#!/usr/bin/env bash
# Runs INSIDE the RunPod pod. Installs vLLM if needed, serves Qwen2.5-7B-Instruct,
# logs GPU telemetry at 1s, and runs the thermal-hygiene protocol:
#   idle baseline, sustained c16 load, forward/reverse concurrency sweeps
#   without cooldown, and a forward sweep with inter-level cooldown.
# Serves /results over HTTP on :8000 so the orchestrator can pull them.
# Time-budgeted: lower-priority phases are skipped if we are close to MAX_SECONDS.
set -uo pipefail
R=/results
mkdir -p $R/raw $R/telemetry $R/bench
export RESULTS_DIR=$R
exec > >(tee -a $R/pod.log) 2>&1
cd $R && nohup python3 -m http.server 8000 >/dev/null 2>&1 &
echo "unknown" > $R/PHASE
echo "start $(date -u +%FT%TZ)" > $R/STATUS
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd || echo /opt/experiment)"

# --- in-pod self-destruct (independent of the box-side watchdog) ---
if [ -n "${MAX_SECONDS:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  ( sleep "$MAX_SECONDS"
    echo "SELF-DESTRUCT $(date -u +%FT%TZ)" >> $R/STATUS
    echo "self_destruct" > $R/PHASE
    pip install -q runpod >/dev/null 2>&1 || pip install -q --break-system-packages runpod >/dev/null 2>&1
    python3 -c "import runpod,os; runpod.api_key=os.environ['RUNPOD_API_KEY']; runpod.terminate_pod(os.environ['RUNPOD_POD_ID'])"
  ) &
fi

MODEL=${MODEL:?}
IN=${INPUT_LEN:-512}
OUT=${OUTPUT_LEN:-256}
SEED=${SEED:-42}
MAXLEN=${MAX_MODEL_LEN:-4096}
DTYPE=${DTYPE:-float16}
CONCS=${CONCS:-"1 4 16 64"}
SUSTAINED_C=${SUSTAINED_CONCURRENCY:-16}
SUSTAINED_S=${SUSTAINED_SECONDS:-900}
IDLE_S=${IDLE_BASELINE_SECONDS:-90}
COOL_MAX=${COOLDOWN_MAX_SECONDS:-480}
COOL_DELTA=${COOLDOWN_DELTA_C:-5}
VLLM_PIN=${VLLM_VERSION_PIN:-0.34.0}
START_MONO=$(date +%s)
MAX_SECONDS=${MAX_SECONDS:-7200}
# Leave a buffer to fetch results and terminate cleanly.
RESERVE_S=180
declare -A NP=( [1]=32 [4]=64 [16]=160 [32]=192 [64]=320 [128]=512 )

log_status() { echo "$* $(date -u +%FT%TZ)" >> $R/STATUS; echo "STATUS: $*"; }
set_phase() { echo "$1" > $R/PHASE; log_status "phase $1"; }
remaining() { echo $(( MAX_SECONDS - ($(date +%s) - START_MONO) - RESERVE_S )); }
have_time() { [ "$(remaining)" -ge "${1:-60}" ]; }

# ---------- GPU identity (static) ----------
nvidia-smi --query-gpu=name,memory.total,driver_version,pci.bus_id,power.min_limit,power.max_limit,power.limit --format=csv > $R/gpu.csv 2>&1 || true
nvidia-smi -q > $R/nvidia_smi_q.txt 2>&1 || true
nvidia-smi > $R/nvidia_smi.txt 2>&1 || true

# ---------- install vLLM ----------
set_phase "install"
pip install -q uv 2>/dev/null || pip install -q --break-system-packages uv
if command -v vllm >/dev/null 2>&1; then
  VLLM=vllm
  VPY=python3
  echo "vllm already on PATH" > $R/vllm_source.txt
else
  uv venv -q /opt/vllm --python 3.11 || uv venv -q /opt/vllm
  if VIRTUAL_ENV=/opt/vllm uv pip install -q "vllm==${VLLM_PIN}"; then
    echo "vllm==${VLLM_PIN} from pip" > $R/vllm_source.txt
  else
    echo "pin ${VLLM_PIN} failed, installing latest vllm" >> $R/vllm_source.txt
    VIRTUAL_ENV=/opt/vllm uv pip install -q vllm || { log_status "FAIL_VLLM_INSTALL"; echo "FAIL_VLLM_INSTALL" > $R/PHASE; exit 1; }
  fi
  VLLM=/opt/vllm/bin/vllm
  VPY=/opt/vllm/bin/python
  export PATH=/opt/vllm/bin:$PATH
fi
$VPY -c "import vllm,torch; print('vllm', vllm.__version__); print('torch', torch.__version__); print('cuda', torch.version.cuda)" > $R/vllm_version.txt 2>&1
(nvidia-smi | head -n 15; nvcc --version 2>/dev/null | tail -2; which $VLLM) > $R/toolchain.txt 2>&1

# ---------- model ----------
set_phase "download_model"
if [ -d /models/m ] && [ -f /models/m/config.json ]; then
  echo "model already present" >> $R/vllm_source.txt
else
  mkdir -p /models/m
  if command -v hf >/dev/null 2>&1; then
    hf download "$MODEL" --local-dir /models/m --exclude "*.pth" "original/*" || $VPY -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL', local_dir='/models/m', ignore_patterns=['*.pth','original/*'])"
  elif [ -x /opt/vllm/bin/huggingface-cli ]; then
    /opt/vllm/bin/huggingface-cli download "$MODEL" --local-dir /models/m --exclude "*.pth" "original/*"
  else
    $VPY -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL', local_dir='/models/m', ignore_patterns=['*.pth','original/*'])"
  fi
fi
log_status "installed+downloaded"

# ---------- telemetry (whole run) ----------
TELE=${SCRIPT_DIR}/telemetry.py
if [ ! -f "$TELE" ] && [ -n "${TELEMETRY_B64:-}" ]; then
  echo "$TELEMETRY_B64" | base64 -d > /tmp/telemetry.py
  TELE=/tmp/telemetry.py
fi
set_phase "telemetry_start"
nohup python3 "$TELE" > $R/telemetry/logger.log 2>&1 &
TELE_PID=$!
sleep 2

# ---------- server ----------
set_phase "server_start"
$VLLM serve /models/m --served-model-name bench --dtype "$DTYPE" \
  --max-model-len "$MAXLEN" --port 30000 --seed "$SEED" \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching \
  > $R/server_vllm.log 2>&1 &
SPID=$!
wait_up() { for i in $(seq 1 180); do curl -sf localhost:30000/v1/models >/dev/null && return 0; sleep 5; done; return 1; }
if ! wait_up; then
  log_status "FAIL_VLLM_START"
  set_phase "fail_server"
  kill $TELE_PID 2>/dev/null || true
  exit 1
fi
log_status "server_up"

gpu_temp() {
  nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' '
}

# Cooldown until temp <= target or COOL_MAX seconds. Target is written to /results/T_IDLE after baseline.
cooldown() {
  local reason="$1"
  local target="${2:-}"
  set_phase "cooldown_${reason}"
  local t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "$COOL_MAX" ]; do
    if ! have_time 30; then echo "cooldown cut short (time budget)"; break; fi
    local t=$(gpu_temp)
    echo "cooldown ${reason} temp=${t} target=${target:-none} elapsed=$(( $(date +%s) - t0 ))s"
    if [ -n "$target" ] && [ -n "$t" ] && [ "$t" -le "$target" ] 2>/dev/null; then
      break
    fi
    sleep 5
  done
  log_status "cooldown_${reason}_done temp=$(gpu_temp)"
}

run_bench() {
  local tag="$1" c="$2" nprompts="$3"
  $VLLM bench serve --backend openai --base-url http://localhost:30000 --endpoint /v1/completions \
    --model bench --tokenizer /models/m --dataset-name random \
    --random-input-len "$IN" --random-output-len "$OUT" \
    --ignore-eos --num-prompts "$nprompts" --max-concurrency "$c" \
    --request-rate inf --seed "$SEED" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --result-dir $R/raw --result-filename "${tag}.json" \
    > $R/bench/${tag}.log 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then log_status "FAIL_${tag}"; fi
  return $rc
}

# ---------- post-load cooldown, then idle baseline ----------
# After weights load the card may already be warm; cool first, then measure idle.
cooldown "post_load"   # no target yet
set_phase "idle_baseline"
sleep "$IDLE_S"
IDLE_TEMP=$(gpu_temp)
echo "$IDLE_TEMP" > $R/T_IDLE
# Cool to idle + delta on later cooldowns.
if [ -n "$IDLE_TEMP" ]; then
  TARGET=$(( IDLE_TEMP + COOL_DELTA ))
else
  TARGET=""
fi
echo "$TARGET" > $R/T_COOL_TARGET
log_status "idle_temp=${IDLE_TEMP} cool_target=${TARGET}"

# ---------- Phase A (must-have): sustained load at fixed concurrency ----------
if have_time $(( SUSTAINED_S + 60 )); then
  set_phase "sustained_c${SUSTAINED_C}"
  end=$(( $(date +%s) + SUSTAINED_S ))
  chunk=0
  # ~80 prompts at c16 is usually 1-2 min on a 3090; we loop until the clock runs out.
  while [ $(date +%s) -lt $end ]; do
    chunk=$((chunk + 1))
    set_phase "sustained_c${SUSTAINED_C}_chunk${chunk}"
    run_bench "sustained_c${SUSTAINED_C}_chunk${chunk}" "$SUSTAINED_C" 80 || true
    log_status "done sustained chunk ${chunk}"
  done
  log_status "done sustained"
  cooldown "after_sustained" "$TARGET"
else
  log_status "SKIP_SUSTAINED_no_time remaining=$(remaining)"
fi

run_sweep() {
  local name="$1"          # e.g. forward_nocool
  local cool_between="$2"  # yes/no
  shift 2
  local levels=("$@")
  local i=0
  for c in "${levels[@]}"; do
    i=$((i + 1))
    if ! have_time 120; then
      log_status "SKIP_${name}_c${c}_no_time remaining=$(remaining)"
      return
    fi
    set_phase "${name}_c${c}"
    run_bench "${name}_c${c}" "$c" "${NP[$c]:-$((c*5))}" || true
    log_status "done ${name} c${c}"
    if [ "$cool_between" = "yes" ] && [ $i -lt ${#levels[@]} ]; then
      cooldown "between_${name}_c${c}" "$TARGET"
    fi
  done
}

# ---------- Phase B (must-have): forward sweep, no cooldown between levels ----------
if have_time 300; then
  run_sweep "forward_nocool" no $CONCS
  cooldown "after_forward_nocool" "$TARGET"
else
  log_status "SKIP_forward_nocool_no_time remaining=$(remaining)"
fi

# ---------- Phase C (should): reverse sweep, no cooldown ----------
if have_time 300; then
  # shellcheck disable=SC2086
  # reverse the configured list
  REV=""
  for c in $CONCS; do REV="$c $REV"; done
  run_sweep "reverse_nocool" no $REV
  cooldown "after_reverse_nocool" "$TARGET"
else
  log_status "SKIP_reverse_nocool_no_time remaining=$(remaining)"
fi

# ---------- Phase D (should): forward sweep WITH cooldown between levels ----------
if have_time 480; then
  run_sweep "forward_cool" yes $CONCS
else
  log_status "SKIP_forward_cool_no_time remaining=$(remaining)"
fi

# ---------- done ----------
set_phase "all_done"
log_status "ALL_DONE"
touch $R/STOP_TELEMETRY
sleep 2
kill $TELE_PID 2>/dev/null || true
# Keep the HTTP server up so the orchestrator can fetch; do not self-kill here.
sleep infinity
