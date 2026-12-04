# GPU thermal drift in LLM serving (RunPod, $3 cap)

**Status: completed 2026-12-04.** One RunPod job, pod `b0ypimopi1w1kq`, **RTX 4090 Secure at $0.89/hr** (the planned last fallback: 3090 Community, 3090 Secure and 4090 Community all returned no instances at launch). Wall time **2,755 s**, estimated spend **$0.681** of the $3.00 cap. The pod was terminated; `termination_verification.json` lists zero pods on the account. This is a single 4090 Secure run, not a 3090.

A benchmark-hygiene study: how GPU temperature, SM clocks and power draw drift during LLM serving, and how much throughput changes with run order, warmup and cooldown.

Motivation: in the LinkedIn thread on the vLLM vs SGLang write-up, Mohommed Motahir Alam reported about 52 tok/s falling to 28 tok/s on an RTX 3090 as the card heated, and cools the card before each concurrency level. Our earlier A100 run did not log GPU telemetry, so we could not speak to that effect.

This experiment reuses the earlier protocol (Qwen2.5-7B-Instruct, `vllm bench serve`, random 512 in / 256 out, `--ignore-eos`, seed 42, concurrencies 1/4/16/64) and adds 1-second GPU telemetry plus order and cooldown conditions.

### Telemetry files

The 1-second Prometheus scrape log (`results/pod/telemetry/gpu_metrics.jsonl`) is stored as `gpu_metrics.jsonl.gz` (8.3 MB) because the uncompressed file is 104 MB, over GitHub's 100 MB file limit. Decompress with `gunzip -k results/pod/telemetry/gpu_metrics.jsonl.gz`. The rectangular 1-second nvidia-smi table is in `results/pod/telemetry/gpu_metrics.csv`.

Chart PNGs and that gzip log are also stored as text-safe base64 under `artifacts/binaries/` (the GitHub file API used to publish this repo accepts text). Rebuild the binary files with `bash scripts/materialize_binaries.sh`, or run the **Materialize binary artifacts** workflow, which commits `charts/*.png` and `results/pod/telemetry/gpu_metrics.jsonl.gz`.

## Hypothesis

Under sustained load, a consumer GPU will heat, SM clocks will drop once thermal or power throttle reasons fire, and output tok/s will fall. A typical "no pause between concurrency levels" sweep will then carry leftover heat into later levels, so part of the concurrency curve may be thermal, not algorithmic. Cooling to near-idle between levels should reduce that carry-over. We will measure the size of the effect rather than assume it.

## Method

| | |
|---|---|
| Hardware (preferred) | 1x RTX 3090, Community Cloud first ($0.22/hr live on 2026-12-04), then 3090 Secure ($0.50/hr), then 4090 Community if it appears, then 4090 Secure ($0.89/hr). No auto-fallback to A100 / L40S / H100. |
| Why a 3090 | It is the card in Mohommed's observation, it is the cheapest fit under the cap, and datacenter GPUs often show weaker consumer-style thermal throttling. |
| Engine | **vLLM only**, pin **0.34.0** (same as the published A100 run); if the pin fails to install, the latest compatible build is used and the actual version is recorded. One engine isolates GPU effects. A second engine would duplicate setup and force us to cut thermal phases under the $3 cap. |
| Image | `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` (bash entrypoint, CUDA 12.8). The official `vllm/vllm-openai:v0.34.0` image exists but its entrypoint is `vllm serve`, which would swallow our `dockerArgs`. |
| Model / dtype | Qwen2.5-7B-Instruct, **float16**, max context 4096. float16, not bfloat16: Ampere consumer cards have poor BF16 tensor-core throughput. 7B FP16 should fit a 24 GB card at 512/256 and c64. |
| Client | `vllm bench serve` against the OpenAI-compatible endpoint, random prompts, 512 in / 256 out, `--ignore-eos`, seed 42, infinite request rate. Same client as the earlier study. |
| Telemetry (1 s) | GPU temp (core and memory if exposed), SM and memory clocks, max SM clock, power draw and limit, GPU/memory util, used memory, fan speed, pstate, throttle reasons (active, hw slowdown, sw/hw thermal, sw power cap, and related flags), plus scraped vLLM `/metrics` token and KV-cache counters. |

### Conditions (time-budgeted)

Must-have, in order:

1. Post-load cooldown, then a 90 s idle baseline (records `T_idle`).
2. **Sustained run:** concurrency 16 for 15 minutes, in short bench chunks (~80 prompts each) so we get a tok/s vs time (and vs temp) curve, not one aggregate number.
3. Cooldown until `T_idle + 5 °C` or 8 minutes, whichever first.
4. **Forward sweep, no cooldown:** c1, 4, 16, 64 with the same prompt counts as before (32/64/160/320). This is the usual published-benchmark pattern.

If time remains:

5. Cooldown, then **reverse sweep, no cooldown:** c64, 16, 4, 1.
6. Cooldown, then **forward sweep with cooldown between levels** (Mohommed's habit).

Lower-priority phases are skipped if the remaining watchdog budget is too small. The in-pod script logs every skip in `STATUS`.


## Results (measured)

Run window **09:57:29–10:42:37 WAT (UTC+1)** (script `STATUS` times; telemetry 09:58:01–10:42:38 WAT). vLLM **0.34.0** from the version pin, torch 2.14.0+cu130, `dtype=torch.float16` (checkpoint weights were cast from bfloat16), `enable_prefix_caching=False`. End-of-run vLLM counters: 1,949,696 prompt tokens, 974,848 generation tokens, **0** `local_cache_hit` and **0** `prompt_tokens_cached`. GPU: NVIDIA GeForce RTX 4090, 24,564 MiB, driver 595.112.07, CUDA 13.2 (nvidia-smi), persistence mode on, power limit **450 W** (min 150, max 450), GPU target temperature 84 °C. Memory used peaked at 21,855 of 24,564 MiB. **Every planned phase completed; none were skipped. Every bench file has `failed=0`.**

Idle baseline after post-load cooldown: **T_idle = 26 °C**, cooldown target **31 °C**. Later cooldowns reached 30–31 °C in 35–41 s (the card never stayed hot). Post-load cooldown, which had no target yet, ran ~5 min and ended at 26 °C.

### Sustained concurrency 16 (15 min 8 s wall, 26 × 80-prompt chunks)

Output tok/s was flat. Across 26 chunks: mean **818.01** tok/s, min **816.97** (chunk 17), max **820.12** (chunk 25), standard deviation **0.81** tok/s (0.38% peak-to-peak around the mean). Chunk 1 (starting from 26 °C): **817.55** tok/s. Chunk 26: **819.43** tok/s. First-three-chunk mean 817.63; last-three mean 819.05. There was **no throughput drop** as the card warmed. Correlation of chunk tok/s with mean GPU temp was **+0.09**.

Temperature rose from **26 °C** at the start of chunk 1 to **47 °C** at the end of chunk 26. Per-chunk peaks reached **56 °C**. The full-run maximum was **58 °C**, during `forward_nocool` c64 (09:28:02 UTC / 10:28:02 WAT), still well below the 84 °C target / slowdown region. After the first-chunk clock ramp from 210 MHz, SM clocks in the sustained window sat around 2,460–2,730 MHz (chunk means about 2,636–2,671 MHz) against a rated max of 3,105 MHz. Chunk-mean power was about 257–267 W, with instantaneous peaks up to 438 W in this phase.

The tok/s panel in the sustained chart is zoomed to 817–820 so that the small variation is visible; that variation is not a downward drift.

### Sweeps: forward no-cooldown vs reverse no-cooldown vs forward with cooldown

The cooldown protocol did what it was supposed to do to start temperature: after a cooldown, a level started at 30–31 °C; without a pause, the next level started at 41–42 °C. Throughput still matched to a few tenths of a percent.

| concurrency | prompts | forward, no cooldown | reverse, no cooldown | forward, with cooldown |
|---|---|---|---|---|
| 1 | 32 | 62.5 tok/s (start 31 °C) | 62.5 (42 °C) | 62.6 (31 °C) |
| 4 | 64 | 236.1 (42 °C) | 236.3 (42 °C) | 236.2 (31 °C) |
| 16 | 160 | 818.2 (41 °C) | 819.3 (42 °C) | 819.1 (30 °C) |
| 64 | 320 | 2024.1 (42 °C) | 2017.4 (31 °C) | 2022.6 (31 °C) |

The largest tok/s gap is at c64: reverse, no cooldown is **6.7 tok/s (0.33%)** below forward, no cooldown. That reverse c64 run *started cooler* (31 °C vs 42 °C) and was slightly slower, which is the opposite of a leftover-heat penalty. Mean GPU temp during c64 was higher without a pre-level cooldown (50.1 °C forward no-cool vs 45.5 °C reverse vs 44.8 °C forward with cooldown), but that did not show up as a throughput loss. Time per output token (p50) at c64 was 28.87 / 29.11 / 29.29 ms.

TTFT is noisier and should not be over-read: at c64, p50 was 748 / 746 / 572 ms, but the means were 849 / 837 / 811 ms, p99 was about 3,000 ms on all three, and the standard deviation was about 570–580 ms.

### Throttling and power

In 2,677 one-second samples:

| reason | samples Active |
|---|---|
| `gpu_idle` | 669 (idle and cooldown, as expected) |
| `sw_power_cap` | 175 (6.5%) |
| `hw_slowdown` | **0** |
| `hw_thermal_slowdown` | **0** |
| `sw_thermal_slowdown` | **0** |
| `hw_power_brake_slowdown` | **0** |

`sw_power_cap` is software power-limit regulation, not thermal throttle. Instantaneous power draw peaked at **460.13 W** (during `forward_cool` c64) against the 450 W cap. Under high GPU util (≥80%, 1,522 samples), SM clocks were 2,460–2,730 MHz (median 2,715) and had a **−0.64** correlation with temperature — clocks eased a little as the card warmed — but that did not produce a tok/s drop at c16, and no thermal event flag fired.

### Charts and tables

- `charts/sustained_tok_s_temp_clocks_power.png` — tok/s by chunk, plus temp / SM clocks / power vs time for the sustained window
- `charts/sweep_comparison.png` — throughput and start temperature for the three sweeps
- `charts/throttle_reasons.png` — 1 s throttle / event flags over the whole run
- `charts/telemetry_timeline.png` — full-run temp, clocks, power, util, and flags
- `charts/tok_s_vs_temp.png` — sustained chunk tok/s vs mean temp
- `results/bench_with_telemetry.csv`, `results/sustained_windows.csv`, `results/sweep_pivot_tok_s.csv`, `results/sweep_pivot_temp_start.csv`, `results/phase_summary.csv`, `results/final_vllm_counters.json`

### Caveats and data notes

- **This is one RTX 4090 on RunPod Secure Cloud, not a 3090, and not a consumer chassis.** At launch (09:57 WAT) 3090 Community, 3090 Secure and 4090 Community all returned `SUPPLY_CONSTRAINT`. This card stayed at or below 58 °C under up to 460 W, far from the 84 °C target temperature. It does not test Mohommed's 52→28 tok/s observation on a 3090, and it should not be generalised to every 4090 either.
- One run, no repeats. Sweep tok/s differences under 0.4% are within the kind of chunk-to-chunk scatter seen in the sustained series (std 0.81 tok/s at c16).
- `fan.speed` was **0% in all 2,677 samples**, including the pre-run `nvidia-smi -q` at 27 °C. We cannot tell whether the fan sensor is unimplemented on this chassis or the fan was actually stopped. The low temperatures under high power are consistent with strong chassis cooling.
- `temperature.memory` was **N/A** on this board.
- vLLM `/metrics` returned `URLError` for the first **146** samples while the server was starting, then succeeded for **2,531** samples. Throughput figures above come from `vllm bench serve` JSON, not from those counters.
- SM clocks never reached the advertised 3,105 MHz max (peak **2,730** MHz). That is boost / power behaviour, not a missing-data issue.
- The NVIDIA lifetime “SW Power Capping” counter was already large at pod start; cap time in this report uses our 1 s Active flags, not that counter.
- Prefix caching was disabled on purpose so repeated seed-42 prompts would not inflate later chunks.

## Cost vs the $3 cap

Live prices and stock were queried from RunPod GraphQL at **2026-12-04 09:43 WAT (UTC+1)**. The REST API (`rest.runpod.io`) was not reachable from this box (SSL EOF), same as the earlier experiment. `lowestPrice` was queried separately for community and secure cloud; the unfiltered stock field can mix a community list price with secure stock and should not be trusted alone.

| GPU | Cloud | List $/hr | Stock 09:43 WAT | Stock 09:47 WAT | Typical 132 min | Conservative | Watchdog max at $2.50 |
|---|---|---|---|---|---|---|---|
| RTX 3090 | Community | **0.22** | Low | Low | **$0.48** | ~$0.61 | 11.36 h |
| RTX 3090 | Secure | **0.50** | Low | **None** | **$1.10** | ~$1.38 | 5.00 h |
| RTX 4090 | Community | **0.34** | **None** | Low | **$0.75** | ~$0.94 | 7.35 h |
| RTX 4090 | Secure | **0.89** | Low | Low | **$1.96** | tight; later phases may be skipped | 2.81 h |

Stock flickered in about four minutes (3090 Secure dropped out; 4090 Community appeared). List prices did not change. The orchestrator retries the preference list at launch time and does not treat a earlier stock reading as a reservation. 4090 Community typical cost is 132/60 × $0.34 = $0.75.

Itemized **time estimates** (not measured; scaled conservatively from the earlier A100 run, where a full vLLM sweep after server start was only a few minutes, plus slower community image pulls):

| Step | Typical min | Conservative min |
|---|---|---|
| Pod boot + image pull | 15 | 25 |
| vLLM install + model download | 8 | 15 |
| Server start | 2 | 3 |
| Post-load cooldown + 90 s idle baseline | 8 | 10 |
| Sustained c16 (15 min) | 15 | 15 |
| Cooldown | 6 | 8 |
| Forward sweep, no cooldown | 15 | 20 |
| Cooldown | 6 | 8 |
| Reverse sweep, no cooldown | 15 | 20 |
| Cooldown | 6 | 8 |
| Forward sweep with inter-level cooldown | 33 | 44 |
| Fetch + terminate buffer | 3 | 5 |
| **Total** | **~132** | **~181** |

The conservative full protocol is fine on a 3090. On a 4090 Secure it would press the $2.50 usable budget, so the orchestrator shortens cooldowns to 5 minutes on GPUs ≥ $0.70/hr and the in-pod script skips reverse / with-cooldown sweeps if time is short. The must-have subset (setup + sustained + one forward sweep) is about 72 typical / 101 conservative minutes, or about $1.07 / $1.50 on a 4090 Secure.

Hard cap **$3.00**. Safety margin **$0.50**. Usable budget **$2.50**. Account balance at query time was about **$13.27**, with **$0/hr** current spend and **no pods running**.

Those dollar figures for run length were pre-run estimates. **Actual:** RTX 4090 Secure at **$0.89/hr**, **2,755 s**, estimated spend **$0.681** (`results/spend_ledger.json`), under the $3.00 cap and $0.50 margin. The job finished every phase in about 46 minutes of billed time because image pull, install and cooldowns were faster than the conservative plan.

## Safety (so the cap cannot be exceeded)

- Orchestrator default is a **dry run**. A pod is created only with `--launch`.
- Watchdog wall time is `(cap − margin) / actual costPerHr`.
- Three independent terminations: box-side `finally`, a detached `watchdog.py` process, and an in-pod self-destruct timer.
- 25-minute boot timeout and 30-minute no-progress timeout.
- After terminate, the orchestrator lists account pods and writes `results/termination_verification.json`. It retries terminate if our pod is still present.
- No auto-fallback onto A100 / L40S / H100: those rates do not leave a safe margin for this protocol, and they are less relevant to the question.

## How to re-run (do not launch without a new go-ahead)

```bash
# Dry run: refresh live prices, list candidates, create nothing
RUNPOD_API_KEY=... python3 scripts/orchestrate.py

# Launch a pod (only after an explicit go-ahead)
RUNPOD_API_KEY=... python3 scripts/orchestrate.py --launch

# After results are fetched
python3 scripts/analyze.py
```

## Repo layout

```
configs/experiment.json      # cap, GPU preference, durations, model, dtype
scripts/orchestrate.py       # dry-run by default; --launch deploys
scripts/watchdog.py          # detached hard stop
scripts/run_on_pod.sh        # in-pod protocol
scripts/telemetry.py         # 1 s nvidia-smi + vLLM /metrics logger
scripts/fetch_results.py     # manual pull if needed
scripts/analyze.py           # summary CSV + charts (after a run)
results/gpu_prices_2026-12-04.json
results/pod/                 # fetched run artifacts (telemetry JSONL is gzipped; see above)
results/bench_with_telemetry.csv
charts/*.png
```

## Uncertainties going in (and what happened)

Stock, cooling and driver concerns from the pre-run plan are recorded above in **Caveats and data notes**. In short: the 3090s were not available, the 4090 Secure never entered a thermal-throttle regime, and several sensors (fan, memory temp) were 0 or N/A. We do not invent 3090 numbers from this run.
