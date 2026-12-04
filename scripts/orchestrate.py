#!/usr/bin/env python3
"""Box-side orchestrator for the GPU thermal-drift study.

Preflight -> pick a 3090/4090 under the cap -> create pod -> poll -> fetch
results -> ALWAYS terminate (finally + detached watchdog + in-pod self-destruct)
-> verify no pods remain.

Uses RunPod GraphQL (api.runpod.io) only; rest.runpod.io is not reachable from this box.

Safety:
  Default is a dry run. A pod is created only with --launch.
  Hard cap and safety margin come from configs/experiment.json.
  max_seconds = (spend_cap - safety_margin) / actual_costPerHr * 3600.

Usage:
  RUNPOD_API_KEY=... python3 scripts/orchestrate.py            # dry run
  RUNPOD_API_KEY=... python3 scripts/orchestrate.py --dry-run  # same
  RUNPOD_API_KEY=... python3 scripts/orchestrate.py --launch   # actually create a pod
"""
from __future__ import annotations

import base64, json, os, signal, sys, threading, time, pathlib, datetime, tarfile, io, subprocess

import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs/experiment.json").read_text())
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
KEY = os.environ.get("RUNPOD_API_KEY", "")
GQL = "https://api.runpod.io/graphql"
LEDGER = RES / "spend_ledger.json"
NOCACHE = {"Cache-Control": "no-cache"}
LAUNCH = "--launch" in sys.argv
DRY = (not LAUNCH) or ("--dry-run" in sys.argv)
POD_NAME = CFG.get("pod_name", "gpu-thermal-drift")


def gql(query, variables=None):
    r = requests.post(
        GQL,
        json={"query": query, "variables": variables or {}},
        headers={"Authorization": f"Bearer {KEY}"},
        timeout=30,
    )
    if r.status_code != 200:
        raise RuntimeError(f"GraphQL HTTP {r.status_code}: {r.text[:300]}")
    j = r.json()
    if j.get("errors"):
        raise RuntimeError(f"GraphQL errors: {j['errors']}")
    return j["data"]


def log(*a):
    msg = f"[{datetime.datetime.now().isoformat(timespec='seconds')}] " + " ".join(map(str, a))
    print(msg, flush=True)
    with open(RES / "orchestrator.log", "a") as f:
        f.write(msg + "\n")


def list_pods():
    return gql("query { myself { pods { id name desiredStatus costPerHr } } }")["myself"]["pods"]


def per_cloud_price_and_stock():
    """Query list price and filtered lowestPrice stock for each preference."""
    types = gql(
        """query { gpuTypes { id displayName memoryInGb communityPrice securePrice
             lowestPrice(input:{gpuCount:1}){ uninterruptablePrice stockStatus } } }"""
    )["gpuTypes"]
    by = {t["id"]: t for t in types}
    out = []
    q = """query($id: String, $lp: GpuLowestPriceInput) {
      gpuTypes(input: {id: $id}) {
        id displayName communityPrice securePrice
        lowestPrice(input: $lp) { uninterruptablePrice stockStatus availableGpuCounts }
      }
    }"""
    for p in CFG["gpu_preference"]:
        t = by.get(p["gpuTypeId"])
        if not t:
            out.append({**p, "error": "unknown gpuTypeId"})
            continue
        list_price = t["communityPrice"] if p["cloudType"] == "COMMUNITY" else t["securePrice"]
        secure = p["cloudType"] == "SECURE"
        try:
            r = gql(q, {"id": p["gpuTypeId"], "lp": {"gpuCount": 1, "secureCloud": secure}})
            gt = (r.get("gpuTypes") or [None])[0] or {}
            lp = gt.get("lowestPrice") or {}
            stock = lp.get("stockStatus")
            lowest = lp.get("uninterruptablePrice")
        except Exception as e:
            stock, lowest = None, None
            log("stock query failed", p, type(e).__name__, str(e)[:160])
        out.append({
            **p,
            "displayName": t.get("displayName"),
            "memoryInGb": t.get("memoryInGb"),
            "list_price_usd_hr": list_price,
            "lowest_uninterruptable_usd_hr": lowest,
            "stockStatus": stock,
        })
    return out, by


def candidates(rows):
    budget = CFG["spend_cap_usd"] - CFG["safety_margin_usd"]
    out = []
    for r in rows:
        price = r.get("list_price_usd_hr")
        if not price:
            continue
        hours = budget / price
        if hours < CFG["min_runtime_hours_for_gpu"]:
            log(f"skip {r['gpuTypeId']} {r['cloudType']} ${price}/hr -> {hours:.2f} h < min")
            continue
        out.append(r | {"max_hours": hours})
    return out


def pack_pod_scripts() -> str:
    """tar.gz of the in-pod scripts, base64-encoded for the env payload."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("run_on_pod.sh", "telemetry.py"):
            path = ROOT / "scripts" / name
            tar.add(path, arcname=name)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    if not KEY:
        sys.exit("RUNPOD_API_KEY missing")
    me = gql("query { myself { id clientBalance currentSpendPerHr pods { id name desiredStatus } } }")["myself"]
    log("auth ok; balance", me["clientBalance"], "spend/hr", me["currentSpendPerHr"],
        "existing pods", [p["id"] for p in me["pods"]])
    if me["pods"]:
        log("WARNING: account already has pods:", me["pods"])

    rows, _ = per_cloud_price_and_stock()
    stamp = datetime.datetime.now().strftime("%Y-%m-%d")
    price_path = RES / f"gpu_prices_{stamp}.json"
    snap = {
        "queried_at_wat": datetime.datetime.now().isoformat(timespec="seconds"),
        "rows": rows,
    }
    if price_path.exists():
        prev = {}
        try:
            prev = json.loads(price_path.read_text())
            history = prev.get("snapshots") or ([prev] if "rows" in prev else [])
        except Exception:
            history = []
        payload = {
            "source": prev.get("source") if isinstance(prev, dict) else None,
            "zone_note": "queried_at timestamps are Africa/Lagos (WAT, UTC+1), the box-local zone.",
            "snapshots": history + [snap],
        }
        price_path.write_text(json.dumps(payload, indent=2))
    else:
        price_path.write_text(json.dumps({"zone_note": "queried_at timestamps are Africa/Lagos (WAT, UTC+1), the box-local zone.", "snapshots": [snap]}, indent=2))
    for r in rows:
        log(
            f"live {r.get('displayName') or r['gpuTypeId']} {r['cloudType']} "
            f"list=${r.get('list_price_usd_hr')}/hr lowestU={r.get('lowest_uninterruptable_usd_hr')} "
            f"stock={r.get('stockStatus')}"
        )

    cands = candidates(rows)
    budget = CFG["spend_cap_usd"] - CFG["safety_margin_usd"]
    for c in cands:
        log(f"candidate {c['gpuTypeId']} {c['cloudType']} ${c['list_price_usd_hr']}/hr -> max {c['max_hours']:.2f} h (budget ${budget})")

    if not cands:
        raise RuntimeError("No preferred GPU fits the budget")

    if DRY:
        log("dry run; not creating a pod. Pass --launch (and not --dry-run) to deploy.")
        return

    script_b64 = pack_pod_scripts()
    env_base = {
        "MODEL": CFG["model"],
        "INPUT_LEN": CFG["input_len"],
        "OUTPUT_LEN": CFG["output_len"],
        "SEED": CFG["seed"],
        "MAX_MODEL_LEN": CFG["max_model_len"],
        "DTYPE": CFG["dtype"],
        "CONCS": " ".join(map(str, CFG["concurrencies"])),
        "SUSTAINED_CONCURRENCY": CFG["sustained_concurrency"],
        "SUSTAINED_SECONDS": CFG["sustained_seconds"],
        "IDLE_BASELINE_SECONDS": CFG["idle_baseline_seconds"],
        "COOLDOWN_MAX_SECONDS": CFG["cooldown_max_seconds"],
        "COOLDOWN_DELTA_C": CFG["cooldown_delta_c"],
        "VLLM_VERSION_PIN": CFG["vllm_version_pin"],
        "TELEMETRY_INTERVAL": CFG["telemetry_interval_seconds"],
        "SCRIPT_B64": script_b64,
    }
    # dockerArgs extracts the tarball and runs run_on_pod.sh. Works with a bash entrypoint
    # (the preferred PyTorch image). The official vLLM image entrypoint is 'vllm serve'
    # and is intentionally not used.
    docker_cmd = (
        "bash -c 'echo $SCRIPT_B64 | base64 -d > /tmp/exp.tgz && "
        "mkdir -p /opt/experiment && tar -xzf /tmp/exp.tgz -C /opt/experiment && "
        "bash /opt/experiment/run_on_pod.sh'"
    )

    inp = {
        "gpuCount": 1,
        "name": POD_NAME,
        "imageName": CFG["image_preferred"],
        "containerDiskInGb": CFG["container_disk_gb"],
        "volumeInGb": 0,
        "ports": "8000/http",
        "supportPublicIp": False,
        "allowedCudaVersions": CFG["allowed_cuda_versions"],
        "dockerArgs": docker_cmd,
        "env": [{"key": k, "value": str(v)} for k, v in env_base.items()],
    }

    pod_id, t0, rate, max_s = None, None, None, None
    stop = threading.Event()

    def terminate(reason):
        if pod_id:
            for i in range(5):
                try:
                    gql("mutation($i:PodTerminateInput!){ podTerminate(input:$i) }", {"i": {"podId": pod_id}})
                    log("TERMINATED", pod_id, "reason:", reason)
                    return
                except Exception as e:
                    log("terminate retry", i, e)
                    time.sleep(5)

    def watchdog():
        if max_s and not stop.wait(max_s):
            log("WATCHDOG fired")
            terminate("watchdog")
            os.kill(os.getpid(), signal.SIGTERM)

    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))

    try:
        d = None
        chosen = None
        for c in cands:
            price = c["list_price_usd_hr"]
            hours = budget / price
            this_max = int(min(hours, CFG.get('max_wall_hours', hours)) * 3600)
            # On the more expensive 4090, shorten cooldowns so the must-have phases fit.
            cool = CFG["cooldown_max_seconds"]
            if price >= 0.7:
                cool = min(cool, 300)
            env_map = {e["key"]: e for e in inp["env"]}
            if "MAX_SECONDS" not in env_map:
                inp["env"].append({"key": "MAX_SECONDS", "value": str(max(60, this_max - 120))})
                env_map = {e["key"]: e for e in inp["env"]}
            env_map["MAX_SECONDS"]["value"] = str(max(60, this_max - 120))
            env_map["COOLDOWN_MAX_SECONDS"]["value"] = str(cool)
            inp.update(gpuTypeId=c["gpuTypeId"], cloudType=c["cloudType"])
            log("trying deploy", c["gpuTypeId"], c["cloudType"], "max_s", this_max, "cooldown", cool)
            try:
                d = gql(
                    "mutation($i:PodFindAndDeployOnDemandInput){ podFindAndDeployOnDemand(input:$i){ id costPerHr machineId } }",
                    {"i": inp},
                )["podFindAndDeployOnDemand"]
                if d and d.get("id"):
                    chosen, max_s = c, this_max
                    break
            except Exception as e:
                log("deploy failed on", c["gpuTypeId"], c["cloudType"], str(e)[:240])
                d = None
        if not d:
            raise RuntimeError("could not deploy on any preferred GPU (3090/4090). Not falling back to A100/L40S/H100.")

        pod_id, t0, rate = d["id"], time.time(), float(d["costPerHr"] or chosen["list_price_usd_hr"])
        max_s = min(max_s, int(budget / rate * 3600))
        # Keep in-pod self-destruct in sync with the actual billed rate.
        log("created pod", pod_id, "gpu", inp["gpuTypeId"], inp["cloudType"], "rate", rate, "max_s", max_s)
        subprocess.Popen(
            [sys.executable, str(ROOT / "scripts/watchdog.py"), pod_id, str(max_s)],
            start_new_session=True,
            stdout=open(RES / "watchdog.log", "a"),
            stderr=subprocess.STDOUT,
        )
        LEDGER.write_text(json.dumps({"pod_id": pod_id, "rate": rate, "start": t0, "max_s": max_s}))
        threading.Thread(target=watchdog, daemon=True).start()

        base = f"https://{pod_id}-8000.proxy.runpod.net"
        last, t_change, booted = "", time.time(), False
        while True:
            time.sleep(30)
            if not booted and time.time() - t0 > 25 * 60:
                raise RuntimeError("pod never served STATUS within 25 min")
            if booted and time.time() - t_change > 30 * 60:
                raise RuntimeError("no progress for 30 min")
            try:
                rr = requests.get(f"{base}/STATUS?t={time.time()}", timeout=15, headers=NOCACHE)
                if rr.status_code != 200:
                    continue
                st = rr.text
            except Exception:
                continue
            if st != last:
                log("STATUS:\n" + st)
                last, t_change, booted = st, time.time(), True
            try:
                pl = requests.get(f"{base}/pod.log?t={time.time()}", timeout=15, headers=NOCACHE).text.splitlines()[-2:]
                log("pod.log tail:", pl)
            except Exception:
                pass
            if "ALL_DONE" in st or "SELF-DESTRUCT" in st:
                break

        import re
        for sub in ["", "raw/", "telemetry/", "bench/"]:
            try:
                idx = requests.get(f"{base}/{sub}?t={time.time()}", timeout=15, headers=NOCACHE).text
            except Exception as e:
                log("fetch index failed", sub, e)
                continue
            (RES / "pod" / sub).mkdir(parents=True, exist_ok=True)
            for name in re.findall(r'href="([^"/?]+)"', idx):
                if name in (".", ".."):
                    continue
                try:
                    (RES / "pod" / sub / name).write_bytes(
                        requests.get(f"{base}/{sub}{name}?t={time.time()}", timeout=60, headers=NOCACHE).content
                    )
                    log("fetched", sub + name)
                except Exception as e:
                    log("fetch failed", sub + name, e)
        log("fetched results")
    finally:
        stop.set()
        terminate("finally")
        if t0:
            secs = time.time() - t0
            spend = {
                "pod_id": pod_id,
                "rate_usd_hr": rate,
                "seconds": round(secs),
                "est_spend_usd": round(rate * secs / 3600, 3),
                "cap_usd": CFG["spend_cap_usd"],
            }
            LEDGER.write_text(json.dumps(spend, indent=1))
            log("spend", spend)
        time.sleep(10)
        pods = list_pods()
        ours = [p for p in pods if p["id"] == pod_id or p["name"] == POD_NAME]
        (RES / "termination_verification.json").write_text(
            json.dumps({"all_pods": pods, "pods_from_this_run": ours}, indent=1)
        )
        log("VERIFY pods on account:", pods, "| from this run:", ours)
        if ours:
            log("WARNING: pods from this run are still present; retrying terminate")
            terminate("verification-retry")
            time.sleep(8)
            pods = list_pods()
            ours = [p for p in pods if p["id"] == pod_id or p["name"] == POD_NAME]
            (RES / "termination_verification.json").write_text(
                json.dumps({"all_pods": pods, "pods_from_this_run": ours, "retried": True}, indent=1)
            )
            log("VERIFY after retry:", pods, "| from this run:", ours)


if __name__ == "__main__":
    main()
