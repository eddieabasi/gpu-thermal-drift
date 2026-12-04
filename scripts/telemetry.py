#!/usr/bin/env python3
"""1-second GPU + vLLM metrics logger. Runs inside the pod for the whole experiment.

Reads /results/PHASE for the current phase label (the shell updates this file).
Writes /results/telemetry/gpu_metrics.csv and /results/telemetry/gpu_metrics.jsonl.

nvidia-smi field support varies by card; we probe a full field set once and
drop any field that makes the query fail, so logging never blocks the run.
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

R = Path(os.environ.get("RESULTS_DIR", "/results"))
OUT = R / "telemetry"
OUT.mkdir(parents=True, exist_ok=True)
INTERVAL = float(os.environ.get("TELEMETRY_INTERVAL", "1"))
METRICS_URL = os.environ.get("VLLM_METRICS_URL", "http://localhost:30000/metrics")
PHASE_FILE = R / "PHASE"

# Prefer a rich query; fall back if a field is unsupported on this GPU.
FIELD_GROUPS = [
    [
        "timestamp",
        "name",
        "index",
        "uuid",
        "temperature.gpu",
        "temperature.memory",
        "clocks.current.sm",
        "clocks.current.memory",
        "clocks.max.sm",
        "clocks.max.mem",
        "power.draw",
        "power.limit",
        "enforced.power.limit",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
        "fan.speed",
        "pstate",
        "clocks_throttle_reasons.active",
        "clocks_throttle_reasons.gpu_idle",
        "clocks_throttle_reasons.applications_clocks_setting",
        "clocks_throttle_reasons.sw_power_cap",
        "clocks_throttle_reasons.hw_slowdown",
        "clocks_throttle_reasons.hw_thermal_slowdown",
        "clocks_throttle_reasons.hw_power_brake_slowdown",
        "clocks_throttle_reasons.sw_thermal_slowdown",
        "clocks_throttle_reasons.sync_boost",
        "pcie.link.gen.current",
        "pcie.link.width.current",
    ],
    [
        "timestamp",
        "name",
        "index",
        "temperature.gpu",
        "clocks.current.sm",
        "clocks.current.memory",
        "clocks.max.sm",
        "power.draw",
        "power.limit",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
        "fan.speed",
        "pstate",
        "clocks_throttle_reasons.active",
        "clocks_throttle_reasons.hw_slowdown",
        "clocks_throttle_reasons.sw_thermal_slowdown",
        "clocks_throttle_reasons.hw_thermal_slowdown",
        "clocks_throttle_reasons.sw_power_cap",
    ],
    [
        "timestamp",
        "name",
        "temperature.gpu",
        "clocks.current.sm",
        "clocks.current.memory",
        "power.draw",
        "power.limit",
        "utilization.gpu",
        "memory.used",
        "clocks_throttle_reasons.active",
    ],
]

TOKEN_RE = re.compile(
    r"^(?P<name>[\w:]+)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>[-+0-9.eE]+)\s*$"
)
KEEP_METRIC_HINTS = (
    "token",
    "request",
    "cache",
    "throughput",
    "latency",
    "generation",
    "prompt",
    "gpu",
    "prefix",
)


def _event_variant(fields):
    return [f.replace("clocks_throttle_reasons", "clocks_event_reasons") for f in fields]


MIN_GROUP = ["timestamp", "name", "temperature.gpu", "clocks.current.sm", "clocks.current.memory",
             "power.draw", "power.limit", "utilization.gpu", "memory.used"]


def probe_fields() -> list[str]:
    groups = []
    for g in FIELD_GROUPS:
        groups.append(g)
        groups.append(_event_variant(g))
    groups.append(MIN_GROUP)
    for fields in groups:
        cmd = [
            "nvidia-smi",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,nounits",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0 and p.stdout.strip():
            (OUT / "nvidia_smi_fields.json").write_text(
                json.dumps({"fields": fields, "sample_header": p.stdout.splitlines()[0]}, indent=2)
            )
            return fields
        (OUT / "nvidia_smi_probe.log").open("a").write(
            f"failed {fields[0:6]}... rc={p.returncode} err={p.stderr[:300]}\n"
        )
    raise RuntimeError("nvidia-smi query failed for all field groups")


def query_gpu(fields: list[str]) -> dict:
    cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"nvidia_smi_error": p.stderr.strip()[:300]}
    line = p.stdout.strip().splitlines()[0] if p.stdout.strip() else ""
    parts = [x.strip() for x in line.split(",")]
    row = {}
    for k, v in zip(fields, parts):
        row[k] = v
    return row


def scrape_metrics() -> dict:
    try:
        with urllib.request.urlopen(METRICS_URL, timeout=1.5) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        return {"metrics_ok": False, "metrics_error": type(e).__name__}
    out = {"metrics_ok": True}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = TOKEN_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        if not any(h in name.lower() for h in KEEP_METRIC_HINTS):
            continue
        key = name
        labels = m.group("labels")
        if labels:
            # keep a short label suffix so multiple series stay distinct
            key = f"{name}{{{labels[:120]}}}"
        try:
            out[key] = float(m.group("value"))
        except ValueError:
            continue
    return out


def phase() -> str:
    try:
        return PHASE_FILE.read_text().strip() or "unknown"
    except FileNotFoundError:
        return "unknown"


def main() -> None:
    fields = probe_fields()
    csv_path = OUT / "gpu_metrics.csv"
    jsonl_path = OUT / "gpu_metrics.jsonl"
    # Stable CSV header: gpu fields + a few always-present bookkeeping columns.
    # Variable vLLM metric names go to jsonl only, so the CSV stays rectangular.
    header = ["wall_utc", "monotonic_s", "phase", *fields]
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as cf, jsonl_path.open("a") as jf:
        writer = csv.DictWriter(cf, fieldnames=header, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        while True:
            t0 = time.monotonic()
            row = {
                "wall_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "monotonic_s": f"{t0:.3f}",
                "phase": phase(),
            }
            row.update(query_gpu(fields))
            metrics = scrape_metrics()
            writer.writerow(row)
            cf.flush()
            record = dict(row)
            record["vllm_metrics"] = metrics
            jf.write(json.dumps(record) + "\n")
            jf.flush()
            # Stop if a flag file appears (optional clean shutdown).
            if (R / "STOP_TELEMETRY").exists():
                break
            dt = time.monotonic() - t0
            time.sleep(max(0.05, INTERVAL - dt))


if __name__ == "__main__":
    main()
