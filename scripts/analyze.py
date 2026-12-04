#!/usr/bin/env python3
"""Join vllm bench JSON with 1 s GPU telemetry. Write CSVs and charts. Measured values only."""
from __future__ import annotations

import json, pathlib, re, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = pathlib.Path(__file__).resolve().parent.parent
POD = ROOT / "results" / "pod"
OUT = ROOT / "results"
CH = ROOT / "charts"
CH.mkdir(exist_ok=True)

# --- load ---
tel = pd.read_csv(POD / "telemetry" / "gpu_metrics.csv", low_memory=False)
tel["t"] = pd.to_datetime(tel["wall_utc"], utc=True, errors="coerce")
t0 = tel["t"].min()
tel["sec"] = (tel["t"] - t0).dt.total_seconds()
tel["min"] = tel["sec"] / 60.0
NUM = [
    "temperature.gpu", "clocks.current.sm", "clocks.current.memory", "clocks.max.sm",
    "power.draw", "power.limit", "enforced.power.limit", "utilization.gpu",
    "utilization.memory", "memory.used", "memory.total", "fan.speed",
]
for c in NUM:
    if c in tel.columns:
        tel[c] = pd.to_numeric(tel[c], errors="coerce")

tel["gpu_idle"] = tel["clocks_throttle_reasons.gpu_idle"].astype(str).str.lower().eq("active")
tel["sw_power_cap"] = tel["clocks_throttle_reasons.sw_power_cap"].astype(str).str.lower().eq("active")
tel["hw_slowdown"] = tel["clocks_throttle_reasons.hw_slowdown"].astype(str).str.lower().eq("active")
tel["hw_thermal"] = tel["clocks_throttle_reasons.hw_thermal_slowdown"].astype(str).str.lower().eq("active")
tel["sw_thermal"] = tel["clocks_throttle_reasons.sw_thermal_slowdown"].astype(str).str.lower().eq("active")
tel["hw_power_brake"] = tel["clocks_throttle_reasons.hw_power_brake_slowdown"].astype(str).str.lower().eq("active")

rows = []
for f in sorted((POD / "raw").glob("*.json")):
    d = json.loads(f.read_text())
    stem = f.stem
    m = re.match(r"(?P<cond>.+?)_c(?P<c>\d+)(?:_chunk(?P<k>\d+))?$", stem)
    cond, c, k = (m["cond"], int(m["c"]), int(m["k"]) if m["k"] else None) if m else (stem, None, None)
    sub = tel[tel["phase"] == stem].sort_values("t")
    r = dict(
        phase=stem, condition=cond, concurrency=c, chunk=k,
        completed=d.get("completed"), failed=d.get("failed"),
        duration_s=d.get("duration"),
        output_tok_s=d.get("output_throughput"),
        total_tok_s=d.get("total_token_throughput"),
        req_s=d.get("request_throughput"),
        tpot_p50_ms=d.get("median_tpot_ms"), tpot_p99_ms=d.get("p99_tpot_ms"),
        ttft_p50_ms=d.get("median_ttft_ms"), ttft_p99_ms=d.get("p99_ttft_ms"),
        itl_p50_ms=d.get("median_itl_ms"), itl_p99_ms=d.get("p99_itl_ms"),
        n_telemetry_s=int(len(sub)),
        start_utc=sub["t"].iloc[0] if len(sub) else pd.NaT,
        end_utc=sub["t"].iloc[-1] if len(sub) else pd.NaT,
        mid_min=float(sub["min"].median()) if len(sub) else np.nan,
    )
    if len(sub):
        r.update(
            temp_start=float(sub["temperature.gpu"].iloc[0]),
            temp_end=float(sub["temperature.gpu"].iloc[-1]),
            temp_mean=float(sub["temperature.gpu"].mean()),
            temp_max=float(sub["temperature.gpu"].max()),
            sm_mhz_mean=float(sub["clocks.current.sm"].mean()),
            sm_mhz_min=float(sub["clocks.current.sm"].min()),
            sm_mhz_max=float(sub["clocks.current.sm"].max()),
            memclk_mhz_mean=float(sub["clocks.current.memory"].mean()),
            power_w_mean=float(sub["power.draw"].mean()),
            power_w_max=float(sub["power.draw"].max()),
            util_mean=float(sub["utilization.gpu"].mean()),
            frac_sw_power_cap=float(sub["sw_power_cap"].mean()),
            frac_gpu_idle=float(sub["gpu_idle"].mean()),
            frac_hw_thermal=float(sub["hw_thermal"].mean()),
            frac_sw_thermal=float(sub["sw_thermal"].mean()),
            frac_hw_slowdown=float(sub["hw_slowdown"].mean()),
        )
    rows.append(r)

B = pd.DataFrame(rows).sort_values(["condition", "concurrency", "chunk"], na_position="first")
B.to_csv(OUT / "bench_with_telemetry.csv", index=False)

ph = tel.groupby("phase", sort=False).agg(
    start_min=("min", "min"), end_min=("min", "max"), n=("min", "size"),
    temp_mean=("temperature.gpu", "mean"), temp_min=("temperature.gpu", "min"),
    temp_max=("temperature.gpu", "max"), sm_mean=("clocks.current.sm", "mean"),
    power_mean=("power.draw", "mean"), util_mean=("utilization.gpu", "mean"),
    frac_sw_power_cap=("sw_power_cap", "mean"), frac_gpu_idle=("gpu_idle", "mean"),
).reset_index()
ph.to_csv(OUT / "phase_summary.csv", index=False)

S = B[B.condition == "sustained"].sort_values("chunk").copy()
S.to_csv(OUT / "sustained_windows.csv", index=False)
W = B[B.condition.isin(["forward_nocool", "reverse_nocool", "forward_cool"])].copy()
piv_tok = W.pivot_table(index="concurrency", columns="condition", values="output_tok_s")
piv_tok = piv_tok.reindex(columns=["forward_nocool", "reverse_nocool", "forward_cool"])
piv_tok.to_csv(OUT / "sweep_pivot_tok_s.csv")
W.pivot_table(index="concurrency", columns="condition", values="temp_start").reindex(
    columns=["forward_nocool", "reverse_nocool", "forward_cool"]
).to_csv(OUT / "sweep_pivot_temp_start.csv")
W.pivot_table(index="concurrency", columns="condition", values="temp_mean").reindex(
    columns=["forward_nocool", "reverse_nocool", "forward_cool"]
).to_csv(OUT / "sweep_pivot_temp_mean.csv")

# last metrics line for cache counters
cache = {}
gen_key = 'vllm:generation_tokens_total{engine="0",model_name="bench"}'
prompt_key = 'vllm:prompt_tokens_total{engine="0",model_name="bench"}'
hit_key = 'vllm:prompt_tokens_by_source_total{engine="0",model_name="bench",source="local_cache_hit"}'
cached_key = 'vllm:prompt_tokens_cached_total{engine="0",model_name="bench"}'
last_ok = None
with (POD / "telemetry" / "gpu_metrics.jsonl").open() as fh:
    for line in fh:
        rec = json.loads(line)
        m = rec.get("vllm_metrics") or {}
        if m.get("metrics_ok"):
            last_ok = m
if last_ok:
    cache = {
        "generation_tokens_total": last_ok.get(gen_key),
        "prompt_tokens_total": last_ok.get(prompt_key),
        "prompt_tokens_local_cache_hit": last_ok.get(hit_key),
        "prompt_tokens_cached_total": last_ok.get(cached_key),
    }
    (OUT / "final_vllm_counters.json").write_text(json.dumps(cache, indent=2))

# --- stdout report ---
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")
print("=== SUSTAINED c16 chunks ===")
cols = [c for c in [
    "chunk", "duration_s", "output_tok_s", "tpot_p50_ms", "ttft_p50_ms",
    "temp_start", "temp_end", "temp_mean", "temp_max",
    "sm_mhz_mean", "sm_mhz_min", "power_w_mean", "power_w_max",
    "frac_sw_power_cap", "completed", "failed",
] if c in S.columns]
print(S[cols].to_string(index=False))
print("\n sustained output_tok_s: first", S.output_tok_s.iloc[0], "last", S.output_tok_s.iloc[-1],
      "min", S.output_tok_s.min(), "max", S.output_tok_s.max(),
      "mean", S.output_tok_s.mean(), "std", S.output_tok_s.std())
print(" first3 mean tok/s", S.output_tok_s.iloc[:3].mean(), "last3", S.output_tok_s.iloc[-3:].mean())
print(" first3 mean temp", S.temp_mean.iloc[:3].mean(), "last3", S.temp_mean.iloc[-3:].mean())
print(" first3 mean SM", S.sm_mhz_mean.iloc[:3].mean(), "last3", S.sm_mhz_mean.iloc[-3:].mean())
print(" corr tok/s vs temp_mean", S.output_tok_s.corr(S.temp_mean))
print(" corr tok/s vs sm_mhz_mean", S.output_tok_s.corr(S.sm_mhz_mean))
print(" corr sm vs temp (chunks)", S.sm_mhz_mean.corr(S.temp_mean))
print(" sustained temp start/end of window", S.temp_start.iloc[0], S.temp_end.iloc[-1], "max", S.temp_max.max())
print(" sum duration_s", S.duration_s.sum(), "n chunks", len(S))

print("\n=== SWEEPS tok/s ===")
print(piv_tok.round(4).to_string())
print("\n=== SWEEPS start temp ===")
print(W.pivot_table(index="concurrency", columns="condition", values="temp_start")
      .reindex(columns=["forward_nocool", "reverse_nocool", "forward_cool"]).to_string())
print("\n=== SWEEPS mean temp ===")
print(W.pivot_table(index="concurrency", columns="condition", values="temp_mean")
      .reindex(columns=["forward_nocool", "reverse_nocool", "forward_cool"]).round(2).to_string())
print("\n=== SWEEPS mean SM / power / cap frac / tpot p50 ===")
for col in ["sm_mhz_mean", "power_w_mean", "frac_sw_power_cap", "tpot_p50_ms", "ttft_p50_ms"]:
    print(col)
    print(W.pivot_table(index="concurrency", columns="condition", values=col)
          .reindex(columns=["forward_nocool", "reverse_nocool", "forward_cool"]).to_string())

print("\n=== FULL-RUN TELEMETRY ===")
print("rows", len(tel), "t0", t0, "t1", tel["t"].max())
print("temp min/max", tel["temperature.gpu"].min(), tel["temperature.gpu"].max())
print("SM min/max", tel["clocks.current.sm"].min(), tel["clocks.current.sm"].max(), "rated max", tel["clocks.max.sm"].iloc[0])
print("power min/max", tel["power.draw"].min(), tel["power.draw"].max(), "limit", tel["power.limit"].unique().tolist())
print("fan unique", sorted(tel["fan.speed"].dropna().unique().tolist()))
print("idle samples", int(tel.gpu_idle.sum()), "sw_power_cap", int(tel.sw_power_cap.sum()),
      "hw_thermal", int(tel.hw_thermal.sum()), "sw_thermal", int(tel.sw_thermal.sum()),
      "hw_slowdown", int(tel.hw_slowdown.sum()), "hw_power_brake", int(tel.hw_power_brake.sum()))
print("final vllm counters", cache)

# percent deltas for sweeps vs forward_nocool
print("\n=== sweep tok/s relative to forward_nocool ===")
for cond in ["reverse_nocool", "forward_cool"]:
    for c in piv_tok.index:
        a, b = piv_tok.loc[c, "forward_nocool"], piv_tok.loc[c, cond]
        print(f"  c{c} {cond}: {b:.4f} vs fwd {a:.4f}  delta={b-a:.4f}  rel={(b-a)/a*100:.3f}%")

# --- charts ---
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
})

PHASE_COLORS = {
    "sustained": ("#d62728", "sustained c16"),
    "forward_nocool": ("#1f77b4", "forward, no cooldown"),
    "reverse_nocool": ("#2ca02c", "reverse, no cooldown"),
    "forward_cool": ("#9467bd", "forward, with cooldown"),
}

def shade(ax, ymin=None):
    for _, r in ph.iterrows():
        p = str(r["phase"])
        for key, (col, _) in PHASE_COLORS.items():
            if p.startswith(key):
                ax.axvspan(r["start_min"], r["end_min"], color=col, alpha=0.08, lw=0)
                break

legend_patches = [Patch(facecolor=c, alpha=0.35, edgecolor="none", label=lab) for _, (c, lab) in PHASE_COLORS.items()]

# 1) full-run telemetry timeline
fig, axs = plt.subplots(5, 1, figsize=(12.5, 12.2), sharex=True,
                        gridspec_kw={"height_ratios": [1, 1, 1, 1, 0.7]})
axs[0].plot(tel["min"], tel["temperature.gpu"], color="#d62728", lw=0.8)
axs[0].set_ylabel("GPU temp (°C)")
axs[0].set_title("Full-run GPU telemetry (RTX 4090 Secure)")
axs[1].plot(tel["min"], tel["clocks.current.sm"], color="#1f77b4", lw=0.7, label="SM")
axs[1].plot(tel["min"], tel["clocks.current.memory"], color="#ff7f0e", lw=0.5, alpha=0.85, label="memory")
axs[1].axhline(tel["clocks.max.sm"].iloc[0], color="#1f77b4", ls="--", lw=0.8, label=f"SM max {int(tel['clocks.max.sm'].iloc[0])} MHz")
axs[1].set_ylabel("Clock (MHz)")
axs[1].legend(loc="lower right", fontsize=8, ncol=3)
axs[2].plot(tel["min"], tel["power.draw"], color="#2ca02c", lw=0.7, label="draw")
axs[2].axhline(450, color="k", ls="--", lw=0.8, label="limit 450 W")
axs[2].set_ylabel("Power (W)")
axs[2].legend(loc="upper right", fontsize=8)
axs[3].plot(tel["min"], tel["utilization.gpu"], color="#17becf", lw=0.7)
axs[3].set_ylabel("GPU util (%)")
# throttle flags as step
axs[4].plot(tel["min"], tel["gpu_idle"].astype(int), lw=0.8, label="gpu_idle", color="#7f7f7f")
axs[4].plot(tel["min"], tel["sw_power_cap"].astype(int), lw=0.9, label="sw_power_cap", color="#d62728")
axs[4].plot(tel["min"], tel["hw_thermal"].astype(int), lw=1.0, label="hw_thermal (always 0)", color="#9467bd")
axs[4].plot(tel["min"], tel["sw_thermal"].astype(int), lw=1.0, label="sw_thermal (always 0)", color="#8c564b", ls=":")
axs[4].set_ylabel("Flag (0/1)")
axs[4].set_ylim(-0.05, 1.15)
axs[4].legend(loc="upper right", fontsize=8, ncol=2)
axs[4].set_xlabel("Minutes since telemetry start (08:58:01 UTC / 09:58:01 WAT)")
for ax in axs:
    shade(ax)
axs[0].legend(handles=legend_patches, loc="upper left", fontsize=8, ncol=2, framealpha=0.9)
fig.tight_layout()
fig.savefig(CH / "telemetry_timeline.png", dpi=140)
plt.close()

# 2) sustained: tok/s + temp/clocks/power vs time
sus_mask = tel["phase"].astype(str).str.startswith("sustained_c16_chunk")
sus = tel[sus_mask].copy()
fig, axs = plt.subplots(4, 1, figsize=(11.5, 10.5), sharex=True)
axs[0].plot(S["mid_min"], S["output_tok_s"], "o-", color="#1f77b4", lw=1.4, ms=4)
axs[0].set_ylabel("Output tok/s")
axs[0].set_title("Sustained concurrency 16 (26 × 80-prompt chunks, ~15 min) — RTX 4090 Secure")
axs[1].plot(sus["min"], sus["temperature.gpu"], color="#d62728", lw=0.8)
axs[1].set_ylabel("GPU temp (°C)")
axs[2].plot(sus["min"], sus["clocks.current.sm"], color="#1f77b4", lw=0.7, label="SM")
axs[2].set_ylabel("SM clock (MHz)")
axs[3].plot(sus["min"], sus["power.draw"], color="#2ca02c", lw=0.7, label="draw")
axs[3].axhline(450, color="k", ls="--", lw=0.8, label="limit 450 W")
# mark power-cap samples
cap = sus[sus["sw_power_cap"]]
if len(cap):
    axs[3].scatter(cap["min"], cap["power.draw"], s=8, c="#d62728", zorder=3, label="sw_power_cap")
axs[3].set_ylabel("Power (W)")
axs[3].legend(loc="lower right", fontsize=8)
axs[3].set_xlabel("Minutes since telemetry start (UTC/WAT as above)")
fig.tight_layout()
fig.savefig(CH / "sustained_tok_s_temp_clocks_power.png", dpi=140)
plt.close()

# 3) tok/s vs temp scatter (sustained chunks)
fig, ax = plt.subplots(figsize=(6.4, 4.8))
sc = ax.scatter(S["temp_mean"], S["output_tok_s"], c=S["chunk"], cmap="viridis", s=40, zorder=3)
for _, r in S.iterrows():
    if r["chunk"] in (1, 13, 26) or r["chunk"] == S["output_tok_s"].idxmin() or r["chunk"] == S.chunk.min():
        ax.annotate(int(r["chunk"]), (r["temp_mean"], r["output_tok_s"]), textcoords="offset points",
                    xytext=(4, 4), fontsize=7)
cb = fig.colorbar(sc, ax=ax)
cb.set_label("chunk")
ax.set_xlabel("Mean GPU temp in chunk (°C)")
ax.set_ylabel("Output tok/s")
ax.set_title("Sustained c16 chunks: throughput vs temperature")
fig.tight_layout()
fig.savefig(CH / "tok_s_vs_temp.png", dpi=140)
plt.close()

# 4) sweep comparison
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
markers = {"forward_nocool": "o", "reverse_nocool": "s", "forward_cool": "D"}
labels = {"forward_nocool": "forward, no cooldown", "reverse_nocool": "reverse, no cooldown", "forward_cool": "forward, with cooldown"}
colors = {k: v[0] for k, v in PHASE_COLORS.items()}
for cond in ["forward_nocool", "reverse_nocool", "forward_cool"]:
    g = W[W.condition == cond].sort_values("concurrency")
    axes[0].plot(g.concurrency, g.output_tok_s, marker=markers[cond], color=colors[cond], label=labels[cond], lw=1.5)
    axes[1].plot(g.concurrency, g.temp_start, marker=markers[cond], color=colors[cond], label=labels[cond], lw=1.5)
axes[0].set_xscale("log", base=2)
axes[1].set_xscale("log", base=2)
axes[0].set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
axes[1].set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
axes[0].set_xlabel("Concurrency")
axes[1].set_xlabel("Concurrency")
axes[0].set_ylabel("Output tok/s")
axes[1].set_ylabel("GPU temp at level start (°C)")
axes[0].set_title("Sweep throughput")
axes[1].set_title("Temperature at the start of each level")
axes[0].legend(fontsize=8)
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CH / "sweep_comparison.png", dpi=140)
plt.close()

# 5) throttle reasons (standalone, full run)
fig, ax = plt.subplots(figsize=(12.5, 3.6))
ax.plot(tel["min"], tel["gpu_idle"].astype(int), lw=0.9, label="gpu_idle", color="#7f7f7f")
ax.plot(tel["min"], tel["sw_power_cap"].astype(int), lw=1.1, label="sw_power_cap", color="#d62728")
ax.plot(tel["min"], tel["hw_thermal"].astype(int) * 0 + tel["hw_thermal"].astype(int), lw=1.2,
        label="hw_thermal_slowdown", color="#9467bd")
ax.plot(tel["min"], tel["sw_thermal"].astype(int), lw=1.2, ls="--", label="sw_thermal_slowdown", color="#8c564b")
ax.plot(tel["min"], tel["hw_slowdown"].astype(int), lw=1.0, ls=":", label="hw_slowdown", color="#e377c2")
ax.set_ylim(-0.05, 1.15)
ax.set_ylabel("Flag (0 = Not Active, 1 = Active)")
ax.set_xlabel("Minutes since telemetry start")
ax.set_title("Clock event / throttle reasons (1 s samples) — no thermal or HW slowdown fired")
shade(ax)
ax.legend(loc="upper right", fontsize=8, ncol=3)
fig.tight_layout()
fig.savefig(CH / "throttle_reasons.png", dpi=140)
plt.close()

print("\ncharts:", sorted(p.name for p in CH.glob("*.png")))
print("done")
