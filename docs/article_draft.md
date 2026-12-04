<!--
Draft for LinkedIn's article editor (Medium-style). Do not publish yet.

How to use this file
- Paste the title into LinkedIn's article title field.
- Paste the italic subtitle into the article’s dek / first-line subtitle if the editor gives you one; otherwise keep it as the first line of the body, italicized, then start the article.
- Inline charts, in this order (files live under charts/):
    1. telemetry_timeline.png — the full run
    2. sustained_tok_s_temp_clocks_power.png — tok/s, temp, SM clocks, and power in the sustained window
    3. tok_s_vs_temp.png — sustained chunks, tok/s vs mean temp
    4. sweep_comparison.png — three sweep conditions, plus start temperature
    5. throttle_reasons.png — power cap vs thermal flags
- The tok/s pane in sustained_tok_s_temp_clocks_power.png is zoomed to 817–820 on purpose, so the small variation is visible. That variation is not a downward drift.
- Repo is not on GitHub yet. Replace [repo link] before publishing.
- Sign-off is two lines: "love and ai" then "eddiebee".
- This note should not be published.
-->

# GPU Heat Rose. Throughput Didn't. How to Read the Numbers.

*I ran an LLM serving benchmark with one-second GPU logs — temperature, clocks, power, and throttle flags — and walked the traces to see what is signal, what is noise, and what the figures actually support.*

A comment on my last article prompted the data check: a reader had seen throughput fall as a 3090 heated. I wanted measured traces, not an assumption. The rest of this piece is a walk through the run itself — what I collected, how to read each figure, and which conclusions the numbers support.

I ran this on 4 December 2026, between 09:57 and 10:43 WAT (West Africa Time, UTC+1), on one NVIDIA GeForce RTX 4090 (24,564 MiB) on RunPod Secure Cloud, at $0.89/hour, under a $3 cap. Estimated spend was $0.681 over 2,755 seconds. The pod was terminated afterward. I had hoped for a 3090; Community and Secure 3090s, and Community 4090s, were out of stock at launch, so this is a 4090 Secure run, not a 3090 run.

The engine was vLLM 0.34.0 (PyTorch 2.14.0+cu130), serving Qwen2.5-7B-Instruct in float16 with a 4,096-token context. Prefix caching was off. The client was `vllm bench serve` on the same pod: random prompts, 512 tokens in and 256 out, `--ignore-eos`, seed 42, infinite request rate. Concurrency levels were 1, 4, 16, and 64, with 32, 64, 160, and 320 prompts. Every planned phase completed, with zero failed requests.

Scripts, raw results, and charts: [repo link]

## What the metrics are

A few terms, because the charts only make sense if the units do.

**Output tok/s** is generation throughput: output tokens produced per second over a bench chunk or sweep level. It is the headline speed number. It is also an average over the whole window, so a short level can look fine even if speed changed midway — which is why the sustained run is split into 26 chunks.

**TPOT** (time per output token) is the other side of that coin, in milliseconds. If decode is steady, TPOT is roughly 1,000 / tok/s, adjusted for concurrency. Median (p50) TPOT is the typical gap between successive output tokens for a request. I treat small TPOT moves the same way I treat small tok/s moves: against the scatter in the run, not in isolation.

**TTFT** (time to first token) is how long a request waits before the first output token. The median (p50) is the typical request; the mean is pulled around by long waits; p99 is a near-worst case; the standard deviation says how spread out the requests were. When that spread is large, a shift in p50 alone is not a finding.

**SM clocks** are the streaming-multiprocessor clock, in MHz — how fast the GPU’s compute units are running. The advertised maximum on this card is 3,105 MHz. The GPU will boost, then ease off, with temperature and power. A lower SM clock is a mechanism that *can* cut throughput; it is not, by itself, proof that throughput fell.

**Power draw** is instantaneous watts. The cap on this card was 450 W. Going to or slightly past that cap is not the same as overheating.

**Throttle and event flags**, sampled every second, tell you *why* clocks may have been limited:

- `hw_thermal_slowdown` / `sw_thermal_slowdown` — the GPU is being slowed because it is too hot.
- `hw_slowdown` / `hw_power_brake_slowdown` — hardware-level slowdown, including an external power-brake signal.
- `sw_power_cap` — the driver is holding the card to its software power limit. That is regulation, not thermal throttle.
- `gpu_idle` — the GPU is idle. Expected during cooldowns and between bursts of load.

**Standard deviation** and **peak-to-peak** describe scatter. Standard deviation is the typical distance of a point from the mean. Peak-to-peak is the distance from the lowest point to the highest. A difference between two conditions that sits inside that scatter is not a result I would claim.

A **correlation** between two series (I use Pearson’s *r*) is a number between −1 and +1. Near 0 means they did not move together. A clearly negative *r* between temperature and SM clocks would mean clocks eased as the card warmed. Correlation is not causation, and a clock correlation does not automatically become a tok/s correlation.

## The full run

The protocol, after the model loaded, was: a 90-second idle baseline (idle temperature 26 °C; later cooldowns aimed at 31 °C), a 15-minute sustained run at concurrency 16, a forward sweep with no pause between levels (1, 4, 16, 64), a reverse sweep with no pause (64, 16, 4, 1), and a forward sweep with a cooldown between levels. After load, the card reached 30–31 °C in 35–41 seconds. It never stayed hot.

![Full-run GPU telemetry: temperature, clocks, power, utilization, and event flags](telemetry_timeline.png)

Read this figure left to right, in minutes since telemetry started (08:58:01 UTC / 09:58:01 WAT). The shaded bands are the load phases: red is the sustained run, blue the forward no-cooldown sweep, green the reverse sweep, purple the forward sweep with cooldowns.

The top pane is GPU core temperature. It starts in the mid-20s °C, steps up when load begins, and sawtooths during the sustained band because each short bench chunk is a burst of work with a brief dip after it. The unshaded gaps after each sweep are cooldowns; temperature falls back toward 31 °C. The highest point on this plot, 58 °C, is still well below the card’s 84 °C target temperature — the region where thermal slowdown would be expected.

The clock pane shows SM (blue) and memory (orange) clocks, with a dashed line at the 3,105 MHz SM maximum. Under load, SM clocks sit well below that line, around 2,460–2,730 MHz. Between phases they drop toward idle (210 MHz). The card never reached its advertised max; I read that as boost and power behaviour, not a missing measurement.

The power pane is draw in watts, with a dashed 450 W limit. Draw jumps with each burst of load and collapses in the dips. A few spikes kiss or pass the limit; we will come back to that with the flag chart. Utilization in the next pane simply confirms when the GPU was busy (near 100%) and when it was not (the valleys and cooldowns).

The bottom pane is the event flags, 0 or 1 each second. Grey is `gpu_idle`, mostly in the early settle and the cooldown gaps. Red is `sw_power_cap`. The thermal and hardware-slowdown flags stay at zero for the whole run — they are there, but they never leave the axis.

Fan speed is not on this figure because it read 0% in every sample, including a pre-run `nvidia-smi` query at 27 °C. Memory temperature was N/A. I cannot treat those as real cooling measurements.

## Sustained load: was throughput drifting?

This is the cleanest place to look for thermal drift, because concurrency is fixed at 16 and the only thing that should change over the 15 minutes is the state of the card. The run is 26 chunks of 80 prompts each. Each chunk has its own tok/s, so a decline would show up as a downward walk in the top pane, not as a single average.

![Sustained concurrency 16: output tok/s by chunk, with temperature, SM clocks, and power](sustained_tok_s_temp_clocks_power.png)

The top pane is zoomed to 817–820 tok/s on purpose. Without that zoom, the line would look like a flat ruler and you would miss the scatter. With it, you can see the wiggle — and you can also see that the wiggle does not trend down. Across the 26 chunks, mean output tok/s was 818.01, the minimum 816.97 (chunk 17), the maximum 820.12 (chunk 25), and the standard deviation 0.81 tok/s. Peak-to-peak is 3.15 tok/s, or 0.38% of the mean. Chunk 1, starting from 26 °C, was 817.55 tok/s. Chunk 26 was 819.43 tok/s. The first three chunks averaged 817.63; the last three averaged 819.05. If heat were cutting throughput, the late chunks would be slower. They were not.

Median TPOT in this window sat between 17.59 and 17.98 ms, which is consistent with a steady decode rate at this concurrency. That is the same story as the flat tok/s line, in the units a streaming client would feel.

The temperature pane is the sawtooth you also saw on the full-run chart. The window starts at 26 °C and ends at 47 °C; per-chunk peaks reached 56 °C. The dips are the gaps between chunks, when power falls and the die cools a little. The card is warming overall, then oscillating, not climbing toward the 84 °C target.

SM clocks in the third pane start with a ramp from 210 MHz — chunk 1 includes the wake-up from idle, which is why its mean SM clock (about 2,000 MHz) is lower than later chunks (about 2,636–2,671 MHz). After that ramp, clocks stay in a tight high band, with small notches, not a long decline.

Power in the bottom pane tells the same burst-and-dip story. Chunk-mean draw was about 257–267 W, with instantaneous peaks up to 438 W in this phase, still usually under the 450 W line. The red dots are one-second samples where `sw_power_cap` was active. Some sit on the high spikes; a few sit in the valleys, which I read as a flag that can linger for a sample at a load transition, not as proof the card was power-capped while drawing 80 W.

![Sustained chunks: output tok/s vs mean GPU temperature](tok_s_vs_temp.png)

This scatter is the same 26 chunks, with mean GPU temperature on the x-axis and tok/s on the y-axis, coloured by chunk number. If hotter meant slower, later (yellower) points would sit down and to the right. They do not. Chunk 1 is the cool outlier, as expected, at a mean of 36.3 °C; everyone else bunches between about 41 and 46 °C, still between 817 and 820 tok/s. The correlation of chunk tok/s with mean temperature was +0.09 — statistically a slightly positive number, practically no relationship. I would not read a positive or negative story into 0.09.

What this section supports: on this card, at concurrency 16, a 20-plus-degree rise in core temperature did not move output throughput outside a ±0.4% band. What it does not support: a claim about 3090s, about longer runs, or about what would happen if the die had approached 84 °C.

## The three sweeps: order and cooldown

The next question is whether the usual “run 1, then 4, then 16, then 64, with no pause” pattern carries leftover heat into later levels, and whether cooling between levels changes the curve. I ran three conditions on the same server: forward with no cooldown, reverse with no cooldown, and forward with a cooldown to 31 °C between levels.

![Sweep throughput and GPU temperature at the start of each level](sweep_comparison.png)

Read the two panes together. The left pane is output tok/s versus concurrency (log scale: 1, 4, 16, 64). The three lines sit on top of each other. Throughput rising with concurrency is the expected scaling of a serving engine; it is not evidence of a thermal effect. The useful comparison is *between* the lines, not along them.

The right pane is the check that the protocol worked. After a cooldown, a level started at 30–31 °C. Without a pause, the next level started at 41–42 °C. So the card was genuinely hotter at the start of later no-cooldown levels. If leftover heat were skewing the curve, the left pane would split at 16 or 64. It does not.

| Concurrency | Prompts | Forward, no cooldown | Reverse, no cooldown | Forward, with cooldown |
|---|---:|---:|---:|---:|
| 1 | 32 | 62.5 tok/s (start 31 °C) | 62.5 (42 °C) | 62.6 (31 °C) |
| 4 | 64 | 236.1 (42 °C) | 236.3 (42 °C) | 236.2 (31 °C) |
| 16 | 160 | 818.2 (41 °C) | 819.3 (42 °C) | 819.1 (30 °C) |
| 64 | 320 | 2,024.1 (42 °C) | 2,017.4 (31 °C) | 2,022.6 (31 °C) |

The largest tok/s difference is at concurrency 64: reverse, no cooldown is 6.7 tok/s, or 0.33%, below forward, no cooldown. That reverse run *started cooler* (31 °C versus 42 °C) and was slightly slower — the opposite of a leftover-heat penalty. Mean temperature during the 64-client level was higher without a pre-level cooldown (50.1 °C forward no-cool, versus 45.5 °C reverse and 44.8 °C forward with cooldown), but that did not show up as a throughput loss.

Is 0.33% signal? In the sustained series, chunk-to-chunk standard deviation was 0.81 tok/s at concurrency 16, and the whole peak-to-peak range was 0.38% of the mean. I only have one run of each sweep, so I cannot quote a c64 standard deviation, but a 0.33% gap sitting next to 0.38% peak-to-peak scatter is not a difference I would treat as real. Median TPOT at 64 clients — 28.87, 29.11, and 29.29 ms — tells the same story in the other units: a fraction of a millisecond, with no consistent advantage for the cooler start.

TTFT at that concurrency is a useful warning about over-reading a table. Median TTFT was 748, 746, and 572 ms. The 572 ms figure, on the cooled forward sweep, looks like a win until you look at the rest of the distribution: means were 849, 837, and 811 ms; p99 was about 3,000 ms on all three; and the standard deviation was about 570–580 ms. When the spread of a metric is almost as large as the median itself, a 176 ms move in p50 is not something I would claim. High concurrency is also where new requests wait behind a deep queue, which fattens TTFT tails. I report the numbers; I do not hang an interpretation on them.

What this section supports: on this card, run order and inter-level cooldown changed start temperature and did not change throughput in a way that survives a noise check. What it does not support: that cooling between levels is pointless on every GPU, or that TTFT improved with cooldown.

## Power cap, not thermal throttle

Throughput can stay flat for more than one reason: the card never got hot, or it got hot and throttled but something else compensated, or the throttle was a power cap that barely moved decode. The event flags and the clock traces are how you tell those apart.

![Clock event reasons over the run: software power cap fired; thermal flags did not](throttle_reasons.png)

This is the same 0/1 flag series as the bottom of the timeline, larger so the red `sw_power_cap` spikes are easier to see. In 2,677 one-second samples, `hw_slowdown`, `hw_thermal_slowdown`, `sw_thermal_slowdown`, and `hw_power_brake_slowdown` were active in **zero** samples. `gpu_idle` was active in 669 samples, during idle and cooldown. `sw_power_cap` was active in 175 samples, or 6.5%.

Those 175 samples are real, and they are not a thermal finding. Instantaneous power draw peaked at 460.13 W, during the forward-with-cooldown run at 64 clients, against the 450 W cap. When draw meets the cap, the driver is allowed to pull clocks back. That is the software power cap doing its job.

Under high GPU utilization (at least 80%, 1,522 samples), SM clocks were 2,460–2,730 MHz, with a median of 2,715 MHz, and had a −0.64 correlation with temperature. That is a genuine association: as the die warmed, clocks eased a little. It is also a good example of a number that does not automatically travel to the metric you care about. The same warming period at concurrency 16 produced a tok/s-versus-temperature correlation of +0.09 and a flat throughput line. Clocks can move inside a band that throughput does not feel.

What this section supports: this 4090 did not thermally throttle; it did occasionally sit against its 450 W power limit; mild clock easing with temperature did not show up as a tok/s drop at concurrency 16. What it does not support: that power capping never matters, or that a hotter, lower-limit, or worse-cooled card would look the same.

## What I would take from the run

If you only kept one habit from this, I would keep the 1-second log of temperature, clocks, power, and event flags, plus a sustained window split into chunks. A single aggregate tok/s for a short level can hide a drift. A flat tok/s line, without flags, cannot tell you whether the card was thermally limited, power-limited, or just not very hot. Here the traces say the third thing, with brief visits to the second, and not the first.

On this 4090, leftover heat between concurrency levels was not large enough to move the throughput curve. The usual no-pause sweep and the cooled sweep agreed to a few tenths of a percent, inside the scatter of the sustained chunks.

## Caveats

This is one RTX 4090 on RunPod Secure Cloud, not a 3090, and not a consumer chassis. The card stayed at or below 58 °C under up to 460 W, far from the 84 °C target. It does not test a 52-to-28 tok/s drop on a 3090, and it should not be generalized to every 4090 either. A tighter chassis, a lower power limit, or a longer run could look different.

It is also one run, with no repeats. Sweep differences under 0.4% sit inside the kind of chunk-to-chunk scatter I saw in the sustained series.

Fan speed read 0% in all 2,677 samples, including at 27 °C before the load. I cannot tell whether the sensor is unimplemented on this chassis or the fan was actually stopped. The low temperatures under high power are consistent with strong chassis cooling. Memory temperature was N/A.

vLLM’s `/metrics` endpoint failed for the first 146 samples while the server was starting, then succeeded for 2,531 samples. The throughput figures above come from `vllm bench serve` JSON, not from those counters. Prefix caching was off; end-of-run counters showed 1,949,696 prompt tokens, 974,848 generation tokens, and zero prefix-cache hits. SM clocks never reached the advertised 3,105 MHz maximum; the peak was 2,730 MHz. The workload is synthetic: random prompts, fixed 512/256 lengths, `--ignore-eos`, with the client on the same pod as the server.

The hard cap was $3. Estimated spend was $0.681. After teardown, the account showed zero pods. Scripts, raw results, and charts: [repo link]

love and ai  
eddiebee
