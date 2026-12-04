<!--
Draft for LinkedIn's article editor (Medium-style). Do not publish yet.

How to use this file
- Paste the title into LinkedIn's article title field.
- Paste the italic subtitle into the article’s dek / first-line subtitle if the editor gives you one; otherwise keep it as the first line of the body, italicized, then start the article.
- Inline charts, in this order (files live under charts/):
    1. telemetry_timeline.png — the full run
    2. sustained_tok_s_temp_clocks_power.png — tok/s held steady while temp, clocks and power moved
    3. tok_s_vs_temp.png — sustained chunks, tok/s vs mean temp
    4. sweep_comparison.png — three sweep conditions, plus start temperature
    5. throttle_reasons.png — power cap vs thermal flags
- The tok/s pane in sustained_tok_s_temp_clocks_power.png is zoomed to 817–820 on purpose, so the small variation is visible. That variation is not a downward drift.
- Repo is not on GitHub yet. Replace [repo link] before publishing.
- Sign-off is two lines: "love and ai" then "eddiebee".
- This note should not be published.
-->

# GPU Heat Rose. Throughput Didn't. A Benchmark Check on a 4090.

*A commenter on my last article watched tok/s fall as his 3090 heated, and now cools the card before each concurrency level. I logged temperature, clocks and power at one-second intervals during a serving run. Here’s what I measured — and what this run cannot say.*

After I published a vLLM vs SGLang serving benchmark, Mohommed Motahir Alam of HyScaler left a useful comment. On his RTX 3090, throughput fell from about 52 tok/s to 28 tok/s as the card heated, so he cools the GPU before each concurrency level. That’s a careful observation, and a smart habit. Our A100 run had not logged GPU temperature, so I could not speak to the effect.

I wanted to measure it rather than assume it: does throughput drift as a consumer GPU heats during a serving benchmark, and do run order or a cooldown between levels change the concurrency curve?

I had hoped to use a 3090, the same class of card. At launch, Community and Secure 3090s, and Community 4090s, were all out of stock. I fell back to one RTX 4090 on RunPod Secure Cloud, at $0.89/hour, under a $3 cap. Estimated spend was $0.68. The pod was terminated afterward.

The short version: on this 4090, temperature rose and throughput did not fall. Cooling between levels changed start temperature, not tokens per second. No thermal throttle flag fired. The software power cap did, briefly, when draw nudged past the 450 W limit. This does not test Mohommed’s 3090 observation, and I am not treating it as a rebuttal.

## Setup

I ran this on 4 December 2026, between 09:57 and 10:43 WAT (West Africa Time, UTC+1).

The GPU was a single NVIDIA GeForce RTX 4090 (24,564 MiB) on Secure Cloud. Driver 595.112.07, CUDA 13.2 as reported by nvidia-smi, persistence mode on, power limit 450 W (the card’s maximum). The GPU target temperature was 84 °C.

The engine was vLLM 0.34.0 only, the same pin as the earlier article, with PyTorch 2.14.0+cu130. I used one engine to isolate GPU effects; a second engine would have duplicated setup and cut into the thermal phases under the cap.

The model is Qwen2.5-7B-Instruct in float16, with a 4,096-token context. I chose float16 because the plan was a 3090, where bfloat16 is a poor fit, and I kept it when the job landed on a 4090. Checkpoint weights were cast from bfloat16. Prefix caching was off, so repeated seed-42 prompts would not inflate later chunks. vLLM’s end-of-run counters showed 1,949,696 prompt tokens, 974,848 generation tokens, and zero prefix-cache hits.

The client was `vllm bench serve`, talking to the OpenAI `/v1/completions` endpoint on the same pod: random prompts, 512 input tokens and 256 output tokens, `--ignore-eos`, seed 42, and an infinite request rate. I swept concurrency 1, 4, 16, and 64, with 32, 64, 160, and 320 prompts respectively — the same shape as the earlier study.

I also logged GPU telemetry every second: core temperature, SM and memory clocks, power draw and limit, utilization, memory used, fan speed, performance state, and clock-event reasons (including hardware and software thermal slowdown, hardware slowdown, and software power cap).

Memory used peaked at 21,855 of 24,564 MiB. Every planned phase completed. Every bench file recorded zero failed requests.

Scripts, raw results, and charts will be here: [repo link]

## Method

After the model loaded I waited for the card to settle, then recorded a 90-second idle baseline. Idle temperature was 26 °C. Later cooldowns aimed at 31 °C, five degrees above idle, or a maximum wait of five minutes on this 4090.

Then, in order:

1. A sustained run at concurrency 16 for just over 15 minutes, split into 26 short chunks of 80 prompts each, so I would get a tok/s-versus-time curve rather than one aggregate number.
2. A cooldown to the 31 °C target.
3. A forward sweep with no pause between levels: 1, 4, 16, then 64 concurrent clients. This is the usual published-benchmark pattern.
4. A cooldown, then a reverse sweep with no pause: 64, 16, 4, then 1.
5. A cooldown, then a forward sweep with a cooldown between levels — Mohommed’s habit.

After a load, the card reached 30–31 °C in 35–41 seconds. It never stayed hot.

![Full-run GPU telemetry: temperature, clocks, power, utilization, and event flags](telemetry_timeline.png)

## Results

### Sustained load

Output tok/s was flat. Across the 26 chunks, the mean was 818.01 tok/s, the minimum 816.97, the maximum 820.12, and the standard deviation 0.81 tok/s. That is a 0.38% peak-to-peak range around the mean. Chunk 1, starting from 26 °C, was 817.55 tok/s. Chunk 26 was 819.43 tok/s. The first three chunks averaged 817.63; the last three averaged 819.05. Throughput did not drop as the card warmed. The correlation of chunk tok/s with mean GPU temperature was +0.09.

Temperature rose from 26 °C at the start of chunk 1 to 47 °C at the end of chunk 26. Per-chunk peaks reached 56 °C. The full-run maximum was 58 °C, during the forward no-cooldown sweep at 64 clients — still well below the 84 °C target. After the first-chunk clock ramp from idle, SM clocks in this window sat around 2,460–2,730 MHz, against a rated maximum of 3,105 MHz. Chunk-mean power was about 257–267 W, with instantaneous peaks up to 438 W in this phase.

![Sustained concurrency 16: output tok/s by chunk, with temperature, SM clocks, and power](sustained_tok_s_temp_clocks_power.png)

The tok/s pane is zoomed to 817–820 so the small variation is visible. That variation is not a downward drift.

![Sustained chunks: output tok/s vs mean GPU temperature](tok_s_vs_temp.png)

### Sweeps

The cooldown protocol did what it was supposed to do to start temperature. After a cooldown, a level started at 30–31 °C. Without a pause, the next level started at 41–42 °C. Throughput still matched to a few tenths of a percent.

| Concurrency | Prompts | Forward, no cooldown | Reverse, no cooldown | Forward, with cooldown |
|---|---:|---:|---:|---:|
| 1 | 32 | 62.5 tok/s (start 31 °C) | 62.5 (42 °C) | 62.6 (31 °C) |
| 4 | 64 | 236.1 (42 °C) | 236.3 (42 °C) | 236.2 (31 °C) |
| 16 | 160 | 818.2 (41 °C) | 819.3 (42 °C) | 819.1 (30 °C) |
| 64 | 320 | 2,024.1 (42 °C) | 2,017.4 (31 °C) | 2,022.6 (31 °C) |

![Sweep throughput and GPU temperature at the start of each level](sweep_comparison.png)

The largest tok/s difference is at concurrency 64: the reverse, no-cooldown run is 6.7 tok/s, or 0.33%, below the forward, no-cooldown run. That reverse run started cooler (31 °C versus 42 °C) and was slightly slower, which is the opposite of a leftover-heat penalty. Mean GPU temperature during the 64-client level was higher without a pre-level cooldown (50.1 °C forward no-cool, versus 45.5 °C reverse and 44.8 °C forward with cooldown), but that did not show up as a throughput loss. Median time per output token at 64 clients was 28.87, 29.11, and 29.29 ms.

Time to first token at that concurrency is noisier, and I would not lean on it. Median TTFT was 748, 746, and 572 ms, but the means were 849, 837, and 811 ms, p99 was about 3,000 ms on all three, and the standard deviation was about 570–580 ms.

### Power cap, not thermal throttle

In 2,677 one-second samples, hardware slowdown, hardware thermal slowdown, software thermal slowdown, and hardware power-brake slowdown were active in zero samples. The GPU-idle flag was active in 669 samples, during idle and cooldown, as expected. The software power cap was active in 175 samples, or 6.5%.

That power-cap flag is limit regulation, not thermal throttling. Instantaneous power draw peaked at 460.13 W, during the forward-with-cooldown run at 64 clients, against the 450 W cap.

Under high GPU utilization (at least 80%, 1,522 samples), SM clocks were 2,460–2,730 MHz, with a median of 2,715 MHz, and had a −0.64 correlation with temperature. Clocks eased a little as the card warmed. That easing did not produce a tok/s drop at concurrency 16, and no thermal event flag fired.

![Clock event reasons over the run: software power cap fired; thermal flags did not](throttle_reasons.png)

## What this means for benchmarking

On this card, a typical “no pause between concurrency levels” sweep did not carry enough heat to move the throughput curve. Cooling between levels is still a reasonable habit — Mohommed’s method is doing the careful thing — but on this 4090 it was not the difference between a clean result and a skewed one.

What was worth logging is the distinction between thermal throttle and a power cap. If I had only looked at tokens per second, I would have called the run stable and stopped there. The 1-second traces show a card that warmed, clipped the 450 W limit at times, eased its clocks a little, and still delivered a flat tok/s line. Those are different stories, and they only show up if you record temperature, clocks, power, and the event flags.

A single aggregate tok/s number for a short level also would have hidden a drift if one had been there. The 15-minute sustained run, in short chunks, is the check I would keep.

## Caveats

This is one RTX 4090 on RunPod Secure Cloud, not a 3090, and not a consumer chassis. The card stayed at or below 58 °C under up to 460 W, far from the 84 °C target. It does not test the 52-to-28 tok/s drop Mohommed saw on his 3090, and it should not be generalized to every 4090 either. A tighter chassis, a lower power limit, or a longer run could look different.

It is also one run, with no repeats. Sweep differences under 0.4% sit inside the kind of chunk-to-chunk scatter I saw in the sustained series.

Two sensors were unhelpful. Fan speed read 0% in all 2,677 samples, including a pre-run `nvidia-smi` query at 27 °C, so I cannot tell whether the sensor is unimplemented on this chassis or the fan was actually stopped. The low temperatures under high power are consistent with strong chassis cooling. Memory temperature was N/A.

vLLM’s `/metrics` endpoint failed for the first 146 samples while the server was starting, then succeeded for 2,531 samples. The throughput figures above come from `vllm bench serve` JSON, not from those counters. SM clocks never reached the advertised 3,105 MHz maximum; the peak was 2,730 MHz, which I take as boost and power behaviour, not missing data.

The workload is the same synthetic one as the earlier article: random prompts, fixed 512/256 lengths, `--ignore-eos`. The client shared the pod with the server.

## Next

The run I still want is this protocol on a 3090, once one is available — the card in Mohommed’s observation, in whatever cooling a given host actually has. A longer sustained load, and more than one physical card, would help too.

If Mohommed or others at HyScaler are open to it, I would be glad to share traces and compare notes.

The hard cap was $3. Estimated spend was $0.681, from $0.89/hour over 2,755 seconds. After teardown, the account showed zero pods. Scripts, raw results, and charts: [repo link]

love and ai  
eddiebee
