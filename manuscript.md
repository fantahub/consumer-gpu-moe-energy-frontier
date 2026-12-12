# Speculative decoding on one RTX 3090

Technical report 2.0.0 · 12 December 2026

Energy, throughput and task outcomes for a quantized mixture-of-experts model

Adam Latrous    /    ORCID 0009-0000-0051-1220    /    12 December 2026

### Abstract

We compared five serving configurations for Qwen4-35B-A3B on a single RTX 3090 with a 249.6 W power limit. Each ran the same 200 math questions and 164 coding tasks five times. We measured GPU energy and elapsed time while serving four requests at a time.

With all experts on the GPU, DFlash 2 plus n-gram lookup (D6) delivered 11.71% more completion tokens per second and used 11.46% less GPU energy than the baseline without speculation (B0). Both effects held in all five rounds. Integrated power gave similar relative savings but about 10% higher absolute energy (page 6).

### Figure 1    Five ways to serve the same 364 tasks

| Configuration | Completion tokens/s | GPU kJ per round |
|---|---:|---:|
| B0   No draft | 168.37 | 66.11 |
| M1   MTP + n-gram | 181.52 | 61.42 |
| D6   DFlash 2 + n-gram | 188.08 | 58.53 |
| S8   Static offload | 121.66 | 85.68 |
| C8   Offload + cache | 154.78 | 71.12 |

Bars start at zero. The scales end at 200 tokens/s and 100 kJ. Throughput pools all five rounds. Energy is the mean per round. Higher throughput and lower energy are preferable.

### What changed for the same workload

D6 spent 263.8 seconds per round serving scored requests, saving 30.9 seconds on average versus B0. The two configurations generated nearly the same number of completion tokens across the study (248,104 for D6 and 248,080 for B0).

D6 passed 1,747 of 1,820 attempts. B0 passed 1,742. D6 gained 23 passes and lost 18 on matched attempts. Repeating the same questions does not establish equivalent accuracy on new ones.

### Scope of the result

These results describe one model, build, device and workload under BenchmarkEnvelope v1. D6 had the highest throughput and the most passes per GPU kilojoule of the five configurations. The comparison covers the whole setup. It cannot isolate the draft model’s contribution.

## What each configuration ran

The primary question was whether D6 would raise completion throughput and reduce GPU joules relative to B0 in every paired round. We fixed the workload, configurations and five-round stopping rule before the full run. Other comparisons are descriptive.

### Table 1    Server settings that differed

| Arm | Speculative path | Expert placement | Expert cache |
|---|---:|---:|---:|
| B0 | Off | GPU | Off |
| M1 | MTP + n-gram | GPU | Off |
| D6 | DFlash 2 + n-gram | GPU | Off |
| S8 | DFlash 2 + n-gram | 8 layers on host | Off |
| C8 | DFlash 2 + n-gram | 8 layers on host | 2,048 MiB requested |

M1 uses multi-token prediction with a two-token draft limit. D6 is a configuration label. Its DFlash draft limit was four tokens, with a 128-token draft microbatch. The n-gram path used match length 12 and proposal settings 16 to 48. All speculative launches warned that the short match could reduce quality. C8 requested a 0.90 CPU share. We did not measure expert-cache hit rates.

### Serving and controls

We ran llama.cpp b13002 (e339c7d31) on Windows 11, a Ryzen 9 9950X and a 24 GiB RTX 3090. A separate 16-task calibration informed the fixed 249.6 W cap. We did not optimize it here. The target used UD-IQ4_XS weights and a Q8_0 key/value cache.

We started each server once GPU temperature was at most 62 degrees C and CPU activity was at most 3.5 threads. Each of four slots held 8,192 tokens. The server used eight threads, affinity 0x5555, polling 0, a 50% CPU job limit and a 32 GiB job memory limit.

We warmed up each suite separately. We served the first 200 GSM8K test items [1], then all 164 HumanEval tasks [2]. The prompts, seed 3407 and temperature zero stayed fixed. Math allowed 1,024 completion tokens with a 384-token reasoning budget. Code allowed 768 with thinking off. We disabled prompt caching and verified zero hits on scored requests.

### Order and one interrupted round

Each configuration occupied each position once. D6 immediately preceded B0 in four rounds. B0 ran first and D6 last in the other. The fixed order leaves possible carryover effects.

The meter flagged another GPU client during the first configuration in round 3. We preserved the excluded attempt and restarted the entire round once that client cleared. We graded all five complete rounds offline.

## The size of the effect varied

### Table 2    Paired performance across five rounds

| Round | B0 tok/s | D6 tok/s | Rate gain | B0 GPU kJ | D6 GPU kJ | Energy saved |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 151.01 | 169.95 | 12.54% | 74.064 | 65.657 | 11.35% |
| 2 | 157.06 | 166.82 | 6.21% | 72.705 | 64.823 | 10.84% |
| 3 | 179.37 | 206.10 | 14.90% | 61.729 | 54.521 | 11.68% |
| 4 | 179.59 | 202.49 | 12.75% | 60.896 | 53.822 | 11.62% |
| 5 | 180.51 | 202.72 | 12.30% | 61.133 | 53.833 | 11.94% |

Leaving out one round at a time gave throughput gains of 10.91 to 13.14% and GPU energy savings of 11.35 to 11.63%. These ranges describe sensitivity to individual rounds.

Table 8 shows the launch order and last prelaunch utilization. Table 7 compares the counter with integrated power. All other tables and Figure 1 use the counter for GPU energy.

### Table 3    Mean energy per round and pooled efficiency

| Arm | GPU kJ | Est. total kJ | Pass/GPU kJ | Pass/est. kJ | Peak MiB |
|---|---:|---:|---:|---:|---:|
| B0 | 66.106 | 83.833 | 5.270 | 4.156 | 21,947.6 |
| M1 | 61.416 | 79.286 | 5.692 | 4.409 | 22,937.3 |
| D6 | 58.531 | 74.809 | 5.969 | 4.671 | 22,754.7 |
| S8 | 85.680 | 131.143 | 4.073 | 2.661 | 19,322.5 |
| C8 | 71.118 | 107.878 | 4.902 | 3.231 | 21,544.3 |

GPU energy is the difference in NVIDIA's cumulative device counter [6], including desktop activity. Estimated total energy adds a host power model based on CPU activity (Appendix A). We had no outlet meter.

### How much does the host estimate matter?

With a hypothetical 60 W average host draw for B0, D6 would use less total energy below 95.73 W of host power. C8 would need to stay below 39.20 W. Both thresholds follow from measured GPU joules and elapsed time.

C8 reduced peak device memory by 86.0 to 481.6 MiB versus B0 across rounds, while delivering 8.08% less pooled throughput. Peaks are device totals sampled about every 100 ms. They include other applications.

## Small score differences changed sign

Our exploratory offline scoring covered 9,100 responses to 364 distinct tasks. D6 passed more tasks than B0 in three rounds and fewer in two. Both passed the same number of math attempts overall. D6 passed five more code attempts.

### Table 4    Pass counts across all five rounds

| Arm | Math / 1,000 | Code / 820 | Pass / 1,820 | At limit | Varied |
|---|---:|---:|---:|---:|---:|
| B0 | 979 | 763 | 1,742 | 2 | 19 |
| M1 | 983 | 765 | 1,748 | 4 | 14 |
| D6 | 979 | 768 | 1,747 | 3 | 15 |
| S8 | 981 | 764 | 1,745 | 2 | 13 |
| C8 | 978 | 765 | 1,743 | 3 | 21 |

At limit counts responses that ended at the token cap. We retained all of them. Varied counts distinct tasks whose pass or fail result changed between rounds within a configuration.

### Table 5    Comparing D6 with B0 on the same questions

| Round | B0 | D6 | Gains | Losses | Change, pp | 95% range, pp | Exact p |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 348 | 352 | 5 | 1 | +1.10 | -0.22 to +2.41 | 0.2188 |
| 2 | 348 | 351 | 5 | 2 | +0.82 | -0.60 to +2.25 | 0.4531 |
| 3 | 348 | 346 | 5 | 7 | -0.55 | -2.41 to +1.31 | 0.7744 |
| 4 | 347 | 350 | 6 | 3 | +0.82 | -0.79 to +2.44 | 0.5078 |
| 5 | 351 | 348 | 2 | 5 | -0.82 | -2.25 to +0.60 | 0.4531 |

A gain is a D6 pass on a B0 failure. A loss is the reverse. Each row covers 364 pairs. The nominal paired Wald intervals use percentage points (pp). The two-sided exact McNemar tests are unadjusted. They are descriptive checks on reused questions. We set no equivalence margin.

### What the grader counted

The numeric grader extracted a decimal and could fall back to the last number. A stricter rule requiring a bare number after the final #### marker reduced both B0 and D6 from 979 to 962 math passes. Units and currency formatting can change that score.

We ran HumanEval tests in separate Windows AppContainers with a six-second limit per program. The 41 B0 and D6 disagreements involved 22 distinct items. Repeating the same grader in response-hash order reproduced all 82 grades.

Each program shared an interpreter with its tests. Rechecking the grades can detect instability, but cannot independently validate the test suite or the meaning of a numeric answer.

## When a cached prefix saves time

A follow-up to an existing prefix and a one-off question have different costs. We measured both in a separate single-slot probe. This experiment does not contribute to the throughput or energy totals.

### Figure 2    Time to first visible text, in milliseconds

| Arm | Condition | Median ms |
|---|---|---:|
| B0 | Reuse off | 1,001.04 |
| B0 | Ready prefix | 81.67 |
| D6 | Reuse off | 1,024.01 |
| D6 | Ready prefix | 105.22 |

Bars show medians across ten pairs per configuration. The client timed from before opening a local connection to receipt of the first nonblank answer chunk. A chunk may contain several tokens. Server prompt time is a separate measurement.

### A matched follow-up

For each pair we used the same target message twice. One request disabled reuse. The other followed a preparation request with a shared prefix. The order alternated. The target asked for the word OK. All 40 target replies were exact. The preparation request asked for READY. Each configuration returned that exact reply in nine of ten trials.

Both configurations reached visible text sooner on every already-primed follow-up. The median paired saving was 924.6 ms on B0 and 920.0 ms on D6. The server reported 3,100 to 3,103 cached tokens and 17 newly evaluated tokens with reuse. Controls had no cache hits.

### When preparation is part of the request

In half of the pairs, the earlier control itself supplied cached tokens to the preparation request. In the five pairs per configuration that began with an uncached prefix, preparation plus follow-up took longer every time. The median extra delay was 111.8 ms for B0 and 162.1 ms for D6.

### Table 6    Preparing a fresh prefix for one answer

| Arm | Pairs | Slower | Median extra ms | Range of extra ms |
|---|---:|---:|---:|---:|
| B0 | 5 | 5 | +111.8 | 70.4 to 150.2 |
| D6 | 5 | 5 | +162.1 | 145.0 to 261.0 |

We measured preparation start to first visible follow-up text, then subtracted the matched direct time. All uncached preparations ran first, so this secondary result is specific to that order. The synthetic prompt and short reply limit generalization. The slot held up to 65,536 tokens.

## Appendix A. Two GPU energy readings

The primary measure is the change in the GPU energy counter. As a cross-check, we integrated 71,807 power readings over the same 50 windows using trapezoids at the recorded times. The integral exceeded the counter by 9.84% to 10.33% per window.

### Table 7    Mean energy per round and pooled power

| Arm | Counter kJ | Integrated kJ | Counter W | Sampled W |
|---|---:|---:|---:|---:|
| B0 | 66.106 | 72.776 | 224.33 | 246.97 |
| M1 | 61.416 | 67.612 | 223.18 | 245.69 |
| D6 | 58.531 | 64.438 | 221.86 | 244.25 |
| S8 | 85.680 | 94.282 | 209.59 | 230.64 |
| C8 | 71.118 | 78.296 | 220.08 | 242.29 |

The watt columns divide each energy total by elapsed time. NVIDIA reports averaged power on this device family [6]. Both signals come from the same GPU. We cannot explain the gap or establish absolute calibration.

Relative to B0, D6 used 11.4579% less energy by the counter and 11.4565% less by integration. Both measures fell in every paired round. Most of the difference came from finishing sooner. Mean power fell by about 1% on either measure.

With the integrated values and the same 60 W host assumption as on page 3, the break-even host powers become 98.62 W for D6 and 37.63 W for C8. Absolute totals and thresholds depend on the GPU signal.

For each window, estimated host power in watts is $H = 35 + 135 min(1, A / 16)$, where A is active CPU seconds divided by elapsed seconds. We add H times the window duration in seconds to GPU joules.

### Table 8    Order, background activity and paired workloads

| Round | Launch order | GPU % | B0 tokens | D6 tokens | B0 s | D6 s |
|---|---:|---:|---:|---:|---:|---:|
| 1 | B0  S8  M1  C8  D6 | 28 / 31 | 49,812 | 50,008 | 329.86 | 294.25 |
| 2 | C8  D6  B0  S8  M1 | 33 / 29 | 50,820 | 48,512 | 323.57 | 290.81 |
| 3 | S8  M1  C8  D6  B0 | 16 / 9 | 49,421 | 50,849 | 275.52 | 246.72 |
| 4 | D6  B0  S8  M1  C8 | 8 / 11 | 48,812 | 49,335 | 271.80 | 243.64 |
| 5 | M1  C8  D6  B0  S8 | 9 / 15 | 49,215 | 49,400 | 272.65 | 243.69 |

GPU % gives the last utilization reading before each launch, in B0 / D6 order. Seconds sum the two scored windows. Both arms ran faster later in the study. Pairing by round limits the effect of broad time trends, but the order cannot separate a carryover effect from the configuration.

## Appendix B. Checking the results

### Measurement boundary

Throughput divides all server-reported completion tokens, including reasoning, by elapsed time across the two scored windows per round. The windows include request handling. They exclude model load, warmup, offline grading and the streaming probe. The baseline and speculative configurations used the same prompts and token budgets.

Across the scored requests, median local completion time was 2.79 s for B0 and 2.44 s for D6. The corresponding 95th percentiles were 6.39 s and 5.72 s. These times cover the individual request through parsing the full reply.

All 25 scored launches logged that the backend disabled the requested --cache-reuse 256 option. Scored responses reported zero cached prompt tokens. The streaming probe varied per-request caching. C8’s expert cache is separate.

### Revision note

This study supersedes the previous performance estimates [8]. We changed the power limit and measurement protocol, so the two studies cannot isolate a power effect. We withdraw the earlier interpretations of server prompt time as user latency and shared characters as matching tokens. The data do not establish equal accuracy.

### Verification and attribution

Run python -I -B reproduce.py beside ENVIRONMENT_LOCK.json (version 2.0.0). It recalculates results from de-identified grades, timing pairs, counts and meter readings. It cannot regenerate responses or validate the grades. Both task sets had been used before this study.

References [3-5] describe the methods. The local Q8_0 draft header names RadixArk. Reference [7] describes a related public draft. The source revision and conversion history remain unverified. Model and executable digests identify the files we tested.

### References and original record

[(1)   K. Cobbe et al. (2021). Training Verifiers to Solve Math Word Problems. arXiv 2110.14168.](https://arxiv.org/abs/2110.14168)

[(2)   M. Chen et al. (2021). Evaluating Large Language Models Trained on Code. arXiv 2107.03374.](https://arxiv.org/abs/2107.03374)

[(3)   Y. Leviathan et al. (2023). Fast Inference from Transformers via Speculative Decoding. ICML.](https://proceedings.mlr.press/v202/leviathan23a.html)

[(4)   J. Chen et al. (2026). DFlash: Block Diffusion for Flash Speculative Decoding. arXiv 2602.06036.](https://arxiv.org/abs/2602.06036)

[(5)   Inco AI (2026). DFlash 2: Keep Drafting Parallel. Technical note, 18 August.](https://inco.ai/blog/dflash2/)

[(6)   NVIDIA. NVML API Reference Guide. Device Queries, energy and power readings.](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)

[(7)   RadixArk. Qwen4-35B-A3B-Dflash2. Model card on Hugging Face.](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

[(8)   A. Latrous (2026). Speculation vs. Host Offloading on Consumer GPUs. Zenodo 10.5281/zenodo.25034929.](https://doi.org/10.5281/zenodo.25034929)
