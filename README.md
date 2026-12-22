# What quantization costs a 3B language model on a laptop

I ran one instruction-tuned model, Qwen2.5 3B Instruct, at seven precisions with llama.cpp on one MacBook Air (Apple M5, 16 GB), and measured what each step down buys (file size, memory, speed) and what it costs (perplexity, drift from the 16-bit model, accuracy on 500 MMLU and 250 GSM8K questions). Every level answered every question, so all comparisons are paired.

**Headline.** Q4_K_M is a third of the size of the 16-bit model (2.10 GB against 6.80 GB), decodes 2.8 times faster on the GPU, and I could not separate its accuracy from Q8_0 or from 16-bit on either benchmark. But the intervals are wide, and it already gives a different answer from the 16-bit model on about one MMLU question in ten and one GSM8K question in six (9.6% and 17.2% of answers differ). Q2_K is where quality really breaks: 10.6 points lost on MMLU and 29.2 on GSM8K.

| Claim I set out to test | Verdict |
|---|---|
| 1. Q4_K_M accuracy is statistically indistinguishable from Q8_0 | **Held, with a caveat.** No significant difference on either task, but the GSM8K interval runs from -6.8 to +0.4 points, so a real loss of a few points is not ruled out. |
| 2. Below 4 bits, quality falls off sharply | **Half held.** Q2_K collapses. Q3_K_M loses a few points that do not survive multiple-comparison correction. |
| 3. Quantization speeds up decoding far more than prefill, and GPU offload helps prefill far more than decode | **Held**, on this machine and this llama.cpp build. |

## What the names mean

A GGUF file stores the weights in blocks. The number in the name is roughly how many bits each weight gets (Q4 is about 4 bits, Q8 about 8), and the file size follows from it. The K in K-quant means the weights are stored in larger blocks that are split into groups, each with its own scale, and the letter suffix (S, M, L) says how many of the more sensitive tensors get extra bits, so Q4_K_M is a mix and averages 4.96 bits per weight here, not exactly 4. F16 is the unquantized reference. I made every level myself from the same F16 file with `llama-quantize` and no importance matrix, so every level comes from the same weights by the same recipe.

Decoding one token has to read every weight once, so it is limited by memory traffic and shrinks with the file. Prefill processes many tokens per weight read and is limited by arithmetic, which is why quantization does not help it much.

## Setup

| | |
|---|---|
| Machine | MacBook Air, Apple M5, 10 cores (4 performance, 6 efficiency), 8-core GPU, 16 GB unified memory, macOS 27.2.1 |
| Software | llama.cpp 1.1.0 (build 12774, commit 171527522) from Homebrew, Metal enabled |
| Model | Qwen2.5 3B Instruct, 3.40 billion parameters, F16 GGUF from the official Qwen repository, other levels made locally |
| Perplexity | WikiText-2 raw test set, context 512 |
| KL divergence | Against the F16 model's token distributions on the first 50 chunks of 512 tokens (a full reference file would need about 80 GB of disk) |
| Accuracy | 500 MMLU questions (all 57 subjects) and 250 GSM8K questions, drawn with seed 20261204, temperature 0, the same prompt text and answer extraction for every level |
| Speed | `llama-bench`, 5 repetitions, 4 threads, weights fully loaded instead of memory-mapped. CPU runs use no GPU at all. Metal runs offload every layer |
| Run conditions | Charger connected, CPU at least 95% idle before each run, 60 seconds of cooldown between runs, other heavy apps closed |

The speed section depends heavily on that last row. Earlier passes I ran with other work going on disagreed with each other by up to nearly seven times (see "Ways this could be wrong").

## Size and memory

| Level | File (GB) | Bits per weight | Peak memory, Metal (GB) | Peak memory, CPU (GB) |
|---|---|---|---|---|
| F16 | 6.80 | 16.02 | 7.09 | 7.24 |
| Q8_0 | 3.62 | 8.52 | 3.89 | 3.94 |
| Q6_K | 2.79 | 6.58 | 3.06 | 3.13 |
| Q5_K_M | 2.44 | 5.74 | 2.71 | 2.77 |
| Q4_K_M | 2.10 | 4.96 | 2.38 | 2.44 |
| Q3_K_M | 1.72 | 4.06 | 1.99 | 2.17 |
| Q2_K | 1.38 | 3.24 | 1.65 | 1.82 |

Peak memory is the peak memory footprint from `/usr/bin/time -l` while generating 128 tokens after a prompt of about 500 tokens, with a context window of 4096. It is the file plus the cache and compute buffers.

## Speed (tokens per second, mean ± standard deviation over 5 repetitions)

**Full Metal offload**

| Level | Prefill, 128-token prompt | Prefill, 512 | Prefill, 2048 | Decode, 128 new tokens |
|---|---|---|---|---|
| F16 | 1326.9 ± 1.6 | 1364.2 ± 7.2 | 1280.0 ± 4.2 | 22.5 ± 0.0 |
| Q8_0 | 1378.8 ± 1.4 | 1371.2 ± 1.6 | 1273.5 ± 4.3 | 39.3 ± 0.2 |
| Q6_K | 1305.0 ± 1.3 | 1313.1 ± 1.9 | 1228.8 ± 0.8 | 49.4 ± 0.1 |
| Q5_K_M | 1273.8 ± 2.2 | 1261.0 ± 3.6 | 1178.6 ± 3.4 | 54.7 ± 0.7 |
| Q4_K_M | 1337.8 ± 0.7 | 1317.1 ± 2.2 | 1223.8 ± 2.1 | 63.2 ± 0.4 |
| Q3_K_M | 1323.0 ± 0.7 | 1291.3 ± 5.3 | 1204.3 ± 1.2 | 66.0 ± 0.3 |
| Q2_K | 1358.0 ± 2.6 | 1356.9 ± 3.5 | 1264.6 ± 2.9 | 79.9 ± 0.4 |

**CPU only, 4 threads**

| Level | Prefill, 128-token prompt | Prefill, 512 | Prefill, 2048 | Decode, 128 new tokens |
|---|---|---|---|---|
| F16 | 83.1 ± 14.3 | 144.7 ± 2.9 | 74.6 ± 6.5 | 4.1 ± 0.1 |
| Q8_0 | 164.4 ± 3.7 | 126.6 ± 4.2 | 65.8 ± 7.0 | 22.8 ± 0.2 |
| Q6_K | 93.4 ± 1.8 | 76.8 ± 1.5 | 45.9 ± 2.9 | 18.5 ± 0.3 |
| Q5_K_M | 95.3 ± 0.6 | 78.2 ± 2.5 | 48.5 ± 3.4 | 19.2 ± 0.5 |
| Q4_K_M | 62.5 ± 1.8 | 52.5 ± 0.9 | 33.9 ± 0.5 | 18.9 ± 0.4 |
| Q3_K_M | 83.5 ± 1.4 | 87.9 ± 1.6 | 51.2 ± 3.6 | 19.0 ± 0.4 |
| Q2_K | 114.4 ± 0.4 | 151.4 ± 1.4 | 76.1 ± 7.6 | 22.8 ± 0.4 |

![Speed against model size](results/figures/speed_vs_size.png)

What this shows:

- On the GPU, decode speed climbs steadily as the file shrinks, from 22.5 tokens per second at F16 to 63.2 at Q4_K_M (2.8 times) and 79.9 at Q2_K (3.6 times). GPU prefill does not move: 1317 tokens per second at Q4_K_M against 1364 at F16 (0.97 times).
- On the CPU, F16 decodes at only 4.1 tokens per second, and every quantized level lands between 18.5 and 22.8, with no clear order. On the CPU, decode past Q8_0 stops getting faster with smaller files, which I take to be the cost of unpacking the smaller formats, but I did not test that.
- CPU prefill gets slower with quantization (Q4_K_M runs at 0.36 of F16), and it is not monotone in bits (Q2_K is faster than Q4_K_M). I did not dig into the kernels; this is a property of llama.cpp on this chip, not of quantization in general.
- Offloading to the GPU multiplies prefill by 9.0 to 25.1 depending on the level, and decode by 1.7 to 5.5.

## Quality: perplexity and KL divergence

| Level | Perplexity, full test set | Mean KL from F16 | 99th percentile KL | Same top token as F16 |
|---|---|---|---|---|
| F16 | 9.062 ± 0.064 | 0 (reference) | 0 | 100% |
| Q8_0 | 9.060 ± 0.064 | 0.0004 | 0.003 | 99.0% |
| Q6_K | 9.101 ± 0.065 | 0.0038 | 0.026 | 96.3% |
| Q5_K_M | 9.157 ± 0.065 | 0.0094 | 0.079 | 94.8% |
| Q4_K_M | 9.297 ± 0.066 | 0.0317 | 0.283 | 90.9% |
| Q3_K_M | 9.862 ± 0.070 | 0.1046 | 0.923 | 84.7% |
| Q2_K | 13.388 ± 0.100 | 0.4517 | 3.590 | 69.8% |

KL divergence measures how far each level's next-token distribution has moved from the 16-bit model's, token by token, so it picks up drift that happens to leave the top answer unchanged and that perplexity can hide. Perplexity can even improve by chance (Q8_0 is a hair under F16, well inside the error bar), while KL can only be zero or positive. Mean KL grows by a factor of between 2.5 and 10 at every step down, and the step from Q3_K_M to Q2_K is the largest in absolute terms (0.35). On the KL subset the F16 run itself gives perplexity 8.359 while the KL runs report 8.332 for the base, because llama.cpp stores the reference log-probabilities in a compressed form, so KL is measured against a slightly lossy copy of F16 and the very small Q8_0 figure partly reflects that floor.

## Accuracy

| Level | MMLU accuracy (500) | Agrees with F16 | GSM8K accuracy (250) | Agrees with F16 |
|---|---|---|---|---|
| F16 | 64.4% (60.2 to 68.6) | 100.0% | 85.6% (81.2 to 89.6) | 100.0% |
| Q8_0 | 64.4% (60.2 to 68.6) | 99.6% | 87.2% (82.8 to 91.2) | 95.6% |
| Q6_K | 63.8% (59.6 to 68.0) | 96.6% | 85.6% (81.2 to 89.6) | 90.8% |
| Q5_K_M | 63.6% (59.4 to 67.8) | 95.2% | 86.4% (82.0 to 90.4) | 89.6% |
| Q4_K_M | 65.4% (61.2 to 69.6) | 90.4% | 84.0% (79.2 to 88.4) | 82.8% |
| Q3_K_M | 62.4% (58.2 to 66.6) | 84.4% | 80.0% (75.2 to 84.8) | 78.0% |
| Q2_K | 53.8% (49.4 to 58.2) | 64.8% | 56.4% (50.0 to 62.8) | 56.0% |

Intervals are 95% bootstrap intervals over questions. "Agrees with F16" is the share of questions where the extracted answer is identical to the 16-bit model's, right or wrong.

![Accuracy against model size](results/figures/accuracy_vs_size.png)

### Paired tests against the 16-bit model and against Q8_0

Each difference is a paired bootstrap interval on the same questions. Each p-value is an exact McNemar test on the questions where the two levels disagree on correctness, adjusted with the Holm correction across all 22 comparisons in this study (both tasks, both baselines).

| Level | MMLU difference vs F16 (95% interval) | Holm p | GSM8K difference vs F16 (95% interval) | Holm p |
|---|---|---|---|---|
| Q8_0 | +0.0 pts (-0.6 to +0.6) | 1.000 | +1.6 pts (-0.4 to +3.6) | 1.000 |
| Q6_K | -0.6 pts (-2.2 to +0.8) | 1.000 | +0.0 pts (-3.2 to +3.2) | 1.000 |
| Q5_K_M | -0.8 pts (-2.4 to +0.8) | 1.000 | +0.8 pts (-2.4 to +4.0) | 1.000 |
| Q4_K_M | +1.0 pts (-1.4 to +3.4) | 1.000 | -1.6 pts (-5.6 to +2.4) | 1.000 |
| Q3_K_M | -2.0 pts (-4.8 to +0.8) | 1.000 | -5.6 pts (-10.4 to -0.8) | 0.490 |
| Q2_K | -10.6 pts (-14.8 to -6.4) | 3.9e-05 | -29.2 pts (-35.6 to -22.8) | 5.1e-16 |

| Level | MMLU difference vs Q8_0 (95% interval) | Holm p | GSM8K difference vs Q8_0 (95% interval) | Holm p |
|---|---|---|---|---|
| Q6_K | -0.6 pts (-2.0 to +0.8) | 1.000 | -1.6 pts (-4.8 to +1.6) | 1.000 |
| Q5_K_M | -0.8 pts (-2.4 to +0.8) | 1.000 | -0.8 pts (-4.0 to +2.4) | 1.000 |
| Q4_K_M | +1.0 pts (-1.4 to +3.4) | 1.000 | -3.2 pts (-6.8 to +0.4) | 1.000 |
| Q3_K_M | -2.0 pts (-4.8 to +0.8) | 1.000 | -7.2 pts (-12.0 to -2.8) | 0.071 |
| Q2_K | -10.6 pts (-14.8 to -6.4) | 4.5e-05 | -30.8 pts (-37.2 to -24.4) | 1.1e-17 |

Raw (unadjusted) p-values are in `results/mcnemar.csv`. Two to note: Q3_K_M against Q8_0 on GSM8K has a raw p of 0.0039 and a Holm p of 0.071, and Q4_K_M against Q8_0 on GSM8K has a raw p of 0.115.

## The three claims

**1. Q4_K_M is indistinguishable from Q8_0 on accuracy: held, with a caveat.** On MMLU Q4_K_M scores +1.0 points against Q8_0 (interval -1.4 to +3.4, Holm p 1.00). On GSM8K it scores -3.2 points (interval -6.8 to +0.4, Holm p 1.00). Failing to find a difference is not the same as showing there is none: with 250 questions I cannot rule out a loss of several points on math. And accuracy is the coarse view. Q4_K_M gives the same top token as F16 on 90.9% of positions, its mean KL is 0.032 against 0.0004 for Q8_0, and it agrees with F16 on 90.4% of MMLU and 82.8% of GSM8K answers (Q8_0: 99.6% and 95.6%). Its mistakes and successes are different questions, which cancel in the average.

**2. Quality falls sharply below 4 bits: half held.** Q2_K is a cliff: -10.6 points on MMLU and -29.2 on GSM8K against F16, both far past any correction. Q3_K_M is not a cliff: -2.0 points on MMLU and -5.6 on GSM8K against F16, a visible loss on math (raw p 0.029) that does not survive the Holm correction (adjusted p 0.49). Step by step on GSM8K, accuracy changes by -2.4 points from Q5_K_M to Q4_K_M, -4.0 from Q4_K_M to Q3_K_M and -23.6 from Q3_K_M to Q2_K. The cliff sits between Q3_K_M and Q2_K, not at 4 bits.

**3. Quantization helps decode far more than prefill, and the GPU helps prefill far more than decode: held.** On the GPU, Q4_K_M decodes 2.8 times faster than F16 and prefills at 0.97 times its speed. On the CPU the ratios are 4.6 and 0.36. Moving from CPU to GPU multiplies prefill by 9.0 to 25.1 and decode by 1.7 to 5.5. The CPU prefill ratio is probably about kernels, since the CPU backend here includes BLAS (Accelerate) and F16 may take that path while the quantized formats use other code; I did not check, so read it as a statement about llama.cpp on this chip.

## What breaks first at Q2_K

I read 15 questions that F16 answered correctly and Q2_K got wrong (7 from MMLU, 8 from GSM8K, drawn at random with the study seed from pools of 88 and 79). They are in `results/f16_right_q2k_wrong.json` with both replies.

- **MMLU:** the format survives. Q2_K still answers with a clean letter, sometimes repeating the option text, and it is simply wrong, on both recall questions (what a transparent D flip-flop is, what chlorine reacts with) and reasoning ones (excise tax burden, resistant mosquitoes). Nothing in the reply signals the error. On 88 of the 500 questions it keeps writing after the letter and hits the 8-token cap; the letter is still read correctly.
- **GSM8K:** the replies are fluent, well formatted and wrong in the middle. The model sets up the problem and then slips: it reads "two weeks" as 2 times 17 days, adds running totals together (100 + 150 + 250 = 500), misreads a relation in the problem (twice the farm's cows, half the sheep), or solves for the wrong quantity. One reply ran out of tokens while still setting up equations. In the cases I read, Q2_K was not producing noise. It reasoned plausibly and made arithmetic and reading errors that F16 did not.

## Run-to-run check

I answered all 750 questions a second time at Q4_K_M. Every reply was identical to the first run, character for character, so at temperature 0 on this build the answers are deterministic (`results/rerun_check.json`).

## Ways this could be wrong

- **One model family, one machine.** Qwen2.5 3B on an M5 Air. Other families and sizes quantize differently (larger models usually tolerate it better). The speed results are specific to this chip, its 16 GB of memory and this llama.cpp build.
- **No importance matrix.** I quantized every level without one, so the low-bit levels are weaker than Qwen's own published GGUF files would be. That may make Q3_K_M and Q2_K look worse than a carefully made file of the same size.
- **Sample size.** 500 and 250 questions give intervals of roughly 4 and 5 points on each side. Effects of one or two points are invisible.
- **Contamination.** MMLU and GSM8K are public and old, and the model may have seen them in training. That inflates every level roughly equally, but I cannot say it does not change the ordering.
- **Answer extraction.** One prompt template and one regex per task. Every MMLU reply started with an option letter, so the fallback patterns were never used. On GSM8K between 2 and 7 replies per level had no final "The answer is" line, mostly at the 512-token cap, and fall back to the last number. A different template could shift the accuracy of every level.
- **KL on a subset.** KL is measured on the first 50 chunks of WikiText-2 (about 25,600 tokens), against a slightly lossy copy of the F16 logits.
- **Speed numbers move with machine state.** A fanless laptop throttles and shares memory with everything else. Three earlier speed passes, taken with other apps open or on battery power, disagreed with the final one: F16 CPU prefill at 512 tokens read 157 tokens per second on battery in the first pass, 23 in the second and 145 in the final one, and GPU decode at Q2_K read 26 in one pass against 80 in the final one. The final pass waited for an idle CPU, ran on the charger with cooldowns, and one run that ended with busy CPU was repeated (Q6_K on the CPU); a second repeat of Q4_K_M on the CPU matched. All passes are kept in `results/raw/bench_earlier_passes/`. Treat the speed tables as this machine on a quiet day, and the ordering and ratios as more reliable than the third digit.
- **Greedy decoding only.** Temperature 0 shows the model's single most likely answer. Sampling could degrade differently.
- **Single-slot server, short outputs.** Nothing here speaks to batching or long contexts beyond 2048 tokens.

## Reproduce

From the repository root, with llama.cpp installed (`brew install llama.cpp` on macOS) and about 30 GB of free disk:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src

python -m pytest -q                       # no model, no network, about a second
python -m quantbench fetch-data           # WikiText-2, MMLU, GSM8K, and the seeded samples
python -m quantbench fetch-model          # the F16 GGUF from Hugging Face, about 6.8 GB
python -m quantbench quantize             # Q8_0 down to Q2_K from the F16 file
python -m quantbench tasks                # MMLU and GSM8K for all levels, about six hours
python -m quantbench tasks --levels Q4_K_M --run 2    # the repeat run
python -m quantbench perplexity           # perplexity and KL, about an hour
python -m quantbench bench                # speed, about an hour. Plug in and close other apps
python -m quantbench memory               # peak memory
python -m quantbench report               # every table and figure in results/
```

`bench` refuses to run on battery and waits for an idle CPU. Every table here is regenerated from the raw files in `results/raw/` by `report`, and every figure in this file comes from it.

## Layout

- `src/quantbench/`: fetching, quantizing, the task runner, answer extraction, statistics, the llama.cpp wrappers and the report
- `tests/`: answer extraction on fixed strings, the bootstrap, McNemar and Holm functions against hand-computed values, and parsers run on saved llama.cpp output. No model, no network
- `results/`: summary tables and figures, with raw per-question answers, perplexity logs, `llama-bench` output and memory measurements in `results/raw/`
- `PROGRESS.md`: my dated working log

## Licences

The code is MIT (see `LICENSE`). The model is Qwen2.5 3B Instruct under the Qwen Research licence, and I do not redistribute its weights (the `.gitignore` excludes every model file). MMLU and GSM8K are MIT licensed and WikiText-2 is CC BY-SA.
