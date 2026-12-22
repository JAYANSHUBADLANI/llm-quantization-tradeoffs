# Progress log

## 2026-12-04

**Setup.** The machine is a MacBook Air with an Apple M5: 10 CPU cores (4 performance, 6
efficiency), an 8-core GPU with Metal 4, 16 GB of unified memory, macOS 27.2.1, 57 GB free on
disk. I installed llama.cpp 1.1.0 from Homebrew (build 12774, commit 171527522), which has
Metal built in. `llama-bench`, `llama-perplexity`, `llama-server`, `llama-completion` and
`llama-quantize` all run.

**Model choice.** I picked Qwen2.5 3B Instruct. Qwen publishes official GGUF files from FP16
down to Q2_K, and Llama 3.2 3B is gated behind an access request. The FP16 file is 6.8 GB, so
it fits in 16 GB of memory with room to spare. Rather than download seven files, I download the
FP16 file once (two shards, merged with `llama-gguf-split`) and make every other level myself
with `llama-quantize`, without an importance matrix. That way every level comes from the same
weights by the same recipe. A 7B model would be about 15 GB at 16 bits, which does not fit next
to the OS, so there is no 7B comparison.

**A size problem with KL divergence.** `llama-perplexity` saves the reference model's whole
next-token distribution for every scored token. With Qwen's vocabulary of about 152,000 tokens,
the full WikiText-2 test set would need a reference file of roughly 80 to 90 GB, more than the
free disk. So perplexity runs on the whole test set and KL divergence runs on the first 50
chunks of 512 tokens (a reference file of about 4 GB). Each level's perplexity on that subset is
reported beside its KL.

**Data.** WikiText-2 raw test, MMLU test (all 57 subjects) and GSM8K test, all from their
Hugging Face parquet exports. MMLU and GSM8K are MIT licensed; WikiText is CC BY-SA. I drew 500
MMLU questions and 250 GSM8K questions with seed 20261204. The sample covers all 57 MMLU
subjects. Hashes of the downloaded files are in `results/data_manifest.json`.

**Code so far.** Prompt templates, answer extraction, paired statistics (bootstrap, exact
McNemar, Holm), the llama-server runner and wrappers for llama-bench, llama-perplexity and
`/usr/bin/time -l`. Tests for extraction and statistics pass (35).

**Pilot and projection.** I timed 20 questions at Q4_K_M before the full grid: 0.28 s per MMLU
question and 8.9 s per GSM8K question (about 260 generated tokens each). That put the whole
accuracy grid at roughly six hours, most of it GSM8K, with FP16 alone near two hours.

## 2026-12-05

**Accuracy runs.** All seven levels answered all 500 MMLU and 250 GSM8K questions. The first
half of the night ran on battery with Low Power Mode on. That changes how long each answer
takes but not what the model answers, so the per-answer times in `results/raw/answers/` are not
used as speed figures anywhere. Answers are appended one per line as they arrive, so the run
could survive a shutdown; I also made the resume step drop a half-written last line.

**Extraction check.** Before trusting the scores I looked at how answers were read. Every MMLU
reply at every level starts with an option letter, so the looser fallback patterns were never
used. Q2_K is the only level that often keeps writing after the letter (it repeats the option
text and hits the 8-token cap on 88 questions), and the letter is still read correctly. On GSM8K
only 2 to 7 replies per level lack a final "The answer is" line, mostly the ones that hit the
512-token cap. I also switched the report to read the answer files with plain `json`, because
pandas was turning extracted answers such as "10" into floats.

**Perplexity and KL.** Full WikiText-2 perplexity ran for all levels, then the FP16 reference
logits for the first 50 chunks (3.87 GB) and KL for each level against them. One detail: on that
subset FP16's own run gives a perplexity of 8.359, while the KL runs report 8.332 for the base,
because llama.cpp stores the reference log-probabilities in a compressed 16-bit form. So KL is
measured against a slightly lossy copy of FP16, and the very small Q8_0 figure partly reflects
that floor.

**Repeat run.** Q4_K_M answered all 750 questions a second time. Every reply was identical to the
first run, character for character.

**Background load.** A PySpark job from another project of mine started during the perplexity
runs and kept relaunching. Perplexity, KL and the answers do not depend on CPU load, so those
went ahead; the speed and memory runs waited until the machine was idle.

## 2026-12-11

**Speed and memory, first attempt.** I ran `llama-bench` for all seven levels, CPU and Metal. The Mac was on battery for the first levels and I plugged in part of the way through, so the passes did not share conditions. The memory step also failed straight away because `llama-completion` does not accept `--no-mmap`; the flag that works there is `-lm none`, the same one the speed runs use. I fixed that and moved on.

**A second pass disagreed with the first.** I set the battery runs aside and repeated them on the charger. F16 on the CPU came out at 23 tokens per second for a 512-token prompt, against 157 in the first pass, and Metal prefill at F16 fell from 1318 to 904. A charger should not make it slower, so I stopped before writing anything down. I checked memory (about 3.4 GB of swap in use, with browsers and chat apps open) and re-ran F16 on the CPU alone on an idle machine: 150 tokens per second, which matches the first pass and not the second. So the second pass was disturbed by something else running, and I could not tell which of the other numbers were clean.

## 2026-12-12

**Clean speed pass.** I changed `bench.py` so a run refuses to start on battery, waits for the CPU to be at least 95% idle, and pauses 60 seconds between runs. Then I ran all 14 (level, backend) pairs again. The older passes are kept in `results/raw/bench_earlier_passes/`: pass 1 (mixed power), pass 2 (the disturbed rerun) and a three-repetition F16 CPU recheck.

The final pass is far more orderly than the earlier ones. GPU decode now rises steadily as the file shrinks (22.5 tokens per second at F16, 79.9 at Q2_K); in pass 1 the low-bit levels were slower than Q4_K_M, which made no sense and came from the disturbance. GPU prefill is flat across levels.

**One run repeated.** Q6_K on the CPU ended with only 39% of the CPU idle, and its decode figure (16.0) fell below its neighbours. I ran it again on a quiet machine (18.5) and used that one; the first is in `bench_earlier_passes/pass3_disturbed`. Q4_K_M on the CPU also ended with 88% idle, so I ran it again as well, and it matched (18.9 and 19.1 decode, 52.5 and 52.2 prefill), so I kept the original.

**Absolute paths.** `llama-bench` writes the full model path into its JSON, which put my home folder into the saved results and the test fixture. I stripped it from the saved files and made `run_one` write a relative path from now on.

**Report and README.** I added the `llama-bench` fixture for the parser test (41 tests pass), rebuilt every table and figure with `quantbench report`, and wrote the README with numbers generated from the results files. I also read the 15 questions F16 gets right and Q2_K gets wrong for the README.

**Left over from the first night.** `results/raw/thread_sweep_Q4_K_M_cpu.json` is a thread-count sweep I took on 2026-12-05 while a Spark job was relaunching in the background. I did not use it for anything, and the README sticks to 4 threads.
