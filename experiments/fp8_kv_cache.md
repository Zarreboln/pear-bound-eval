# Experiment: FP8 KV cache

**Question.** If PEAR's KV cache is stored in FP8 instead of bf16, does PEAR still succeed, and how much KV cache
memory does it save?

**Answer so far.** On the 50-episode development set, an FP8 KV cache leaves the success rate unchanged (30.0% vs.
30.0%, 4 episodes gained and 4 lost, McNemar _p_ = 1.00) and halves the KV cache per token (64 → 32 KiB), cutting
the mean peak KV cache per episode from 12.30 to 5.64 GiB. It does not change how many tokens PEAR generates: 31 of
50 episodes still end at the 256k-token budget.

## Setup

|                    |                                                                                                                                                                                                                                                                                                                         |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Method             | `KV_CACHE_DTYPE=fp8_e4m3`: vLLM stores the KV cache of the 16 full-attention layers in FP8 (E4M3, scale 1.0, no calibration), as PEAR's own RTX 5090 deploy config does. Weights and the 48 Gated DeltaNet layers' state are unchanged (bf16). See [Quantization: FP8 KV cache](../README.md#quantization-fp8-kv-cache) |
| Context            | full context (official setting, no context management)                                                                                                                                                                                                                                                                  |
| Budget             | 256k tokens of visible context (official rule)                                                                                                                                                                                                                                                                          |
| Episodes           | the development set, [`ctx_dev.json`](../pear_local/ctx_dev.json): 50 episodes of LIBERO-Long                                                                                                                                                                                                                           |
| Reference          | full context, bf16 KV cache, run 9100, on the same 50 episodes (no re-run)                                                                                                                                                                                                                                              |
| Model and decoding | official PEAR LIBERO-only checkpoint and settings ([Setup](../README.md#setup))                                                                                                                                                                                                                                         |
| Hardware           | 4×H200 per job (one TP4 replica), MIT Engaging `mit_preemptable`; the reference ran on H100s                                                                                                                                                                                                                            |
| Run                | job 31053017, [`results/dev_full_fp8_31053017`](../results/dev_full_fp8_31053017)                                                                                                                                                                                                                                       |
| Dates              | 2026-11-30 to 2026-12-01                                                                                                                                                                                                                                                                                                |

Paired comparison: bootstrap 95% CI of the success difference and the exact McNemar test, from
[`score_eval.py`](../pear_local/score_eval.py) with `--ref results/baseline_9100 --kv-dtype fp8`.

## Success

| condition                        | success rate       | Δ vs. bf16          | gained | lost | McNemar _p_ | ended: 520-step limit | ended: token budget | ended: parse failure |
| -------------------------------- | ------------------ | ------------------- | ------ | ---- | ----------- | --------------------- | ------------------- | -------------------- |
| Full context, bf16 KV (run 9100) | 30.0% [18, 44]     | –                   | –      | –    | –           | 0                     | 35                  | 0                    |
| **Full context, FP8 KV**         | **30.0% [18, 42]** | **+0.0 [−12, +12]** | 4      | 4    | 1.00        | 4                     | 31                  | 0                    |

The flips go both ways in equal numbers, as expected from sampling variation alone. With 50 episodes the data rule
out a drop of more than about 12 points; they do not show that FP8 costs nothing. No episode ended in a parse
failure, so FP8 did not break the output format.

## Efficiency

| condition                | peak KV cache, mean / max (GiB) | KV per token | generated tokens per episode | generated tokens per success | reasoning tokens per round |
| ------------------------ | ------------------------------- | ------------ | ---------------------------- | ---------------------------- | -------------------------- |
| Full context, bf16 KV    | 12.30 / 15.68                   | 64 KiB       | 183k                         | 0.61M                        | 6,159                      |
| **Full context, FP8 KV** | **5.64 / 7.84**                 | **32 KiB**   | 166k                         | 0.55M                        | 5,234                      |

KV cache figures are computed from token counts (peak context × KV bytes per token: 16 layers × 4 KV heads × 256
dims × K,V × 2 bytes for bf16, 1 byte for FP8), as for the other experiments, not measured on the GPU. The mean is
slightly below half of bf16's because this run's contexts were slightly shorter (mean peak 185k tokens); the per-token
size is exactly half. Token counts differ between runs through sampling; FP8 does not reduce them by design.

The budget-ended episodes show the same pattern as the baseline: similar numbers of rounds (30.8 vs. 29.7 for
env-ended episodes) but far more tokens per round (8,302 vs. 2,239). Reasoning is 86.5% of response tokens.

## Notes and caveats

- **Hardware.** FP8 ran on H200s, the reference on H100s. Success rates are comparable; speed and GPU-hours are not.
- **Attention kernel.** PEAR's Hopper decode kernel
  (`pear/models/qwen3_5/rollout/hopper/attention.py`) only runs on a bf16 KV cache, so FP8 runs use vLLM's standard
  attention path. Any speed difference mixes the KV format and the kernel.
- **One run per condition**, on a development set chosen to be hard (the 35 budget-ended baseline episodes plus 15
  long successes).
- **Interruptions.** The job was preempted twice and resumed (episodes in progress are rerun). In the first attempt it
  reached its 500 GB host-memory limit and Slurm killed a vLLM worker; the in-flight episodes were rerun after the
  restart. All 50 episodes ended normally (success, step limit or budget). The `eval_0_summary.json` in the run
  directory covers only the last attempt's 2 episodes; the merged `eval_0.jsonl` and the tables above cover all 50.

## What FP8 changed in the serving stack

- **Block size.** vLLM sizes an attention block of this hybrid model to the bytes of one Gated DeltaNet state page.
  FP8 halves the bytes per token, so the block doubles from 784 to 1568 tokens, and LMCache's chunk size must be a
  multiple of it. The model file sets 1568 when `KV_CACHE_DTYPE` is FP8 and keeps 784 otherwise.
- **Kernel.** The bf16-only Hopper kernel above.

## Running on MIT Engaging (what it took)

| issue                                                                                                                              | fix                                                                                                                           |
| ---------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| verl build ran out of memory at 64 GB (24 parallel compile jobs)                                                                   | build with `MAX_JOBS=8 --mem=128G`                                                                                            |
| Engaging's default `gcc/12.2.0` module builds code that needs `GLIBCXX_3.4.30`; Rocky 8's system library has 3.4.25                | `LD_PRELOAD` the conda-forge `libgcc_s.so.1` and `libstdc++.so.6` from `$WORK_DIR/envs` in eval jobs and verl Python commands |
| Eval hung at startup with 32 Ray CPU slots: 32 TransferQueue storage units held every slot, so the 16 LIBERO servers never started | `RAY_NUM_CPUS=80` (new override in `eval_long.sbatch`) on a 32-core job                                                       |
| FP8 + LMCache: chunk size 784 not a multiple of the 1568-token block                                                               | chunk size 1568 for FP8 (model file)                                                                                          |
| 50 episodes reached the 500 GB `--mem` limit (LMCache's 400 GB tier + 64 GB object store + the rest)                               | `--mem=700G`                                                                                                                  |
| node4301: CUDA fails to initialize (Error 919)                                                                                     | `--exclude=node4301`                                                                                                          |

Submission used (4×H200, preemptable):

```bash
sbatch --exclude=node4301 -p mit_preemptable --gres=gpu:h200:4 -c 32 --mem=700G --time=24:00:00 \
  --export=ALL,RAY_NUM_CPUS=80,LD_PRELOAD=$P/libgcc_s.so.1:$P/libstdc++.so.6,MODEL_FILE=$HOME/code/pear_local/qwen3_8_27b_pear_libonly.sh,EPISODES=$HOME/code/pear_local/ctx_dev.json,TAG=dev_full_fp8,KV_CACHE_DTYPE=fp8_e4m3 \
  ~/code/pear_local/eval_long.sbatch
```
