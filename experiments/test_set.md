# Experiment: context management on the test set

**Question.** Do the context-management conditions that we tried on the development set hold up on the test set? We
compare the full context with reasoning eviction (*k* ∈ {0, 1} × outcome summaries, see
[k_and_summary.md](k_and_summary.md)) and with PEAR managing its own context.

## Setup

| | |
|---|---|
| Method | [`context_loop.py`](../pear_local/context_loop.py); self-management in [`ctx_manager.py`](../pear_local/self_manage/ctx_manager.py) |
| Reasoning eviction | *k* ∈ {0, 1} × outcome summary off / on, as on the development set |
| Self-management | after every round, PEAR itself is given its history and may rewrite it with shell commands (for example into a structured note: task and progress, object positions, camera axes, failures, plan); the system prompt and the first observation are never edited; context budget 28,672 tokens, up to 3 edits per round |
| Budget | 256k tokens of visible context (the official rule for the full context), plus a cap of 1M generated tokens per episode |
| Episodes | test set, [`ctx_test.json`](../pear_local/episodes/ctx_test.json): 100 episodes of LIBERO-Long (tasks 0–9 × initial states 10–19); self-management also on the development set, [`ctx_dev.json`](../pear_local/episodes/ctx_dev.json) (50 episodes) |
| Reference | full context on the same episodes: run 9456 (test) and run 9100 (development) |
| Model and decoding | official PEAR LIBERO-only checkpoint and settings ([Setup](../README.md#setup)) |
| Hardware | H100 GPUs, TP4 replicas, 32 episodes per replica |
| Dates | 2026-11-30 to 2026-12-01 |

Paired comparison with the full context on the same episodes: bootstrap 95% CI of the success difference and the exact
McNemar test.

## Test set: success

| condition | success rate | Δ vs. full context | McNemar *p* | ended: 520-step limit | ended: token budget | ended: parse failure |
|---|---|---|---|---|---|---|
| **Full context** | **54.0% [44, 64]** | – | – | 10 | 36 | 0 |
| *k* = 1, summary | 42.0% [32, 52] | −12.0 [−21, −4] | 0.012 | 37 | 17 | 4 |
| *k* = 1, no summary | 28.0% [19, 37] | −26.0 [−36, −16] | < 0.001 | 67 | 4 | 1 |
| *k* = 0, summary | 17.0% [10, 25] | −37.0 [−47, −27] | < 0.001 | 50 | 9 | 24 |
| *k* = 0, no summary | 11.0% [5, 17] | −43.0 [−53, −33] | < 0.001 | 66 | 0 | 23 |
| Self-management | 49.0% [39, 59] | −5.0 [−13, +2] | 0.30 | 38 | 11 | 1 |

## Test set: efficiency

| condition | peak KV cache, mean / max (GiB) | generated tokens per episode | generated tokens per success | tokens per round | rounds per episode | ideal prefix reuse |
|---|---|---|---|---|---|---|
| **Full context** | **8.19 / 15.68** | **116k** | **0.22M** | **3,921** | 28.2 | **98.9%** |
| *k* = 1, summary | 5.93 / 15.69 | 350k | 0.83M | 9,386 | 36.9 | 58.7% |
| *k* = 1, no summary | 4.86 / 15.69 | 266k | 0.95M | 6,060 | 43.5 | 68.8% |
| *k* = 0, summary | 4.93 / 14.03 | 417k | 2.45M | 11,104 | 37.3 | 95.6% |
| *k* = 0, no summary | 3.27 / 7.98 | 241k | 2.19M | 6,611 | 36.1 | 95.6% |
| Self-management, PEAR only | 4.02 / 15.69 | 246k | 0.50M | 6,318 | 38.6 | ≈ 65% |
| Self-management, PEAR + manager | 4.02 / 15.69 | 475k | 0.96M | 12,273 | 38.6 | ≈ 47% |

- **Peak KV cache** is computed from the peak context length (64 KiB per token).
- **Tokens per round** is the reasoning per round; for "PEAR + manager" it is everything PEAR and the manager generate
  per round.
- **Ideal prefix reuse**: for every round after the first, the longest common prefix of its prompt with the previous
  round's prompt and response, divided by its prompt length, summed over all rounds (token-weighted); computed with
  [`ideal_reuse.py`](../pear_local/score/ideal_reuse.py). For self-management it is estimated from the per-round edit flags:
  in a round the manager left alone, the previous observation's two images become a text placeholder (the prompt grows
  by exactly the previous round's tokens + 620 − 521), so the prefix is reused up to those images; the manager rewrites
  the context in 21% of rounds, and a rewritten round reuses only the system prompt and the first observation. "PEAR + manager" also counts the manager's prompts.
- Self-management: the manager is called 1.15 times per round and reads 766k prompt tokens per episode.

## Development set: self-management

The rows for reasoning eviction are on [k_and_summary.md](k_and_summary.md).

| condition | success rate | Δ vs. full context | McNemar *p* | peak KV cache, mean (GiB) | generated tokens per episode | generated tokens per success | ideal prefix reuse |
|---|---|---|---|---|---|---|---|
| **Full context** | **30.0% [18, 44]** | – | – | **12.30** | **183k** | **0.61M** | **99.2%** |
| Self-management, PEAR only | 40.0% [26, 54] | +10.0 [−2, +22] | 0.23 | 4.28 | 296k | 0.74M | ≈ 62% |
| Self-management, PEAR + manager | | | | | 581k | 1.45M | ≈ 44% |

## Findings

1. **Reasoning eviction does not hold up on the test set.** All four conditions are significantly below the full
   context. The best one, *k* = 1 with summaries, tied the full context on the development set (28% vs 30%) but is
   12 points lower on the test set.
2. **Self-management keeps success close to the full context.** It is 10 points higher on the development set and 5
   points lower on the test set; neither difference is significant.
3. **Bounding the context trades memory for compute.** Every condition lowers the mean peak KV cache by 28–60%, but
   each generates 2–4× the tokens of the full context: the policy re-derives what it no longer sees, and the
   self-management manager runs every round. Prefix reuse also drops, from 99% to 47–69%, except for *k* = 0, whose
   edit sits right after the previous prompt.
4. **The development set favors these methods.** Full context solves 30% of the development episodes but 54% of the
   test episodes. Conditions that looked even or better on the development set fall behind on the test set, so test-set
   results should be used to compare methods.

## Data and logs

| condition | results |
|---|---|
| *k* = 1, summary (test) | [`results/test_k1_summary/`](../results/test_k1_summary/) |
| *k* = 1, no summary (test) | [`results/test_k1_nosummary/`](../results/test_k1_nosummary/) |
| *k* = 0, summary (test) | [`results/test_k0_summary/`](../results/test_k0_summary/) |
| *k* = 0, no summary (test) | [`results/test_k0_nosummary/`](../results/test_k0_nosummary/) |
| Self-management (test) | [`results/test_self/`](../results/test_self/) |
| Self-management (development) | [`results/dev_self/`](../results/dev_self/) |
| Full context (reference) | [`results/test_full_9456/`](../results/test_full_9456/), [`results/baseline_9100/`](../results/baseline_9100/) |

Each results folder has `analysis/episodes.json` (per-episode outcome, end reason, peak context and token counts) and
`eval_0.jsonl.gz` (the eval dump; its `ctx` record has the per-round generated, reasoning and context lengths, and for
self-management the manager's log).

The conditions ran mixed in the same jobs (each episode names its own settings); [`split_run.py`](../pear_local/run/split_run.py)
splits a mixed run into one folder per condition. To reproduce the tables:

```bash
python3 pear_local/score/score_eval.py results/test_k1_summary pear_local/episodes/ctx_test.json --ref results/test_full_9456
python3 pear_local/score/ideal_reuse.py <tokenizer dir> test=results/test_k1_summary/eval_0.jsonl.gz
```

## Compute

About 190 GPU-hours on H100 for all test-set conditions and the development-set self-management run.
