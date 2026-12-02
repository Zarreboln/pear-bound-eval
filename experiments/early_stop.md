# Experiment: early stop after repeated long reasoning

**Question.** Episodes that run out of budget spend most of it on very long reasoning rounds. If an episode is ended
after its second round of at least 16k reasoning tokens, how many successes are lost, and how much compute is saved?

**Conclusion.** Most of the compute goes to episodes that fail anyway: after two long rounds only 3–8% succeed.
Stopping them keeps 56 of 59 test successes with 71% fewer KV reads, more than any context-management method saves.

## Setup

| | |
|---|---|
| Method | end the episode (end reason `budget`) after the second round with ≥ 16,000 reasoning tokens; that round still acts |
| Settings | offline: `score_eval.py --stop-long 16000x2` on a recorded full-context run; online: `CTX_STOP_LONG=16000x2` |
| Code | `pear_local/score/score_eval.py` (`cut()`, added in `6eb20b7`); online rule in `pear_local/context_loop.py` |
| Episodes | development set (`ctx_dev.json`, 50) and test set (`ctx_test.json`, 100) |
| Reference | full context on the same episodes: `dev_full` (job 30305795, `0a6cae1`), `test_full` (jobs 30427761 + 30427763, `f55e8b4`) |
| Runs | none of its own: the rule is applied to the reference runs |
| Hardware | the reference runs: 2×B200, TP2 |
| Rule chosen | 2026-11-22, by scoring candidate rules on earlier recorded full-context runs (`early_stop.py`, Jiapeng's PEAR fork), before the test runs existed; which episodes those runs used is to be confirmed |

**Why offline is exact.** Stopping only truncates an episode: up to the stop, the online run sees the same prompts as
the full-context run, so the recorded rounds are what the online run would generate (in distribution). An episode that
succeeded before the stop keeps its success; one that had not is a failure. `ctx_methods_test.py` checks that the
online rule and the offline cut give the same success and token counts on the same rounds. Offline cannot measure
wall-clock time or throughput. The online rule has unit tests but has not been run on a GPU.

## Results

| set | condition | success | Δ vs. full context [95% CI] | McNemar *p* | peak KV, mean (GiB) | generated tokens / episode | KV reads (TB) |
|---|---|---|---|---|---|---|---|
| dev | full context | 14 / 50 | – | – | 11.48 | 169.6k | – |
| dev | early stop | 13 / 50 | −2 points [−6, 0]; lost 1, gained 0 | 1.00 | 6.45 | 91.3k | – |
| test | full context | 59 / 100 | – | – | 7.50 | 104.9k | 757.3 |
| test | early stop | 56 / 100 | −3 points [−7, 0]; lost 3, gained 0 | 0.25 | 4.44 | 57.6k | 216.6 |

### Who the rule stops

| set | episodes where the rule fires | of them, successes under full context | episodes where it does not fire | of them, successes | round at which it fires (median) |
|---|---|---|---|---|---|
| dev | 34 | 1 (3%) | 16 | 13 (81%) | 19 |
| test | 38 | 3 (8%) | 62 | 56 (90%) | 17 |

The successes lost (round the rule fires / rounds the episode took): dev 13 / 16; test 25 / 37, 18 / 39, 13 / 16.

## How to reproduce

```bash
python3 pear_local/score/score_eval.py <runs>/dev_full  pear_local/episodes/ctx_dev.json  --stop-long 16000x2
python3 pear_local/score/score_eval.py <runs>/test_full pear_local/episodes/ctx_test.json --stop-long 16000x2
python3 pear_local/score/score_eval.py <runs>/test_full pear_local/episodes/ctx_test.json                     # full context
```

KV reads come from `efficiency_metrics.py` (to be added to `pear_local/`).

## Notes

- Offline early stop can only lower success on the run it is applied to. A comparison that shows early stop above full
  context compares two different runs; sampling at temperature 1.0 moves success by several points between runs.
- `--ref` is not used for the paired numbers above: it would apply the same cut to the reference. The Δ, its bootstrap
  CI (20,000 resamples of the per-episode difference) and the exact McNemar *p* were computed from the lost / gained
  counts.
- Why these episodes get stuck: most are tasks that place an object into a closed container (tasks 3, 5, 9), where the
  move is blocked repeatedly and the policy re-derives the scene geometry from pixels every round (failure analysis in
  the [README](../README.md#failure-analysis)).
