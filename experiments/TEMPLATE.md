# Experiment: <what it tests, in words>

**Question.** <one or two sentences>

**Conclusion.** <one or two sentences, written when the runs are scored>

## Setup

| | |
|---|---|
| Method | <what changes, in words> |
| Settings | `CTX_...=...` (all others off) |
| Code | `pear_local/<file>` at commit `<hash>` |
| Episodes | development set (`ctx_dev.json`) / test set (`ctx_test.json`) / other: <file> |
| Reference | full context on the same episodes: run `<name>` |
| Runs | `<run name>` (job <id>), … |
| Hardware | <GPUs, replicas> |
| Dates | <yyyy-mm-dd> to <yyyy-mm-dd> |

## Results

| condition | success | Δ vs. full context [95% CI] | McNemar *p* | peak KV (GiB) | generated tokens / episode |
|---|---|---|---|---|---|

## How to reproduce

```bash
TAG=<run name> EPISODES=pear_local/episodes/ctx_dev.json CTX_...=... sbatch pear_local/run/eval_long.sbatch
python3 pear_local/score/analyze_run.py <run dir> <model dir>
python3 pear_local/score/score_eval.py <run dir> pear_local/episodes/ctx_dev.json --ref <reference run dir>
```

## Notes

<deviations, failed jobs, anything a reader needs to trust the numbers>
