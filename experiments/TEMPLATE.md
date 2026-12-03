# Experiment: <what it tests, in words>

**Question.** <one or two sentences>

**Conclusion.** <one or two sentences, written when the runs are scored>

## Setup

| | |
|---|---|
| Method | <what changes, in words> |
| Settings | `CTX_...=...` (all others off) |
| Code | `pear_bound/<file>` at commit `<hash>` |
| Episodes | development set (`dev.json`) / test set (`test.json`) / other: <file> |
| Reference | full context on the same episodes: run `<name>` |
| Runs | `<run name>` (job <id>), … |
| Hardware | <GPUs, replicas> |
| Dates | <yyyy-mm-dd> to <yyyy-mm-dd> |

## Results

| condition | success | Δ vs. full context [95% CI] | McNemar *p* | peak KV (GiB) | generated tokens / episode |
|---|---|---|---|---|---|

## How to reproduce

```bash
./run.sh <method> episodes/dev.json <run name>    # a new method: a new line in methods.txt
python score.py <run dir> --ref <reference run dir>
```

## Notes

<deviations, failed jobs, anything a reader needs to trust the numbers>
