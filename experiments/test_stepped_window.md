# Experiment: the stepped window against the full context on the test set

Status: **submitted** (2026-11-25). Everything up to "Results" was written and committed before the first job started.

**Question.** On the held-out test set, is a context cut back from 32k to 8k as good as the full context, and at what cost?

Follows [bounded_context_two_budgets.md](bounded_context_two_budgets.md), which chose the stepped window on the
development set (19 / 18 successes of 50 against 14 / 14). That choice was made after seeing those results, so the
development gap is likely to be optimistic. The development set is also selected for hard and long episodes.

## Conditions

| condition | settings |
|---|---|
| Full context | `CTX_K=-1` |
| Stepped window 32k to 8k | `CTX_K=-1 CTX_CAP=32000 CTX_CAP_KEEP=8000` |

## Setup

| | |
|---|---|
| Episodes | [`ctx_test.json`](../pear_local/ctx_test.json): tasks 0–9 × initial states 10–19 (100), one sample each |
| Code | the loop of f55e8b4, unchanged from the development runs; nothing is tuned on this set |
| Reference | a fresh full-context run on the same hardware. Job 9456 (54/100, 8×H100, official loop) is reported next to it as a second sample of the full context, not as the reference |
| Budgets | as before: run once under the visible-context rule (256k visible, 1M generated), score under it and under the cumulative rule (256k response tokens) |
| Hardware | 2×B200, one TP2 replica, 24 episodes in flight |
| Jobs | each condition runs as two jobs of 50 episodes into one run directory (initial states 10–14, then 15–19), so that no job reaches the 6 h limit: restarting cut-off episodes would give the long ones a second try |

If a job fails, its finished episodes are kept, the rest are run again, and the number of restarted episodes is reported.

## Planned comparison

- Primary (two tests, one per budget): success of the stepped window against the full context, paired by episode, exact
  McNemar, two-sided. p below 0.025 counts as a difference (Bonferroni over the two).
- Not significant is not "equally good": the bootstrap 95% CI of the difference is reported with it. "No worse" is
  claimed only if its lower end is above -10 points.
- Secondary: mean and maximum peak KV, generated tokens per episode and per success, container tasks (3, 5, 9).
- Secondary, fixed here because it was picked after the fact on the development set: the stepped window with the early
  stop (`--stop-long 16000x2 --spend-cap 256000`, scored offline) against the full context at `--spend-cap 256000`.
- Nothing else is scored before these are written down; anything added later is marked exploratory.

## Results

Pending.
