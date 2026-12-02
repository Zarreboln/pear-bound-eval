# Experiment: the stepped window against the full context on the test set

Status: **done** (2026-11-26). Everything up to "Results" was written and committed before the first job started.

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
| Episodes | [`ctx_test.json`](../pear_local/episodes/ctx_test.json): tasks 0–9 × initial states 10–19 (100), one sample each |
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

Written 2026-11-26, after all 100 episodes of both runs were in (jobs 30427761, 30427763, 30438841, 30438842; no job
failed, no episode restarted). Scored with `score_eval.py --ref` against the fresh full-context run.

| | full context | stepped 32k to 8k |
|---|---|---|
| success, visible-context rule | 59 [49, 69] | 49 [39, 59] |
| success, cumulative 256k | 59 | 49 |
| paired difference (both rules) | | -10 points [-19, -1]; gained 6, lost 16; McNemar p = 0.052 |
| mean / max peak KV per session (GiB), visible rule | 7.50 / 15.69 | 2.81 / 8.05 |
| generated per episode (k), visible / cumulative | 104.9 / 104.9 | 189.9 / 112.1 |
| successes on container tasks 3, 5, 9 (30 episodes) | 3 | 0 |

**Primary.** p = 0.052 under both rules, above 0.025: no difference is shown. The lower end of the 95% CI (-19 points) is
below -10, so "no worse" is not claimed either. The point estimate is a loss of 10 points; the development gain (+5 / +4)
did not carry over.

**Secondary.** The window keeps 37% of the full context's mean peak KV and halves its maximum, but generates more tokens:
1.8 times as many under the visible rule. Losses are spread over tasks (task 4: 10 to 6, task 6: 9 to 7, task 8: 2 to 0,
the three container tasks 3 to 0); task 2 gains (6 to 8). The window ends no episode on the budget under the visible
rule; 48 of its 100 reach the 520-step limit (full context: 12), with 392 steps and 5.2k reasoning tokens per round on
average (full context: 305 and 3.7k).

**Early stop, as planned** (window with `--spend-cap 256000 --stop-long 16000x2` against the full context at
`--spend-cap 256000`): 48 against 59, gained 5, lost 16, p = 0.027, at 61k generated tokens per episode against 105k.
Not a planned primary test, and worse than the window alone. `score_eval.py --ref` applies the stop to the reference
as well; scored that way it is 48 against 56, -8 points [-16, 0], p = 0.096.

**Conclusion.** The development result did not hold on the test set. The stepped window saves memory (37% of the mean
peak KV) but its success is 10 points lower, which is not significant under the planned threshold and not ruled out
as a real loss; on the test set it does not support "as good as the full context". Its failures move from the budget to
the step limit: with older rounds evicted, the model takes more steps and longer reasoning per round.

Figure: `test_stepped` (success by task, end reasons, peak KV, generated tokens, steps, two example episodes chosen by a
fixed rule).

Job 9456 (official loop, 8×H100) scored 54/100; the fresh full-context run scored 59/100.
