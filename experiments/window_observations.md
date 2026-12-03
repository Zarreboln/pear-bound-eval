# Experiment: a window that keeps observations, on the development set

> **Code.** The forgetting options (`CTX_SURVIVE`, `CTX_REPLAY`) and this page's scripts are not in the release's
> loop; they are at commit `a3f8646`, `pear_local/bound_context/forgetting/` (and `pear_local/context_loop.py`).
> The results files are in `results/window_forgetting/`.

Status: **done** (2026-11-30). Everything up to "Results" was written and committed (bcbd44b) before any job of it.

**Question.** When the context passes 32k tokens, is it better to keep the newest observations (images and arm state)
than the newest whole rounds, over a whole episode with repeated cuts?

## Why this one

- On the test set the stepped window (cut at 32k to the most recent 8k of whole rounds) solved 49 of 100 against 59 for
  the full context ([test_stepped_window.md](test_stepped_window.md)). 48 of its episodes ended at the 520-step limit
  (full context: 12).
- The window-forgetting ablation ([window_forgetting.md](window_forgetting.md)) varied what survives one cut, from the
  same recorded prefix, on 45 development states. Keeping observations scored highest (61.1%, full context 57.8%, the
  stepped window 56.3%); keeping reasoning scored lowest (42.2%). These comparisons are exploratory, and that ablation
  looks only at the first cut.
- So the candidate is `CTX_SURVIVE=observations`: at every cut keep the fixed prefix, then as many of the newest
  observations as fit in 8k, newest last, and no reasoning or answers of earlier rounds. One observation is about 620
  tokens, so a cut keeps about a dozen. Rounds after a cut are kept whole until the next cut.

The condition was picked after seeing the ablation; the ctx_dev runs below were seen before. Nothing here uses the test
set.

## Conditions

| condition | settings | run |
|---|---|---|
| Observations window 32k to 8k (new) | `CTX_K=-1 CTX_CAP=32000 CTX_CAP_KEEP=8000 CTX_SURVIVE=observations` | `dev_obs32k_8k` |
| Full context (existing) | `CTX_K=-1` | `dev_full` (job 30305795) |
| Stepped window 32k to 8k (existing) | `CTX_K=-1 CTX_CAP=32000 CTX_CAP_KEEP=8000` | `dev_step32k_8k` (job 30338448) |

The existing runs used the loop of f55e8b4. This run uses the loop of branch `window-forgetting` (91cfc38), which adds
`CTX_SURVIVE` and `CTX_REPLAY` and leaves the other settings as they were. The references are not run again.

## Setup

| | |
|---|---|
| Episodes | [`dev.json`](../episodes/dev.json), 50 episodes (official initial states 0–9), one sample each |
| Budgets | run under the visible-context rule (256k visible, 1M generated); scored under it and under the cumulative rule (`--spend-cap 256000`) |
| Hardware | 2×B200, one TP2 replica, mit_normal_gpu; nodes node5502-c1, node5701-c1, node5702-c1, node5800-c1 excluded |

Before the run, one smoke job (2 episodes, cut at 8k to 4k so that cuts repeat early) checks that repeated cuts keep
only the prefix and observations, stay at or under the kept size, raise no prefix mismatch, and end no round without an
action. Its successes are not counted.

## Decision rule, fixed now

- **Go to the test set** only if the observations window has at least as many successes as the stepped window on
  ctx_dev under both budgets: 19 or more under the visible-context rule and 18 or more under the cumulative rule.
- Otherwise the test set is not used for it, and the result is reported as a development result only.
- 50 episodes and one run per condition separate only large differences: two full-context runs of the same test
  episodes differed by 5 of 100. This rule is a screen for the test set, not evidence on its own.
- Reported with it: paired differences against both references (exact McNemar, bootstrap 95% CI), end reasons
  (step limit, budget, no action), mean steps, reasoning per round, mean and maximum peak KV, generated tokens, and the
  number of cuts per episode.

## If it goes to the test set

Same plan as [test_stepped_window.md](test_stepped_window.md), against the fresh full-context run `test_full` (59/100):

- Episodes `test.json` (100), run as two jobs of 50 into one run directory.
- Primary: exact McNemar per budget, p below 0.025 counts as a difference. "No worse" only if the lower end of the
  bootstrap 95% CI of the difference is above −10 points.
- The test set has already been used for the stepped window and for three more windows (reset 32k, stepped 16k to 4k,
  stepped 64k to 16k), so this is at least its fifth method; the report says so.

## Results

Written 2026-11-30. Smoke: job 30994878 (2 episodes, cut 8k to 4k; it reached its 1 h limit with one episode done: 30
cuts, each keeping 2 or 3 observations and at most 3,498 tokens, no prompt over 8k, no prefix mismatch, no round without
an action). Run: job 31009007, `dev_obs32k_8k`, 3 h 48 min, completed, no restarts, no prefix mismatch.

| | full context | stepped (rounds) | observations |
|---|---|---|---|
| success, visible-context rule | 14 | 19 | 17 |
| success, cumulative 256k | 14 | 18 | 16 |
| ends under the visible rule: step limit / budget | 6 / 30 | 31 / 0 | 32 / 1 |
| mean environment steps | 306 | 434 | 440 |
| mean reasoning per round (mean over episodes) | 6.3k | 6.2k | 7.3k |
| mean / max peak KV per session (GiB) | 11.48 / 15.69 | 3.30 / 9.11 | 3.46 / 8.19 |
| generated per episode, visible / cumulative | | | 338k / 160k |

Paired, observations window against each reference (exact McNemar, bootstrap 95% CI):

| | visible-context rule | cumulative 256k |
|---|---|---|
| against full context | +6 points [-8, +20]; gained 8, lost 5; p = 0.58 | +4 [-10, +18]; gained 8, lost 6; p = 0.79 |
| against the stepped window | -4 points [-18, +10]; gained 6, lost 8; p = 0.79 | -4 [-18, +10]; gained 5, lost 7; p = 0.77 |

**Decision rule.** 17 and 16 successes are below 19 and 18: **the observations window does not go to the test set.**
This is a development result only.

**Conclusion.** Keeping observations instead of whole rounds does not change the window's failure mode: it ends 32 of
50 episodes at the 520-step limit (stepped window 31, full context 6), takes as many steps (440 against 434), and
reasons a little longer per round. Its success is between the full context and the stepped window and differs from
neither (all p above 0.5). Memory is the same as the stepped window. The ablation's lead for observations at the first
cut (exploratory, +3 points over full context) is not seen over whole episodes with repeated cuts. What the window
loses is not restored by keeping earlier images; whatever makes windowed episodes run to the step limit is not what
this choice of survivors controls.

Figure: `dev_observations` (success under both budgets, end reasons, steps, reasoning per round, peak KV, two example
episodes chosen by a fixed rule).
