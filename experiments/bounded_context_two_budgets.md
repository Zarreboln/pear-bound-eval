# Experiment: bounded context and reasoning caps, scored under two budgets

Status: **done** (2026-11-24). One run per condition on the 50 development episodes; the test set was not used.

**Question.** Can PEAR work from a context that is cut back (reset, stepped window), or with a capped reasoning per
round, and is it still as good as the full context when every condition gets the same amount of work?

## Two budgets

| | visible-context rule (README) | cumulative rule |
|---|---|---|
| what 256k counts | the context the model sees | every response token so far: reasoning, actions and observations, evicted or not |
| evicting history | frees budget | frees nothing |
| second limit | 1M generated tokens | none |
| full context | identical to the cumulative rule | the official rule |
| question it answers | can the task be done from little context, given enough work? | at equal work, who solves more? |

Every condition runs **once, under the visible-context rule**, and is scored under both: the model is never told its
budget, so the cumulative rule only cuts the recorded episode short. `score_eval.py --spend-cap 256000` does this from
the per-round record; `ctx_methods_test.py` checks that it equals running with `CTX_SPEND_CAP=256000`. Wall-clock time
can be reported for the visible-context rule only, since no run stops at the cumulative cap.

## Conditions

| condition | settings | asks |
|---|---|---|
| Full context | `CTX_K=-1` | the reference; also the pending end-to-end check of the loop with nothing evicted |
| Reset at 32k | `CTX_K=-1 CTX_CAP=32000 CTX_CAP_KEEP=0` | over 32k, start afresh from the newest observation |
| Stepped window 32k to 8k | `CTX_K=-1 CTX_CAP=32000 CTX_CAP_KEEP=8000` | over 32k, keep the most recent 8k |
| *k* = 1, summary, reasoning cap 16k | `CTX_K=1 CTX_SUMMARY=1 CTX_THINK_CAP=16000` | does the cap remove the extra generation *k* = 1 costs (run 9455)? |

Scored offline on the same runs, no extra GPU time: response budgets 64k and 96k (`--spend-cap`), and the early stop
after two rounds of at least 16k reasoning tokens (`--stop-long 16000x2`, online as `CTX_STOP_LONG`).

## Setup

| | |
|---|---|
| Episodes | the development set, [`ctx_dev.json`](../pear_local/ctx_dev.json) (50 episodes). The test set is not used |
| Reference | the full-context run of this page. It is a fresh run of every episode, so it does not share run 9100's selection: `ctx_dev.json` was picked from run 9100's failures and longest successes |
| Where the settings come from | 32k, 8k, 16k and 2 rounds: earlier runs on other initial states (LIBERO-Goal and -Long, 1000-1029), disjoint from both sets here |
| Model and decoding | official PEAR LIBERO-only checkpoint and settings |
| Hardware | 2×B200, one TP2 replica, 24 episodes in flight, for every condition. Success and token counts compare with the H100 runs; times do not |

## Planned comparison

- Primary: success against the full context on the 50 episodes, under each budget; paired, exact McNemar, two-sided.
- Secondary: peak KV, generated tokens per episode and per success, reasoning per round, container tasks (3, 5, 9).
- 50 episodes and one run per condition: a difference of fewer than about 8 episodes is not a conclusion.

## Results

Success of 50, under the visible-context rule (V) and the cumulative rule (C). Each condition ran once, under V; C is
scored from the same record. Gained / lost and p: paired exact McNemar against the full context, under the same rule,
not corrected for the several comparisons.

| condition | success V / C | gained / lost V | p V | gained / lost C | p C |
|---|---|---|---|---|---|
| Full context | 14 / 14 | | | | |
| Reset at 32k | 17 / 17 | 5 / 2 | 0.45 | 5 / 2 | 0.45 |
| Stepped window 32k to 8k | 19 / 18 | 8 / 3 | 0.23 | 7 / 3 | 0.34 |
| *k* = 1, summary, reasoning cap 16k | 10 / 8 | 5 / 9 | 0.42 | 3 / 9 | 0.15 |

| condition | mean peak KV V / C (GiB) | generated tokens per episode V / C (k) | per success V / C (k) |
|---|---|---|---|
| Full context | 11.5 / 11.5 | 170 / 170 | 606 / 606 |
| Reset at 32k | 3.1 / 2.8 | 293 / 159 | 863 / 468 |
| Stepped window 32k to 8k | 3.3 / 3.1 | 275 / 158 | 723 / 440 |
| *k* = 1, summary, reasoning cap 16k | 3.6 / 3.1 | 342 / 196 | 1708 / 1225 |

Smaller cumulative budgets and the early stop, scored offline from the same runs (success of 50):

| condition | 96k | 64k | 256k, stop after 2 rounds of 16k+ reasoning |
|---|---|---|---|
| Full context | 13 | 12 | 13 |
| Reset at 32k | 13 | 11 | 14 |
| Stepped window 32k to 8k | 14 | 13 | 17 |
| *k* = 1, summary, reasoning cap 16k | 6 | 4 | 5 |

## Findings

1. **Bounding the context cuts peak KV to about a quarter and was not seen to cost success.** Reset and the stepped
   window are 3 to 5 episodes above the full context; all of these gaps are below the 8-episode line set before the
   runs (p at least 0.23), so they are not a gain either. The two windows do not differ (stepped gained 5, lost 3
   against reset under V, p = 0.73).
2. **The visible-context rule spends more tokens for about one more success.** Reset generates 1.7 times and the
   stepped window 1.6 times the full context's tokens under V. Only one success in the two window runs (stepped
   window, 264k cumulative tokens) needed more than 256k, so C keeps 17 of 17 and 18 of 19 at about the full context's
   generated tokens.
3. **k = 1 with summaries and a 16k reasoning cap is the worst condition here.** 10 and 8 successes, and the most
   generated tokens. The cap was reached in 779 of 2260 rounds (34%). The primary tests against the full context are
   not significant; against the stepped window it is 1 gained, 10 lost under V (p = 0.012, exploratory, uncorrected).
   Run 9455 (k = 1 with summaries, no cap, the same 50 episodes, other hardware) had 28%; the two were not compared
   episode by episode here, so whether the cap is what costs successes is not established.
4. **Under smaller budgets the windows track the full context** (64k: 11 and 13 against 12). The stepped window with
   the early stop (17 at 70k generated tokens per episode) is the cheapest of these that keeps 17; it was picked after
   seeing the results and needs a fresh check.

The window is a soft limit: it applies when the prompt is rebuilt, so one long round can exceed it (reset: 32 of 50
episodes peaked above 40k tokens, maximum 112k; stepped window: 35 of 50, maximum 149k).

Figure and script: `two_budgets` in the private reproduction repository (not in this one). Runs: `dev_full` (30305795),
`dev_reset32k` (30338447), `dev_step32k_8k` (30338448), `dev_k1_summary_cap16k` (30338449), 2×B200.
