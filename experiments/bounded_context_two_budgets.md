# Experiment: bounded context and reasoning caps, scored under two budgets

Status: **design; runs submitted, no results yet.**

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
