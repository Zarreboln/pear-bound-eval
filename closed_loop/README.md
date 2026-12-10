# Closed loop: PEAR on LIBERO under a KV cache rule

The rules in [`../kv_heads/rules`](../kv_heads/rules) were selected by teacher forcing on recorded episodes: the
recorded tokens are fed back and only the log-probability of the executed actions is scored. Here the round-6 rule
runs in closed loop instead. PEAR generates its own reasoning and actions with the compressed cache, the simulator
executes them, and an episode ends in success or failure.

**Status (2026-12-10): 22 of 28 episodes are done, and all 22 succeed.** The remaining 6 episodes are still running;
this page will be updated when they finish.

## Setup

| | |
|---|---|
| Policy | PEAR (27B), bf16 weights |
| Tasks | LIBERO-Long, the 14 test initial states of [`../kv_heads/eps_test.txt`](../kv_heads/eps_test.txt) (tasks 0–8, trials 10–13) |
| Caches | `fp8_full`: every key and value in fp8, no rule. `s6_r6_age4_h2o_runwin4k`: the round-6 rule ([source](../kv_heads/rules/round6/s6_r6_age4_h2o_runwin4k.py)) |
| Decoding | greedy, one episode per initial state and cache |
| Engine | [`kvloop/`](kvloop), described below |

## Results

| Cache | Episodes done | Success | Median rounds | KV kept |
|---|---|---|---|---|
| `fp8_full` | 11 / 14 | 11 / 11 | 21 | 100% |
| `s6_r6_age4_h2o_runwin4k` | 11 / 14 | 11 / 11 | 23 | 46% |

- **Success.** Both caches succeed on every finished episode.
- **Rounds.** Nine initial states are finished under both caches. On those nine, the rule takes more rounds on six
  and fewer on three. The largest difference is task 6, trial 10: 31 rounds under the rule, 18 under fp8.
- **KV kept.** This is the cache size relative to keeping every key and value in fp8, read at the end of each round
  and weighted by the tokens generated in that round. It is computed over the 8 rule episodes whose job parts are
  complete (206 rounds), and ranges from 23% to 79% across rounds. Teacher forcing on the same 14 initial states gave
  41%. The closed-loop number is measured on PEAR's own trajectories, which differ from the recorded ones.

Per-episode results are in [`results/episodes.json`](results/episodes.json), and the per-round cache size of the rule
episodes is in [`results/kv_kept_rule.json`](results/kv_kept_rule.json).

### Episodes still running

| Cache | Task | Trial | Rounds so far |
|---|---|---|---|
| `fp8_full` | 4 | 11 | 33 |
| `fp8_full` | 5 | 13 | 14 |
| `fp8_full` | 8 | 13 | 43 |
| `s6_r6_age4_h2o_runwin4k` | 2 | 12 | 27 |
| `s6_r6_age4_h2o_runwin4k` | 4 | 12 | 43 |
| `s6_r6_age4_h2o_runwin4k` | 5 | 13 | 18 |

These are the episodes with the longest reasoning rounds. A single round can take longer than a cluster job's time
limit, which is why they finish last.

## Engine

`kvloop` replaces the vLLM server in PEAR's agent loop with a small inference engine. For each episode, the engine
keeps its own KV store for the 16 full-attention layers and applies a rule file with the same interface as the
offline scorer ([`../kv_heads/eval_rule.py`](../kv_heads/eval_rule.py)).

- **Same as the offline scorer.** The engine uses the same per-(layer, KV head) codes for K and V (drop, int2, int4,
  fp8) and the same token labels, rounds, positions and paragraphs. It applies the same fake quantization (fp8 e4m3;
  KIVI-style int4/int2 with K per channel and V per token). `k_score` is the attention that earlier rounds' action
  tokens gave each key under the rule's own cache.
- **Different, because generation is causal.** The rule is applied again every 256 generated tokens and at each new
  observation. Quantities such as the length of the current reasoning run are therefore the length so far, not the
  final length. Codes only go down over time: a dropped key is never restored. The action block being written and
  the 64 tokens before it stay in fp8.
- **Linear-attention layers.** The 48 linear-attention layers run as in HF transformers, with their states kept per
  episode.
- **Resuming.** Episodes resume across cluster jobs. Finished rounds are rebuilt by replaying the episode's history.
  A round cut by a time limit is not lost either: every 256 generated tokens, the round's tokens are saved, and the
  next job replays them by teacher forcing (applying the rule at the same token counts) before it continues
  sampling. [`kvloop/resume_test.py`](kvloop/resume_test.py) checks this against two uninterrupted runs. Greedy
  decoding on a GPU is not bitwise reproducible, so the test compares a resumed run against the variation between two
  uninterrupted runs rather than requiring identical tokens.

| File | Role |
|---|---|
| [`kvloop/engine.py`](kvloop/engine.py) | KV store, rule application, quantization, attention |
| [`kvloop/server.py`](kvloop/server.py) | serves PEAR's agent loop, matches requests to episodes, saves and replays partial rounds |
| [`kvloop/replica.py`](kvloop/replica.py) | registers the server as PEAR's rollout backend |
| [`kvloop/fp8_ref.py`](kvloop/fp8_ref.py) | plain-torch forward for block-FP8 weights (used by the checks) |
| [`kvloop/selftest.py`](kvloop/selftest.py) | checks against HF and against the offline scorer on a recorded episode |
| [`kvloop/resume_test.py`](kvloop/resume_test.py) | checks resuming a round cut by a time limit |
| [`kvloop/server_test.py`](kvloop/server_test.py) | server tests without PEAR's training stack |
