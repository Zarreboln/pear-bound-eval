# Experiment: self-evolved KV cache rules

**Question.** The context-management experiments decide *what goes into* PEAR's context. Here the context stays
the same, and we ask how much of the KV cache can be dropped or quantized, per token, layer and KV head, without
changing the actions PEAR takes. The cache rules are written by an LLM (Claude Opus 5.5) in a self-evolution loop.

![Evolution loop](../results/kv_evolution/media/loop.png)

## Setup

| | |
|---|---|
| Rule | A Python function ([`kv_heads/eval_rule.py`](../kv_heads/eval_rule.py) documents the interface). For each cached token, in each of the 16 full-attention layers and 4 KV heads, at each round, it sets the precision of the token's K and of its V: fp8, int4, int2 or drop. int4 and int2 are quantized as in KIVI (K per channel, V per token). |
| What a rule can use | token type (system, arm state, image, reasoning, action, template), rounds since the token was written, position in its segment; from round 5 also the absolute round and position, paragraph index, and the attention the token has received so far |
| What a rule cannot change | the action block being written and the 64 tokens before it (fp8), the 48 linear-attention layers, the weights. A dropped token never comes back (the scorer enforces this). |
| Score | Teacher forcing on recorded successful episodes. Per round *r*, the change in log-probability of the executed action block *a_r*: log p_rule(*a_r*) − log p_full(*a_r*), averaged over rounds, then over episodes. The reference is the full bf16 cache on the same GPU type. 0 means no change; lower means the executed action became less likely. |
| Cost | KV kept: bytes of KV per decoded token, averaged over the decoded tokens of every round, as a fraction of a full fp8 cache |
| Goal given to the LLM | a higher score at every cost (there is no fixed budget). On the poster and below, "best" is the highest score with KV kept ≤ 45%. |
| Evolution loop | [`opus_sandbox_loop.py`](../kv_heads/opus_sandbox_loop.py), task text [`opus_task.md`](../kv_heads/opus_task.md). Each round, Opus 5.5 runs in a Docker sandbox (no network except the model API) with every earlier rule, score, per-episode result and its own notes, and writes 6 new rules. Rules are checked on CPU ([`kv_check.py`](../kv_heads/kv_check.py)) and scored on GPU. 6 rounds, 36 rules, $6.07 of model calls in total. |
| Episodes | Search: 10 successful development episodes ([`eps_search.txt`](../kv_heads/eps_search.txt), run 9100, initial states 0–9). Opus sees these scores. Held-out: 5 other successful development episodes ([`eps_select.txt`](../kv_heads/eps_select.txt)). Test: 14 successful test episodes, the first two of each task in run 9456 (initial states 10–19); tasks 3 and 9 have no success and tasks 5 and 8 have one. |
| Baselines | keep the last 1 / 2 / 3 rounds; StreamingLLM (4 sink tokens + the last 16,384 tokens); every token at fp8 |
| Model | the FP8 LIBERO-only checkpoint in transformers, attention in a reference implementation with fake quantization |
| Hardware | MIT ORCD: B200, H200, H100, A100, RTX Pro 6000 (one GPU per rule) |
| Dates | 2026-12-06 to 2026-12-07 |

## Search episodes: best rule per round

Every rule of every round is in [`scores_search.csv`](../results/kv_evolution/scores_search.csv).

| rule | KV kept | score | recipe |
|---|---|---|---|
| Full context (bf16) | 100% | 0 | reference |
| All KV fp8 | 100% | −0.0105 | |
| Keep the last 1 round | 37% | −0.417 | |
| Keep the last 2 rounds | 43% | −0.350 | |
| Keep the last 3 rounds | 49% | −0.306 | |
| StreamingLLM 16k | 45% | −0.916 | |
| Round 1 | 38% | −0.079 | 14 reasoning heads keep old reasoning (int2) |
| Round 2 | 40% | −0.056 | plan + last round + run ends, all int2 |
| Round 3 | 43% | −0.053 | run ends int4 + old images in image heads |
| Round 4 | 44% | −0.016 | last 6k tokens int4 + plan + run ends |
| Round 5 | 44% | **−0.0003** | last 4 rounds int4 + current round int4 |
| Round 6 | **32%** | −0.006 | last 4 rounds int4 + attention-picked old reasoning + long runs keep first 256 / last 4k |

![Rules vs. baselines](../results/kv_evolution/media/frontier.png)

## Held-out and test episodes

Pending: the best rule of each round and the baselines are being scored on the 5 held-out and the 14 test episodes.

## What each round learned

The best rule of each round, from the rule's own description (full text in [`kv_heads/rules/`](../kv_heads/rules/)
and Opus's notes in `results/kv_evolution/round*/NOTES.md`).

1. **Per-head roles.** An attention probe showed that 14 of the 64 KV heads read old reasoning. They keep all of it
   at int2; the other heads keep only the last 128 tokens of each reasoning run. Layers 0–7 drop old images.
2. **Coverage over precision.** All images dropped; the round-0 plan, the previous round and the first 32 / last 128
   tokens of every older run, all at int2.
3. **Progress notes at higher precision.** The run ends move to int4; old images stay only in the 25 heads that read
   them.
4. **Recency in tokens, not rounds.** Reasoning runs range from 60 to 13.7k tokens, so the recent window is the last
   6,144 tokens of any round.
5. **Compress the current round.** The last 4 rounds at int4, and for the first time the current round's own
   reasoning at int4 (its last 3 paragraphs stay fp8): −0.0003 at 44%.
6. **Drop the middle of long runs.** Every reasoning run keeps only its first 256 and last 4,096 tokens, and the
   middle is dropped as soon as it is written: −0.006 at 32%.

![Best rule per round](../results/kv_evolution/media/best_rule_per_round.png)

## Findings

1. **The evolved rules beat the hand-written baselines at the same cost.** At 43–45% KV, keeping the last 2 rounds
   scores −0.35 and StreamingLLM −0.92; the round-5 rule scores −0.0003. Recent-window rules lose the plan and the
   progress notes that the actions still read.
2. **Each round found one structural idea.** Per-head roles, run ends, token-based recency, compressing the current
   round, and dropping the middle of long runs. Round 6 moved the frontier to lower cost: −0.006 at 32% KV, where the
   best rule of round 5 near that cost scored −0.035.
3. **V is more sensitive than K, but neither goes to int2 for free.** Old reasoning with K int4 / V int2 loses 0.034
   against both at int4 (round 5); K int2 / V int4 loses 0.012 (round 6).
4. **Caveats.** These scores are on the search episodes, which Opus sees, so they are optimistic; see the held-out
   and test results. The same rule scores up to about 0.015 apart on different GPU types, so rules closer than that are
   not distinguishable. Teacher forcing measures how likely the executed actions stay, not closed-loop success.

## Example episode

The video replays one search episode (t1_r0) under each rule: the robot, the score per round, and what each rule
keeps in the cache. Numbers in the video are means over the 10 search episodes; the curves and bars are this
episode.

[evolution_rounds1-6_t1_r0.mp4](../results/kv_evolution/media/evolution_rounds1-6_t1_r0.mp4)

## Data and logs

| item | location |
|---|---|
| Rules (36 evolved + baselines) | [`kv_heads/rules/`](../kv_heads/rules/) |
| Scores, every rule, search episodes | [`results/kv_evolution/scores_search.csv`](../results/kv_evolution/scores_search.csv), per round `round*/scores.json` |
| Opus's notes per round | `results/kv_evolution/round*/NOTES.md` |
| Opus's sessions (its text and commands) | `results/kv_evolution/round*/opus_session.md` |
| Loop log | [`results/kv_evolution/loop.log`](../results/kv_evolution/loop.log) |
| Scorer, loop, figures, cluster scripts | [`kv_heads/`](../kv_heads/) |
| Figures and video | [`results/kv_evolution/media/`](../results/kv_evolution/media/) |
