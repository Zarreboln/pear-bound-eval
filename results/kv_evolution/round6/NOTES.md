# Round 6 notes

## What the data and scores so far say

- **Near-lossless frontier is at 0.44.** r5_age4_cur_i4 -0.0003 at 0.444 (worse 0.132), r5_age4_cur_h2o_mid -0.0019 at
  0.461 (worse 0.119, worst round -0.78). With 272 scored rounds, a worse share of 0.113 is ~31 rounds; the binomial
  noise is about +-0.02, so 0.119-0.132 is within noise of fp8_full, while the cheap rules (0.21-0.25) are clearly
  worse. Per episode, h2o_mid is the most even of the cheap-ish rules: the h2o-selected old middles helped the worst
  rounds (min -2.4 -> -0.78).
- **Where the bytes go** (my breakdown of r5_age4_cur_i4, per-episode averaged like kv_check; kept / full-fp8 share):
  current round reasoning 0.132 / 0.219, reasoning 1 back 0.050, 2-4 back 0.065, 5+ back 0.082 (heads/tails + plan),
  images 0.030 in total, all text (system, states, action blocks, template) about 0.08. **The current round's own
  reasoning is the largest item.** The reason: mean_frac weights each round by its generated tokens, so the few very
  long rounds (4k-22k reasoning tokens: t2_r5 rounds 21-24, t5_r1 rounds 0/5/7/10/11, t1_r0 rounds 19/25) dominate
  the cost. In those rounds the cache is mostly the round's own reasoning, and every earlier rule kept it whole.
  The round-0 plan can also be huge (22k tokens in t5_r1); age4 rules kept it whole.
- **Paragraphs**: long runs have 40-190 paragraph breaks, short ones 0-5, so k_para tails act very differently on long
  and short runs.
- **Mixed precision**: K4/V2 on old reasoning (r5_v2split) lost 0.034 against the same rule at K4/V4: V int2 hurts.
  K int2 alone is untested.
- **Per-head probe** (action queries, mass per KV head on reasoning 2+ rounds back): from 0.03 (layer 15 head 2) and
  0.04 (layer 2 head 3) to 0.35 (layer 1 head 3). Late layers read old action blocks much more (up to 0.53 for layer
  15 head 1) and old reasoning less. This gives the per-head table used in r6_headbudget_runwin4k.

## This round: the per-run self-window

Every reasoning run keeps only its first 256 and its last W tokens, from the moment it is written (current round
included, monotone: a key is never brought back after a drop, so a deployed cache could do this while decoding). Short
rounds are untouched. Each run's end (the decision / progress note before the action) is always kept. Cost effect,
on top of r5_age4_cur_h2o_mid (0.461): W=8192 -> 0.381, W=4096 -> 0.320. Caveat: the score cannot see whether the
reasoning written under a 4k self-window would stay on track. The window always holds the recent 4k tokens and the
run's opening, so it compresses the *earlier* part of the round, as the task advises.

| rule | mean_frac | tests |
|---|---|---|
| r6_age4_h2o_runwin8k | 0.381 | gentle self-window (only the longest runs lose their middle): new cheapest lossless point? |
| r6_age4_h2o_runwin4k | 0.320 | the same with 4k: how far the window can shrink |
| r6_age4_ownread_h2o | 0.391 | *(not a prior)* current run kept whole; a past long run keeps what its own action queries read (k_score, top 30% per head) + head 256 / tail 2048. Compared with runwin4k: is the current round's full reasoning needed? |
| r6_runwin4k_k2v4 | 0.294 | *(not a prior, mixed precision)* runwin4k with K int2 / V int4 on reasoning 2+ back: the mirror of r5's V2 test |
| r6_headbudget_runwin4k | 0.314 | *(not a prior, per-head roles)* no age window beyond the previous round; each KV head keeps a share of old reasoning set by its probe mass (0.11-0.99), cost matched to runwin4k |
| r6_cheap_age2_runwin2k | 0.236 | cheap point: 2-round window, plan capped to 512+512, self-window 256+2048, h2o middles. Compare with kvwin1 (0.369) and r5 cheap rules (0.34) |

(mean_frac from kv_check; peaks: 0.332, 0.272, 0.320, 0.246, 0.270, 0.203.)

Progress information: all six keep every action block and arm state at fp8, the opening and the closing note of every
reasoning run, the round-0 plan (whole or its first and last 512 tokens), and the previous round's images.

## Interface wishes

- **Monotonicity check / flag**: several earlier rules (and the scorer) allow a key to be dropped or lowered and later
  brought back at a higher precision (e.g. current round int4, previous round fp8). A deployed cache cannot do that.
  A reported "non-monotone" flag would keep the frontier honest. All rules this round are monotone by position and age (fp8 -> int4 -> drop). The
  k_score selections are only nearly monotone, because a key's score rank can change between rounds.
- **Score of the current round's own reasoning queries** (a k_score from reasoning queries of the round being
  generated, e.g. a running H2O sum): this would let the self-window keep the heavy hitters of a long run's middle
  instead of dropping it blind. Cost: one float per key and head, and a reduction during decoding.
- **Closed-loop check of the self-window** on a few long episodes. The teacher-forced score cannot see whether reasoning
  under a 4k self-window drifts or runs longer. Since the window is the largest cost lever found so far, this is the
  first check I would run in closed loop.
