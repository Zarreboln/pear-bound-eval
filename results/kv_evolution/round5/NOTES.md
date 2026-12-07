# Round 5 notes

## What the scores so far say (evidence)

- **Near-lossless frontier.** `s2_reas_i4_img1_lossless` -0.006 at 0.652 (worse share 0.105, the only rule under
  fp8_full's 0.113); `s4_age4_tails_dropmid` -0.010 at 0.531 (worse 0.129); `s3_age_mix_tails_i4` -0.014 at 0.581.
  Per episode, fp8_full's own episode means range from -0.040 to +0.028 and its worse-round counts from 1 to 7 per
  episode. age4 and lossless differ by no more than that (e.g. t0_r8 -0.037 vs -0.045, t6_r6 -0.054 vs -0.023), so
  age4's 0.53 is about as lossless as the 0.65 rule, given the noise.
- **Window of 2 vs 4 rounds of reasoning** (with the same head/tail notes): age2 -0.044 at 0.448 vs age4 -0.010 at 0.531.
  Dropping the reasoning of rounds 3-4 back costs about 0.03 nats. Cutting the previous round's middle as well
  (`cheap_prev_i4_notes`, -0.075 at 0.363) costs more, spread over every episode (6 to 9 worse rounds in each).
- **int2 ≈ drop** for old reasoning (round 1/2 pairs), so I haven't used int2 for both K and V since round 3.
- **The floor.** Without CURRENT_ROUND, the fp8 current round is about 0.24 of every rule's cost. kv_check shows that
  putting the current round's earlier reasoning at int4 saves about 0.09 on both bases (age4 0.531 -> 0.444,
  lossless 0.652 -> 0.566).
- **Paragraph structure** (data/episodes, k_para): reasoning runs have a median of 2 to 21 paragraphs (the median run is
  195 to 2231 tokens), and the last paragraph averages 35 to 62 tokens per episode (the last two together, 100 to 175).
  The last paragraph is usually the decision ("Action: close the gripper to ~3.5"), and the one before it the
  situation/progress, so "last paragraph" is a content-defined note roughly half the size of the old 128-token tail.

## What each rule tests

| rule | mean_frac | tests |
|---|---|---|
| r5_age4_cur_i4 | 0.444 | age4 + current-round earlier reasoning int4 (last 3 paragraphs fp8). Is compressing the current round free? If yes, this is a lossless point at 0.44. |
| r5_lossless_cur_i4 | 0.566 | the same change on the only lossless rule: clean pair for the current-round effect. |
| r5_age4_cur_v2split | 0.413 | **not a prior**: K int4 / V int2 for reasoning 2+ rounds back. Tests whether int2's damage comes from K (if this matches r5_age4_cur_i4, V2 is free). |
| r5_age4_cur_h2o_mid | 0.461 | **not a prior**: per-head attention-chosen tokens. Adds back the top 20% (by k_score) of the dropped middle of old runs. Do H2O heavy hitters recover age_mix/lossless quality? |
| r5_h2o_budget_cheap | 0.341 | **not a prior**: pure per-head H2O. All text fp8, the previous round whole, and of the older reasoning and images only the top 15% by k_score per head, with no positional notes. Compare with the next rule at the same cost. |
| r5_cheap_age2_cur_paranotes | 0.335 | cheap point below kvwin1's cost (0.369): age2 + paragraph-based notes (first 32 tokens + last paragraph) + current round compressed + prefix images dropped. |

Progress information. Every rule keeps every action block and arm state at fp8 (the complete action log). The
position-based rules also keep each older round's closing note (or last paragraph). The H2O rules keep whatever
the action queries actually read. Caveat for all CURRENT_ROUND rules: the score cannot see whether reasoning written
under a compressed own round stays on track. So the last 3 paragraphs and the 64 tokens before the action stay fp8,
and only earlier paragraphs are compressed, at int4, never dropped.

Expected readings: if r5_age4_cur_i4 is at about -0.01 with a worse share of about 0.12, the lossless point moves to
0.44. In that case round 6 stacks v2split / h2o onto it and tries int4 for the current images. If h2o_budget_cheap
beats cheap_paranotes, position-based notes are not what the heads read, and round 6 moves to score-based selection.

## Interface wishes

- **A k_score from reasoning queries as well** (or separated by query type). Right now only action queries add score,
  so keys that matter for keeping the reasoning on track (the progress loop failure) are invisible to H2O selection.
  Cost: one more float per key and head.
- **k_score per query head (6 per KV head) or the max over the group, instead of the mean.** A key read heavily by one
  query head can be diluted by the mean. Cost: 6 floats, or the same 1 float for the max.
- **A token-type flag for numbers inside reasoning** (coordinates such as "x=45" and "v=245"): reasoning carries
  numeric progress estimates that may be what a compressed memory needs to keep. Cost: none at run time (tokenizer
  lookup).
