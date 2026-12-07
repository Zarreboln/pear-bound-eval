# Round 4 notes

## What the scores and data taught me

**The frontier so far** (act_dlogp_round @ mean_frac): -0.056 @ 0.399 (s2 cheap_anchor_tails_i2), -0.053 @ 0.430
(s3 cheap_headmix_tails), -0.033 @ 0.490 (s2 anchor_r0_layerrole), -0.0136 @ 0.581 (s3 age_mix_tails_i4, worse share
0.122 vs fp8_full's 0.113, so nearly lossless), -0.006 @ 0.652 (s2 reas_i4_img1_lossless, worse share 0.105, the
cheapest strictly lossless point). kvwin2 is -0.35 @ 0.43: every rule that keeps the action/state log plus some
reasoning beats the windows by about 0.3 nats.

**Cost breakdown** (my script runs the scorer's `kv_cost` per segment and age on the 10 search episodes) of
age_mix_tails_i4, 0.581 in total:
the round being generated 0.24 (the floor; long rounds dominate because cost is weighted by decoded tokens);
round-0 reasoning at int4 0.060; reasoning 1-4 rounds back at int4 0.115; the int2 middle of older runs 0.050;
int4 first-32/last-128 notes of older runs 0.022; old text (state, action, template, system) about 0.06; all images
about 0.03. So reasoning is the only cost lever left, and the round-0 plan alone costs as much as all old notes and
text together. Reasoning runs range from 60 to 13.7k tokens (t2_r5: rounds 21-24 are 4k-14k, most rounds 100-700),
so a window measured in rounds varies hugely in tokens.

**int2 old reasoning seems to be worth about as much as dropping it.** cheap_anchor_tails_i2 (middle of old runs
dropped, all int2) -0.056 @ 0.399 vs allreason_i2_noimg (middle int2) -0.056 @ 0.508: same score for 0.11 more cost.
Adding int2 keys sometimes hurts: s3 layer_split (old images int2 in late layers) -0.040 and s3 imgheads_i2 -0.018 are
both worse than the same rules without those keys (-0.015). Hypothesis: int2 keys are noisy and distract attention.
On the other hand int4 vs fp8 makes no difference (reas_all_i4 -0.015 vs prev-round-fp8 -0.006 is within noise, and
headmix int2 in 28 low heads costs almost nothing).

**Per episode**: t1_r0, t6_r1 and t6_r6 lose under nearly every cheap rule; t5_r1 (12 rounds) gains under most rules
that keep reasoning at int4.

## What each rule of this round tests

| rule | mean_frac | tests |
|---|---|---|
| r4_age4_tails_dropmid | 0.531 | age_mix_tails_i4 with the int2 middle **dropped**: is int2 = drop at the lossless end? Candidate for cheapest lossless (-0.05 cost vs 0.581). |
| r4_age2_plan_ht_dropmid | 0.448 | at kvwin2's cost: 2 recent rounds int4, round-0 plan trimmed to first 256 / last 512, every run's notes int4. Target: beat -0.053 @ 0.43. |
| r4_cheap_prev_i4_notes | 0.363 | near the floor: notes (first 32 / last 128) of every run + previous round's last 1024, int4; target: beat memo_tail128_i4 (-0.110 @ 0.349). |
| r4_tokwin6k_plan_notes | 0.442 | NOT the priors: recency in **tokens** (last 6144 past tokens kept), same anchors and cost as r4_age2: token window vs round window. |
| r4_headrole_full_vs_notes | 0.462 | NOT the priors: per-KV-head roles: the 36 old-reasoning heads get r4_age4's memory, the 28 others only the notes. |
| r4_layer_split_allreason_notes | 0.496 | NOT the priors: per-layer roles: layers 0-7 keep ALL reasoning int4, layers 8-15 only notes (fewer keys at int4, not int2 everywhere). |

Progress information: every rule keeps every action block and arm state at fp8 (the complete action log, the
most-read memory in the probe) and every past round's closing progress note (last 128 reasoning tokens) and opening
situation (first 32) at int4. They differ in how much full reasoning (the plan, recent rounds) they keep.

## Interface wishes

1. **Query-type awareness** (different cache for reasoning tokens and for action-block tokens). The probe: action
   queries read old action blocks at lift 5-33, reasoning queries focus on their own round (39%) and read old action
   blocks much less. A rule could give reasoning queries a short window and action queries the long memory. Cost:
   two cache views (or a mask per query segment), so no extra bytes, some kernel complexity.
2. **A sentence/content signal in the rule** (e.g. a flag for the tokens of the last paragraph of a run or a
   newline-position index), instead of fixed token counts for "the progress note". Tails of 128 tokens are a guess:
   some runs end with a 40-token note, others with a 400-token plan. Cost: one more LongTensor per key.
3. **Absolute round index and the key's absolute position** passed explicitly (I derive the round as
   max(k_back) - k_back and the position from arange, which works only because the keys arrive in order).
4. **Attention-score-based eviction (H2O/SnapKV-style)** using the accumulated attention of past action-block
   queries: the probe shows the reading is concentrated (lift up to 33) but varies by head; a score-based rule could
   keep the read reasoning tokens instead of guessing with head/tail. Cost: keeping an accumulator per key and head
   (4 bytes per key), computed during decoding.
5. **Separate K and V precision** (e.g. K int4 and V int2): KIVI's K and V errors behave differently, and K
   quantization decides *which* tokens are read. That could make int2 useful where today it seems no better than
   dropping. Cost: none beyond the codes.
