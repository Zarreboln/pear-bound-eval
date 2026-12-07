# Round 3 notes

## What the scores so far taught me (10 search episodes)

- **The only lossless point is `s2_s2_reas_i4_img1_lossless`**: -0.006, worse share 0.105 (fp8_full: -0.010,
  0.113) at mean_frac 0.652. It keeps all old reasoning at int4 (previous round at fp8), the previous round's and the
  prefix images at int4, and all text at fp8.
- **Old reasoning at int2 costs about 0.03 to 0.07 nats**: s1_allreason_i2_noimg -0.056 (0.508),
  s2_anchor_r0_layerrole -0.033 (0.490), s2_late_layer_old_images_i2 -0.049 (0.538). In all of them the worse-round
  share is 0.18 to 0.24, about twice fp8_full's. Putting the previous round at fp8 with old reasoning still at int2
  did not help (s2_reas_i2_b1fp8 -0.071 at 0.550). So the precision of *old* reasoning, not of the previous round,
  is what separates lossless from not.
- **Dropping old reasoning costs more** (tails only: -0.11; actions + states only: -0.27; kvwin2: -0.35). Text-only
  memories lose most in the third and fourth quarters of an episode (per-quartile means from the score JSONs).
- **Hotspot rounds.** I averaged by round index over episodes. Round 5 is bad for almost every rule, and one round
  drives it: t0_r8 r5 (lossless -1.07; rules without old images -2.2 to -3.3). Only `s2_late_layer_old_images_i2`
  (all past images at int2 in layers 8-15) nearly fixed it (-0.18), and the prefix-images-int2 rule got -0.37.
  t0_r8 is a short episode (35k tokens; per round about 100-300 reasoning tokens against 512 image tokens), so the
  model there relies on what earlier images showed. Old images are a real but narrow need.
- **Cost structure (kv_check):** past images are cheap in mean_frac, because mean_frac is weighted by decoded tokens
  and so dominated by the long, reasoning-heavy episodes. Dropping every past image from the lossless rule saves
  only 0.015 (0.652 -> 0.637). Reasoning precision is the lever: the previous round fp8 -> int4 saves 0.034
  (-> 0.618), and the int4 -> int2 middles of old runs save about another 0.04.
- **Probe, per KV head** (action queries, mass on keys 2+ rounds back):
  - Old reasoning gets 3-35% of a head's mass. It is high in layers 0-9 (mostly > 15%) and low in layers 12-15.
  - Old images get 0.4-3% in layers 0-7 and 2-17% in layers 8-15; the top heads are L14h1 (17%), L14h2 and L13.
  - The two roles split by depth almost cleanly. Tables IMG_HEAD (>= 4%, 25 heads) and OLD_REASON (>= 15%, 36
    heads; >= 19%, 20 heads) are built from these numbers.

## What each rule tests

| rule | mean_frac | question |
|---|---|---|
| r3_reas_all_i4_img1 | 0.618 | the lossless rule with the previous round's reasoning at int4 instead of fp8. A cheaper lossless point? |
| r3_age_mix_tails_i4 | 0.581 | reasoning int4 for the previous 4 rounds, round 0 (the plan) and every run's first 32 / last 128 tokens; the middle of older runs int2. Is the int2 loss in the *middle* of *old* runs tolerable? |
| r3_headmix_reas_i4_i2 (not the priors: per-head roles) | 0.609 | old reasoning int4 only in the 36 heads that read it (>= 15%), int2 in the other 28; otherwise the lossless rule. Does int2 hurt only where reasoning is read? |
| r3_layer_split_reason_image (not the priors: per-layer roles, old images kept) | 0.628 | layers 0-7 hold the old reasoning at int4 and no old images; layers 8-15 hold the old reasoning at int2 plus every past image at int2. Role by depth. |
| r3_reas_i4_imgheads_i2 (not the priors: old images kept per head) | 0.675 | the lossless rule plus every past image at int2 in the 25 image-reading heads. Does it beat fp8_full (fix t0_r8 r5-type rounds)? |
| r3_cheap_headmix_tails (image heads: not the priors) | 0.430 | at kvwin2's cost: the previous round's and round 0's reasoning at int2, every older run's head/tail at int4, old images in the image heads at int2. Successor to s2_cheap_anchor_tails_i2 (-0.056 at 0.399). Can it clearly beat kvwin2 (-0.35) at the same cost? |

Progress information: every rule keeps all action blocks and arm states at fp8 (the most-read memory in the
probe). Every rule except the cheap one keeps the whole reasoning record (the plan, each round's progress note), at
int4 or better at least in the heads and rounds that read it. The cheap rule keeps the plan, the previous round,
and every round's opening situation and closing progress note.

## For next round

- If r3_reas_all_i4_img1 is lossless, go down from 0.618: per-head int2 (combine it with headmix) and drop images.
- If r3_age_mix is near lossless, the middle of old runs can go lower (int2 -> drop in the low-reading heads).
- If the image-head rules fix t0_r8 r5, keep old images per head in every frontier rule: they cost little.
