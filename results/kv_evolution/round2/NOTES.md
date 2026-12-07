# Round 2 notes

## What the scores and data taught me

**1. At KV level, old reasoning is needed. Precision is the cheap way to keep it.**
Round 1, mean over 10 episodes:
- s1_allreason_i2_noimg keeps every past reasoning token (previous round at int4, older at int2) and no old images:
  -0.056 at 0.508. This was the best of round 1 and is already clearly better than kvwin2 / textwin2 (-0.35 / -0.26 at 0.43).
- Dropping old reasoning: s1_memo_ans_state_fp8 (action blocks + states only) scored -0.270 at 0.317.
- Keeping only reasoning tails (128 tokens, int4): -0.110 / -0.116 at 0.349.
- Head roles (14 heads keep all reasoning at int2, the others keep tails): -0.079 at 0.378.

The more reasoning a rule keeps, the better it scores, even at int2. But allreason still makes 20% of rounds worse
(fp8_full: 11%), so it is not lossless.

**2. Cost structure.** I measured each key class's share of the fp8 cost (gen-weighted, mean over 10 episodes):
- current round: 0.236 (the floor)
- reasoning 1+ back: 0.48 (back 1: 0.085, back 2: 0.046, back 3+: 0.349)
- images 1+ back: 0.19
- states, action blocks, template and prefix text together: about 0.064

So keeping all text at fp8 is nearly free. The real choice is the precision of old reasoning:
int2 ≈ 0.16, int4 ≈ 0.28, fp8 0.48.

**3. Noise.** No rule can change round 0, yet its paired dlogp moves by up to ±0.8 between runs
(t6_r6: +0.61 for fp8_full, -0.82 for allreason). One round of one episode dominates: t0_r8 round 5 (closing the
gripper) costs -2 to -4.8 nats in every reduced rule, against +0.37 for fp8_full. It alone moves a rule's mean by
about 0.01. Judge by aggregates.

**4. Episode structure.** Round 0's reasoning is long: 1k to 22k tokens (median about 3k), against 100 to 600 for a
typical later round. It holds the setup: camera axes, pixel-to-cm scale, which object is which, and the plan
("first the tomato can, then the red box"). Later rounds are short and open with a situation line ("Currently at
z=5.9, holding the ...") and close with the next step. So the round-0 reasoning is the episode's plan, which is
progress-relevant memory.

**5. Probe per KV head (action queries).**
- Old reasoning (3+ back) is read most in layers 0-7: up to 29% of a head's mass, against 3-16% in layers 8-15.
- Old images are read almost only in layers 8-15: 2-19% of a head's mass, against 1-4% in layers 0-7.
- Past action blocks are read everywhere (3-64%).

## What each rule tests

| rule | mean_frac | tests |
|---|---|---|
| s2_reas_i4_img1_lossless | 0.652 | Cheapest lossless candidate: previous round's reasoning fp8, older reasoning int4, previous + prefix images int4, text fp8. Does int4 (vs int2) close the gap to fp8_full's worse-round share? |
| s2_reas_i2_b1fp8_img1_i4 | 0.550 | Ablation of allreason: is its loss in the previous round (int4 reasoning, int2 images, prefix images dropped)? The previous round is complete here; reasoning 2+ back stays int2. |
| s2_late_layer_old_images_i2 (non-prior) | 0.538 | Per-layer image roles: layers 8-15 keep ALL past images at int2, layers 0-7 none; otherwise allreason. Do the late layers' old-image reads carry signal? |
| s2_anchor_r0_layerrole (non-prior) | 0.490 | Round-0 reasoning as an anchor at int4 in all heads, whatever its age. Layers 0-7 keep all reasoning (int2); layers 8-15 keep the last 2 rounds plus 128-token tails of older rounds, and the previous round's images at int2. |
| s2_cheap_anchor_tails_i2 | 0.398 | Coverage over precision at low cost: round 0 whole, the previous round whole, and head 32 + tail 128 of older runs, all at int2; no images. Compare with the int4 tails of round 1 (-0.11 at 0.349) and headrole (-0.079 at 0.378). |
| s2_textwin4 | 0.529 | Text-level window of 4 rounds, testable in the closed loop. Compare directly with the KV rules that keep the full history at low precision at the same cost. |

Progress information: every KV rule keeps the full action-block and arm-state log at fp8 (about 3% of the cost) and,
at some precision, each round's closing progress note. The anchor rules also keep the round-0 plan.
