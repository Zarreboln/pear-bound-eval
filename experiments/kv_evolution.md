# Experiment: self-evolved KV cache rules

**Question.** The context-management experiments decide what goes into PEAR's context. Here the context stays the
same, and we ask how much of the KV cache can be dropped or quantized without changing the actions PEAR takes. The
cache rules are written by an LLM (Claude Opus 5.5) in a self-evolution loop.

![Evolution loop](../results/kv_evolution/media/loop.png)

## Setup

| | |
|---|---|
| Rule | A Python function that sets, for each cached token in each of the 16 full-attention layers and 4 KV heads, the precision of its K and of its V at each round: fp8, int4, int2 or drop (int4 / int2 as in KIVI). The action being written and the 64 tokens before it stay fp8; a dropped token never comes back. |
| Score | Teacher forcing on recorded successful episodes: the change in log-probability of each round's executed action block, rule cache vs. full bf16 cache, averaged over rounds and episodes. 0 = no change. |
| Cost | KV kept, as a fraction of a full fp8 cache |
| Loop | 6 rounds. Each round Opus 5.5, in a Docker sandbox, reads every earlier rule and score and writes 6 new rules ($6.07 in total). "Best" below = highest score with KV kept ≤ 45%. |
| Episodes | search: 10 successful development episodes (Opus sees these scores); held-out: 5 other development episodes; test: 14 successful test episodes |
| Baselines | keep the last 1 / 2 / 3 rounds; StreamingLLM (4 sink + last 16,384 tokens); all KV fp8 |

## Search episodes: best rule per round

| rule | KV kept | score |
|---|---|---|
| Full context (bf16) | 100% | 0 |
| All KV fp8 | 100% | −0.0105 |
| Keep the last 1 round | 37% | −0.417 |
| Keep the last 2 rounds | 43% | −0.350 |
| Keep the last 3 rounds | 49% | −0.306 |
| StreamingLLM 16k | 45% | −0.916 |
| Round 1 | 38% | −0.079 |
| Round 2 | 40% | −0.056 |
| Round 3 | 43% | −0.053 |
| Round 4 | 44% | −0.016 |
| Round 5 | 44% | **−0.0003** |
| Round 6 | **32%** | −0.006 |

All 36 rules: [`scores_search.csv`](../results/kv_evolution/scores_search.csv).

![Rules vs. baselines](../results/kv_evolution/media/frontier.png)

## Held-out and test episodes

Pending: the best rule of each round and the baselines are being scored on the 5 held-out and the 14 test episodes.

## The best rule of each round

In every rule, action blocks, arm states, the system prompt and the chat template stay fp8.

### Round 1: [`s1_headrole_reason_cam.py`](../kv_heads/rules/round1/s1_headrole_reason_cam.py), 38% KV, score -0.0788

**Per-head roles.** An attention probe on the search episodes measured, for each of the 64 KV heads, the share of
the action tokens' attention that falls on reasoning written 3 or more rounds earlier (0.03 to 0.29). The 14 heads
at 0.17 or more keep all past reasoning at int2. The other 50 heads keep only the last 128 tokens of each past
reasoning run, at int4, and drop the rest. Layers 0–7 drop every past image, including the first observation's;
layers 8–15 keep the previous round's wrist image at int4 and its agent-view image at int2.

### Round 2: [`s2_s2_cheap_anchor_tails_i2.py`](../kv_heads/rules/round2/s2_s2_cheap_anchor_tails_i2.py), 40% KV, score -0.0558

**Plan, previous round and run ends, all at int2.** Every past image is dropped. Past reasoning kept at int2: the
whole reasoning of round 0 (the task plan), the whole reasoning of the previous round, and from every older round
the first 32 tokens (the current situation) and the last 128 tokens (the progress note and next step) of its
reasoning. The rest of older reasoning is dropped.

### Round 3: [`s3_r3_cheap_headmix_tails.py`](../kv_heads/rules/round3/s3_r3_cheap_headmix_tails.py), 43% KV, score -0.0527

**Run ends at int4, old images only in the heads that read them.** Round 0's and the previous round's reasoning
at int2; the first 32 and last 64 tokens of every older reasoning run at int4; other old reasoning dropped. Old
images (every round, both cameras, the first observation) are kept at int2 only in the 25 KV heads, all in layers
8–15, that put at least 4% of their attention on images two or more rounds back; the other heads drop them. The
previous round's images stay at int2 in every head.

### Round 4: [`s4_r4_tokwin6k_plan_notes.py`](../kv_heads/rules/round4/s4_r4_tokwin6k_plan_notes.py), 44% KV, score -0.0159

**Recent window counted in tokens.** Reasoning runs range from 60 to 13.7k tokens, so a window of rounds is
sometimes 300 tokens and sometimes 30k. Here the last 6,144 past tokens, whatever rounds they belong to, keep their
reasoning and images at int4. Older than that: round 0's plan (its first 256 and last 512 tokens) and the first 32
and last 128 tokens of each reasoning run at int4, the first observation's images at int4; everything else dropped.

### Round 5: [`s5_r5_age4_cur_i4.py`](../kv_heads/rules/round5/s5_r5_age4_cur_i4.py), 44% KV, score -0.0003

**The current round's own reasoning compressed.** The last 4 rounds of reasoning are kept in full at int4. Older
rounds keep round 0's plan and the first 32 and last 128 tokens of each reasoning run at int4. The previous round's
and the first observation's images at int4; older images dropped. New in this round: the reasoning being written in
the current round, before its action, is also int4, except its last 3 paragraphs at fp8.

### Round 6: [`s6_r6_age4_h2o_runwin4k.py`](../kv_heads/rules/round6/s6_r6_age4_h2o_runwin4k.py), 32% KV, score -0.0058

**The middle of long reasoning runs dropped.** Built on round 5's rule `s5_r5_age4_cur_h2o_mid`: reasoning 1–4
rounds back at int4; round 0's plan at int4; older runs keep their first 32 and last 128 tokens at int4 plus, per KV
head, the 20% of their middle tokens that have received the most attention so far; the previous round's and the
first observation's images at int4. New in this round: every reasoning run longer than 4,352 tokens keeps only its
first 256 and last 4,096 tokens, and its middle is dropped as soon as it is written, also in the current round. In
the current round the last 3 paragraphs stay fp8 and the rest is int4.

![Best rule per round](../results/kv_evolution/media/best_rule_per_round.png)

## Findings

1. **The evolved rules beat the hand-written baselines at the same cost.** At 43–45% KV, keeping the last 2 rounds
   scores −0.35 and StreamingLLM −0.92; the round-5 rule scores −0.0003. Recent-window rules lose the plan and the
   progress notes that the actions still read.
2. **Round 6 moved the frontier to lower cost.** −0.006 at 32% KV, where the best rule of round 5 near that cost scored
   −0.035.
3. **V is more sensitive than K, but neither goes to int2 for free.** Old reasoning with K int4 / V int2 loses 0.034
   against both at int4 (round 5); K int2 / V int4 loses 0.012 (round 6).
4. **Caveats.** These scores are on the search episodes, which Opus sees, so they are optimistic. The same rule scores
   up to about 0.015 apart on different GPU types. Teacher forcing measures how likely the executed actions stay, not
   closed-loop success.

## Example episode

The video replays one search episode (t1_r0) under each rule. Numbers in the video are means over the 10 search
episodes; the curves and bars are this episode: [`evolution_rounds1-6_t1_r0.mp4`](../results/kv_evolution/media/evolution_rounds1-6_t1_r0.mp4).

## Files

### Per round

| round | rules | Opus's notes | Opus's session | scores |
|---|---|---|---|---|
| 1 | [`s1_allreason_i2_noimg.py`](../kv_heads/rules/round1/s1_allreason_i2_noimg.py)<br>[`s1_floor_sys_i4_ans2.py`](../kv_heads/rules/round1/s1_floor_sys_i4_ans2.py)<br>[`s1_headrole_reason_cam.py`](../kv_heads/rules/round1/s1_headrole_reason_cam.py)<br>[`s1_memo_ans_state_fp8.py`](../kv_heads/rules/round1/s1_memo_ans_state_fp8.py)<br>[`s1_memo_headtail64_i4.py`](../kv_heads/rules/round1/s1_memo_headtail64_i4.py)<br>[`s1_memo_tail128_i4.py`](../kv_heads/rules/round1/s1_memo_tail128_i4.py) | [`NOTES.md`](../results/kv_evolution/round1/NOTES.md) | [`opus_session.md`](../results/kv_evolution/round1/opus_session.md) | [`scores.json`](../results/kv_evolution/round1/scores.json) |
| 2 | [`s2_s2_anchor_r0_layerrole.py`](../kv_heads/rules/round2/s2_s2_anchor_r0_layerrole.py)<br>[`s2_s2_cheap_anchor_tails_i2.py`](../kv_heads/rules/round2/s2_s2_cheap_anchor_tails_i2.py)<br>[`s2_s2_late_layer_old_images_i2.py`](../kv_heads/rules/round2/s2_s2_late_layer_old_images_i2.py)<br>[`s2_s2_reas_i2_b1fp8_img1_i4.py`](../kv_heads/rules/round2/s2_s2_reas_i2_b1fp8_img1_i4.py)<br>[`s2_s2_reas_i4_img1_lossless.py`](../kv_heads/rules/round2/s2_s2_reas_i4_img1_lossless.py) | [`NOTES.md`](../results/kv_evolution/round2/NOTES.md) | [`opus_session.md`](../results/kv_evolution/round2/opus_session.md) | [`scores.json`](../results/kv_evolution/round2/scores.json) |
| 3 | [`s3_r3_age_mix_tails_i4.py`](../kv_heads/rules/round3/s3_r3_age_mix_tails_i4.py)<br>[`s3_r3_cheap_headmix_tails.py`](../kv_heads/rules/round3/s3_r3_cheap_headmix_tails.py)<br>[`s3_r3_headmix_reas_i4_i2.py`](../kv_heads/rules/round3/s3_r3_headmix_reas_i4_i2.py)<br>[`s3_r3_layer_split_reason_image.py`](../kv_heads/rules/round3/s3_r3_layer_split_reason_image.py)<br>[`s3_r3_reas_all_i4_img1.py`](../kv_heads/rules/round3/s3_r3_reas_all_i4_img1.py)<br>[`s3_r3_reas_i4_imgheads_i2.py`](../kv_heads/rules/round3/s3_r3_reas_i4_imgheads_i2.py) | [`NOTES.md`](../results/kv_evolution/round3/NOTES.md) | [`opus_session.md`](../results/kv_evolution/round3/opus_session.md) | [`scores.json`](../results/kv_evolution/round3/scores.json) |
| 4 | [`s4_r4_age2_plan_ht_dropmid.py`](../kv_heads/rules/round4/s4_r4_age2_plan_ht_dropmid.py)<br>[`s4_r4_age4_tails_dropmid.py`](../kv_heads/rules/round4/s4_r4_age4_tails_dropmid.py)<br>[`s4_r4_cheap_prev_i4_notes.py`](../kv_heads/rules/round4/s4_r4_cheap_prev_i4_notes.py)<br>[`s4_r4_headrole_full_vs_notes.py`](../kv_heads/rules/round4/s4_r4_headrole_full_vs_notes.py)<br>[`s4_r4_layer_split_allreason_notes.py`](../kv_heads/rules/round4/s4_r4_layer_split_allreason_notes.py)<br>[`s4_r4_tokwin6k_plan_notes.py`](../kv_heads/rules/round4/s4_r4_tokwin6k_plan_notes.py) | [`NOTES.md`](../results/kv_evolution/round4/NOTES.md) | [`opus_session.md`](../results/kv_evolution/round4/opus_session.md) | [`scores.json`](../results/kv_evolution/round4/scores.json) |
| 5 | [`s5_r5_age4_cur_h2o_mid.py`](../kv_heads/rules/round5/s5_r5_age4_cur_h2o_mid.py)<br>[`s5_r5_age4_cur_i4.py`](../kv_heads/rules/round5/s5_r5_age4_cur_i4.py)<br>[`s5_r5_age4_cur_v2split.py`](../kv_heads/rules/round5/s5_r5_age4_cur_v2split.py)<br>[`s5_r5_cheap_age2_cur_paranotes.py`](../kv_heads/rules/round5/s5_r5_cheap_age2_cur_paranotes.py)<br>[`s5_r5_h2o_budget_cheap.py`](../kv_heads/rules/round5/s5_r5_h2o_budget_cheap.py)<br>[`s5_r5_lossless_cur_i4.py`](../kv_heads/rules/round5/s5_r5_lossless_cur_i4.py) | [`NOTES.md`](../results/kv_evolution/round5/NOTES.md) | [`opus_session.md`](../results/kv_evolution/round5/opus_session.md) | [`scores.json`](../results/kv_evolution/round5/scores.json) |
| 6 | [`s6_r6_age4_h2o_runwin4k.py`](../kv_heads/rules/round6/s6_r6_age4_h2o_runwin4k.py)<br>[`s6_r6_age4_h2o_runwin8k.py`](../kv_heads/rules/round6/s6_r6_age4_h2o_runwin8k.py)<br>[`s6_r6_age4_ownread_h2o.py`](../kv_heads/rules/round6/s6_r6_age4_ownread_h2o.py)<br>[`s6_r6_cheap_age2_runwin2k.py`](../kv_heads/rules/round6/s6_r6_cheap_age2_runwin2k.py)<br>[`s6_r6_headbudget_runwin4k.py`](../kv_heads/rules/round6/s6_r6_headbudget_runwin4k.py)<br>[`s6_r6_runwin4k_k2v4.py`](../kv_heads/rules/round6/s6_r6_runwin4k_k2v4.py) | [`NOTES.md`](../results/kv_evolution/round6/NOTES.md) | [`opus_session.md`](../results/kv_evolution/round6/opus_session.md) | [`scores.json`](../results/kv_evolution/round6/scores.json) |

### Baselines

[`fp8_full.py`](../kv_heads/rules/baselines/fp8_full.py), [`identity_bf16.py`](../kv_heads/rules/baselines/identity_bf16.py), [`kvwin1.py`](../kv_heads/rules/baselines/kvwin1.py), [`kvwin2.py`](../kv_heads/rules/baselines/kvwin2.py), [`kvwin3.py`](../kv_heads/rules/baselines/kvwin3.py), [`streamingllm.py`](../kv_heads/rules/baselines/streamingllm.py), [`textwin2.py`](../kv_heads/rules/baselines/textwin2.py)


### Code

| file | what it does |
|---|---|
| [`assemble.py`](../kv_heads/assemble.py) | tokenizes a rebuilt episode for teacher forcing |
| [`build_episode.py`](../kv_heads/build_episode.py) | rebuilds a recorded episode in the simulator (CPU) |
| [`cluster/build_test.sh`](../kv_heads/cluster/build_test.sh) | test set: choose and rebuild the episodes |
| [`cluster/eval_bundle_orcd.sbatch`](../kv_heads/cluster/eval_bundle_orcd.sbatch) | Slurm job: several rules on one GPU |
| [`cluster/eval_rule_orcd.sbatch`](../kv_heads/cluster/eval_rule_orcd.sbatch) | Slurm job: one rule |
| [`cluster/probe_test_orcd.sbatch`](../kv_heads/cluster/probe_test_orcd.sbatch) | Slurm job: probe on the test episodes |
| [`cluster/test_pipeline.sh`](../kv_heads/cluster/test_pipeline.sh) | test set: pull, probe, score |
| [`eps_search.txt`](../kv_heads/eps_search.txt) | search episodes |
| [`eps_select.txt`](../kv_heads/eps_select.txt) | held-out episodes |
| [`eval_rule.py`](../kv_heads/eval_rule.py) | scorer: runs a rule on rebuilt episodes by teacher forcing; documents the rule interface |
| [`export_ws_data.py`](../kv_heads/export_ws_data.py) | exports episodes and scores into Opus's workspace |
| [`figures/make_figs3.py`](../kv_heads/figures/make_figs3.py) | poster figures B2–B4 |
| [`figures/make_loop.py`](../kv_heads/figures/make_loop.py) | poster figure B1 (the loop) |
| [`keepmap.py`](../kv_heads/keepmap.py) | what a rule keeps per token and round (for the figures and video) |
| [`kept_mass.py`](../kv_heads/kept_mass.py) | share of the actions' attention on kept tokens |
| [`kept_tokens.py`](../kv_heads/kept_tokens.py) | number of tokens a rule keeps readable |
| [`kv_check.py`](../kv_heads/kv_check.py) | CPU check of a rule's output and its exact KV cost |
| [`opus_loop.py`](../kv_heads/opus_loop.py) | job submission, scoring and pairing used by the loop |
| [`opus_sandbox_loop.py`](../kv_heads/opus_sandbox_loop.py) | the evolution loop: one sandboxed Opus session per round |
| [`opus_task.md`](../kv_heads/opus_task.md) | the task text Opus reads every round |
| [`para_ids.json`](../kv_heads/para_ids.json) | token ids for paragraph breaks and digits |
| [`probe.py`](../kv_heads/probe.py) | full-context attention probe and reference log-probabilities |
| [`render_evo_video.py`](../kv_heads/render_evo_video.py) | renders the evolution video |
| [`rule_guard.py`](../kv_heads/rule_guard.py) | checks that a rule file only uses allowed operations |

### Results and media

| file | what it is |
|---|---|
| [`scores_search.csv`](../results/kv_evolution/scores_search.csv) | every rule's score and KV kept on the search episodes |
| [`loop.log`](../results/kv_evolution/loop.log) | the loop's log |
| [`attention_lift.png`](../results/kv_evolution/media/attention_lift.png) | what the actions read (poster B3) |
| [`best_rule_per_round.png`](../results/kv_evolution/media/best_rule_per_round.png) | best rule per round (poster B4) |
| [`evolution_rounds1-6_t1_r0.mp4`](../results/kv_evolution/media/evolution_rounds1-6_t1_r0.mp4) | the evolution video |
| [`frontier.png`](../results/kv_evolution/media/frontier.png) | rules vs. baselines (poster B2) |
| [`loop.png`](../results/kv_evolution/media/loop.png) | the loop (poster B1) |
