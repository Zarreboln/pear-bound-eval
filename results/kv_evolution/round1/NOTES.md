# Round 1 notes

## What the data and scores taught me

**Cost structure: there is a hard floor of 0.240.** The round being generated is always fp8 and counts in its own
cost, and `mean_frac` is weighted by decoded tokens, so long-reasoning rounds dominate the cost. A rule that drops
*everything* else (`scratch/floor.py`, returns 0) measures **mean_frac 0.240** (per episode 0.12 to 0.43; short
episodes such as t1_r3 and t2_r9 are at 0.39 to 0.43 by themselves). So the "best score at mean_frac <= 0.25" target
leaves about 0.01 of memory. Marginal costs I measured with my own copy of the scorer's cost function:

| added to the floor | mean_frac |
|---|---|
| nothing | 0.240 |
| system prompt int4 | 0.247 |
| system prompt fp8 | 0.251 |
| whole prefix fp8 (text and its two images) | 0.267 |
| + all action blocks fp8 | 0.290 |
| prefix text fp8 (prefix images dropped) + all action blocks int2 / int4 / fp8 | 0.262 / 0.267 / 0.276 |
| + all arm states + template tokens fp8 (= memo_ans_state_fp8) | 0.317 |
| + prefix images fp8 | +0.013 |
| + last 128 reasoning tokens of every round, int4 | +0.028 |
| + previous round's images int2 | +0.005 |
| + previous round's whole reasoning int4 | +0.05 |

So images are cheap to keep for the last round; the cost is in reasoning, which is 41 to 89% of the tokens.

**Scores so far:** `kvwin2` (prefix + last 2 rounds whole, fp8) is -0.35 at 0.43 and `textwin2` -0.26 at 0.43,
with 39 to 40% of rounds worse (fp8_full: 11%). Keeping recent rounds whole and dropping all memory is costly in
score. Both windows also drop the old action blocks and states, which the probe says are the most-read memory.

**Probe (action queries, per KV head, averaged over 10 episodes):**
- Old reasoning (3+ rounds back) mass per KV head ranges from 0.03 to 0.29; the heaviest heads are in layers 0-7
  (L0 all four heads 0.19 to 0.23, L1h3 0.29, L5h0/h1 0.23). Later layers are 0.03 to 0.16. This is the basis for
  `headrole_reason_cam`.
- Old answer (action block) mass up to 0.44 per KV head (L12h1, L15h1), heavier in later layers.
- Images are almost unread in layers 0-7 (old: <= 2.4%, rounds 1-2: <= 1.5%); layers 8-15 read them more
  (old up to 15%, L14h1).

**Episode text:** reasoning runs range from 44 to 18.6k tokens. Their *end* holds the progress state and next plan
("So the butter is placed. Next, do the cream cheese ... Let me move x+2, y-10"); their *start* often holds the
observed situation ("Currently grasping the cream cheese box (gripper width 4.2) ... Next, lift it up", "Wait - in
the wrist camera ..."). Each round's two image runs come in a fixed order (agentview first, then wrist, separated by a
3-token "[wrist]" state run), so a rule can tell the cameras apart by counting image runs within a round
(`camera_index` in headrole_reason_cam, checked on t1_r3).

## The rules of this round

| rule | mean_frac | tests | follows priors? |
|---|---|---|---|
| floor_sys_i4_ans2 | 0.249 | the <= 0.25 point: task (system prompt int4) + last 2 action blocks int4, nothing else. How much is lost with no memory at all? | n/a (budget probe) |
| memo_ans_state_fp8 | 0.317 | "tiny memory": all action blocks + arm states + templates + prefix text at fp8, no old reasoning or images. Is the trajectory log enough? | yes |
| memo_tail128_i4 | 0.349 | + last 128 tokens of every reasoning run int4 + previous round's images int2. Value of the stated progress/plan. | yes |
| memo_headtail64_i4 | 0.349 | same budget, 64 head + 64 tail tokens per run instead of 128 tail. Is the start of a run (situation summary, per-run anchor) worth more than the deeper tail? | **no** (run starts as sinks) |
| headrole_reason_cam | 0.378 | per-head roles: the 14 KV heads that read old reasoning most keep all reasoning int2, the others the 128-token tail int4; images only in layers 8-15, wrist int4 and agentview int2 for the previous round. | **no** (per-head roles, per-layer images, cameras apart) |
| allreason_i2_noimg | 0.508 | mixed precision instead of dropping: ALL reasoning kept (int2, previous round int4), old images dropped. Is old reasoning useful at low precision, compared with kvwin2 at a similar budget? | **no** (keeps old reasoning) |

Read-outs I expect next round:
- memo_ans_state_fp8 vs kvwin2: is the action/state log better than recent whole rounds (at less cost)?
- memo_tail128_i4 vs memo_ans_state_fp8: value of the reasoning tail (+0.03 cost).
- memo_tail128_i4 vs memo_headtail64_i4: tail vs head of the run.
- headrole_reason_cam vs memo_tail128_i4: does keeping full reasoning in 14 heads help (+0.03 cost)?
- allreason_i2_noimg: the upper end; if it is near 0, int2 is a usable precision for reasoning and the next round can
  look for cheaper mixes (int2 for recent rounds only, tails elsewhere).

Text-level note: TEXT_WINDOW can only express "prefix + last R rounds", which cannot keep a log of all actions/states.
If memo_ans_state_fp8 or memo_tail128_i4 does well, the text-level counterpart would be a rebuilt prompt with the old
rounds replaced by their action blocks and arm states (plus the last sentences of the reasoning). That needs a new
context method, not a TEXT_WINDOW value, so I did not spend a slot on a TEXT_WINDOW rule this round.
