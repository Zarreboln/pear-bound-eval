# Experiment: what may a 32k-to-8k context cut forget?

> **Code.** The forgetting options (`CTX_SURVIVE`, `CTX_REPLAY`) and this page's scripts are not in the release's
> loop; they are at commit `a3f8646`, `pear_local/bound_context/forgetting/` (and `pear_local/context_loop.py`).
> The results files are in `results/window_forgetting/`.

Status: **done** (2026-11-29). Plan and code committed before any GPU job of it; one smoke job, then the full batch
(see "Results"). The test set is never used.

**Question.** The stepped window (cut at 32k to 8k) loses nothing measurable on dev (19 / 18 against 14 / 14). Why can
PEAR work from 8k? If a robot's state is re-observable from the newest images, old reasoning is redundant and could
anchor the model on wrong beliefs. Opposite prediction: where progress is not visible now (e.g. which of two subgoals
was done, what is inside a closed drawer), cutting loses success. What survives the cut is the only thing that varies;
cap (32k) and kept length (8k) are the same in every condition.

## An observation from the recorded runs that the design uses

In 207 recorded first cuts of full-context runs on development states (trial >= 1000), the shipped window keeps no
earlier round at all in 132 cases (64%): an observation is about 620 tokens and the round before the cut is usually a
long deliberation (median 9.1k reasoning tokens), so nothing older fits in 8k. At its first cut the shipped window behaves like a reset in two thirds of
cases, which fits reset and the stepped window being indistinguishable on ctx_dev (17 and 19
successes). The count is from recorded token lengths, not from rebuilt prompts.

## Design: branch from recorded cut points

Every condition replays the same recorded prefix up to the moment the full context first passes 32k tokens, then cuts
and goes on generating. Its rounds are the recorded texts, played through the simulator (LIBERO is deterministic), so
two conditions of one branch differ only in what survives the cut and in sampling after it. The full context is run as
its own branch (no cut), so nothing comes from a different trajectory. Continuations stop at 96k response tokens of the
episode (`CTX_SPEND_CAP=96000`), which allows about 60k tokens after the cut; in the recorded full-context runs of the 45 states used here, 24
of their 28 successes come within 96k.

Conditions, and what they keep of the rounds before the cut (next to the fixed prefix and the newest observation):

| condition | settings | asks |
|---|---|---|
| Full context | `CTX_SURVIVE=full` | reference on the same branch |
| Newest observation only | `CTX_SURVIVE=none` | the limit of forgetting: is anything old needed? |
| Recent rounds (the shipped window) | `CTX_SURVIVE=recent` | the window under study |
| Newest reasoning | `CTX_SURVIVE=reasoning` | does keeping the model's own recent thinking help or anchor it? |
| Oldest reasoning | `CTX_SURVIVE=oldest-reasoning` | matched-length control: thinking, but stale |
| Actions | `CTX_SURVIVE=actions` | a compact record of what was tried, with no observations or thinking |
| Observations | `CTX_SURVIVE=observations` | what is seen, without what was thought or done |
| Actions and observations | `CTX_SURVIVE=history` | the rounds without their reasoning |

All are cut to at most 8000 tokens, newest parts first (oldest first for the oldest-reasoning control), within the same
fixed prefix (system prompt, task, first observation). Reasoning conditions fill what is left by cutting the one part
that does not fit to the size that does (its end for newest, its start for oldest).

Two confounds are measured, not removed: text tokens and image tokens are not equal content (an
observation is two images plus the arm-state text), and actions take only about 65 tokens per round, so that condition
is short at 8k. The kept token counts of each cut are in the run records (`ctx.cuts`). Reasoning-only prompts have no json block
for old rounds, which is out of the training format. A parse-failure rate is reported per condition as a validity check
(a condition whose prompts make the model end without an action is not comparable).

## Data

Only development states (trial 1000 and up, `LiberoDevEnv`); no official trials and no ctx_test. ctx_dev is
not used either: its 50 episodes were picked for being hard, and the window was judged on them.

Branch points: the first recorded run of a start state (A, B, the held-out confirm set, then long 5 and 8) whose
full context passed 32k. Of 340 recorded episodes, 207 reached the cap, from 162 start states. The primary set keeps
the 8 tasks where the recorded full-context runs that pass the cap succeed at least 30% of the time, at least 2 of
them: Long 0, 1, 2, 4, 6, 7 and Goal 2, 6 (45 start states, one branch each). These were chosen by the full-context record only,
which is run again here, and every condition gets the same states. Because
the tasks were chosen by full-context success, its recorded rate is optimistic; the fresh full-context branch is the
reference, not the recorded rate. The states include 18 from the trials 1005-1009 that an earlier early-stop check held
out; nothing is tuned here. Long 3, 5, 8, 9 and Goal 0, 3, 4, 5, 9 are at or
near zero (0-12%), cannot show a loss, and are left out.

### What was known when this was fixed

Nothing of this experiment had run: no outcome of any ablation condition exists. The **full-context** records were open.
Per-task full-context success was seen before the visibility rule was written, and the rule was revised once after it:
Goal 3 went from hidden to occluded (its goal has no Close), Long 8 and Goal 7 from visible to occluded (Turnon), to
apply one rule everywhere. The labels are therefore blind to the ablation's outcomes, but not to full-context outcomes.
The 30% task threshold, the 96k limit and the power simulation's base rate were also chosen after seeing those records.
The primary tests were cut from three to two after the power calculation: the third, actions and observations against
newest reasoning, became secondary.

### Progress visibility (from the BDDL goals)

Labels by task, in `make_branch_points.py` and `forgetting_states.json`: **hidden** if an In and a Close predicate occur
together (Long 3, 9: the object ends behind a closed door), **occluded** for an In in an open container or a Turnon (a
small knob is the only cue: Long 0, 1, 2, 5, 7, 8, Goal 3, 7), **visible** otherwise (On, Open).
The rule reads the goals only, so anyone can re-derive the labels. A limit of these tasks: nothing is hidden for good. A goal that
holds ends the episode, so a correct solution never has to remember what is behind a closed door. The opposite
prediction is therefore tested where it can be in LIBERO, not in its sharpest form, and the hidden tasks (Long 3, 9) never
succeed, so success cannot test the opposite prediction on them at all. Sub-goal progress (which goal predicates hold at
the end of the continuation) is an exploratory outcome that could, and needs a replay of the recorded actions; it is not
computed here.

## Primary tests

Two comparisons, two-sided, paired by start state: the difference in success rate between two conditions averaged over
the state's samples, tested by a sign-flip permutation over states; Holm-corrected over the two (0.025 and 0.05).

1. **Newest observation only against the full context**: is anything from the first 32k needed?
2. **Newest reasoning against newest observation only**: does keeping recent thinking help or anchor?

Everything else is secondary and reported with its interval, uncorrected, labelled exploratory: every other condition
against the newest observation only, actions and observations against newest reasoning, newest against oldest reasoning
(same length), the visibility label as a moderator (25 visible and 20 occluded branch states; hidden: none in the
primary set). Also: parse failures, generated tokens and rounds per continuation, and the share of actions after the
cut that repeat one tried before it (within 1 cm and 0.1 rad, exploratory).

## Power and cost

45 start states; S = 3 samples per condition for four conditions (full, newest observation, newest reasoning, recent),
2 for the other four: 45 × (4·3 + 4·2) = 900 continuations. Base success in the simulation is 0.55 (24 of 45 of the
recorded full-context runs of these states succeed within 96k). `forgetting_power.py` (400 simulations, two assumed
spreads each of the states' base rates and of the true effects over states):

| S | alpha | 10 points | 15 points | 20 points | 25 points |
|---|---|---|---|---|---|
| 2 | 0.05 | 0.21-0.26 | 0.42-0.53 | 0.71-0.77 | 0.89-0.93 |
| 3 | 0.05 | 0.30-0.38 | 0.62-0.73 | 0.85-0.95 | 0.97-0.99 |
| 3 | 0.025 (Holm, first) | 0.19-0.29 | 0.48-0.61 | 0.78-0.89 | 0.94-0.98 |
| 4 | 0.05 | 0.38-0.51 | 0.75-0.85 | 0.94-0.98 | 0.99-1.00 |

**A true difference under about 20 points will probably be missed.** The earlier dev gap (19 against 14 of 50: 10
points) is inside that range, so this design cannot decide it; it separates only large effects. A non-significant
difference is not evidence that two conditions are equal: equivalence is claimed only if the 95% bootstrap interval of
the difference lies within ±15 points, and an inconclusive result is reported as such. More start states would help
more than more samples, and need new full-context prefix runs, which are not part of this plan.
Conclusions the result can support: (a) the newest-observation condition close to full, and above it or not, says whether
old context carries anything for the tasks tried; (b) the reasoning conditions say whether thinking text helps or
anchors; (c) the matched-length controls say whether the effect is about the text's content or its presence.

GPU estimate: recorded runs generate 1.16M (full context) to 1.93M (window) tokens per GPU-hour on 2×B200. The recorded
full-context continuations of these 45 states add 33k response tokens on average up to the 96k limit, so 900 of them are
about 30M tokens, 16 to 26 GPU-hours (8 to 13 h wall on one 2×B200 pair), about 1 to 2 h per condition, plus start-up
(conditions with several samples cannot resume: the resume tool keeps one record per episode). The replayed prefixes are not generated. The smoke job will refine the number.
**The full batch is not submitted.**

## Smoke

One job, at most 1 h, 2×B200: 16 of the primary start states (2 per condition, different states), all eight conditions
in one run through `CTX_REPLAY` with a survive value per entry, `CTX_SPEND_CAP=64000`. It checks: the replayed rounds
reproduce the recorded simulator states (executed steps, outcome, arm pose) for every round; the recorded prompt length
at the cut is close to the replayed one; every condition's cut has the size and parts it names; parse failures; token
throughput. Two episodes per condition say nothing about success.

## Files and running

```bash
python make_branch_points.py <out> <dumps>                     # branches.json and states.json (the list in the repo)
python forgetting_test.py <model> <dump> <base context_loop>   # CPU, Slurm
python forgetting_check.py <smoke run dir>                     # replay fidelity, cuts, parse failures
```
`forgetting_states.json` holds the 162 branch states with their visibility, run and cut round (no texts), so the list is
fixed; `forgetting_power.py` is the power simulation. The recorded texts (branches.json) stay out of the repository:
they are a run's outputs, on the cluster's scratch.

## Results

### Smoke (job 30485908, 2026-11-25, node5601-c1, 2×B200, 31 min 50 s, completed)

16 start states, 2 per condition, one run. Output of `forgetting_check.py`:

| condition | replayed rounds equal to the record | prompt right after the cut (tokens) | parse failures | generated after the cut | success |
|---|---|---|---|---|---|
| full (no cut) | 23/23 | 51175, 32975 | 0 | 13247, 2171 | 1/2 |
| none | 31/31 | 1653, 1651 | 0 | 11347, 29229 | 1/2 |
| recent | 28/28 | 1651, 2577 | 0 | 18849, 18030 | 1/2 |
| reasoning (newest) | 51/51 | 7994, 7994 | 0 | 1754, 1459 | 2/2 |
| oldest-reasoning | 37/37 | 7994, 7994 | 1 | 173, 24448 | 0/2 |
| actions | 35/35 | 3025, 2629 | 0 | 8974, 29506 | 1/2 |
| observations | 29/29 | 7795, 7780 | 0 | 12340, 22420 | 0/2 |
| history | 14/14 | 5102, 6462 | 0 | 5650, 22288 | 1/2 |

- **Replay is exact**: all 248 replayed rounds reproduce the recorded simulator state; every branch is cut at the
  recorded round. The cuts have the sizes their conditions name (reasoning conditions fill the 8k to within 6 tokens;
  `recent` keeps no whole earlier round in both states, so it equals `none` there, as expected from 132 of 207 cuts).
- **One parse failure** (oldest-reasoning, libero_10 task 6 trial 1000): one round after the cut the model closed its
  thinking and wrote no action. In the reasoning conditions the kept assistant turns are thinking without their
  actions, so the context shows turns that end without a json block; this may teach the model to omit the action. It
  is part of what these conditions do, not a bug, but parse failures per condition are reported as a secondary
  outcome so that a reasoning-condition loss from format can be told apart from one from content.
- Success over 2 episodes per condition says nothing (as planned).
- **Cost**: start-up (Ray, vLLM load and warm-up) took about 24 min of the 32; the rollout 7 min for 222k generated
  tokens at 16 concurrent episodes, 1.9M tokens per wall-hour on the pair. Generation after the cut averaged 14k
  tokens here (the 64k spend cap) against 33k in the recorded runs up to 96k. With more concurrent episodes the full
  batch runs faster than this; at the smoke's rate 30M tokens would take 16 h wall. Estimate: **16 to 32 GPU-hours
  (8 to 16 h wall on one 2×B200 pair), plus about 0.4 h start-up per job.**

### Full batch (jobs 30877061-30877070, 2026-11-28/29, eight 2×B200 jobs, 8.4 h of jobs, about 17 GPU-hours)

Numbers: `window_forgetting_results.json` (from `forgetting_analyze.py`). 45 start states, 900 continuations, every one with the
expected count (135 or 90 per condition); all replayed rounds equal the record (2037/2037 per three-sample condition,
1358/1358 per two-sample one).

**Conclusion.** After the cut, the model needs what it **sees** more than what it **thought**. Dropping
everything before the newest observation costs a little or nothing measurable (−5 points, not significant,
inconclusive); the shipped window equals full context within ±15 points (−1.5). Keeping the model's own recent
thinking instead is the worst condition (42% against 58% full context), and it fails mostly by running out of tokens,
not only through format: the hypothesis that old reasoning is redundant and may anchor gets support, not proof, since the
primary test of it falls short after Holm correction.

| condition | success (mean over states) | step limit | token budget | no action | generated after the cut |
|---|---|---|---|---|---|
| full context | 57.8% | 3 | 54 | 0 | 33k |
| recent rounds (window) | 56.3% | 6 | 53 | 0 | 39k |
| newest observation only | 52.6% | 9 | 55 | 0 | 41k |
| observations | 61.1% | 0 | 35 | 0 | 35k |
| actions + observations | 53.3% | 6 | 29 | 7 | 36k |
| actions | 52.2% | 4 | 38 | 1 | 41k |
| oldest reasoning | 51.1% | 3 | 33 | 8 | 38k |
| newest reasoning | 42.2% | 1 | 66 | 11 | 39k |

Counts are continuations (135 for the first three and newest reasoning, 90 for the others).

Primary tests (paired over 45 states, sign-flip permutation, Holm over the two):

1. Newest observation only − full context: **−5.2 points** [−17.8, +7.4], p = 0.50 (Holm 0.50); 10 states better,
   14 worse. Not significant, and the interval is wider than ±15, so equivalence is not shown either.
2. Newest reasoning − newest observation only: **−10.4 points** [−20.7, −0.7], p = 0.070 (Holm 0.14); 8 better,
   14 worse. Not significant after correction.

Exploratory (uncorrected): newest reasoning − full context −15.6 [−25.9, −5.9], p = 0.005; recent rounds − full
−1.5 [−12.6, +9.6], p = 0.90 (within ±15: equivalent at that margin); observations − full +3.3 [−6.3, +13.3]
(within ±15); actions + observations − newest reasoning +11.1 [0.0, +22.2], p = 0.066; newest − oldest reasoning
(same length) −8.9 [−20.7, +3.0], p = 0.17; actions − newest observation −0.4; oldest reasoning − newest
observation −1.5. Excluding continuations that ended without an action, newest reasoning still succeeds in 46% of the
rest against 53% for newest observation only, so the format problem (kept thinking without its actions) explains only
part of the loss; the rest is more continuations exhausting the token budget (66 of 135 against 55).
By visibility (exploratory, 25 visible and 20 occluded states): newest observation − full −9.3 on visible and 0.0 on
occluded states; newest reasoning − newest observation −5.3 on visible and −16.7 on occluded. The opposite prediction
(cutting hurts where progress is not visible) is not supported by these labels; the hidden tasks could not be tested.

Example episodes (figure, D):
- **Long 2 · 1005** (turn on the stove, put the moka pot on it): the newest-reasoning branches start from a thinking
  text cut mid-argument ("…the true center might be outside the frame at the upper left. The knob at (60,90) is
  near…") and keep re-deriving where the knob is, until the token budget ends all three. The newest-observation
  branches re-read the scene ("in the agentview, the stove is now glowing red") and two of three succeed.
- **Long 4 · 1004** (white mug on the right plate, yellow-and-white mug on the left): without old observations the
  model cannot tell from the current image whether the first mug is placed ("the yellow-and-white mug is already…
  no, actually…") and all three newest-observation branches fail; full context recalls its own earlier step ("when
  placing the yellow mug, it stopped at about 9.6") and all three succeed, as do both observations branches. This is
  the opposite prediction at the level of one state.
- **Long 7 · 1002**: full context 0 of 3, newest observation 2 of 3, observations 2 of 2: here the old context hurts.

**What it says about the test-set gap.** On ctx_test the window lost 10 points to full context, with many more
episodes at the 520-step limit. On these dev branches, from the same trajectory up to the cut, the window is within
1.5 points of full context and step-limit endings are rare in every condition (3 to 9 of 135); most failures are the
96k token budget. So the test-set loss is not reproduced here as a loss at the first cut. It may come from later cuts,
from where the first cut falls, or from the harder test tasks; this experiment branches only at the first cut and
from tasks where full context succeeds at least 30%.

Limits: 45 states, power about 80% for 20 points only (see "Power and cost"); full-context outcomes were seen
before the labels and the task threshold were fixed; the 96k token budget truncates long continuations equally for
every condition; repeated actions after the cut (planned, exploratory) were not computed.
