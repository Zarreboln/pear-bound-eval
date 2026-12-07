# Task: rules for what a robot policy keeps in its KV cache

You design rules that decide, for every cached key/value of a long robot episode, whether it is kept and at what
precision. Each round you write 6 rules as Python files. We score them offline and send you the scores; you then write
the next 6. There are 8 rounds.

## The model and its context

- PEAR: Qwen3.8-27B fine-tuned for LIBERO manipulation. 64 layers: 48 Gated DeltaNet (linear attention, fixed-size
  state, not affected by your rules) and 16 full-attention layers (layers 3, 7, ..., 63). Each full-attention layer has
  24 query heads sharing 4 KV heads (head_dim 256). Only these 16 x 4 = 64 KV heads hold a cache that grows.
- One episode is a multi-turn conversation. Round r = one user turn (arm state as JSON + two 256-token camera images,
  agentview and wrist) followed by one assistant turn (long reasoning, then a short JSON action block). The fixed prefix
  is the system prompt plus the first observation.
- Episodes are long: 35k to 156k tokens. Reasoning is most of it (in the longest, 133k of 156k tokens; images 17k).
  Short episodes are about half images.
- In the deployment the KV cache is fp8 (e4m3); fp8 against bf16 changes almost nothing at the action tokens. Your
  rule's budget is measured against a full fp8 cache.

## The rule interface

```python
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    # layer: 0..15 (index among the 16 full-attention layers); kv_head: 0..3
    # per key of the rounds up to the query's round, LongTensors [S]:
    #   k_seg  segment: 0 system, 1 state, 2 image, 3 reasoning, 4 answer (the JSON action block), 5 template
    #   k_back rounds between the key's round and the query's round (0 = the round being generated)
    #   k_pos  index of the key inside its segment run (a run = consecutive tokens of one segment)
    #   k_len  length of that run
    #   k_prefix  BoolTensor: the fixed prefix (system prompt + first observation)
    return codes  # LongTensor [S]: 0 drop, 2 int2, 4 int4, 8 fp8
```

- Must be deterministic, vectorized torch, no state between calls, no data files. It is called once per layer, KV head
  and round, so a key's code may change as it ages (a deployed cache would requantize or drop it).
- Keys of the round being generated (k_back == 0) are always fp8, whatever you return, unless the rule file sets
  `CURRENT_ROUND = True` (see the extended interface below).
- int4 / int2 are KIVI-style min-max: K per channel over groups of 32 tokens, V per token over groups of 64 channels.
  Bytes per token per KV head, metadata included: fp8 512, int4 about 300, int2 about 170, drop 0.
- Rules act on the KV cache only: the token sequence and its positions never change.

### Extended interface (from round 5; every earlier rule still runs unchanged)

Added from your interface wishes and from what limits the frontier (the 0.24 floor, int2 being no better than
dropping, fixed head/tail lengths). All optional:

```python
CURRENT_ROUND = True   # optional module constant: your codes also apply to the round being generated
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix,
           k_round=None, k_abs=None, k_para=None, k_score=None, q_round=None,
           k_score_max=None, k_score_reason=None, k_num=None):   # declare only what you use, or **extra
    ...
    return codes                  # as before, or
    return k_codes, v_codes       # K and V at separate precisions
```

- `k_round` LongTensor [S]: the key's absolute round; `q_round` int: the query's round.
- `k_abs` LongTensor [S]: the key's absolute token position.
- `k_para` LongTensor [S]: paragraph index of the key inside its run, counted from the end of the run (0 = the last
  paragraph; paragraphs are split at tokens that contain a blank line). 0 in runs without a break. A content signal
  for "the progress note at the end of a reasoning run" instead of a fixed tail length.
- `k_score` FloatTensor [S]: the attention this KV head has given the key so far (H2O-style): the sum, over the
  action-predicting queries of all earlier rounds, of their attention probability on the key under your rule's own
  cache (mean over the 6 query heads of the group; each query adds 1 in total over the keys). 0 for the keys of the
  round being generated and for keys that were not kept when those queries ran (a dropped key cannot gain score).
  It is computed on the GPU during scoring; `tools/kv_check.py` has no model and passes a deterministic pseudo-random
  stand-in, so the cost it prints is exact only if the *amount* you keep does not depend on the score's values (e.g.
  keep the top 20% of a class by score, not "every key above 0.01"). Deployment cost: one float per key and head.
- Return `(k_codes, v_codes)` to store K and V at different precisions (each 0/2/4/8; a key is dropped only if both
  are 0, one 0 and the other not is an error). Bytes per token per KV head: K fp8 256, int4 160, int2 96;
  V fp8 256, int4 144, int2 80 (metadata included). KIVI: K per channel over 32-token groups, V per token.
- `CURRENT_ROUND = True`: the round being generated is no longer forced to fp8, except its action block and the 64
  tokens just before it (the tokens being written and their local window, always fp8). This lifts the 0.24 floor: in
  long rounds most of the current round is its own reasoning. Caveat for this one: we score only the action block, so
  the score cannot see whether the reasoning itself, written under a cache that compresses its own earlier part,
  would stay on track; prefer compressing the current round's *earlier* paragraphs over its recent ones.

### Added from round 7 (your round-5 and round-6 wishes)

- **Codes are now monotone, enforced by the scorer**: a key's K and V precision can only stay or go down from one
  round to the next, and a key dropped once stays dropped (a deployed cache cannot raise a precision or bring a key
  back). Whatever a rule returns is capped by the key's code at the previous round. Rules that re-pick keys by score
  every round were not monotone (a dropped key came back as the pool grew); they have been re-scored under this
  constraint, and their scores in `data/scores/` are the new ones. Design selections that stay valid as keys age.
- `k_score_max` FloatTensor [S]: as `k_score`, but the max over the 6 query heads of the group instead of the mean.
- `k_score_reason` FloatTensor [S]: as `k_score`, but from the queries that predict *reasoning* tokens of earlier
  rounds (up to 256 per round, evenly spaced over its reasoning). A score from the current round's own reasoning is
  not possible: the codes of a round are set before that round's queries run.
- `k_num` BoolTensor [S]: the token contains a digit (Qwen splits numbers into single digits), e.g. coordinates and
  progress counts inside reasoning.
- In `tools/kv_check.py` all three scores are deterministic pseudo-random stand-ins (no model), as for `k_score`.

Not added: separate caches for reasoning queries and action queries. The score reads only the action block (the
reasoning is copied from the recording), so it could not tell if a short reasoning-side cache derails the reasoning.
- **If this interface limits you**, say so in your notes: under a heading "Interface wishes", list what else you would
  want a KV rule to be able to do (any mechanism acting on the cache), why the data suggests it would help, and what
  it would cost. We may add some of them in later rounds.

## How a rule is scored

Teacher forcing on recorded successful episodes: the model reads the recorded episode with your rule applied to the
cache, and we read its probabilities at the tokens of the action blocks the robot actually executed (and which led to
success).

- **Primary: `act_dlogp_round`**, mean over rounds of the change in log-probability of the whole executed action block,
  rule minus full context (the full cache kept in bf16, scored by the same scorer, paired round by round).
  0 = as full context; positive = your rule makes the action that succeeded *more* likely.
  Full context is not the target: improving on it is allowed and welcome.
- Also reported: `act_dlogp_round_min` (worst round), `act_frac_rounds_worse` / `_better` (rounds changed by more
  than 0.1 nats), `kl_mean` and `top1_agree` against full context (reference only), and the KV kept:
  `mean_frac` (bytes per decoded token, averaged over the episode, as a fraction of a full fp8 cache) and `peak_frac`.
- **The goal: push the frontier of `act_dlogp_round` against `mean_frac`.** There is no fixed KV budget: the budget
  is a deployment choice, so every point of the frontier counts. Two things matter most:
  1. **The cheapest lossless rule**: the smallest `mean_frac` at which the rule is as good as the deployment's
     `fp8_full`, i.e. `act_dlogp_round` >= -0.05 and `act_frac_rounds_worse` no higher than `fp8_full`'s.
  2. **Clearly better than a recent window at its cost**: `kvwinR` keeps the fixed prefix and the last R rounds of
     the cache (R = 1, 2, 3; scores in the baselines table): `kvwin2` scores -0.35 at mean_frac 0.43.
     `streamingllm` (StreamingLLM-style: 4 sink tokens + the last 16384 tokens, fp8) scores -0.92 at 0.45.
  Note the floor: without `CURRENT_ROUND = True`, the round being generated is always kept in fp8 and counts in the
  cost, so even keeping nothing else costs about mean_frac 0.24 (more in short episodes).
  Single rounds are noisy: even `fp8_full` (mean change about -0.01) moves about one round in ten by more than 0.1
  nats, in both directions, so judge rules by the mean and by how far their worse-round share exceeds `fp8_full`'s,
  not by single rounds.

**What this score cannot see.** It is computed one step at a time along a successful trajectory. When the policy runs
with a reduced memory, it fails mostly across steps: the robot loses track of its progress and loops until the
520-step limit, while each single action may still look reasonable. So a rule that throws away the record of
*what has been done* can score well here and fail in the loop. Design for keeping progress information, and say in
each rule's comment what progress information it keeps.

## What is already known about what the policy needs

From earlier closed-loop experiments in which the policy ran with a shortened memory (development set):

- Keeping only recent *reasoning* was the worst option, failing mostly by running out of tokens; keeping recent
  *observations* (images and arm state) did better. Supporting, not proving, that old reasoning is redundant and may
  anchor the model.
- Over whole episodes, the shortened memories ended about two thirds of the episodes at the step limit (full memory:
  about one in eight): the robot lost track of its progress. Keeping more old images did not fix this.
- So the open question is **what keeps the robot aware of its progress at small cost**. Candidates: all past action
  blocks (tiny), the last sentences of each round's reasoning (often the plan and the progress), the arm state, the
  newest images only.

These priors may be wrong for KV-level rules. **In every round, at least 2 of your 6 rules must try an idea that does
not follow them** (for example: per-head or per-layer roles, mixed precision instead of dropping, attention sinks,
different treatment of the two cameras).

## Where the heads look (attention probe, full context, the same episodes)

Teacher-forced full-context pass (FP8 weights, the deployment's numbers) over 15 successful episodes (35k to 156k
tokens): for every query token, the attention distribution of each of the 24 query heads of the 16 full-attention
layers, summed by key class. "Share of mass" = average attention probability on that class; "lift" = mass share / key
share (how much more each token of the class is read than under uniform attention). Queries = the tokens of the
action blocks (as predicted).

| rounds back | system | state | image | reasoning | answer (action block) |
|---|---|---|---|---|---|
| 0 (own round) | 0.6% (x10) | 4.6% (x14) | 1.9% (x1.1) | 17.9% (x3.2) | 12.4% (x126, the block being written) |
| 1 | 0.3% (x5) | 1.7% (x6) | 0.9% (x0.5) | 5.1% (x1.0) | 6.2% (x33) |
| 2 | 0.3% (x4) | 1.0% (x4) | 0.6% (x0.3) | 2.9% (x0.6) | 2.9% (x16) |
| 3-5 | 0.7% (x4) | 1.9% (x2.4) | 1.1% (x0.2) | 5.2% (x0.4) | 4.7% (x10) |
| 6+ | 2.5% (x2.3) | 3.3% (x1.2) | 2.1% (x0.1) | 8.2% (x0.2) | 9.1% (x5.5) |

What this says (attention mass is a hint, not proof that a token is needed):

- **Old rounds are read.** About 42% of the action tokens' attention goes to rounds 3 or more back. No head is local:
  for every one of the 64 KV heads, some query head of its group puts at least 18% of its mass (median about 50%) on
  rounds 3+ back. There is no attention sink (position 0 gets under 1%). So a uniform "recent window" drops a lot of
  what the model reads, and per-head windows (DuoAttention-style streaming heads) have no obvious candidates.
- **Past action blocks are the most-read memory.** They are about 2.5% of the tokens of older rounds but get about 23%
  of the action tokens' attention (lift 5 to 33). The arm state is also read far above its size (lift 1.2 to 14).
  Both are tiny: keeping all of them for every round costs a few percent of the cache.
- **Old images are read least**: 21% of the keys at 3+ rounds back, 3% of the mass (lift 0.1 to 0.2). Even the newest
  round's images get only lift 1.1.
- **Old reasoning is under-read per token** (lift 0.2 to 0.4) but, being half of all tokens, still gets 13% of the
  mass in total.
- Reasoning queries (sampled reasoning tokens of later rounds) are more focused on their own round (39% on own-round
  reasoning) and read old action blocks much less than action queries do.

## Output format

For each rule, a fenced Python block starting with a one-line comment `# name: <short_name>`, then a docstring saying
the idea, the progress information it keeps, and the `mean_frac` you expect. Nothing else is executed.
After round 1 you also get, per rule: the scores above per episode, and whether it ran (an invalid rule is reported
with its error and costs its slot).
