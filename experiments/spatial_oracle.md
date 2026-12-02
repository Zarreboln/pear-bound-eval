# Experiment: PEAR failures come from a lack of spatial ability

**Question.** Failed episodes spend most of their tokens reasoning from two camera frames about where things are and
what blocked the last move. If the policy is told the objects' positions and extents, do those episodes succeed?

**Conclusion.** The failures come from a lack of spatial ability, not of memory or thinking: given object
positions, Long task 8 goes from 4 to 21 of 25. Placing into containers is not fixed this way.

## Setup

| | |
|---|---|
| Method | each observation also carries the scene: the axis-aligned collision boxes of every object (0.1 cm) and fixture part (whole cm) in the arm's frame in the first observation, then the boxes that moved ≥ 0.5 cm after each action, plus the robot's contacts at the end of the last move. Privileged simulator state: an upper bound, not deployable |
| Control | contact only (where the robot touched and was pushed back; deployable with force or tactile sensing) |
| Code | [`pear_local/spatial_oracle/`](../pear_local/spatial_oracle/): `LiberoDevSpatialOracleEnv`, `LiberoDevContactEnv` (`sensing.py`) on `LiberoDevEnv` (`env.py`, development initial states in `init_states/`), subclasses of PEAR's `LiberoEnv`; PEAR itself is not edited |
| Episodes | development initial states, not LIBERO's evaluation trials 0–49 and not the team's dev / test sets: stage 1 `dev_hard` (35 episodes: Goal 0, 3, 5 and Long 3, 5, 8, 9 × trials 1000–1004); stage 2 Long 5 and 8 × fresh trials 1005–1029 (50 episodes, init states at `215df95`) |
| Budget | 256k response tokens (PEAR's official rule) |
| Test | stage 2 pre-registered on 2026-11-23 before the runs: exact two-sided sign test over the 50 pairs, α = 0.05 |
| Runs | stage 1: `eval-dev_hard_oracle_part1` / `_part2` (30091306, 30166857), contact (30087941), two baselines; stage 2: `eval-long8_oracle_more` (30279796), `eval-long5_oracle_more` (30279798), `eval-long8_baseline_more` (30279797), `eval-long5_baseline_more` (30279799), baseline trials 1005–1009 from `eval-dev_confirm_baseline` (30068562 + 30097625) |
| Hardware | 2×B200, `mit_normal_gpu` |
| Dates | 2026-11-22 to 2026-11-24 |

## Results

**Stage 1: which extra information helps** (`dev_hard`, 35 episodes the baseline nearly never solves).

| condition | successes | response tokens / episode |
|---|---|---|
| baseline, run A / run B | 2 / 2 | 225k / 226k |
| contact | 2 | 222k |
| spatial oracle (contact + object boxes) | 7 | 205k |

Telling the model where it touched does not help; object positions do, and only on Long 5 and 8. Long 3, 9 and the Goal tasks stay near 0 under every condition. With 35 episodes the
gain is suggestive, not significant, which is why stage 2 was run.

**Stage 2: fresh initial states, pre-registered.**

| task | baseline | spatial oracle | gained / lost | sign test *p* |
|---|---|---|---|---|
| both (primary) | 6 / 50 | **26 / 50** | 22 / 2 | 4 × 10⁻⁵ |
| Long 8 (two moka pots on the stove) | 4 / 25 | **21 / 25** | 17 / 0 | 2 × 10⁻⁵ |
| Long 5 (book into the caddy's back compartment) | 2 / 25 | 5 / 25 | 5 / 2 | 0.45 |

**Where the gripper comes down** (Long 8, exploratory, not pre-registered): offset of the first descent to ≤ 15 cm from
the centre of the nearest pot's box. Baseline: median 3.8 cm, 0 of 25 within 2 cm, nearly the same offset (3–5 cm
towards +y) in every episode. Oracle: median 0.8 cm, 21 of 25 within 2 cm. The baseline's error is a consistent bias
in where it believes the pot is, not scatter.

On Long 8 the oracle also halves the work: 74k response tokens per episode against 147k, 22 turns against 45.

## How to reproduce

PEAR loads an environment by the class name in `env_class`, which the episode file and the tool config both give.
Its Ray workers and simulator servers import only from the PEAR checkout, so link the package into it once (as
`context_loop.py` is linked into `pear/agent_loop/`):

```bash
ln -s "$PWD/pear_local/spatial_oracle" "$PEAR_DIR/spatial_oracle"
```

Then, from the PEAR checkout (one batch: Long task 8, states 1005–1029):

```bash
O=<this repository>/pear_local/spatial_oracle
EPISODES=$O/episodes/long8_oracle_more.json \
  bash examples/eval/eval_libero.sh actor_rollout_ref.rollout.multi_turn.tool_config_path=$O/configs/tool_config_spatial_oracle.yaml
```

Baseline: `long8_baseline_more.json` with `configs/tool_config.yaml`; contact only: `dev_hard_contact.json` with
`configs/tool_config_contact.yaml`. `check_env.py` checks on CPU that the development states differ from the official
ones; `make_init_states.py` is how they were sampled.

Imports checked against PEAR `d604856` on 2026-12-02; not yet run end to end from this repository. The published runs
used the same code under `engaging/dev/` in Jiapeng's PEAR fork (class `engaging.dev.sensing.LiberoDevOracleEnv`).
**Scoring** (stage 2, the pre-registered test; reads only each episode's success, so it works on unmodified PEAR's
output; Python ≥ 3.8):

```bash
python3 pear_local/spatial_oracle/score.py \
  --oracle   <runs>/eval-long5_oracle_more <runs>/eval-long8_oracle_more \
  --baseline <runs>/eval-dev_confirm_baseline <runs>/eval-long5_baseline_more <runs>/eval-long8_baseline_more
```

On the published runs it prints 6/50 → 26/50, 22 gained / 2 lost, p = 3.6 × 10⁻⁵ (2026-12-02). The secondary numbers
(response tokens, reasoning per turn, where the gripper comes down) were computed by `plot_oracle_more.py` in
Jiapeng's PEAR fork (commit `55f3e08`) from per-turn records that only the fork's agent loop writes; they are not
reproducible from this repository.

## Notes

- Upper bound only: the boxes come from the simulator. A deployable version would need a perception module that
  outputs object positions.
- Long 5 (caddy) improves but not significantly; Long 3 and 9 (drawer, microwave) are not helped. These three are the tasks where
  full-context episodes run out of budget (failure group A in the [README](../README.md#failure-analysis)), so knowing
  object positions does not remove the budget failures that context management targets.
- Fixture boxes are whole cm because the Goal scene's 67 fixture boxes at 0.1 cm exceeded the 4,096-token prompt limit.
