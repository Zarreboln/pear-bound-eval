# PEAR-bound: evaluation

Evaluation code and results for **PEAR-bound**, our 6.5940 (TinyML) final project on bounding the context of PEAR
(Qwen3.8-27B) on LIBERO-Long without retraining.

This repository contains:

- the full-context baseline and its failure analysis;
- the development and test episode sets;
- the implementation of the context-management method (`pear_local/context_loop.py`);
- one page per experiment in [`experiments/`](experiments/);
- the scoring script used to compare conditions.

## Status (2026-12-02)

| item | status |
|---|---|
| Full-context baseline | Run 9100 (initial states 0–9): 50% success, 35% ended by the token budget. Test set (initial states 10–19): 54% success, 36% ended by the budget. The paper reports 53.2% / 33%. |
| Failure analysis | Budget failures concentrate on the tasks that place an object into a closed container (tasks 3, 5, 9). The cause is very long reasoning in single rounds. |
| Method | Implemented in `pear_local/context_loop.py`: reasoning eviction with the last *k* rounds kept, per-round outcome summaries, a context cap *C*, the reset and stepped windows (`CTX_CAP_KEEP`), early stop (`CTX_STOP_LONG`), the per-round reasoning cap (`CTX_THINK_CAP`) and self-management (`CTX_MANAGER`). See [Settings](#settings). |
| Development-set runs | *k* ∈ {0, 1} × with / without summaries; reset, stepped windows and *k* = 1 with a reasoning cap, under two budgets; self-management: done. See [experiments/](experiments/README.md). |
| Test-set runs | Full context, *k* ∈ {0, 1} × with / without summaries, self-management, reset and stepped windows: done. See [experiments/README.md](experiments/README.md). |

## Setup

We follow the official PEAR evaluation setting. The released LIBERO-only checkpoint is
`mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only` at revision `63e96d9`. Settings:

- temperature 1.0, top-*p* 0.95, `xhigh` reasoning effort;
- at most 520 simulator steps and 256k tokens per episode;
- two camera views (agent view and wrist) per observation, 256 image tokens each.

Serving uses vLLM 0.28.0 with tensor parallelism 4 (TP4) on 4×H100 per replica. Run 9100 used one replica; all later
runs use 8×H100 per job, i.e., two TP4 replicas. The replica configuration is the same, so results are comparable; only
throughput differs.

The scripts in `pear_local/` assume:

- the PEAR repository at `~/code/pear`;
- this folder at `~/code/pear_local`;
- the environments and runs under `$WORK_DIR` (set in `pear_local/run/env.sh`).

The model files `qwen3_8_27b_pear_libonly.sh` and `qwen3_8_27b_pear_ckpt.sh` are copies of PEAR's
`examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh` with only the checkpoint changed.

## Baseline: full context (run 9100)

LIBERO-Long (`libero_10`), tasks 0–9 × initial states 0–9, 100 episodes. The job ran for 3 h 50 min on 4×H100
(≈15.3 GPU-hours).

| | ours (100 episodes) | PEAR paper (500 episodes) |
|---|---|---|
| Success rate | 50.0% [40.0, 60.0] | 53.2% |
| Ended because the token budget ran out | 35% | 33% |
| Ended at the 520-step limit | 15% | – |
| Peak context per episode (mean / max) | 136,689 / 256,894 tokens | – |
| Peak KV cache per episode (mean / max) | 8.34 / 15.68 GiB | – |

KV cache size per token is 64 KiB: 16 full-attention layers × 4 KV heads × 256 dims × (K, V) × bf16. The other 48
layers are linear attention (Gated DeltaNet), which keeps a fixed-size state per session.

Data: [`results/baseline_9100/`](results/baseline_9100/) (per-episode analysis, goal traces, full eval dump with the
model's reasoning).

### Where the context goes

| reasoning | images | template | observation text | actions |
|---|---|---|---|---|
| 83.0% | 10.5% | 3.5% | 1.9% | 1.2% |

Budget-ended episodes do not take more rounds than episodes that end in the simulator (28.3 vs 28.6 on average).
Instead, they write more per round: 9.1k vs 2.5k tokens per round. In 34 of the 35 budget-ended episodes, at least
one round exceeds 20k reasoning tokens; for example, round 12 of task 9 / initial state 4 alone has 66,754.

Budget-ended episodes by task: task 9: 10/10, task 5: 9/10, task 3: 8/10, tasks 2, 4, 8: 2 each, tasks 1, 6: 1 each.

### Failure analysis

We replay every episode in the simulator (CPU) and evaluate LIBERO's goal predicates after each round. The replay
agrees with the evaluation on all 100 episodes. The 50 failures fall into three groups:

| group | episodes | tasks | what happens |
|---|---|---|---|
| A. cannot place a held object into a closed container | 29 | 9 (microwave), 5 (caddy back compartment), 3 (drawer) | The grasp is stable, but the move into the container is blocked repeatedly. The model then re-derives the scene geometry from pixels at length in every round until the token budget runs out. |
| B. unstable grasp or placement | 19 | 8, 2, 4, 1 | Repeated grasp attempts. These episodes reach the 520-step limit. |
| C. knocks off a completed subgoal | 2 | 6 | A later placement undoes an earlier one. |

Compared with successful episodes, failed ones have a much higher empty-grasp rate (23% vs 4%) and more blocked moves
(49% vs 26% of moves are stopped).

## Episode sets

| set | file | episodes | used for |
|---|---|---|---|
| Baseline | [`libero_long_first10.json`](pear_local/episodes/libero_long_first10.json) | tasks 0–9 × initial states 0–9 (100) | the full-context run above |
| Development | [`ctx_dev.json`](pear_local/episodes/ctx_dev.json) | 50 | choosing design settings (*k*, *C*) |
| Test | [`ctx_test.json`](pear_local/episodes/ctx_test.json) | tasks 0–9 × initial states 10–19 (100) | final results only |

The development set contains:

- the 35 episodes of run 9100 that ran out of budget;
- the 15 successful episodes with the most response tokens.

[`make_sets.py`](pear_local/episodes/make_sets.py) writes both files from run 9100.

The full-context baseline scores 30.0% [18.0, 44.0] on the development set, with a mean peak KV cache of 12.30 GiB.

The development set is selected from one stochastic run, so a re-run of the same setting would likely score higher on
it (regression to the mean). The comparisons below use run 9100 as the reference, so they slightly favor the full
context. Final conclusions come from the test set.

## Method implementation

[`context_loop.py`](pear_local/context_loop.py) subclasses PEAR's agent loop. Before every generation, it rebuilds the
prompt from the message list:

- **Fixed prefix:** the system prompt, the task and the first observation are never evicted.
- **Observations and actions:** kept for every round, with their images.
- **Reasoning:** kept for the last *k* rounds and removed from older ones. A round without its reasoning renders as an
  empty `<think></think>` block, as Qwen's chat template renders past turns.
- **Outcome summary** (optional): the system prompt asks for one line starting with `Progress:` after the thinking and
  before the action. The line is kept when the round's reasoning is removed.
- **Context cap *C*** (optional): if the rebuilt context exceeds *C*, whole rounds are evicted, oldest first. Not used
  in the runs below.

**Budget rule.** The 256k-token budget applies to the context the model sees. For the full context this is identical
to the official rule (it never removes anything). Because evicting reasoning frees budget, each episode also has a
cap of 1M generated tokens.

**Correctness check (CPU).** With nothing evicted, the rebuilt prompt matches the official loop's tokens exactly
(8 rounds of a real episode, 10,181 tokens): [`ctx_probe.py`](pear_local/tests/ctx_probe.py),
[`ctx_loop_test.py`](pear_local/tests/ctx_loop_test.py). An end-to-end run with nothing evicted is still pending.

### Settings

All settings are environment variables read by `context_loop.py`; unset means off, and with every one unset the
prompt is the official one. They fall into three groups that act on different things, so settings from different
groups combine freely. Overlap is only inside group A.

**A. What the model sees.** Applied in order before every generation; the fixed prefix and the newest observation
always stay.

| setting | unit | default | effect |
|---|---|---|---|
| `CTX_K` | rounds | `-1` (keep all) | reasoning is kept for the last *k* rounds; older rounds keep their observation and action only |
| `CTX_SUMMARY` | `0` / `1` | `0` | each round writes a `Progress:` line, kept when its reasoning is removed |
| `CTX_CAP` | tokens | `0` (none) | when the context is longer, whole rounds (reasoning, observation, action) are removed, oldest first, every round |
| `CTX_CAP_KEEP` | tokens | `-1` (sliding) | needs `CTX_CAP`: instead of sliding, a context over `CTX_CAP` is cut once to this many tokens and stays until it passes `CTX_CAP` again; `0` = start afresh from the newest observation (reset) |
| `CTX_SURVIVE` | name | `recent` | needs `CTX_CAP_KEEP`: what a cut keeps — `recent` (whole rounds), `reasoning`, `oldest-reasoning`, `actions`, `observations`, `history` (research option) |
| `CTX_MANAGER` | `self` / `clm` | unset | after every round a manager rewrites the history (`ctx_manager.py`); `CTX_K`, `CTX_SUMMARY` and `CTX_CAP` are then not used. Manager options: `CTX_MGR_BUDGET` (28,672), `CTX_MGR_MAX_TOKENS`, `CTX_MGR_URL`, `CTX_MGR_MODEL`, `CTX_CLM_PATH` |

**B. How long one round may think.**

| setting | unit | default | effect |
|---|---|---|---|
| `CTX_THINK_CAP` | tokens | `0` (none) | a round still reasoning after this many tokens has its reasoning closed and goes on to its action; the episode continues |

**C. When the episode ends.** Each ends the episode with end reason `budget`.

| setting | unit | default | effect |
|---|---|---|---|
| (always on) | tokens | 256k | visible context longer than 256k |
| `CTX_GEN_CAP` | tokens | `1000000` | tokens generated in the episode |
| `CTX_SPEND_CAP` | tokens | `0` (none) | response tokens counted as the official loop counts them (generated and injected, evicted or not) |
| `CTX_STOP_LONG` | `<tokens>x<rounds>` | unset | after that many rounds of at least that many reasoning tokens; the last of them still acts. `score_eval.py --stop-long` applies the same rule offline to a recorded full-context run, with the same result (`ctx_methods_test.py`) |

Note that "cap" means two things: `CTX_CAP` and `CTX_THINK_CAP` shorten what is kept and the episode goes on;
`CTX_GEN_CAP` and `CTX_SPEND_CAP` end the episode.

**Poster methods.**

| method | settings |
|---|---|
| Full context | none |
| Early stop | `CTX_STOP_LONG=16000x2` (poster numbers: offline, `score_eval.py --stop-long 16000x2` on the full-context runs) |
| Keep none / keep last (± summary) | `CTX_K=0` or `CTX_K=1`, optionally `CTX_SUMMARY=1` |
| Reset at 32k | `CTX_CAP=32000 CTX_CAP_KEEP=0` |
| Stepped *C* → *S* | `CTX_CAP=C CTX_CAP_KEEP=S` (64000→16000, 32000→8000, 16000→4000) |
| Self-manage | `CTX_MANAGER=self` |

**Combinations that are refused or ignored.** `CTX_CAP_KEEP` without a larger `CTX_CAP` is an error; `CTX_SURVIVE`
other than `recent` needs `CTX_CAP` and `CTX_CAP_KEEP`; with `CTX_MANAGER`, the group A settings above it are ignored.

Each episode record gets a `ctx` field: the settings, peak context, generated and reasoning tokens per round, and the
context length at every rebuild. [`analyze_run.py`](pear_local/score/analyze_run.py) reads it.

## Results on the test set

| condition | success rate | ended by budget | peak KV cache, mean / max (GiB) | generated tokens per episode | data |
|---|---|---|---|---|---|
| Full context (job 9456) | 54.0% [44, 64] | 36% | 8.19 / 15.68 | 116k | [`results/test_full_9456/`](results/test_full_9456/) |
| *k* = 1, summary | 42.0% [32, 52] | 17% | 5.93 / 15.69 | 350k | [`results/test_k1_summary/`](results/test_k1_summary/) |
| *k* = 1, no summary | 28.0% [19, 37] | 4% | 4.86 / 15.69 | 266k | [`results/test_k1_nosummary/`](results/test_k1_nosummary/) |
| *k* = 0, summary | 17.0% [10, 25] | 9% | 4.93 / 14.03 | 417k | [`results/test_k0_summary/`](results/test_k0_summary/) |
| *k* = 0, no summary | 11.0% [5, 17] | 0% | 3.27 / 7.98 | 241k | [`results/test_k0_nosummary/`](results/test_k0_nosummary/) |
| Self-management | 49.0% [39, 59] | 11% | 4.02 / 15.69 | 475k (PEAR + manager) | [`results/test_self/`](results/test_self/) |

The full-context run took 2 h 21 min on 8×H100 (18.8 GPU-hours). Paired comparisons, efficiency and findings for the
other conditions: [experiments/test_set.md](experiments/test_set.md).

## Next steps

1. **End-to-end correctness check:** run `context_loop.py` with nothing evicted (`CTX_K=-1`) on the development set;
   it should reproduce the full context's ~30%.
2. **Per-round reasoning cap** with a forced action when a round is cut off (part of the method, not implemented yet).
3. **Context cap *C*** (32k, 64k) and the **recent-window baseline** at the same *C* (RQ1, RQ2).
4. **Test set** for the best configuration and the recent window.
5. **Efficiency:** offline measurement of how many recomputed tokens suffix cache reuse could save, and a throughput
   test at maximum concurrency.

## Scoring a run

```bash
python3 pear_local/score/analyze_run.py <run dir> <model dir>     # writes <run>/analysis/episodes.json
python3 pear_local/score/score_eval.py <run dir> pear_local/episodes/ctx_dev.json [--ref <reference run dir>]
```

[`score_eval.py`](pear_local/score/score_eval.py) reports:

- success rate with a 95% bootstrap CI;
- end reasons (success / step limit / budget / parse failure);
- peak context and peak KV cache per episode;
- generated tokens and reasoning tokens per round, with the container tasks reported separately.

With `--ref`, it adds the paired comparison on the shared episodes: episodes gained and lost, the exact McNemar *p*,
and a bootstrap CI of the success difference.

Examples with the data in this repository:

```bash
python3 pear_local/score/score_eval.py results/test_full_9456 pear_local/episodes/ctx_test.json
python3 pear_local/score/score_eval.py results/dev_k1_summary_9455 pear_local/episodes/ctx_dev.json --ref results/baseline_9100
```

## Running an evaluation

Full context (official loop):

```bash
sbatch --gres=gpu:8 \
    --export=ALL,MODEL_FILE=$HOME/code/pear_local/run/qwen3_8_27b_pear_libonly.sh,EPISODES=$HOME/code/pear_local/episodes/ctx_dev.json,TAG=<name> \
    pear_local/run/eval_long.sbatch
```

Managed context: link the loop into PEAR once, then add the settings:

```bash
ln -s ~/code/pear_local/context_loop.py ~/code/pear/pear/agent_loop/context_loop.py
sbatch --gres=gpu:8 \
    --export=ALL,MODEL_FILE=...,EPISODES=...,TAG=<name>,CTX_K=1,CTX_SUMMARY=1[,CTX_CAP=32768] \
    pear_local/run/eval_long.sbatch
```

| variable | meaning |
|---|---|
| `CTX_K` | rounds whose reasoning is kept; `-1` keeps all |
| `CTX_SUMMARY` | `1`: ask for a `Progress:` line each round |
| `CTX_CAP` | context cap in tokens (`0`: none) |
| `CTX_GEN_CAP` | generated tokens per episode (default 1M) |
| `CTX_CAP_KEEP` | with `CTX_CAP`: the cap moves in steps. A context over the cap is cut once to at most this many tokens (`0`: to the newest observation alone) and the cut stays until the cap is passed again. `-1` (default): the cap slides |
| `CTX_SPEND_CAP` | cumulative response tokens per episode, counted as the official loop counts them (generated + observations, evicted or not); the episode ends at this many. `256000` gives every setting the full context's amount of work. `0` (default): off |
| `CTX_THINK_CAP` | reasoning tokens per round: a round still thinking after this many has its reasoning closed and goes on to its answer. `0` (default): no cap |
| `CTX_STOP_LONG` | `<tokens>x<rounds>`, e.g. `16000x2`: the episode ends after that many rounds of at least that many reasoning tokens (the last of them still acts). Empty (default): off |

Notes:

- [`eval_long.sbatch`](pear_local/run/eval_long.sbatch) runs the official `examples/eval/eval_libero.sh`, one TP4 replica
  per 4 GPUs. Add the partition and QoS of your cluster.
- **Run one job per machine.** Each job starts its own Ray cluster, and two jobs on one machine interfere (a job's
  `ray stop` kills the other's Ray).
- The job is submitted with `--requeue`, so a preempted job restarts. The official eval rewrites its output file on
  every start, so [`resume_episodes.py`](pear_local/run/resume_episodes.py) keeps the finished episodes and runs only the
  remaining ones.

## Files

| file | purpose |
|---|---|
| [`pear_local/context_loop.py`](pear_local/context_loop.py) | the method: managed-context agent loop |
| [`pear_local/evict_reasoning/`](pear_local/evict_reasoning/__init__.py) | drop old reasoning: `CTX_K`, `CTX_SUMMARY` |
| [`pear_local/bound_context/`](pear_local/bound_context/__init__.py) | bound the context: sliding cap, reset and stepped windows (`CTX_CAP`, `CTX_CAP_KEEP`) |
| [`pear_local/bound_context/forgetting/`](pear_local/bound_context/forgetting/__init__.py) | research: what a cut keeps (`CTX_SURVIVE`), replaying recorded rounds (`CTX_REPLAY`), window-forgetting scripts |
| [`pear_local/early_stop/`](pear_local/early_stop/__init__.py) | early stop (`CTX_STOP_LONG`) and the reasoning cap (`CTX_THINK_CAP`) |
| [`pear_local/self_manage/`](pear_local/self_manage/__init__.py) | self-management (`CTX_MANAGER`, `ctx_manager.py`) |
| [`pear_local/spatial_oracle/`](pear_local/spatial_oracle/__init__.py) | the spatial-oracle environments, their configs and episode files, and `score.py` |
| [`pear_local/run/ctx_agent_loop.yaml`](pear_local/run/ctx_agent_loop.yaml) | agent-loop config that registers it |
| [`pear_local/tests/ctx_methods_test.py`](pear_local/tests/ctx_methods_test.py) | CPU checks of the budget caps, the reasoning cap and the early stop |
| [`pear_local/tests/ctx_probe.py`](pear_local/tests/ctx_probe.py), [`ctx_loop_test.py`](pear_local/tests/ctx_loop_test.py) | CPU checks of the prompt rebuild against the official tokens |
| [`pear_local/run/eval_long.sbatch`](pear_local/run/eval_long.sbatch) | evaluation job (official eval, episode-level resume, optional managed context) |
| [`pear_local/run/resume_episodes.py`](pear_local/run/resume_episodes.py) | resume: `prepare` (skip finished episodes) and `merge` |
| [`pear_local/score/analyze_run.py`](pear_local/score/analyze_run.py) | per-episode outcome, end reason, rounds and token counts → `analysis/episodes.json` |
| [`pear_local/score/score_eval.py`](pear_local/score/score_eval.py) | scores a run, optionally paired against a reference run |
| [`pear_local/analysis/budget_rounds.py`](pear_local/analysis/budget_rounds.py) | reasoning tokens per round of the budget-ended episodes |
| [`pear_local/analysis/token_timeline.py`](pear_local/analysis/token_timeline.py) | round-by-round token timeline of one episode against the 256k budget |
| [`pear_local/episodes/make_sets.py`](pear_local/episodes/make_sets.py) | writes the development and test sets |
| `pear_local/analysis/render_run.py`, `replay.sh`, `replay_video.py`, `render_videos.sh` | replay episodes into videos (CPU rendering) |
| `pear_local/analysis/trace_goals.py`, `trace_all.sh`, `run_libero_py.sh` | goal-predicate trace after every round (CPU) |
| [`pear_local/analysis/failure_summary.py`](pear_local/analysis/failure_summary.py) | subgoal progress, grasps and stopped moves |
| [`pear_local/analysis/peek_rounds.py`](pear_local/analysis/peek_rounds.py) | prints the action, outcome and reasoning tail of chosen rounds |
| `pear_local/run/build_cpu.sh` | builds the LIBERO and verl environments on a CPU node |
| [`experiments/`](experiments/) | one page per experiment: setup, results, findings, data and logs |
| [`results/`](results/) | the data of every run |

Earlier, smaller runs are also included: `eval_libero_long30.sbatch` (30 episodes with the general PEAR checkpoint)
and `eval_libero40.sbatch`.
