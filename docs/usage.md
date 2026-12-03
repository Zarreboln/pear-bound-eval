# Usage

How to run and score the evaluation, and every setting of the agent loop. Overview: [README](../README.md).

## Setup

We follow the official PEAR evaluation setting. The released LIBERO-only checkpoint is
`mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only` at revision `63e96d9`. Settings:

- temperature 1.0, top-*p* 0.95, `xhigh` reasoning effort;
- at most 520 simulator steps and 256k tokens per episode;
- two camera views (agent view and wrist) per observation, 256 image tokens each.

Serving uses vLLM 0.28.0 with tensor parallelism 4 (TP4) on 4×H100 per replica. Run 9100 used one replica; all later
runs use 8×H100 per job, i.e., two TP4 replicas. The replica configuration is the same, so results are comparable; only
throughput differs.

Paths (set in [`tools/env.sh`](../tools/env.sh)):

- `PEAR_BOUND`: this repository (found from the script's location);
- `PEAR_DIR`: the PEAR checkout, `third_party/pear` by default (the submodule, pinned at `d604856`);
- `WORK_DIR`: the environments, model weights and runs.

PEAR's Ray workers and simulator processes import only from the PEAR checkout. `tools/env.sh` links `pear_bound/` into
it once (`$PEAR_DIR/pear_bound`); the submodule ignores the untracked link. PEAR's files are not changed.

The model files in `configs/` (`qwen3_8_27b_pear_libonly.sh`, the default, and `qwen3_8_27b_pear_ckpt.sh`) are copies
of PEAR's `examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh` with only the checkpoint changed.

## Running a method

```bash
./run.sh <method> <episode file> <run name> [sbatch options]
```

`<method>` is a line of [`methods.txt`](../methods.txt) (`./run.sh list`): its name, its settings and its row in the
README. `full` is PEAR's own loop, unchanged; the other context methods select the loop of `pear_bound/loop.py` with
their `CTX_*` settings, and the spatial-oracle lines select another environment with `TOOL_CONFIG`. A new method or
variant is a new line. `DRY_RUN=1` prints what would be submitted. The run lands in `$WORK_DIR/runs/<run name>_<job id>`
with a `config.json`: the method, its settings, the episode file, the job, the model and the commits of this repository
and of PEAR.

Episode files: `episodes/dev.json` (50 hard development episodes, to choose settings), `episodes/test.json` (100, for
final numbers), `episodes/oracle/` (development initial states, for the spatial oracle).

Notes:

- [`tools/eval_job.sbatch`](../tools/eval_job.sbatch) runs PEAR's `examples/eval/eval_libero.sh`, one TP4 replica per
  4 GPUs. Add the partition and QoS of your cluster as sbatch options.
- **Run one job per machine.** Each job starts its own Ray cluster, and two jobs on one machine interfere (a job's
  `ray stop` kills the other's Ray).
- The job is submitted with `--requeue`, so a preempted job restarts. The official eval rewrites its output file on
  every start, so [`resume_episodes.py`](../tools/resume_episodes.py) keeps the finished episodes and runs only the
  remaining ones.

## Scoring a run

```bash
python score.py <run dir> [--ref <reference run dir>] [--stop-long 16000x2] [--spend-cap TOKENS]
```

[`score.py`](../score.py) prints the run's row of the README table and writes it to `<run>/analysis/summary.md`, in
three steps, each reading only the previous one's output:

1. **extract**: the run's records to `analysis/episodes.json`, one row per episode (success, end reason, and per round
   the reasoning, generated tokens and context). Needs the model's tokenizer (from `config.json`, or `--model`).
2. **success**: success rate with a 95% bootstrap CI, end reasons, tokens per round; with `--ref`, the paired
   comparison on the shared episodes: gained, lost, exact McNemar *p*, CI of the difference.
3. **memory**: per episode, peak KV (peak context × 64 KiB), generated tokens and KV reads while decoding
   (Σ over rounds of g·(p + g/2) tokens × 64 KiB; p = the round's prompt, g = its generated tokens; the 16
   full-attention layers; prefill not counted). Needs the per-round record, which runs before it was added lack.

`--stop-long` scores the run as if early stop had ended it (offline, equal to `CTX_STOP_LONG`); `--spend-cap` scores
it under a smaller budget counted as PEAR counts. Only the episodes of the episode file count (`--episodes`, or the
one in `config.json`). Examples with the data in this repository:

```bash
python score.py results/test_full_9456 --episodes episodes/test.json
python score.py results/dev_k1_summary_9455 --episodes episodes/dev.json --ref results/baseline_9100
```

## Videos of a run

```bash
./videos.sh <run dir> [episode]        # e.g. libero_10_t3_r12; default: every episode
```

It replays the recorded actions in the LIBERO simulator with software rendering ([`tools/sim_env.sh`](../tools/sim_env.sh);
Mesa under `$WORK_DIR/envs/mesa`) and writes `<run>/videos/<episode>_<ok|fail>.mp4`, both cameras. CPU only; episodes
replay in parallel (`JOBS`, default 8), so use a compute node.

## How the loop works

[`pear_bound/loop.py`](../pear_bound/loop.py) subclasses PEAR's agent loop; the methods it applies are in
[`pear_bound/methods.py`](../pear_bound/methods.py). Before every generation, it rebuilds the
prompt from the message list:

- **Fixed prefix:** the system prompt, the task and the first observation are never evicted.
- **Observations and actions:** kept for every round, with their images.
- **Reasoning:** kept for the last *k* rounds and removed from older ones. A round without its reasoning renders as an
  empty `<think></think>` block, as Qwen's chat template renders past turns.
- **Outcome summary** (optional): the system prompt asks for one line starting with `Progress:` after the thinking and
  before the action. The line is kept when the round's reasoning is removed.
- **Context cap *C*** (optional): if the rebuilt context exceeds *C*, whole rounds are evicted, oldest first; with
  `CTX_CAP_KEEP`, the cut is made once to a smaller size (stepped window, reset).

**Budget rule.** The 256k-token budget applies to the context the model sees. For the full context this is identical
to the official rule (it never removes anything). Because evicting reasoning frees budget, each episode also has a
cap of 1M generated tokens.

**Correctness check (CPU).** With nothing evicted, the rebuilt prompt matches the official loop's tokens exactly
(8 rounds of a real episode, 10,181 tokens): [`ctx_probe.py`](../tests/ctx_probe.py),
[`ctx_loop_test.py`](../tests/ctx_loop_test.py).

## Settings

All settings are environment variables, listed in `SETTINGS` of `pear_bound/methods.py`; unset means off, and with every one unset the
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
| `CTX_MANAGER` | `self` / `clm` | unset | after every round a manager rewrites the history (`pear_bound/self_manage.py`, `manager.py`; needs the CLM harness at `CTX_CLM_PATH`); `CTX_K`, `CTX_SUMMARY` and `CTX_CAP` are then not used. Manager options: `CTX_MGR_BUDGET` (28,672), `CTX_MGR_MAX_TOKENS`, `CTX_MGR_URL`, `CTX_MGR_MODEL`, `CTX_CLM_PATH` |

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
| `CTX_STOP_LONG` | `<tokens>x<rounds>` | unset | after that many rounds of at least that many reasoning tokens; the last of them still acts. `score.py --stop-long` applies the same rule offline to a recorded full-context run, with the same result (`ctx_methods_test.py`) |

Note that "cap" means two things: `CTX_CAP` and `CTX_THINK_CAP` shorten what is kept and the episode goes on;
`CTX_GEN_CAP` and `CTX_SPEND_CAP` end the episode.

**Methods of the table.** Every one is a line of [`methods.txt`](../methods.txt).

**Combinations that are refused or ignored.** `CTX_CAP_KEEP` without a larger `CTX_CAP` is an error; `CTX_MANAGER`
with `CTX_CAP_KEEP` or `CTX_THINK_CAP` is an error; with `CTX_MANAGER`, `CTX_K`, `CTX_SUMMARY` and `CTX_CAP` are ignored.

Each episode record gets a `ctx` field: the settings, peak context, generated and reasoning tokens per round, and the
context length at every rebuild. [`score.py`](../score.py) reads it.
