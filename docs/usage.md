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

The scripts in `pear_local/` assume:

- the PEAR repository at `~/code/pear`;
- this folder at `~/code/pear_local`;
- the environments and runs under `$WORK_DIR` (set in `pear_local/run/env.sh`).

The model files `qwen3_8_27b_pear_libonly.sh` and `qwen3_8_27b_pear_ckpt.sh` are copies of PEAR's
`examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh` with only the checkpoint changed.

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

All settings: [Settings](#settings).

Notes:

- [`eval_long.sbatch`](../pear_local/run/eval_long.sbatch) runs the official `examples/eval/eval_libero.sh`, one TP4 replica
  per 4 GPUs. Add the partition and QoS of your cluster.
- **Run one job per machine.** Each job starts its own Ray cluster, and two jobs on one machine interfere (a job's
  `ray stop` kills the other's Ray).
- The job is submitted with `--requeue`, so a preempted job restarts. The official eval rewrites its output file on
  every start, so [`resume_episodes.py`](../pear_local/run/resume_episodes.py) keeps the finished episodes and runs only the
  remaining ones.

## Scoring a run

```bash
python3 pear_local/score/analyze_run.py <run dir> <model dir>     # writes <run>/analysis/episodes.json
python3 pear_local/score/score_eval.py <run dir> pear_local/episodes/ctx_dev.json [--ref <reference run dir>]
```

[`score_eval.py`](../pear_local/score/score_eval.py) reports:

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

## How the loop works

[`context_loop.py`](../pear_local/context_loop.py) subclasses PEAR's agent loop. Before every generation, it rebuilds the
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
(8 rounds of a real episode, 10,181 tokens): [`ctx_probe.py`](../pear_local/tests/ctx_probe.py),
[`ctx_loop_test.py`](../pear_local/tests/ctx_loop_test.py).

## Settings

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
context length at every rebuild. [`analyze_run.py`](../pear_local/score/analyze_run.py) reads it.
