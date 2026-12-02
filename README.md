# PEAR-bound

**Does a reasoning robot policy need all of its thoughts?** PEAR, a 27B reasoning vision-language-action policy, keeps
every round's reasoning in its context: a long LIBERO episode reaches 256k tokens, most of it old reasoning. This
repository adds inference-time context management to PEAR — evicting old reasoning, bounding the context, early stop,
and letting the policy manage its own history — without retraining and without changing PEAR's code, and evaluates it
on LIBERO-Long.

Jiapeng Chen, Zining Liu, Xuan Ly · MIT 6.5940 TinyML and Efficient Deep Learning Computing

## Findings

- **Early stop gives the best trade-off.** Ending an episode after two rounds of ≥ 16k reasoning keeps 56 of 59 test
  successes (not significant, *p* = 0.25) with half the generated tokens and 71% fewer KV reads.
- **Bounding the context saves memory, not success.** The 64k → 16k stepped window and the 32k reset lower peak KV
  memory by 43% and 62% without a significant loss on the test set (−5 and −9 successes, *p* = 0.38 and 0.11); smaller
  windows lose significantly (16k → 4k: −14, *p* = 0.004). The policy re-derives what it forgot, so every window
  generates about twice the tokens.
- **Self-management is the best on hard episodes but does not hold up.** It solves 20 of 50 hard dev episodes (full
  context: 14) and halves peak KV, but on the test set it loses 10 successes (*p* = 0.06) and, with the manager's own
  calls, costs 64% more KV reads. Dropping old reasoning loses up to 48 test successes.
- **Failures come from a lack of spatial ability.** Given object positions, Long task 8 goes from 4 to 21 of 25.

## Results

LIBERO-Long, official PEAR LIBERO-only checkpoint and decoding. Hard dev: 50 episodes chosen for long reasoning;
test: tasks 0–9 × initial states 10–19, used for final numbers only.

| method | settings | success, hard dev (50) | success, test (100) | peak KV, test | KV reads / episode, test |
|---|---|---|---|---|---|
| Full context | – | 14 | 59 | 7.5 GiB | 757 TB |
| Early stop | `CTX_STOP_LONG=16000x2` | 13 | 56 | 4.4 GiB | 217 TB |
| Keep no old reasoning | `CTX_K=0` | 2 | 11 | 3.3 GiB | 479 TB |
| … + progress note | `CTX_K=0 CTX_SUMMARY=1` | 1 | 17 | 4.9 GiB | 1,090 TB |
| Keep the last reasoning | `CTX_K=1` | 10 | 28 | 4.9 GiB | 949 TB |
| … + progress note | `CTX_K=1 CTX_SUMMARY=1` | 14 | 42 | 5.9 GiB | 1,498 TB |
| Reset at 32k | `CTX_CAP=32000 CTX_CAP_KEEP=0` | 17 | 50 | 2.9 GiB | 300 TB |
| Stepped window 64k → 16k | `CTX_CAP=64000 CTX_CAP_KEEP=16000` | 18 | 54 | 4.3 GiB | 598 TB |
| Stepped window 32k → 8k | `CTX_CAP=32000 CTX_CAP_KEEP=8000` | 19 | 49 | 2.8 GiB | 296 TB |
| Stepped window 16k → 4k | `CTX_CAP=16000 CTX_CAP_KEEP=4000` | 16 | 45 | 2.1 GiB | 201 TB |
| Self-manage | `CTX_MANAGER=self` | 20 | 49 | 4.0 GiB | 1,240 TB (with the manager) |

Peak KV and KV reads are means per episode. Every number, its run, job and code commit: [experiments/README.md](experiments/README.md).

## Installation

The extension runs on PEAR at commit `d604856` (vLLM 0.28.0); newer PEAR is not supported.

```bash
git clone https://github.com/mit-han-lab/pear ~/code/pear && git -C ~/code/pear checkout d604856
# install PEAR and its LIBERO environment as PEAR's README describes
git clone https://github.com/Zarreboln/pear-bound-eval ~/code/pear-bound
ln -s ~/code/pear-bound/pear_local ~/code/pear_local
ln -s ~/code/pear_local/context_loop.py ~/code/pear/pear/agent_loop/context_loop.py
```

Set `WORK_DIR` (environments, checkpoint, runs) in [`pear_local/run/env.sh`](pear_local/run/env.sh).

## Usage

Run a method on an episode set, then score it against the full context:

```bash
P=$HOME/code/pear_local
sbatch --gres=gpu:8 --export=ALL,MODEL_FILE=$P/run/qwen3_8_27b_pear_libonly.sh,EPISODES=$P/episodes/ctx_test.json,TAG=test_step32k_8k,CTX_K=-1,CTX_CAP=32000,CTX_CAP_KEEP=8000 \
    $P/run/eval_long.sbatch
python3 pear_local/score/analyze_run.py <run dir> <model dir>
python3 pear_local/score/score_eval.py <run dir> pear_local/episodes/ctx_test.json --ref <full-context run dir>
```

Settings, cluster notes and the scoring output: [docs/usage.md](docs/usage.md).

## Repository layout

```
pear_local/
  context_loop.py      the agent loop PEAR loads; every method is off unless its CTX_* setting is set
  evict_reasoning/     keep the last k rounds' reasoning, progress notes
  bound_context/       sliding cap, reset and stepped windows (forgetting/: research options)
  early_stop/          early stop, per-round reasoning cap
  self_manage/         the policy rewrites its own history
  spatial_oracle/      LIBERO environments that add object boxes (an upper bound)
  run/  score/  episodes/  tests/  analysis/
experiments/           one page per experiment, indexed in experiments/README.md
results/               scored runs
```

With every setting off, the rebuilt prompt equals PEAR's official prompt token for token
([`pear_local/tests/`](pear_local/tests/)).

## Acknowledgements

Built on [PEAR](https://github.com/mit-han-lab/pear) (MIT HAN Lab) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
