# PEAR-bound

**Does a reasoning robot policy need all of its thoughts?** PEAR, a 27B reasoning vision-language-action policy, keeps
every round's reasoning in its context: a long LIBERO episode reaches 256k tokens, most of it old reasoning. This
repository adds inference-time context management to PEAR — evicting old reasoning, bounding the context, early stop,
and letting the policy manage its own history — without retraining and without changing PEAR's code, and evaluates it
on LIBERO-Long.

Jiapeng Chen, Zining Liu, Xuan Ly · MIT 6.5940 TinyML and Efficient Deep Learning Computing

## Findings

- **Stopping early beats remembering less.** Ending episodes stuck in long reasoning keeps nearly every success and
  cuts KV reads by 71%.
- **Bounded context saves memory, not success.** A reset or a large stepped window cuts peak KV by up to 62% at no
  significant cost, but the policy re-derives what it forgot and generates twice the tokens.
- **Self-management helps on hard episodes only.** It solves the most hard episodes, but does not hold up on the test
  set and costs more compute.
- **The bottleneck is spatial, not memory.** Given object positions, PEAR's failures on a long task drop from 21 of 25
  to 4.

## Results

LIBERO-Long, official PEAR LIBERO-only checkpoint and decoding. Hard dev: 50 episodes chosen for long reasoning;
test: tasks 0–9 × initial states 10–19, used for final numbers only.

| method | `./run.sh` name | success, hard dev (50) | success, test (100) | peak KV, test | KV reads / episode, test |
|---|---|---|---|---|---|
| Full context | `full` | 14 | 59 | 7.5 GiB | 757 TB |
| Early stop | `early_stop` | 13 | 56 | 4.4 GiB | 217 TB |
| Keep no old reasoning | `evict_k0` | 2 | 11 | 3.3 GiB | 479 TB |
| … + progress note | `evict_k0_note` | 1 | 17 | 4.9 GiB | 1,090 TB |
| Keep the last reasoning | `evict_k1` | 10 | 28 | 4.9 GiB | 949 TB |
| … + progress note | `evict_k1_note` | 14 | 42 | 5.9 GiB | 1,498 TB |
| Reset at 32k | `reset_32k` | 17 | 50 | 2.9 GiB | 300 TB |
| Stepped window 64k → 16k | `step_64k_16k` | 18 | 54 | 4.3 GiB | 598 TB |
| Stepped window 32k → 8k | `step_32k_8k` | 19 | 49 | 2.8 GiB | 296 TB |
| Stepped window 16k → 4k | `step_16k_4k` | 16 | 45 | 2.1 GiB | 201 TB |
| Self-manage | `self_manage` | 20 | 49 | 4.0 GiB | 1,240 TB (with the manager) |

Each row is one line of [`methods.txt`](methods.txt) (its settings) and one `./run.sh <name>` run;
[`score.py`](score.py) prints the row's numbers. The early-stop row is scored on the full-context run
(`score.py <full run> --stop-long 16000x2`), which equals running `early_stop` (checked in `tests/`). Peak KV
and KV reads are means per episode. Every number, its run, job and code commit: [experiments/README.md](experiments/README.md).

## Installation

PEAR is a submodule pinned at commit `d604856` (vLLM 0.28.0); this extension does not edit it.

```bash
git clone --recursive https://github.com/Zarreboln/pear-bound-eval pear-bound
cd pear-bound/third_party/pear   # install PEAR and its LIBERO environment as PEAR's README describes
```

Set `WORK_DIR` (environments, model weights, runs) in [`tools/env.sh`](tools/env.sh).

## Usage

Reproduce a row of the table: run its method, then score the run.

```bash
./run.sh list                                                       # the methods (methods.txt)
./run.sh full       episodes/test.json test_full       --gres=gpu:8
./run.sh early_stop episodes/test.json test_early_stop --gres=gpu:8
python score.py <runs>/test_early_stop_<job> --ref <runs>/test_full_<job>   # the row's numbers
./videos.sh <runs>/test_early_stop_<job>                            # optional: the episodes as videos (CPU)
```

Settings, the scoring output and cluster notes: [docs/usage.md](docs/usage.md).

## Repository layout

```
methods.txt      every method of the table: its name, its settings, its README row
run.sh           run one method on an episode file (a Slurm job)
score.py         a run -> its row of the table: success, peak KV, KV reads; --ref for the paired comparison
videos.sh        a run's episodes as videos
pear_bound/      the code PEAR loads
  loop.py          the agent loop: each round, rebuild the prompt and apply the method
  methods.py       the context methods and their settings: evict reasoning, window, early stop, reasoning cap
  self_manage.py   self-management (manager.py: the manager; needs the CLM harness)
  spatial_oracle.py  LIBERO environments that add contacts and object positions
configs/         PEAR's model files, the agent-loop file, the spatial oracle's tool configs and initial states
episodes/        dev.json (50 hard development episodes), test.json (100), oracle/
tools/           what run.sh and videos.sh call: the Slurm job, paths, resume, video replay
tests/           with every method off, the prompt equals PEAR's token for token
studies/         scripts behind single experiment pages (rule search, prefix reuse, failure analysis, oracle test)
experiments/     one page per experiment, indexed in experiments/README.md
results/         scored runs
third_party/pear PEAR, pinned
```

## Acknowledgements

Built on [PEAR](https://github.com/mit-han-lab/pear) (MIT HAN Lab) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
