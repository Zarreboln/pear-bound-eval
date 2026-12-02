# PEAR-bound: rules for this repository

Shared by the team and by every coding agent working here. Public repository: everything committed is published.
Personal, machine-specific notes go in `CLAUDE.local.md` (not committed).

## What is here

- `pear_local/`: all code. `context_loop.py` is the agent loop PEAR loads (the per-round flow, the record, resume);
  each method is a package next to it: `evict_reasoning/`, `bound_context/` (research options in
  `bound_context/forgetting/`), `early_stop/`, `self_manage/`, and the environments of `spatial_oracle/`. Shared:
  `run/` (eval scripts), `score/`, `episodes/`, `tests/`, `analysis/`.
- `experiments/`: pages only, no code: one page per experiment, indexed in [experiments/README.md](experiments/README.md) with its
  question, settings, runs and code commit. New experiments start from [experiments/TEMPLATE.md](experiments/TEMPLATE.md).
- `results/`: scored summaries of runs.

## Rules

- **PEAR is not edited.** Each method is a package in `pear_local/` behind a `CTX_*` switch that is off by default,
  called from `context_loop.py`.
  With every switch off the prompt equals the official PEAR prompt token for token (`pear_local/tests/ctx_probe.py`).
- **Pinned versions.** PEAR `d604856` (vLLM 0.28.0); checkpoint `mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only` at `63e96d9`.
- **Episode sets.** Choose settings on the development set (`ctx_dev.json`) only; the test set (`ctx_test.json`) is
  for final numbers.
- **Every number names its run and commit** in its experiment page and in the index.
- **Future experiments:** add a row to the index and a page from the template; a new method is a package next to
  `context_loop.py` behind a new `CTX_*` switch, or on an `exp/<name>` branch while it is still exploratory. A new environment is a package in `pear_local/`
  subclassing PEAR's env, named by the tool config's `env_class` (as `pear_local/spatial_oracle/`); code that must edit PEAR itself stays outside this
  repository, and its page says where it is.
