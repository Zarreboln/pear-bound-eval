# Release plan (submission)

Branch `release`, off `main` at `3237fe5`. Goal: one repository with the code of every method on the poster, a README
that says how to run each one, and an experiment index that ties every poster number to its run and commit.

## Steps

- [ ] **Merge** Jiapeng's branches (`window-observations`, `bounded-context-methods`) into `release`: early stop,
  reset and stepped windows, the extra caps, and their experiment pages. Resolve the conflicts in `pear_bound/loop.py`,
  `score_eval.py`, `analyze_run.py` and the README. After the merge, make `CTX_MANAGER` refuse (or ignore, as the
  README says) `CTX_CAP_KEEP` and `CTX_SURVIVE` too, and check that groups B and C work with the manager.
- [ ] **Check** that nothing changed for published runs: the CPU tests of both sides pass (`ctx_probe.py`,
  `ctx_loop_test.py`, `ctx_methods_test.py`, `forgetting_test.py`), and re-scoring the committed runs gives the same
  tables.
- [ ] **README:** one "how to run" table, one row per poster method with its `CTX_*` settings; one setting for the
  PEAR path instead of `~/code/...`; LICENSE (Apache-2.0, as PEAR).
- [ ] **Experiment index** ([experiments/README.md](../experiments/README.md)) filled for every poster number.
- [ ] **Pull request** into `main`, reviewed by both.

## Open questions

- [ ] Self-manage imports `clm_harness` from the Context Language Models code: which repository and commit, so the
  README can say how to install it? — Zining
