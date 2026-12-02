# Experiments: index

Every number on the poster, with the run that produced it, the code commit and the settings. One page per experiment;
new experiments start from [TEMPLATE.md](TEMPLATE.md) and get a row in the last table.

Settings are `CTX_*` variables of `pear_local/context_loop.py` (unset = off). Episodes: **dev** = `ctx_dev.json` (50
hard LIBERO-Long episodes), **test** = `ctx_test.json` (tasks 0–9 × initial states 10–19, 100 episodes). Budget for all
rows: 256k tokens of visible context plus 1M generated tokens per episode.

## Pages

[baseline](baseline.md) (full context, failure analysis, episode sets) · [k_and_summary](k_and_summary.md) · [test_set](test_set.md) ·
[bounded_context_two_budgets](bounded_context_two_budgets.md) · [test_stepped_window](test_stepped_window.md) · [early_stop](early_stop.md) ·
[spatial_oracle](spatial_oracle.md) · [window_forgetting](window_forgetting.md) · [window_observations](window_observations.md)

## Poster results

| poster row | settings | dev run (job, commit) | test run (job, commit) | page |
|---|---|---|---|---|
| Full context | `CTX_K=-1` | `dev_full` (30305795, `0a6cae1`) | `test_full` (30427761 + 30427763, `f55e8b4`) | [bounded_context_two_budgets](bounded_context_two_budgets.md), [test_stepped_window](test_stepped_window.md) |
| Early stop | full context, cut offline: `score_eval.py --stop-long 16000x2` (online: `CTX_STOP_LONG=16000x2`) | `dev_full`, cut offline | `test_full`, cut offline | [early_stop](early_stop.md) |
| Keep none | `CTX_K=0` | `dev_k0_nosummary_9452` (9452, –) | `test_k0_nosummary` (–, –) | [k_and_summary](k_and_summary.md), [test_set](test_set.md) |
| Keep none + summary | `CTX_K=0 CTX_SUMMARY=1` | `dev_k0_summary_9453` (9453, –) | `test_k0_summary` (–, –) | same |
| Keep last | `CTX_K=1` | `dev_k1_nosummary_9454` (9454, –) | `test_k1_nosummary` (–, –) | same |
| Keep last + summary | `CTX_K=1 CTX_SUMMARY=1` | `dev_k1_summary_9455` (9455, –) | `test_k1_summary` (–, –) | same |
| Reset at 32k | `CTX_K=-1 CTX_CAP=32000 CTX_CAP_KEEP=0` | `dev_reset32k` (30338447, `f55e8b4`) | `test_reset32k` (30430795 + 30430796, `f55e8b4`) | [bounded_context_two_budgets](bounded_context_two_budgets.md) |
| Stepped 64k → 16k | `CTX_K=-1 CTX_CAP=64000 CTX_CAP_KEEP=16000` | `dev_step64k_16k` (30438892, `f55e8b4`) | `test_step64k_16k` (30438894 + 30438895, `f55e8b4`) | none yet |
| Stepped 32k → 8k | `CTX_K=-1 CTX_CAP=32000 CTX_CAP_KEEP=8000` | `dev_step32k_8k` (30338448, `f55e8b4`) | `test_step32k_8k` (30438841 + 30438842, `f55e8b4`) | [test_stepped_window](test_stepped_window.md) |
| Stepped 16k → 4k | `CTX_K=-1 CTX_CAP=16000 CTX_CAP_KEEP=4000` | `dev_step16k_4k` (30430794, `f55e8b4`) | `test_step16k_4k` (30430799 + 30430800, `f55e8b4`) | none yet |
| Self-manage | `CTX_K=-1 CTX_MANAGER=self` (manager budget 28,672) | `dev_self` (–, –) | `test_self` (–, –) | [test_set](test_set.md) |

Test jobs of Jiapeng's runs are two halves of 50 episodes (initial states 10–14, 15–19) writing into one run.
Zining's test conditions ran mixed in shared jobs and were separated with `split_run.py`.

## Metrics

| metric | definition | computed by |
|---|---|---|
| Success | episodes whose LIBERO goal is reached; 95% bootstrap CI; paired exact McNemar test against full context | `pear_local/score/score_eval.py` |
| Peak KV | peak visible context × 64 KiB per token (16 full-attention layers) | `pear_local/score/score_eval.py` |
| Tokens | generated tokens per episode (self-manage: PEAR + manager) | `pear_local/score/score_eval.py` |
| KV reads | per episode (mean): Σ over rounds of g·(p + g/2) tokens read by the 16 full-attention layers × 64 KiB, in TB; p = prompt, g = generated tokens of the round; prefill not counted | `efficiency_metrics.py` (not yet in this repository) |

## Other poster claims

| claim | source | code / runs |
|---|---|---|
| After a cut, reasoning rises 1.2–7.0× | window mechanism analysis | test window runs against `test_full`; `plot_window_mechanism.py` |
| Quest keeps more attention than a recent window (0.71 vs 0.42 at the same budget) | Quest page-coverage probe | job 31085230 (smoke 31083440) |
| Scene boxes: Long task 8 from 4 to 21 of 25 | [spatial_oracle](spatial_oracle.md) | oracle `eval-long8_oracle_more` (30279796), `eval-long5_oracle_more` (30279798); baselines `eval-long8_baseline_more` (30279797), `eval-long5_baseline_more` (30279799), `eval-dev_confirm_baseline` (30068562 + 30097625); init states at `215df95`; env `LiberoDevSpatialOracleEnv`, a subclass of PEAR's `LiberoEnv` chosen by `env_class` (no PEAR edit); code in [`pear_local/spatial_oracle/`](../pear_local/spatial_oracle/) |

## To fix before submission

- [ ] Commit and job ids of Zining's runs (k rows, self-manage) — "–" above.
- [ ] Self-manage test KV reads (1,240 TB) is not written in any file: add it to its page. (Early stop dev peak KV,
  6.45 GiB, is now in [early_stop](early_stop.md).)
- [x] `dev_full` ran at `0a6cae1`, the other runs at `f55e8b4`: `pear_local/context_loop.py` is byte-identical at the
  two commits (checked 2026-12-02).
- [ ] Pages for the 64k → 16k and 16k → 4k windows (now only in run summaries).
- [ ] `test_self` has 99 episodes, not 100.
- [ ] Two full-context references: the poster uses `dev_full` / `test_full` (2×B200); `k_and_summary` and `test_set`
  compare with runs 9100 / 9456 (8×H100). Say which in each page.
- [ ] Bring `efficiency_metrics.py` (KV reads) into `pear_local/`.

## Future experiments

| experiment | status | where |
|---|---|---|
| *(add a row: name, one-line question, status, page or branch)* | | |
