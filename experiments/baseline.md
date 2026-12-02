# Experiment: the full-context baseline and why episodes fail

**Question.** How does PEAR do on LIBERO-Long with its full context, and where do the failed episodes spend their tokens?

**Conclusion.** 50% success, close to the paper's 53.2%. Budget failures are almost all placing an object into a closed container (tasks 3, 5, 9), where single rounds reason for tens of thousands of tokens.

## Run 9100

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

Data: [`results/baseline_9100/`](../results/baseline_9100/) (per-episode analysis, goal traces, full eval dump with the
model's reasoning).

## Where the context goes

| reasoning | images | template | observation text | actions |
|---|---|---|---|---|
| 83.0% | 10.5% | 3.5% | 1.9% | 1.2% |

Budget-ended episodes do not take more rounds than episodes that end in the simulator (28.3 vs 28.6 on average).
Instead, they write more per round: 9.1k vs 2.5k tokens per round. In 34 of the 35 budget-ended episodes, at least
one round exceeds 20k reasoning tokens; for example, round 12 of task 9 / initial state 4 alone has 66,754.

Budget-ended episodes by task: task 9: 10/10, task 5: 9/10, task 3: 8/10, tasks 2, 4, 8: 2 each, tasks 1, 6: 1 each.

## Failure analysis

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
| Baseline | [`libero_long_first10.json`](../pear_local/episodes/libero_long_first10.json) | tasks 0–9 × initial states 0–9 (100) | the full-context run above |
| Development | [`ctx_dev.json`](../pear_local/episodes/ctx_dev.json) | 50 | choosing design settings (*k*, *C*) |
| Test | [`ctx_test.json`](../pear_local/episodes/ctx_test.json) | tasks 0–9 × initial states 10–19 (100) | final results only |

The development set contains:

- the 35 episodes of run 9100 that ran out of budget;
- the 15 successful episodes with the most response tokens.

[`make_sets.py`](../pear_local/episodes/make_sets.py) writes both files from run 9100.

The full-context baseline scores 30.0% [18.0, 44.0] on the development set, with a mean peak KV cache of 12.30 GiB.

The development set is selected from one stochastic run, so a re-run of the same setting would likely score higher on
it (regression to the mean). The comparisons below use run 9100 as the reference, so they slightly favor the full
context. Final conclusions come from the test set.
