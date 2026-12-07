# LeanVLA: Trimming the Context and the KV Cache of Reasoning VLAs

Jiapeng Chen, Zining Liu, Xuan Ly · MIT 6.5940 TinyML and Efficient Deep Learning Computing

PEAR, a 27B reasoning vision-language-action policy, keeps every round's reasoning in its context: a long LIBERO
episode reaches 256k tokens, most of it old reasoning. A long context costs twice. It ends episodes (most failures run
out of the token budget), and every decoded token reads the whole KV cache, so decoding is bound by memory bandwidth.
We reduce it at two levels, without retraining PEAR:

- **A · Context management: what goes into the context.** Evicting old reasoning, bounding the context or letting PEAR
  manage its own history lowers the peak KV cache by up to 62%, but the policy forgets what it had worked out and
  re-derives it: after a cut its reasoning grows 1.2–7.0×, and these methods generate 1.6–3.6× the tokens of the full
  context.
- **B · KV cache eviction: how what was read is stored.** Cache rules, written by an LLM in a self-evolution loop, set the
  precision of every token's K and V per layer and KV head (fp8, int4, int2 or drop). They are scored by how well the
  probability of each executed action token matches the full cache. The rules learned to keep the actions and arm states in fp8,
  the plan, the start and end of each reasoning run and the recent tokens in int4 or int2, old content only in the KV
  heads that read it, and to drop the rest. On held-out episodes the round-6 rule keeps 31% of
  the KV cache and changes the action log-probability by −0.035, where keeping the last 2 rounds (38%) changes it by
  −0.35 and StreamingLLM (47%) by −0.79.

![Poster](docs/poster.png)

## Demos

**A · Context management.** One test episode (task 4, trial 15), full context against the stepped window (32k → 8k).
These are two separate sampled runs from the same initial state, so the trajectories differ. Both succeed; the
window finishes in 9.9 min against 24.7 min. Shown 30× faster.
Details on the [`release`](https://github.com/Zarreboln/pear-bound-eval/tree/release) branch.

![Full context against the stepped window on one test episode](docs/context_demo.gif)

**B · KV cache eviction.** One search episode replayed step by step under the full cache, two baselines and the best cache rule of each
evolution round: the robot, each rule's score round by round, and what each rule keeps in the cache. The curves and
bars are this example episode; every number is a mean over the 10 search episodes. Click for the video
([mp4](docs/kv_evolution_demo.mp4)); details on the
[`kv-eviction`](https://github.com/Zarreboln/pear-bound-eval/tree/kv-eviction) branch.

[![KV cache rules, rounds 1-6, on one example episode](docs/kv_evolution_demo.gif)](docs/kv_evolution_demo.mp4)

## Index

| part | branch | what is there |
|---|---|---|
| A · Context management | [`release`](https://github.com/Zarreboln/pear-bound-eval/tree/release) | the method code, `run.sh` for every condition, the results table and a demo video |
| A · Context management | [`evaluation`](https://github.com/Zarreboln/pear-bound-eval/tree/evaluation) | per-experiment pages and logs of the context-management runs (development and test sets) |
| A · Context management | [`fp8-kv-cache`](https://github.com/Zarreboln/pear-bound-eval/tree/fp8-kv-cache) | the full-context run with an FP8 KV cache on the development set |
| B · KV cache eviction | [`kv-eviction`](https://github.com/Zarreboln/pear-bound-eval/tree/kv-eviction) | the self-evolved KV cache rules: scorer, evolution loop, all 36 rules, Opus's notes and sessions per round, scores, held-out and test results, and a video |
