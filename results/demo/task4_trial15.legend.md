**One LIBERO-Long test episode, full context against the stepped window (32k to 8k), each served as it would be deployed.**
Task 4, trial 15 of the test set: "put the white mug on the left plate and put the yellow and white mug on the right
plate". Both runs solve it: full context in 42 rounds, 60.4k generated tokens, context up to 86.9k; the window in 34
rounds, 32.8k generated tokens, context up to 32.7k, 18 rounds evicted.

Each recorded episode was replayed on one engine (2 x B200, tensor parallel 2, the evaluation's engine and KV pool,
node5600-c1, job 31367143) among 31 sessions that replay its own method's test runs (N = 32, 6 min warm-up, 5 s between
rounds), one repeat each. Episode time **24.7 against 9.9 min (2.5x)**; other sessions' decoding 1350 against 2063
tokens/s; KV use 0.61 against 0.18; waiting sessions 0.02 against 0; no preemptions. Shown 30 times faster.

The robot's motion is the recorded actions replayed in the LIBERO simulator on a B200 node (Intel Xeon, the CPU the
evaluation's simulator ran on), where both replays reproduce the recorded episode and succeed (video job 31368386).
Both successes hold after the gripper opens and the arm backs off.

**One episode.** The two runs are separate stochastic runs: part of the 2.5x is the window's run generating fewer tokens
(32.8k against 60.4k), the rest is faster decoding at a bounded context among lighter neighbours. It says nothing about
success rates: on the test set the window solves 49 episodes and full context 59 (Results).
