**One LIBERO-Long task-8 episode ("put both moka pots on the stove"), full context against the same policy told
where the objects are.** Development initial state, trial 1025 (stage 2 of [spatial_oracle](../../experiments/spatial_oracle.md),
states 1005–1029; not LIBERO's evaluation trials 0–49 and not the dev / test sets). Runs `eval-long8_baseline_more`
(job 30279797) and `eval-long8_oracle_more` (job 30279796), 256k response budget, PEAR's official rule.

- **Full context:** fails (step limit), 47 rounds, 202k generated tokens (reasoning and answers). It grasps the first
  pot and carries it over, but sets it down on the stove's edge (steps 110–112, the only steps where a "pot on the
  stove" predicate holds), where it tips over by step 122; the remaining 35 rounds try to recover it, and the episode
  ends with no pot on the stove. The early-stop rule ([early_stop](../../experiments/early_stop.md): end after the second
  round with ≥ 16k reasoning tokens) would end it after round 38.
- **+ object positions:** each observation also lists the axis-aligned boxes of every object in the arm's frame
  (privileged simulator state: a diagnostic, not a deployable method). Succeeds in 16 rounds, 13k generated tokens.

Shown 60 times faster (the speed of every GIF here). The clocks are the recorded call times of each run, minutes from
the episode's first observation: 52.4 against 3.6 min. They were measured under each run's own load (20 and 25 episodes
in the two runs), **not under equal load**, so the time difference is not a serving comparison; the point of this pair is the
outcome and the tokens. Each side shows the round, the subgoals done (the two "pot on the stove" predicates, evaluated
after every step; the stove being on holds from the start and is left out), the tokens generated so far and the clock;
the plot gives the native steps executed against minutes. The robot's motion is the recorded native actions replayed in
the LIBERO simulator (CPU rendering), and both replays reproduce the recorded outcome. Made by `gif60.py --pair l8r1025`
(kept outside this repository with the replay scripts).

**One episode, one task.** This trial is one of the 17 of the 25 stage-2 states that the boxes turned from failure into
success (none went the other way; 4 to 21, pre-registered sign test p = 2 × 10⁻⁵); it was picked for a long baseline
failure (231k response tokens) and a short boxes success. Across those states the baseline's first descent lands a
median 3.8 cm from the pot, nearly always towards +y. The result holds for this task: on Long 5 the gain is not
significant, and Long 3 and 9 are not helped (spatial_oracle.md).
