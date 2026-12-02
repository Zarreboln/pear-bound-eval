**Window forgetting: what may a 32k-to-8k cut forget?** 45 development start states (trials 1000-1009,
LIBERO-Long 0, 1, 2, 4, 6, 7 and Goal 2, 6), each branched from one recorded full-context run at the round where its
context first passes 32k; the recorded rounds are replayed through the simulator, then each condition continues to 96k
response tokens. 3 samples per state for full context, recent rounds, newest observation and newest reasoning; 2 for
the others (900 continuations).
Conditions say what survives the cut next to the fixed prefix (system prompt, task, first observation) and the newest
observation, at most 8000 tokens: recent rounds = the shipped stepped window; newest observation = nothing else;
observations / actions / actions + observations = those parts of the newest earlier rounds; newest / oldest reasoning =
the model's thinking text of the newest / oldest earlier rounds, cut to fill 8000 tokens.
**A.** Success rate (mean over start states of the per-state rate), 95% bootstrap interval over states; dashed line =
full context. **B.** Paired difference in success rate, 95% bootstrap interval; filled = the two primary tests (Holm-corrected sign-flip
permutation p: newest observation − full 0.50, newest reasoning − newest observation 0.14), open = exploratory secondary comparisons
(uncorrected p in the Results). Shaded band = ±15 points, the equivalence margin fixed in the plan. **C.** How each continuation
ended: success; step limit (the episode's 520 simulator steps, failed); token budget (96k response tokens reached);
no action (the model ended a round without a parseable action). **D.** Four start states, conditions in the rows of C: one square per sample,
green = success. Long 2 · 1005 (moka pot onto the stove): the newest-reasoning branches inherit a half-finished
knob-localisation argument and run out of tokens, while the newest-observation branches re-read the scene and succeed.
Long 4 · 1004 (two mugs onto two plates): without old observations the model misreads from the current image whether
the first mug is already placed; full context and observations succeed in every sample.
