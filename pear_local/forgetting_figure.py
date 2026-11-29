"""Figure of the window-forgetting results, from forgetting_analyze.py's output and the run dumps.

    python forgetting_figure.py <results.json> <folder with runs/> <out stem, e.g. experiments/figures/window_forgetting>
"""
import json
import random
import sys
from collections import Counter

import matplotlib.pyplot as plt
import research_style as rs

results, folder, stem = sys.argv[1:4]
R = json.load(open(results))
rs.apply()
C = rs.C
MODES = ["full", "recent", "none", "observations", "history", "actions", "oldest-reasoning", "reasoning"]
NAME = {"full": "full context", "recent": "recent rounds", "none": "newest observation", "observations": "observations",
        "history": "actions + observations", "actions": "actions", "oldest-reasoning": "oldest reasoning",
        "reasoning": "newest reasoning"}
COLOUR = {"full": C["oracle"], "recent": C["ours"], "none": C["control"], "reasoning": C["highlight"]}
colour = lambda m: COLOUR.get(m, C["variant"])
per_state = R["per_state"]
states = list(per_state["full"])

fig, rects = rs.rows_page([[("A", rs.flex(1, ml=34)), ("B", rs.flex(1.1, ml=34))],
                           [("C", rs.flex(1.3, ml=34)), ("D", rs.flex(0.8, ml=4))]], row_h=62)

# A: success rate per condition with a bootstrap interval over start states
ax = fig.add_axes(rects["A"]); rs.letter(ax, "A")
rng = random.Random(0)
for i, m in enumerate(MODES):
    v = [per_state[m][s] for s in states]
    boot = sorted(sum(v[rng.randrange(len(v))] for _ in v) / len(v) for _ in range(5000))
    r = sum(v) / len(v)
    ax.plot([100 * boot[124], 100 * boot[4874]], [i, i], color=colour(m), lw=1.6, solid_capstyle="round")
    ax.plot(100 * r, i, "o", color=colour(m), ms=5)
ax.axvline(100 * R["outcomes"]["full"]["rate"], color=C["oracle"], lw=0.6, ls=(0, (2, 2)))
ax.set_yticks(range(len(MODES)), [NAME[m] for m in MODES], fontsize=8); ax.invert_yaxis()
ax.set_xlim(25, 80); ax.set_xlabel("success (%)"); ax.set_title("Success after the cut", loc="left")

# B: paired differences, primary (filled) and selected secondary (open)
ax = fig.add_axes(rects["B"]); rs.letter(ax, "B")
rows = [(r, True) for r in R["primary"]] + [(r, False) for r in R["secondary"] if (r["a"], r["b"]) in
        {("recent", "full"), ("observations", "full"), ("reasoning", "full"), ("history", "reasoning"),
         ("reasoning", "oldest-reasoning")}]
ax.axvspan(-15, 15, color=C["paper2"], lw=0)
ax.axvline(0, color=C["soft"], lw=0.6)
for i, (r, primary) in enumerate(rows):
    c = colour(r["a"])
    ax.plot([100 * r["ci"][0], 100 * r["ci"][1]], [i, i], color=c, lw=1.6, solid_capstyle="round")
    ax.plot(100 * r["diff"], i, "o", ms=5, color=c, mfc=c if primary else "white", mew=1.2)
ax.set_yticks(range(len(rows)), [f"{NAME[r['a']]}\n− {NAME[r['b']]}" for r, _ in rows], fontsize=7)
ax.invert_yaxis()
ax.set_xlim(-30, 30); ax.set_xlabel("difference (points)"); ax.set_title("Paired by start state", loc="left")

# C: how each continuation ended
ax = fig.add_axes(rects["C"]); rs.letter(ax, "C")
ends = {}
for m in MODES:
    c = Counter()
    for line in open(f"{folder}/runs/{m}/val_dumps/eval_0.jsonl"):
        d = json.loads(line)
        e, end = d["extra_fields"]["episode"], d["extra_fields"]["episode_stats"]["end_reason"]
        c["success" if e["success"] else {"env": "step limit", "budget": "token budget", "parse": "no action"}[end]] += 1
    ends[m] = c
KINDS = [("success", C["oracle"]), ("step limit", C["variant"]), ("token budget", C["control"]),
         ("no action", C["highlight"])]
for i, m in enumerate(MODES):
    n, x = sum(ends[m].values()), 0
    for k, c in KINDS:
        w = 100 * ends[m][k] / n
        ax.barh(i, w, left=x, color=c, height=0.7, lw=0)
        x += w
ax.set_yticks(range(len(MODES)), [NAME[m] for m in MODES], fontsize=8)
ax.set_ylim(len(MODES) - 0.5, -0.5)
ax.set_xlim(0, 100); ax.set_xlabel("continuations (%)"); ax.set_title("How continuations ended", loc="left")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in KINDS], labels=[k for k, _ in KINDS],
          ncol=4, loc="lower left", bbox_to_anchor=(0, 1.08), frameon=False, fontsize=7, handlelength=0.8,
          columnspacing=0.8, handletextpad=0.3)

# D: example start states, successes per condition
ax = fig.add_axes(rects["D"]); rs.letter(ax, "D")
EX = ["libero_10/2/1005", "libero_10/4/1004", "libero_10/6/1002", "libero_10/7/1002"]
LABEL = {"libero_10/2/1005": "Long 2 · 1005", "libero_10/4/1004": "Long 4 · 1004",
         "libero_10/6/1002": "Long 6 · 1002", "libero_10/7/1002": "Long 7 · 1002"}
samples = {m: R["outcomes"][m]["samples"] for m in MODES}
for j, s in enumerate(EX):
    for i, m in enumerate(MODES):
        k = round(per_state[m][s] * samples[m])
        for t in range(samples[m]):
            ax.plot(j + (t - (samples[m] - 1) / 2) * 0.2, i, "s", ms=5.5, mew=0,
                    color=C["oracle"] if t < k else C["fill_control"])
ax.set_yticks([])
ax.set_xticks(range(len(EX)), [LABEL[s].replace(" · ", "\n") for s in EX], fontsize=8)
ax.set_ylim(len(MODES) - 0.5, -0.5); ax.set_xlim(-0.5, len(EX) - 0.5)
ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
ax.set_title("Example start states", loc="left")

o = R["outcomes"]
legend = f"""**Window forgetting: what may a 32k-to-8k cut forget?** 45 development start states (trials 1000-1009,
LIBERO-Long 0, 1, 2, 4, 6, 7 and Goal 2, 6), each branched from one recorded full-context run at the round where its
context first passes 32k; the recorded rounds are replayed through the simulator, then each condition continues to 96k
response tokens. 3 samples per state for full context, recent rounds, newest observation and newest reasoning; 2 for
the others ({sum(v['episodes'] for v in o.values())} continuations).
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
"""
rs.save(fig, stem, legend=legend)
print("saved", stem)
