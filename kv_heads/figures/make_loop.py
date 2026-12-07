"""B1: the self-evolution loop in the FunSearch / AlphaEvolve style: database -> LLM -> evaluator -> database, the
evolved object shown as code, the output (best rule per KV budget) leaving the loop."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": ["Arial", "Helvetica"]})
INK, MUTED, RED, GREY = "#1A1A1A", "#525352", "#A31F34", "#6B6B6B"
fig = plt.figure(figsize=(3.8, 2.4), dpi=300); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 40); ax.set_ylim(0, 24); ax.axis("off")

def box(x, y, w, h, title, sub, ec, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.9", fc="#FFFFFF", ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h * 0.64, title, fontsize=9, weight="bold", color=tc, ha="center", va="center")
    ax.text(x + w / 2, y + h * 0.28, sub, fontsize=7.2, color=MUTED, ha="center", va="center", linespacing=1.15)

def arrow(p, q, label=None, at=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=INK,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))
    if label:
        ax.text(*at, label, fontsize=7.0, color=MUTED, ha="center", va="center")

box(0.5, 15.2, 13.0, 7.0, "Rule database", "rules + scores", GREY)
box(26.5, 15.2, 13.0, 7.0, "Opus 5.5", "writes 6 rules", RED, tc=RED)
box(13.5, 1.2, 13.0, 7.0, "Scorer", "10 episodes\nteacher forcing", GREY)
arrow((13.6, 19.4), (26.4, 19.4), "best rules, scores", at=(20.0, 21.0))
arrow((33.0, 15.1), (24.0, 8.3), None)
arrow((14.6, 8.3), (8.5, 15.1), None)
ax.text(32.4, 10.6, "new rules", fontsize=7.0, color=MUTED, ha="center", va="center")
ax.text(9.2, 10.4, "scores", fontsize=7.0, color=MUTED, ha="center", va="center")
# the evolved object: per cached token, the precision of its K and of its V, or drop (both)
F8, I4, I2, DR = "#A31F34", "#C9677A", "#E3A9B3", "#EEEDEA"
kcol = [F8, I4, I4, DR, F8, I4, DR, I4, F8, DR, I2]
vcol = [F8, I2, I4, DR, I4, I2, DR, I2, F8, DR, I2]
w = 0.95; x0 = 20.6 - len(kcol) * w / 2
for i2, (kc, vc) in enumerate(zip(kcol, vcol)):
    ax.add_patch(plt.Rectangle((x0 + i2 * w, 13.6), 0.8, 1.2, color=kc, ec="#BDBDBD", lw=0.3))
    ax.add_patch(plt.Rectangle((x0 + i2 * w, 12.2), 0.8, 1.2, color=vc, ec="#BDBDBD", lw=0.3))
ax.text(x0 - 0.4, 14.2, "K", fontsize=6.8, weight="bold", color=INK, ha="right", va="center")
ax.text(x0 - 0.4, 12.8, "V", fontsize=6.8, weight="bold", color=INK, ha="right", va="center")
ax.text(20.3, 11.0, "each token: K and V (may differ)\nfp8 · int4 · int2 · drop", fontsize=6.4, color=INK,
        ha="center", va="center", linespacing=1.2)
ax.text(20.0, 8.9, "×6 rounds", fontsize=8.5, weight="bold", color=RED, ha="center", va="center")
ax.add_patch(FancyArrowPatch((4.0, 15.1), (4.0, 5.2), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=RED, shrinkA=1, shrinkB=1))
ax.text(4.0, 3.8, "best rule:\ntop score\nat ≤ 45% KV", fontsize=7.2, color=RED, weight="bold", ha="center", va="center", linespacing=1.15)
# what the scorer measures and what "best" means (bottom right, beside the scorer)
for yy, k, v in ((7.4, "score", "Δ log p of the executed\nactions vs. full bf16 cache"),
                 (3.9, "cost", "KV kept vs. full fp8"),
                 (1.6, "goal", "higher score at every cost")):
    ax.text(27.6, yy, k, fontsize=6.6, weight="bold", color=INK, ha="left", va="top")
    ax.text(31.2, yy, v, fontsize=6.6, color=INK, ha="left", va="top", linespacing=1.15)
fig.savefig(HERE / "Q1_loop.png", facecolor="white", bbox_inches="tight", pad_inches=0.02)
print("ok")
