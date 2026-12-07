"""KV row of the poster, v3: shorter row (2.4 in), legends outside the axes, the strips in two columns.
    python3 poster_kv/make_figs3.py"""
import glob, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import render_evo_video as RV                                   # noqa: E402
RV.SEG_COLOR.update({0: "#4A4A4A", 1: "#1F4E79", 2: "#9A9A9A", 3: "#A31F34", 4: "#1F4E79", 5: "#4A4A4A"})
RV.DROPPED[:] = np.array([0xEE, 0xED, 0xEA]) / 255; RV.SURF[:] = 1.0
plt.rcParams.update({"font.family": ["Arial", "Helvetica"], "font.size": 9})
INK, MUTED, RED, BLUE = "#1A1A1A", "#525352", "#A31F34", "#1F4E79"
ROUND_C = ["#E3A9B3", "#C9677A", "#A31F34", "#5E0F1C", "#8F2D45", "#6E1F35", "#4E1426", "#2E0A16"]
ROUND_T = ["#B4566A", "#A6475A", "#A31F34", "#5E0F1C", "#8F2D45", "#6E1F35", "#4E1426", "#2E0A16"]
H = 2.4; DPI = 300
TINT = "#FFFFFF"
NR = int(sys.argv[1]) if len(sys.argv) > 1 else 4                # evolution rounds to show
from matplotlib.colors import LinearSegmentedColormap as _LSC, to_hex as _hex
_g = _LSC.from_list("rounds", ["#EBB3BD", "#C9677A", "#A31F34", "#3A0A12"])
ROUND_C = [_hex(_g(i / max(1, NR - 1))) for i in range(NR)] + ["#3A0A12"] * 8          # light -> dark by round
ROUND_T = [_hex(_g(0.25 + 0.75 * i / max(1, NR - 1))) for i in range(NR)] + ["#3A0A12"] * 8   # readable as text
S = ROOT / "scores_all"
PENDING = set()   # rounds 2 and 5 re-scored (monotone) on 2026-12-06
summ = {Path(f).stem: json.load(open(f))["summary"] for f in glob.glob(str(S / "*.json")) if Path(f).stem not in PENDING}

# ---- K: loop ----
fig = plt.figure(figsize=(3.0, H), dpi=DPI); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 30); ax.set_ylim(0, 24); ax.axis("off")
def box(x, y, w, h, title, sub, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc="#F7F7F7", ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.5, color=MUTED)
box(0.6, 9.5, 11.5, 6.5, "Opus 5.5", "writes 6 rules", RED)
box(17.9, 9.5, 11.5, 6.5, "Scorer", "10 episodes", "#6B6B6B")
ax.add_patch(FancyArrowPatch((8.5, 16.6), (21.5, 16.6), connectionstyle="arc3,rad=-0.45", arrowstyle="-|>", mutation_scale=10, lw=1.2, color=MUTED))
ax.add_patch(FancyArrowPatch((21.5, 8.9), (8.5, 8.9), connectionstyle="arc3,rad=-0.45", arrowstyle="-|>", mutation_scale=10, lw=1.2, color=MUTED))
ax.text(15, 22.3, "rules", ha="center", fontsize=8, color=MUTED)
ax.text(15, 2.6, "Δ log p, KV kept", ha="center", fontsize=8, color=MUTED)
ax.text(15, 12.75, "×8", ha="center", va="center", fontsize=10, weight="bold", color=RED)
fig.savefig(HERE / "Q1_loop_simple_unused.png", facecolor=TINT)   # B1 now comes from make_loop.py; plt.close(fig)

# ---- L: frontier, broken y axis (the rules crowd near 0; the baselines sit far below), legend outside ----
fig = plt.figure(figsize=(3.35, H), dpi=DPI); fig.patch.set_facecolor(TINT)
axt = fig.add_axes([0.17, 0.42, 0.80, 0.54]); axb = fig.add_axes([0.17, 0.15, 0.80, 0.22])
TOP, BOT = (-0.135, 0.02), (-1.0, -0.24)
best = []
for ax in (axt, axb):
    for sp in ax.spines.values():
        sp.set_color(INK); sp.set_linewidth(0.8)
    ax.tick_params(colors=INK, length=2.5, width=0.6, labelsize=8, direction="out"); ax.grid(True, color="#EEEEEE", lw=0.7); ax.set_axisbelow(True)
    ax.axhline(0, color="#9A9A9A", lw=0.8, ls=(0, (4, 3)))
    kv = [summ[b] for b in ("kvwin1", "kvwin2", "kvwin3")]
    ax.plot([100 * v["mean_frac"] for v in kv], [v["act_dlogp_round"] for v in kv], "-s", color="#8A8A8A", ms=4, lw=1)
    v = summ["streamingllm"]; ax.plot(100 * v["mean_frac"], v["act_dlogp_round"], "D", color="#3A3A3A", ms=4)
    v = summ["fp8_full"]; ax.plot(100, v["act_dlogp_round"], "s", color=INK, ms=4)
    pts = []
    for k in range(1, NR + 1):
        rs = {n: x for n, x in summ.items() if n.startswith(f"s{k}_")}
        if not rs:
            continue
        ax.scatter([100 * x["mean_frac"] for x in rs.values()], [x["act_dlogp_round"] for x in rs.values()], s=9,
                   color=ROUND_C[k - 1], ec="white", lw=0.3, zorder=4)
        ok = {n: x for n, x in rs.items() if x["mean_frac"] <= 0.45}
        if ok:
            b = max(ok, key=lambda n: ok[n]["act_dlogp_round"]); pts.append((100 * ok[b]["mean_frac"], ok[b]["act_dlogp_round"], k))
    for i2, (x, y, k) in enumerate(pts):
        ax.scatter(x, y, marker="*", s=90, color=ROUND_C[k - 1], ec=INK, lw=0.5, zorder=6)
        if i2:
            ax.annotate("", xy=(x, y), xytext=pts[i2 - 1][:2], arrowprops=dict(arrowstyle="->", color=INK, lw=0.6), zorder=5)
    ax.set_xlim(20, 103)
    best = pts
axt.set_ylim(*TOP); axb.set_ylim(*BOT)
axt.set_yticks([0, -0.05, -0.1]); axb.set_yticks([-0.5, -1.0])
axt.spines["bottom"].set_visible(False); axt.tick_params(labelbottom=False, bottom=False); axb.spines["top"].set_visible(False)
for ax, y in ((axt, 0.0), (axb, 1.0)):                    # the break marks
    kw = dict(transform=ax.transAxes, color=INK, clip_on=False, lw=0.8)
    ax.plot([-0.02, 0.02], [y - 0.03, y + 0.03], **kw); ax.plot([0.98, 1.02], [y - 0.03, y + 0.03], **kw)
axb.set_xlabel("KV kept (%)", fontsize=8.5, color=INK, labelpad=1)
fig.text(0.0, 0.55, "Δ log p (action)", rotation=90, fontsize=8.5, color=INK, va="center")
h = [Line2D([], [], color="#9A9A9A", ls=(0, (4, 3)), lw=0.8, label="full context"),
     Line2D([], [], color="#8A8A8A", marker="s", ms=4, lw=1, label="last 1 / 2 / 3 rounds"),
     Line2D([], [], color="#3A3A3A", marker="D", ms=4, lw=0, label="StreamingLLM 16k"),
     Line2D([], [], color=INK, marker="s", ms=4, lw=0, label="all KV fp8")]
from matplotlib.legend_handler import HandlerTuple
rt = tuple(Line2D([], [], color=ROUND_C[k - 1], marker="o", ms=3.5, lw=0) for k in range(1, NR + 1))
h += [rt]
h += [Line2D([], [], color="#BDBDBD", marker="*", ms=8, mec=INK, mew=0.5, lw=0, label="best ≤ 45% KV")]
labs = [x.get_label() for x in h if not isinstance(x, tuple)]; labs.insert(4, f"rules, round 1 → {NR}")
axt.legend(handles=h, labels=labs, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="lower right", ncol=2, frameon=True, framealpha=1, edgecolor="none", fontsize=6.3, handletextpad=0.3,
           labelspacing=0.3, columnspacing=0.8, borderpad=0.3, handlelength=1.6)       # inside, in the empty lower right
fig.savefig(HERE / "Q2_frontier.png", facecolor=TINT, bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---- M: lift, smaller ----
LIFT = np.array([[10, 14, 1.1, 3.2, 126], [5, 6, 0.5, 1.0, 33], [4, 4, 0.3, 0.6, 16], [4, 2.4, 0.2, 0.4, 10], [2.3, 1.2, 0.1, 0.2, 5.5]])
fig = plt.figure(figsize=(2.15, H), dpi=DPI); ax = fig.add_axes([0.25, 0.17, 0.74, 0.8])
cmap = LinearSegmentedColormap.from_list("lift", ["#FFFFFF", "#F2DADE", "#D98A97", "#A31F34", "#5E0F1C"])
ax.imshow(LIFT, cmap=cmap, norm=LogNorm(0.1, 130), aspect="auto")
for i in range(5):
    for j in range(5):
        v = LIFT[i, j]; ax.text(j, i, f"{v:g}×", ha="center", va="center", fontsize=6.6, color="white" if v >= 10 else INK)
ax.set_xticks(range(5)); ax.set_xticklabels(["sys.", "arm", "img.", "reas.", "act."], fontsize=7, color=MUTED)
ax.set_yticks(range(5)); ax.set_yticklabels(["now", "1 back", "2 back", "3–5", "6+"], fontsize=7, color=MUTED)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_color(INK); sp.set_linewidth(0.8)
ax.set_xticks(np.arange(-0.5, 5), minor=True); ax.set_yticks(np.arange(-0.5, 5), minor=True)
ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
fig.savefig(HERE / "Q3_lift.png", facecolor=TINT, bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---- N: attention + strips in two columns ----
RECIPE = {1: "14 reasoning heads keep old reasoning (int2)",
          2: "plan + last round + run ends, all int2",
          3: "run ends int4 + old images in image heads",
          4: "last 6k tokens int4 + plan + run ends",
          5: "last 4 rounds int4 + current round int4",
          6: "last 4 rounds int4 + attention-picked old reasoning + long runs keep first 256 / last 4k", 7: "", 8: ""}
EX = "t1_r0"                                                    # the example episode (bars); numbers are 10-ep. means
A = torch.load(ROOT / f"attn/{EX}__identity_bf16.attn.pt"); att = A["attn"].float()[:, -1].mean(0).numpy()
km = torch.load(ROOT / "video/keepmap_6rounds_v2_t1_r0.pt"); seg = km["seg"].long().numpy(); T = len(seg)
km["rules"].update(torch.load(ROOT / "video/keepmap_win13_t1_r0.pt")["rules"])
kept = json.load(open(ROOT / "attn/kept_mean10.json"))           # {rule: mean over the 10 search episodes}
ZR, ZW = 5, 0.45                                  # the last ZR rounds of the episode get ZW of the strip width
cut = int(km["starts"][-ZR]); nz = int(RV.STRIP_PX * ZW)
edges = np.concatenate([np.linspace(0, cut, RV.STRIP_PX - nz + 1)[:-1], np.linspace(cut, T, nz + 1)]).astype(int)
def strip_px(row):
    base = np.stack([RV.hex2rgb(RV.SEG_COLOR[int(q)]) for q in range(6)])[seg]
    lev = row[:, None]
    c = np.where(lev < 0, RV.SURF, np.where(lev == 0, RV.DROPPED, base * lev + RV.SURF * (1 - lev)))
    return np.stack([c[a:max(b, a + 1)].mean(0) for a, b in zip(edges[:-1], edges[1:])])
px = np.array([att[a:max(b, a + 1)].mean() for a, b in zip(edges[:-1], edges[1:])])   # per-token density
acm = LinearSegmentedColormap.from_list("att", ["#FFFFFF", "#F2DADE", "#D98A97", "#A31F34", "#3A0A12"])
# KV kept (cost) and score of each strip, all 10 episodes
SC = {"kvwin1": summ["kvwin1"], "kvwin2": summ["kvwin2"], "kvwin3": summ["kvwin3"], "sllm": summ["streamingllm"]}
for x, y, k in best:
    SC[f"best_r{k}"] = {"mean_frac": x / 100, "act_dlogp_round": y}
FW = 7.6
fig = plt.figure(figsize=(FW, H), dpi=DPI)
colw, gap, numw = 0.30, 0.03, 0.145             # strip width, gap between columns, room for the three numbers
NX = (0.006, 0.040, 0.104)                       # x of KV / score / attn after the strip
left = [("att", "attention of the last round's actions", INK), ("kvwin1", "last 1 round", INK), ("kvwin2", "last 2 rounds", INK),
        ("kvwin3", "last 3 rounds", INK), ("sllm", "StreamingLLM 16k", INK)]
right = [(f"best_r{k}", f"round {k}", ROUND_T[k - 1]) for k in range(1, NR + 1) if f"best_r{k}" in km["rules"]]
nrow = max(len(left), len(right)); top = 0.86; step = (top - 0.04) / nrow; hh = step * 0.50
def strip(x0, y, h, lev):
    a = fig.add_axes([x0, y, colw, h]); a.axis("off")
    a.imshow(strip_px(lev[-1].float().numpy())[None], aspect="auto", interpolation="nearest")
    brk(x0, y, h)
def brk(x0, y, h):
    """axis-break mark between the compressed and the zoomed part: a white gap with two slanted strokes"""
    xb = x0 + colw * (1 - ZW)
    fig.patches.append(plt.Rectangle((xb - 0.0022, y - 0.002), 0.0044, h + 0.004, color="white", transform=fig.transFigure, zorder=5))
    for dx in (-0.0022, 0.0022):
        fig.lines.append(plt.Line2D([xb + dx - 0.0018, xb + dx + 0.0018], [y - 0.003, y + h + 0.003], color=MUTED, lw=0.7,
                                    transform=fig.transFigure, zorder=6))
def col(rows, x0):
    for i, (n, lab, c) in enumerate(rows):
        y = top - (i + 1) * step + 0.01
        if n == "att":
            a = fig.add_axes([x0, y, colw, hh]); a.axis("off")
            a.imshow(px[None], aspect="auto", cmap=acm, norm=LogNorm(px.max() * 1e-3, px.max()), interpolation="nearest")
            brk(x0, y, hh)
        else:
            r = km["rules"][n]
            if n.startswith("best_r") and "level_k" in r and not torch.equal(r["level_k"], r["level_v"]):          # K and V can differ: two thin rows
                g = hh * 0.08; h2 = (hh - g) / 2
                strip(x0, y + h2 + g, h2, r["level_k"]); strip(x0, y, h2, r["level_v"])
                fig.text(x0 - 0.004, y + h2 + g + h2 / 2, "K", fontsize=6, color=MUTED, ha="right", va="center")
                fig.text(x0 - 0.004, y + h2 / 2, "V", fontsize=6, color=MUTED, ha="right", va="center")
            else:
                strip(x0, y, hh, r["level"])
            ccol = c if n.startswith("best") else INK
            sc = SC[n]
            for xx, t in zip(NX, (f"{100 * sc['mean_frac']:.0f}%", f"{sc['act_dlogp_round']:+.4f}".replace("-", "−"),
                                  f"{100 * kept[n]:.0f}%")):
                fig.text(x0 + colw + xx, y + hh / 2, t, fontsize=7.6, weight="bold" if xx == NX[1] else "normal",
                         va="center", color=ccol)
        fig.text(x0, y + hh + 0.012, lab, fontsize=8, va="bottom", color=c, weight="bold" if n.startswith("best") or n == "att" else "normal")
        if n.startswith("best_r"):
            fig.text(x0 + 0.061, y + hh + 0.012, RECIPE.get(int(n[6:]), ""), fontsize=7.6, va="bottom", color=INK)
xr = colw + numw + gap
col(left, 0.0)
col(right, xr)
fz = (T - cut) / T                                    # true share of the last ZR rounds
for x0 in (0.0, xr):
    y1, y2 = 0.975, 0.915                             # whole-episode line, zoomed line
    xs, xz = x0 + colw * (1 - fz), x0 + colw * (1 - ZW)
    fig.lines.append(plt.Line2D([x0, xs], [y1, y1], color="#BDBDBD", lw=1.6, transform=fig.transFigure))
    fig.lines.append(plt.Line2D([xs, x0 + colw], [y1, y1], color=INK, lw=2.4, transform=fig.transFigure))
    fig.text(x0, y1 + 0.012, "whole episode", fontsize=6.8, color=MUTED, va="bottom")
    fig.patches.append(plt.Polygon([(xs, y1), (x0 + colw, y1), (x0 + colw, y2), (xz, y2)], closed=True, fc="#EFEFEF", ec="none",
                                   transform=fig.transFigure, zorder=0))
    for a_, b_ in (((xs, y1), (xz, y2)), ((x0 + colw, y1), (x0 + colw, y2))):
        fig.lines.append(plt.Line2D([a_[0], b_[0]], [a_[1], b_[1]], color=MUTED, lw=0.6, ls=(0, (2, 1.5)), transform=fig.transFigure))
    fig.lines.append(plt.Line2D([x0, xz - 0.004], [y2, y2], color="#BDBDBD", lw=1.6, transform=fig.transFigure))
    fig.lines.append(plt.Line2D([xz + 0.004, x0 + colw], [y2, y2], color=INK, lw=2.4, transform=fig.transFigure))
    fig.text(x0 + colw * (1 - ZW) / 2, y2 - 0.012, "earlier (compressed)", fontsize=6.8, color=MUTED, ha="center", va="top")
    fig.text((xz + x0 + colw) / 2, y2 - 0.012, f"last {ZR} rounds (zoomed)", fontsize=6.8, color=INK, ha="center", va="top")
    fig.text(x0 + colw + NX[0], top + 0.045, "10-ep. mean", fontsize=6.5, color=MUTED, va="bottom")
    for xx, t in zip(NX, ("KV", "score", "attn")):
        fig.text(x0 + colw + xx, top - 0.005, t, fontsize=7, color=MUTED, va="bottom")
# legends, rightmost column
lx = 2 * (colw + numw) + gap + 0.02
fig.text(lx, 0.88, "token", fontsize=8, weight="bold", color=INK)
for i, (sid, nm) in enumerate(((3, "reasoning"), (4, "actions, arm states"), (2, "images"), (0, "system"))):
    yy = 0.80 - i * 0.085
    fig.patches.append(plt.Rectangle((lx, yy - 0.025), 0.012, 0.05, color=RV.SEG_COLOR[sid], transform=fig.transFigure))
    fig.text(lx + 0.017, yy, nm, fontsize=7.5, color=INK, va="center")
fig.text(lx, 0.40, "precision", fontsize=8, weight="bold", color=INK)
base = RV.hex2rgb(RV.SEG_COLOR[3])
for i, (lev, nm) in enumerate(((1.0, "fp8"), (0.6, "int4"), (0.35, "int2"), (0.0, "dropped"))):
    yy = 0.32 - i * 0.085
    c = RV.DROPPED if lev == 0 else base * lev + RV.SURF * (1 - lev)
    fig.patches.append(plt.Rectangle((lx, yy - 0.025), 0.012, 0.05, color=c, ec="#DCDCDC", lw=0.4, transform=fig.transFigure))
    fig.text(lx + 0.017, yy, nm, fontsize=7.5, color=INK, va="center")
fig.savefig(HERE / "Q4_attention.png", facecolor=TINT, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
print("done", NR)
