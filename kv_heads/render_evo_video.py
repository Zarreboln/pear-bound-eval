"""Evolution video for one recorded episode: the robot (replayed actions) on top; per rule a strip of the context as the
rule keeps it at the current round (colour = token type, strength = precision, blank = dropped) and the rule's score per
round so far (paired change in log-probability of the executed action block; red = worse by more than 0.1 nat).

    render_evo_video.py --keepmap KM.pt --robot ROBOT.mp4 --rounds ROUNDS.json --scores SCORES.json --out OUT.mp4
        [--frame R --png OUT.png]   (one frame only, for checking the layout)
SCORES.json: {rule: {"label": str, "mean_frac": float, "rounds": [round ids], "dlogp": [per round]}} in display order.
ROUNDS.json: the run's per-round call log (steps_before, executed, action), as tools/replay_video.py reads it.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SURF = np.array([0xfc, 0xfc, 0xfb]) / 255
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"
SEG_COLOR = {0: "#8c8b86", 1: "#eb6834", 2: "#1baf7a", 3: "#2a78d6", 4: "#d4387a", 5: "#8c8b86"}
SEG_NAME = {0: "system", 1: "arm state", 2: "images", 3: "reasoning", 4: "action block"}
plt.rcParams.update({"font.family": ["Arial", "Helvetica"]})
DROPPED = np.array([0xec, 0xeb, 0xe7]) / 255
STRIP_PX = 1400


def hex2rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def strip_image(level_row, seg, T):
    """[3, STRIP_PX] colours: each pixel = mean colour of its tokens; tokens not yet in the context = surface"""
    base = np.stack([hex2rgb(SEG_COLOR[int(s)]) for s in range(6)])[seg]          # [T, 3]
    lev = level_row[:, None]
    col = np.where(lev < 0, SURF, np.where(lev == 0, DROPPED, base * lev + SURF * (1 - lev)))
    edges = np.linspace(0, T, STRIP_PX + 1).astype(int)
    return np.stack([col[a:max(b, a + 1)].mean(0) for a, b in zip(edges[:-1], edges[1:])])


def robot_frames(mp4, rounds, every=2):
    """frame of the robot at the end of each round (the replay keeps every `every`-th native step); the replay's own
    text header (64 px) is cut off"""
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["/opt/homebrew/bin/ffmpeg", "-v", "error", "-i", mp4, f"{tmp}/f%05d.png"], check=True)
        files = sorted(Path(tmp).glob("f*.png"))
        out = []
        for c in rounds:
            idx = min(len(files) - 1, (c["steps_before"] + c["executed"]) // every)
            out.append(np.asarray(Image.open(files[idx]).convert("RGB"))[64:])
    return out


ACCENT = "#2a78d6"
BASE_GREYS = ["#6f6e69", "#9a9994", "#c2c1bc"]


def running_mean(xs):
    return list(np.cumsum(xs) / np.arange(1, len(xs) + 1)) if len(xs) else []


def draw(fig, r, km, scores, robot, calls, T, ylim=None, title=None):
    """left: robot + running average score of every rule; right: one card per rule with its context strip"""
    fig.clf()
    R = len(km["ends"])
    names = list(scores)
    ours_set = {n for n in names if scores[n].get("ours")} or {names[-1]}   # ours: accent; the others are baselines
    refs = [n for n in names if scores[n].get("ref")]     # full context: the dashed 0 line, no curve of its own
    bases = [n for n in names if n not in ours_set and n not in refs]
    colors = {n: scores[n].get("color") or (ACCENT if n in ours_set else INK if n in refs
                                             else BASE_GREYS[min(bases.index(n), len(BASE_GREYS) - 1)]) for n in names}
    fig.text(0.03, 0.95, "Keeping the right memory in the KV cache", fontsize=20, weight="bold", color=INK, va="top")
    if title:
        fig.texts[-1].set_text(title)
    fig.text(0.03, 0.905, f"Example: one LIBERO episode that the full context solves, replayed under each rule  ·  round {r + 1} of {R}",
             fontsize=12, color=MUTED, va="top")
    # robot
    multi = sum(1 for n in names if scores[n].get("ours")) > 1
    ax = fig.add_axes([0.03, 0.575, 0.47, 0.29] if multi else [0.03, 0.47, 0.44, 0.40])
    if robot is not None:
        ax.imshow(robot[r]); ax.axis("off"); ax.set_anchor("W")
    else:
        ax.set_facecolor("#efeeea"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.5, 0.5, "robot replay", ha="center", va="center", color=MUTED, fontsize=12, transform=ax.transAxes)
    act = calls[r]["action"] if r < len(calls) else {}
    arm = act.get("arm", {}); grip = act.get("gripper", {})
    move = ", ".join(f"{k} {v:+g}" for k, v in arm.items() if v) or "hold"
    fig.text(0.03, 0.562 if multi else 0.445, f"action: {move}   ·   gripper {grip.get('width', '-')}", fontsize=10, color=MUTED, va="top")
    # running average score
    if len(ours_set) > 1 and STYLE.get("bars"):
        lift_inset(fig, [0.37, 0.625, 0.13, 0.175])
        bar_panel(fig, r, R, names, scores, refs, ours_set, colors, ylim)
    elif len(ours_set) > 1:
        if STYLE.get("lift"):
            lift_inset(fig, [0.37, 0.625, 0.13, 0.175])
        small_multiples(fig, r, R, names, scores, refs, ours_set, colors, ylim)
    else:
        single_plot(fig, r, R, names, scores, refs, ours_set, colors, ylim)
    cards(fig, r, names, scores, ours_set, colors, km, T)


# attention probe (full context, FP8 weights, 15 successful episodes): lift of each key class for the action tokens
# (mass share / key share); rows = rounds back, columns = segment (the table of opus_task.md)
LIFT_ROWS = ["this round", "1 back", "2 back", "3-5 back", "6+ back"]
LIFT_COLS = ["system", "arm state", "images", "reasoning", "action"]
LIFT = [[10, 14, 1.1, 3.2, 126], [5, 6, 0.5, 1.0, 33], [4, 4, 0.3, 0.6, 16], [4, 2.4, 0.2, 0.4, 10],
        [2.3, 1.2, 0.1, 0.2, 5.5]]


def lift_inset(fig, rect):
    """small heat map: how much more than average each key class is read by the action tokens"""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    ax = fig.add_axes(rect)
    cmap = LinearSegmentedColormap.from_list("lift", ["#f3f2ee", "#f6c9a8", "#e8743b", "#a33a12"])
    a = np.array(LIFT, dtype=float)
    ax.imshow(a, cmap=cmap, norm=LogNorm(0.1, 130), aspect="auto")
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            v = a[i, j]
            ax.text(j, i, f"{v:g}x", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if v >= 10 else INK)
    ax.set_xticks(range(len(LIFT_COLS))); ax.set_xticklabels(LIFT_COLS, fontsize=8.5, color=MUTED, rotation=30, ha="right")
    ax.set_yticks(range(len(LIFT_ROWS))); ax.set_yticklabels(LIFT_ROWS, fontsize=8.5, color=MUTED)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, a.shape[1]), minor=True); ax.set_yticks(np.arange(-0.5, a.shape[0]), minor=True)
    ax.grid(which="minor", color="#fcfcfb", linewidth=2); ax.tick_params(which="minor", length=0)
    fig.text(rect[0] - 0.065, rect[1] + rect[3] + 0.07, "What the action tokens read", fontsize=11.5, weight="bold",
             color=INK, va="top")
    fig.text(rect[0] - 0.065, rect[1] + rect[3] + 0.043, "attention per token vs. average\n(full context, 15 episodes)",
             fontsize=8.5, color=MUTED, va="top", linespacing=1.2)


STYLE = {}


def bar_panel(fig, r, R, names, scores, refs, ours_set, colors, ylim):
    """one bar per rule: its average score over the rounds played so far (baselines grey, evolved rules by round)"""
    lo, hi = ylim if ylim else (-0.65, 0.1)
    fig.text(0.03, 0.53, "Average score so far" + (" (curves: the example episode; numbers: 10-ep. mean)" if any(scores[n].get("score10") is not None for n in names) else ""), fontsize=12.5, weight="bold", color=INK, va="top")
    fig.text(0.03, 0.502, f"after round {r + 1} of {R}  ·  0 = as likely as with the full cache; lower = the executed action "
             "is less likely", fontsize=9.5, color=MUTED, va="top")
    ax = fig.add_axes([0.075, 0.07, 0.43, 0.36])
    show = [n for n in names if n not in refs]
    vals, cols, labs = [], [], []
    for n in show:
        sc = scores[n]
        xs = [x for x in sc["rounds"] if x <= r]
        ys = [sc["dlogp"][sc["rounds"].index(x)] for x in xs]
        vals.append(float(np.mean(ys)) if ys else 0.0)
        cols.append(colors[n]); labs.append(sc["short"])
    xpos = np.arange(len(show)) + np.array([0 if n not in ours_set else 0.6 for n in show])
    ax.bar(xpos, vals, width=0.72, color=cols, zorder=3)
    for x, v, n in zip(xpos, vals, show):
        ax.text(x, v + (0.015 if v >= 0 else -0.015), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=10, weight="bold" if n in ours_set else "normal", color=INK if n in ours_set else MUTED)
    ax.axhline(0, color="#9a9994", lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(xpos[-1] + 0.5, 0.012, "full context", fontsize=8.5, color=MUTED, ha="right", va="bottom")
    ax.set_ylim(lo, hi); ax.set_xlim(xpos[0] - 0.6, xpos[-1] + 0.6)
    ax.set_xticks(xpos); ax.set_xticklabels(labs, fontsize=9.5, color=INK)
    ax.tick_params(axis="y", labelsize=9, colors=MUTED, length=0); ax.tick_params(axis="x", length=0)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#d6d5d0")
    ax.grid(axis="y", color="#efeeea", lw=0.8); ax.set_axisbelow(True)
    nb = sum(1 for n in show if n not in ours_set)
    ax.text((xpos[0] + xpos[nb - 1]) / 2, lo + 0.02 * (hi - lo), "baselines", ha="center", fontsize=9, color=MUTED)
    ax.text((xpos[nb] + xpos[-1]) / 2, lo + 0.02 * (hi - lo), "self-evolved rule, by round", ha="center", fontsize=9, color=MUTED)


def small_multiples(fig, r, R, names, scores, refs, ours_set, colors, ylim):
    """one small panel per evolved rule (its colour), the baselines in grey behind it in every panel"""
    ours = [n for n in names if n in ours_set]
    bases = [n for n in names if n not in ours_set and n not in refs]
    styles = ["-", (0, (1.2, 1.6)), (0, (5, 2))]
    curves = {}
    for n in names:
        if n in refs:
            continue
        sc = scores[n]
        xs = [x for x in sc["rounds"] if x <= r]
        curves[n] = ([x + 1 for x in xs], running_mean([sc["dlogp"][sc["rounds"].index(x)] for x in xs]))
    lo, hi = ylim if ylim else (-0.45, 0.15)
    fig.text(0.03, 0.53, "Average score so far" + (" (curves: the example episode; numbers: 10-ep. mean)" if any(scores[n].get("score10") is not None for n in names) else ""), fontsize=12.5, weight="bold", color=INK, va="top")
    fig.text(0.03, 0.502, "0 = the executed action is as likely as with the full cache; lower = less likely",
             fontsize=9.5, color=MUTED, va="top")
    # baseline key: full context (the dashed 0 line) and the baselines
    kx = 0.03
    if refs:
        ax = fig.add_axes([kx, 0.457, 0.03, 0.016]); ax.axis("off")
        ax.plot([0, 1], [0.5, 0.5], color="#9a9994", linewidth=1.2, linestyle=(0, (4, 3))); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        fig.text(kx + 0.035, 0.465, "full context (0)", fontsize=9, color=MUTED, va="center")
        kx += 0.035 + 0.0055 * len("full context (0)") + 0.03
    for j, n in enumerate(bases):
        ax = fig.add_axes([kx, 0.457, 0.03, 0.016]); ax.axis("off")
        ax.plot([0, 1], [0.5, 0.5], color="#8f8e89", linewidth=1.6, linestyle=styles[j % 3]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        y_end = curves[n][1][-1] if curves[n][1] else float("nan")
        m10 = scores[n].get("score10")
        fig.text(kx + 0.035, 0.465, f"{scores[n]['short']} ({m10 if m10 is not None else y_end:+.3f})", fontsize=9, color=MUTED, va="center")
        kx += 0.035 + 0.0055 * len(scores[n]["short"]) + 0.06
    nc = 2 if len(ours) <= 4 else 3
    nr = (len(ours) + nc - 1) // nc
    x0, y0, W, Hh = 0.06, 0.05, 0.42, 0.39
    pw, ph = W / nc, Hh / nr
    for i, n in enumerate(ours):
        c, rr = i % nc, i // nc
        ax = fig.add_axes([x0 + c * pw + 0.012, y0 + (nr - 1 - rr) * ph + 0.012, pw - 0.03, ph - 0.05])
        ax.axhline(0, color="#9a9994", linewidth=0.9, linestyle=(0, (4, 3)))
        for j, bn in enumerate(bases):
            xs, ys = curves[bn]
            ax.plot(xs, ys, color="#b5b4af", linewidth=1.3, linestyle=styles[j % 3], zorder=2)
        xs, ys = curves[n]
        if ys:
            ax.plot(xs, ys, color=colors[n], linewidth=2.6, solid_capstyle="round", zorder=3)
            ax.scatter([xs[-1]], [ys[-1]], s=26, color=colors[n], zorder=4)
        ax.set_xlim(1, R); ax.set_ylim(lo, hi)
        ax.set_yticks([0.0, round(lo / 2, 1)] if c == 0 else [])
        if c == 0:
            ax.set_yticklabels(["0 full", f"{round(lo / 2, 1):+.1f}"])
        ax.set_xticks([1, R] if rr == nr - 1 else [])
        ax.tick_params(labelsize=8.5, colors=MUTED, length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#d6d5d0")
        m10 = scores[n].get("score10")
        val = (f"{m10:+.4f}" if m10 is not None else f"{ys[-1]:+.3f}") if ys else ""
        ax.text(0.02, 1.02, f"{scores[n]['short']}", transform=ax.transAxes, fontsize=10.5, weight="bold",
                color=colors[n], va="bottom", ha="left")
        ax.text(0.98, 1.02, val, transform=ax.transAxes, fontsize=10.5, weight="bold", color=colors[n], va="bottom",
                ha="right")


def single_plot(fig, r, R, names, scores, refs, ours_set, colors, ylim):
    b = fig.add_axes([0.075, 0.09, 0.30, 0.27])
    ends = []
    b.axhline(0, color="#9a9994", linewidth=1, linestyle=(0, (4, 3)))
    for n in names:
        if n in refs:
            continue
        sc = scores[n]
        xs = [x for x in sc["rounds"] if x <= r]
        ys = running_mean([sc["dlogp"][sc["rounds"].index(x)] for x in xs])
        if not ys:
            continue
        lw = 2.6 if n in ours_set else 1.8
        b.plot([x + 1 for x in xs], ys, color=colors[n], linewidth=lw, solid_capstyle="round", zorder=3 if n in ours_set else 2)
        b.scatter([xs[-1] + 1], [ys[-1]], s=28 if n in ours_set else 18, color=colors[n], zorder=4)
        ends.append([ys[-1], f"{ys[-1]:+.3f}  {sc['short']}", n])
    lo = min(min(running_mean(scores[n]["dlogp"])) for n in names if n not in refs)
    lo = float(np.floor(min(lo, -0.2) * 5) / 5) - 0.05
    hi = max(max(running_mean(scores[n]["dlogp"])) for n in names if n not in refs)
    hi = float(np.ceil(max(hi, 0.1) * 10) / 10) + 0.05   # every curve stays inside the axes, early rounds too
    if ylim:                                              # shared axes across several figures
        lo, hi = ylim
    b.set_xlim(1, R); b.set_ylim(lo, hi)
    # end-of-line labels, pushed apart so that none overlaps (min gap 7% of the axis)
    gap = 0.07 * (hi - lo)
    ends.sort(key=lambda e: -e[0])
    for j in range(1, len(ends)):
        if ends[j - 1][0] - ends[j][0] < gap:
            ends[j][0] = ends[j - 1][0] - gap
    for yv, txt, n in ends:
        b.text(R + 1.2, yv, txt, va="center", fontsize=10, color=colors[n] if n in ours_set else MUTED,
               weight="bold" if n in ours_set else "normal", clip_on=False)
    yt_ = sorted({0.0, round(lo / 2, 1), round(lo + 0.05, 1), round(hi - 0.05, 1)})
    b.set_xticks([1, R // 2, R]); b.set_yticks(yt_)
    b.set_yticklabels(["full context  0" if v == 0 else f"{v:+.1f}" for v in yt_])   # the dashed 0 line is full context
    b.tick_params(labelsize=9, colors=MUTED, length=0)
    for sp in ("top", "right"):
        b.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        b.spines[sp].set_color("#d6d5d0")
    b.set_xlabel("round", fontsize=9.5, color=MUTED)
    fig.text(0.03, 0.42, "Average score so far", fontsize=12.5, weight="bold", color=INK, va="top")
    fig.text(0.03, 0.392, "0 = the executed action is as likely as with the full cache; lower = less likely",
             fontsize=9.5, color=MUTED, va="top")


def cards(fig, r, names, scores, ours_set, colors, km, T):
    x0, w = 0.54, 0.43
    fig.text(x0, 0.865, "What each rule keeps in the cache now", fontsize=12.5, weight="bold", color=INK, va="top")
    fig.text(x0, 0.837, "bars: the example episode, left to right, growing as it goes on;  KV and score: 10-episode means",
             fontsize=9.5, color=MUTED, va="top")
    card_top = 0.79
    card_h, gap = ((0.165, 0.035) if len(names) <= 3 else (0.104, 0.016) if len(names) <= 5 else
                   (0.09, 0.012) if len(names) <= 6 else (0.078, 0.01) if len(names) <= 7 else (0.068, 0.008) if len(names) <= 8 else (0.061, 0.007))
    small = len(names) > 3
    tiny = len(names) > 5
    for i, n in enumerate(names):
        sc = scores[n]
        yt = card_top - i * (card_h + gap)
        card = plt.Rectangle((x0, yt - card_h), w, card_h, transform=fig.transFigure, facecolor="#ffffff",
                             edgecolor=colors[n] if n in ours_set else "#e4e3df", linewidth=1.6 if n in ours_set else 1, zorder=-10)
        fig.patches.append(card)
        ty, dy = ((0.013, 0.027) if len(names) > 8 else (0.014, 0.03) if len(names) > 7 else (0.016, 0.034) if len(names) > 6 else (0.017, 0.037) if tiny else (0.022, 0.045) if small
                  else (0.03, 0.058))
        fig.text(x0 + 0.015, yt - ty, sc["label"], fontsize=11.5 if small else 12, weight="bold",
                 color=colors[n] if n in ours_set else INK, va="center")
        fig.text(x0 + w - 0.015, yt - ty, (f"KV {100 * sc['mean_frac']:.0f}%  ·  score {sc['score10']:+.4f}" if sc.get("score10") is not None else f"KV kept {100 * sc['mean_frac']:.0f}%"), fontsize=11, color=MUTED,
                 va="center", ha="right")
        det, _, extra = sc["detail"].partition("   ·   ")          # "what it keeps   ·   10-episode mean" -> two places
        fig.text(x0 + 0.015, yt - dy, det, fontsize=9 if small else 9.5, color=MUTED, va="center")
        if extra:
            fig.text(x0 + w - 0.015, yt - dy, extra, fontsize=9 if small else 9.5, color=MUTED,
                     va="center", ha="right")
        lev = km["rules"][n]["level"][r].float().numpy()
        img = strip_image(lev, km["seg"].long().numpy(), T)
        a = fig.add_axes([x0 + 0.015, yt - card_h + 0.006, w - 0.03, 0.017] if len(names) > 8 else
                         [x0 + 0.015, yt - card_h + 0.007, w - 0.03, 0.019] if len(names) > 7 else
                         [x0 + 0.015, yt - card_h + 0.008, w - 0.03, 0.022] if len(names) > 6 else
                         [x0 + 0.015, yt - card_h + 0.009, w - 0.03, 0.024] if tiny else
                         [x0 + 0.015, yt - card_h + 0.012, w - 0.03, 0.036] if small else [x0 + 0.015, yt - card_h + 0.02, w - 0.03, 0.06])
        a.set_zorder(5)
        a.imshow(img[None], aspect="auto", interpolation="nearest")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    # legend
    ly = card_top - len(names) * (card_h + gap) + gap - 0.035
    x = x0
    seq = (((3, "reasoning"), (4, "actions + arm states"), (2, "images"), (0, "system")) if STYLE.get("poster")
           else tuple((sid, SEG_NAME[sid]) for sid in (3, 4, 1, 2, 0)))
    for sid, nm in seq:
        fig.patches.append(plt.Rectangle((x, ly - 0.007), 0.011, 0.014, color=SEG_COLOR[sid], transform=fig.transFigure))
        fig.text(x + 0.015, ly, nm, fontsize=9.5, color=INK, va="center")
        x += 0.015 + 0.0052 * len(nm) + 0.012
    # precision key: one token type at each precision, as the bars draw it
    ly2 = ly - 0.035
    fig.text(x0, ly2, "precision:", fontsize=9.5, color=INK, va="center")
    x = x0 + 0.06
    base = hex2rgb(SEG_COLOR[3])
    for lev, name in ((1.0, "fp8"), (0.6, "int4"), (0.35, "int2"), (0.0, "dropped")):
        col = DROPPED if lev == 0 else base * lev + SURF * (1 - lev)
        fig.patches.append(plt.Rectangle((x, ly2 - 0.008), 0.022, 0.016, color=col, transform=fig.transFigure))
        fig.text(x + 0.026, ly2, name, fontsize=9.5, color=INK, va="center")
        x += 0.026 + 0.0055 * len(name) + 0.018
    fig.text(x0, ly2 - 0.028, "bars average the 64 KV heads: an in-between shade means the heads keep it differently",
             fontsize=8.5, color=MUTED, va="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keepmap", required=True)
    ap.add_argument("--robot")
    ap.add_argument("--rounds", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out")
    ap.add_argument("--frame", type=int)
    ap.add_argument("--png")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--ylim", type=float, nargs=2)
    ap.add_argument("--title")
    ap.add_argument("--bars", action="store_true", help="bar chart of the average score so far instead of curves")
    ap.add_argument("--lift", action="store_true", help="the attention lift heat map next to the robot")
    ap.add_argument("--poster", action="store_true", help="the poster's palette: reasoning red, actions + arm states "
                    "dark blue, images and system greys")
    a = ap.parse_args()
    STYLE["bars"] = a.bars; STYLE["lift"] = a.lift; STYLE["poster"] = a.poster
    if a.poster:
        SEG_COLOR.update({0: "#4A4A4A", 1: "#1F4E79", 2: "#9A9A9A", 3: "#A31F34", 4: "#1F4E79", 5: "#4A4A4A"})
    km = torch.load(a.keepmap)
    scores = json.load(open(a.scores))
    calls = json.load(open(a.rounds))
    T = len(km["seg"])
    robot = robot_frames(a.robot, calls) if a.robot else None
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="#fcfcfb")
    if a.frame is not None:
        draw(fig, a.frame, km, scores, robot, calls, T, a.ylim, a.title)
        fig.savefig(a.png, facecolor="#fcfcfb"); return
    with tempfile.TemporaryDirectory() as tmp:
        for r in range(len(km["ends"])):
            draw(fig, r, km, scores, robot, calls, T, a.ylim, a.title)
            fig.savefig(f"{tmp}/f{r:04d}.png", facecolor="#fcfcfb")
        subprocess.run(["/opt/homebrew/bin/ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", f"{tmp}/f%04d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=1600:900", a.out], check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
