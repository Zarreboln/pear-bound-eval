"""How the early-stop rule was chosen: candidate rules scored exactly on recorded full-context runs. A rule looks at the
episode's turns as they end and may stop it there. A stopped episode fails (unless it already succeeded) and costs
the response tokens used so far; the rest of the trajectory is the recorded one, so the result is what the rule would
have given on these samples.

    python3 studies/early_stop_rule.py RUN [RUN ...] [--json OUT]

RUN is a PEAR run directory (its val_dumps/eval_*.jsonl). The rule kept, "2 turns >= 16k", is CTX_STOP_LONG=16000x2.
"""

from __future__ import annotations

import argparse
import glob
import json


def episodes(run: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(f"{run}/val_dumps/eval_*.jsonl")):
        for line in open(f):
            r = json.loads(line)["extra_fields"]
            out.append({"env": r["episode"]["env"], "success": bool(r["episode"]["success"]), "stats": r["episode_stats"]})
    return out


# a rule: (name, params, fn(turns, i) -> stop after turn i?)
def flat(c):
    return f"tokens >= {c // 1000}k", lambda T, i: T[i]["response_tokens_after"] >= c


def long_turns(k, n):
    def fn(T, i):
        return sum(t["think_tokens"] >= k for t in T[: i + 1]) >= n
    return f"{n} turns >= {k // 1000}k", fn


def window(w, c):
    def fn(T, i):
        return sum(t["think_tokens"] for t in T[max(0, i - w + 1) : i + 1]) >= c
    return f"last {w} turns >= {c // 1000}k", fn


def think_share(c, share):
    def fn(T, i):  # past c tokens, and most of them reasoning in the last few turns: deliberation, not motion
        used = T[i]["response_tokens_after"]
        recent = T[max(0, i - 3) : i + 1]
        r = sum(t["think_tokens"] for t in recent) / max(1, sum(t["think_tokens"] + t["observation_tokens"] + t["answer_tokens"] for t in recent))
        return used >= c and r >= share
    return f"tokens >= {c // 1000}k and recent reasoning >= {share:.0%}", fn


RULES = (
    [("no stop", lambda T, i: False)]
    + [flat(c) for c in (32_000, 48_000, 64_000, 96_000, 128_000)]
    + [long_turns(k, n) for k in (8_000, 12_000, 16_000) for n in (2, 3, 4)]
    + [window(w, c) for w, c in ((1, 24_000), (1, 32_000), (2, 40_000), (3, 48_000), (3, 64_000))]
    + [think_share(c, s) for c in (32_000, 48_000, 64_000) for s in (0.9, 0.95)]
)


def apply(rule, eps: list[dict]) -> tuple[int, float]:
    succ, tokens = 0, 0
    for e in eps:
        T, used, ok = e["stats"]["turns"], e["stats"]["response_tokens"], e["success"]
        for i in range(len(T) - 1):  # the last turn ends the episode anyway
            if rule(T, i):
                used, ok = T[i]["response_tokens_after"], False
                break
        succ += ok
        tokens += used
    return succ, tokens / len(eps)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--json")
    a = p.parse_args()
    data = {run.rstrip("/").rsplit("eval-", 1)[-1]: episodes(run) for run in a.runs}
    names = list(data)
    print(f"{'rule':<42}" + "".join(f"{n[:22]:>24}" for n in names))
    rows = []
    for name, fn in RULES:
        cells = [apply(fn, data[n]) for n in names]
        rows.append({"rule": name, **{n: {"success": s, "tokens": t} for n, (s, t) in zip(names, cells)}})
        base = [apply(RULES[0][1], data[n]) for n in names]
        print(f"{name:<42}" + "".join(f"{s:>5}/{len(data[n])} {t / 1e3:>6.0f}k {t / b[1]:>5.0%}   " for n, (s, t), b in zip(names, cells, base)))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
