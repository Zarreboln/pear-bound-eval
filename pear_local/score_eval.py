"""Scores a PEAR LIBERO run for the context-management evaluation: one table for every condition.

    python score_eval.py <run dir> <episode file> [--ref <run dir>] [--spend-cap TOKENS] [--stop-long TOKENSxROUNDS]
                                                  [--common]
Needs <run>/analysis/episodes.json (analyze_run.py). Only the episodes of <episode file> count.
Metrics (per episode, then mean over the set):
  success          LIBERO success; 95% CI by bootstrap over episodes
  end reason       env success / env step limit (520) / budget (context full or generation cap) / parse (no
                   usable json block)
  peak context     the most tokens the model saw at once: the episode's peak_context_tokens when the run logs it (a
                   managed context), else prompt + response (the official loop never drops anything)
  KV               peak context x 64 KiB (16 full-attention layers x 4 KV heads x 256 dims x K,V x bf16); the 48
                   linear-attention layers hold a fixed state per session, the same for every condition
  generated        tokens the model wrote (logged by managed runs; else reasoning + action + template): the
                   compute a condition spends
  reasoning/round  mean over rounds; also over the container tasks alone (3, 5, 9: the budget failures)
With --ref, the paired comparison on the episodes both runs have: discordant pairs, exact McNemar p, bootstrap CI of
the success difference.

Two budgets from one run. Run with the visible-context rule (no CTX_SPEND_CAP) and score twice:
  (no option)          the team's rule: 256k tokens of visible context, at most 1M generated tokens
  --spend-cap 256000   the cumulative rule: the episode ends at that many response tokens (generated + observations,
                       evicted or not). The model is never told its budget, so the smaller cap only cuts the recorded
                       episode short: exact from the per-round record, no second run. For the full context both
                       rules are the same.
--stop-long applies the early stop the same way. Runs without the per-round record (before it was added) can be scored
under the first rule only, unless nothing was evicted and the cap is 256k or more. Both options apply to the reference
too. --common scores the episodes both runs have.
"""
import argparse
import itertools
import json
import math
import random

KV_BYTES_PER_TOKEN = 2 * 16 * 4 * 256 * 2
CONTAINER_TASKS = {3, 5, 9}
BOOT = 10000


def parse_range(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def episode_keys(path):
    spec = json.load(open(path))
    keys = set()
    for product in spec["env"] if isinstance(spec["env"], list) else [spec["env"]]:
        values = [parse_range(v) if isinstance(v, str) else list(v) for v in (product["task_id"], product["trial_id"])]
        keys.update(itertools.product(*values))
    return keys


def load(run, keys):
    rows = {(e["task"], e["trial"]): e for e in json.load(open(f"{run}/analysis/episodes.json"))}
    return {k: rows[k] for k in keys if k in rows}


def cut(e, spend_cap, stop_long):
    """The episode as the smaller budget and the early stop would have ended it."""
    spent = e.get("spent_rounds")
    if spent is None:
        if stop_long or (spend_cap and (spend_cap < 256_000 or "peak_context_tokens" in e)):
            raise SystemExit("this run has no per-round record (spent_rounds): the team's rule only")
        return e  # the official full-context run: both rules are the same at 256k
    end, partial = len(spent), 0  # rounds kept, tokens of the last one past the cap
    if spend_cap:
        for i, s in enumerate(spent):
            if s >= spend_cap:
                end, partial = i + 1, s - spend_cap
                break
    over, capped = False, end < len(spent) or (spend_cap and spent and spent[-1] >= spend_cap)
    if stop_long:  # the round that meets the rule still acts; the next one is not generated
        count = 0
        for i, r in enumerate(e["reasoning_rounds"][: end - 1]):
            count += r >= stop_long[0]
            if count >= stop_long[1]:
                end, partial, over = i + 1, 0, True
                break
    if not (capped or over):
        return e
    generated = e["generated_rounds"][:end]
    # the last round's tokens the budget had no room for; below 0 when the observation before it used the budget up
    partial = min(partial, generated[-1])
    generated[-1] -= partial
    reasoning = e["reasoning_rounds"][:end]
    reasoning[-1] = min(reasoning[-1], generated[-1])
    return {**e, "success": False, "end_reason": "budget", "rounds": end - (0 if over else 1), "generated": sum(generated),
            "reasoning": sum(reasoning), "gen_capped": False, "cut": True,
            "peak_context_tokens": max([e["prompt_tokens"]] + e["context_rounds"][: end - 1]
                                       + [e["context_rounds"][end - 1] - partial])}


def end_class(e):
    if e["success"]:
        return "success"
    return {"budget": "budget", "parse": "parse"}.get(e["end_reason"], "step_limit")


def peak_context(e):
    return e.get("peak_context_tokens", e["prompt_tokens"] + e["response_tokens"])


def ci(values, stat, rng):
    boots = sorted(stat([rng.choice(values) for _ in values]) for _ in range(BOOT))
    return boots[int(0.025 * BOOT)], boots[int(0.975 * BOOT)]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def summary(rows, rng):
    es = list(rows.values())
    succ = [float(e["success"]) for e in es]
    lo, hi = ci(succ, mean, rng)
    gen = [e["generated"] if "generated" in e else e["reasoning"] + e["action"] + e["template"] for e in es]
    peak = [peak_context(e) for e in es]
    per_round = lambda sub: sum(e["reasoning"] for e in sub) / max(1, sum(e["rounds"] for e in sub))
    ends = {c: sum(end_class(e) == c for e in es) for c in ["success", "step_limit", "budget", "parse"]}
    print(f"episodes {len(es)} | success {mean(succ):.1%} [{lo:.1%}, {hi:.1%}] | ends {ends}")
    print(f"peak context mean {mean(peak):,.0f} max {max(peak):,} tokens | KV mean {mean(peak) * KV_BYTES_PER_TOKEN / 2**30:.2f}"
          f" max {max(peak) * KV_BYTES_PER_TOKEN / 2**30:.2f} GiB per session")
    print(f"generated mean {mean(gen):,.0f} tokens | reasoning/round {per_round(es):,.0f} "
          f"(container tasks {per_round([e for e in es if e['task'] in CONTAINER_TASKS]):,.0f}) | "
          f"rounds mean {mean([e['rounds'] for e in es]):.1f}" + ("" if any(e.get("cut") for e in es) else
          f", steps mean {mean([e['steps'] for e in es]):.0f}"))  # the record has no steps per round to cut at
    print(f"generated per success {sum(gen) / max(1, sum(succ)):,.0f} tokens")
    if all("cum_context" in e for e in es):  # logged per round from the closed-loop runs on
        cum = [e["cum_context"] for e in es]
        print(f"cumulative context (summed over every round of an episode) mean {mean(cum):,.0f} | per success "
              f"{sum(cum) / max(1, sum(succ)):,.0f} tokens")
    if all("mgr_generated" in e for e in es):  # closed-loop manager runs
        mg, mp = [e["mgr_generated"] for e in es], [e["mgr_prompt"] for e in es]
        rounds = sum(e["mgr_rounds"] for e in es)
        print(f"manager generated mean {mean(mg):,.0f} | manager prompt mean {mean(mp):,.0f} tokens | "
              f"PEAR + manager generated mean {mean([g + m for g, m in zip(gen, mg)]):,.0f}, per success "
              f"{(sum(gen) + sum(mg)) / max(1, sum(succ)):,.0f}")
        print(f"manager calls/round {sum(e['mgr_calls'] for e in es) / max(1, rounds):.2f} | rounds edited "
              f"{sum(e['mgr_edit_rounds'] for e in es) / max(1, rounds):.1%} | over budget after managing "
              f"{sum(e['mgr_over_budget_rounds'] for e in es) / max(1, rounds):.1%} | call errors "
              f"{sum(e['mgr_errors'] for e in es)}")


def paired(rows, ref, rng):
    keys = sorted(rows.keys() & ref.keys())
    a = [ref[k]["success"] for k in keys]
    b = [rows[k]["success"] for k in keys]
    only_ref, only_run = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n = only_ref + only_run
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_ref, only_run) + 1)) / 2**n) if n else 1.0
    diffs = [float(y) - float(x) for x, y in zip(a, b)]
    lo, hi = ci(diffs, mean, rng)
    print(f"paired on {len(keys)} episodes vs ref: {mean([float(x) for x in a]):.1%} -> {mean([float(y) for y in b]):.1%}, "
          f"diff {mean(diffs):+.1%} [{lo:+.1%}, {hi:+.1%}] | gained {only_run}, lost {only_ref}, McNemar exact p {p:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("episodes")
    ap.add_argument("--ref")
    ap.add_argument("--spend-cap", type=int, default=0)
    ap.add_argument("--stop-long", default="")
    ap.add_argument("--common", action="store_true")
    args = ap.parse_args()
    rng = random.Random(0)
    stop = tuple(map(int, args.stop_long.split("x"))) if args.stop_long else None
    score = lambda rows: {k: cut(e, args.spend_cap, stop) for k, e in rows.items()}
    keys = episode_keys(args.episodes)
    rows = score(load(args.run, keys))
    ref = score(load(args.ref, keys)) if args.ref else None
    if args.common and ref:
        rows = {k: rows[k] for k in rows.keys() & ref.keys()}
    if len(rows) < len(keys):
        print(f"WARNING: {len(keys) - len(rows)} of {len(keys)} episodes missing from the run")
    summary(rows, rng)
    if args.ref:
        paired(rows, ref, rng)
