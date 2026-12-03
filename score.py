"""Score a run: the numbers of its row in the README's results table.

    python score.py <run dir> [--ref <reference run dir>] [--episodes FILE] [--stop-long 16000x2] [--spend-cap TOKENS]

Three steps, each reading only the previous one's output:
  1. extract  the run's records (val_dumps/, train.log) -> <run>/analysis/episodes.json, one row per episode
              (needs the model's tokenizer: --model, or the model in the run's config.json)
  2. success  success rate and its 95% CI (bootstrap), end reasons, tokens; with --ref, the paired comparison on the
              shared episodes: gained, lost, exact McNemar p, CI of the difference
  3. memory   per episode: peak KV (peak context x 64 KiB), generated tokens, KV reads while decoding
              (sum over rounds of g * (p + g / 2) tokens x 64 KiB; p = the round's prompt, g = its generated tokens;
              the 16 full-attention layers; prefill not counted)
Only the episodes of the episode file count (--episodes, or the one in config.json).

Options:
  --stop-long TxN   score the run as if early stop had ended it (offline; equal to the online rule, CTX_STOP_LONG)
  --spend-cap N     score it under a smaller budget counted as PEAR counts (generated + observations, evicted or not)
  --common          only the episodes both runs have
Writes <run>/analysis/summary.md and prints it.
"""
import argparse
import ast
import glob
import io
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path


# ---- 1. extract ----

IMAGE_TOKENS = 256  # one 512 x 512 frame: (512+16)//32 = 16 columns x 16 rows
FRAMES_PER_OBS = 2  # agentview, wrist


def extract(run, model):
    """The run's records -> <run>/analysis/episodes.json."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    n = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731

    ends = {}
    # train.log, and the train_from_<run>.log of runs folded into this one (consolidate_runs.py)
    for line in (l for f in sorted(glob.glob(os.path.join(run, "train*.log"))) for l in open(f, errors="ignore")):
        m = re.search(r"EPISODE_END (\{.*\})", line)
        if m:
            rec = ast.literal_eval(m.group(1))
            ends[rec["uid"]] = rec

    rows = []
    for line in open(os.path.join(run, "val_dumps", "eval_0.jsonl")):
        r = json.loads(line)
        ep, out = r["extra_fields"]["episode"], r["output"]
        end = ends.get(r["uid"], {})
        reasoning = re.findall(r"<think>\n?(.*?)</think>", out, flags=re.S)
        if "<think>" in out.rsplit("</think>", 1)[-1]:  # a last turn cut off inside its thinking (budget)
            reasoning.append(out.rsplit("<think>", 1)[-1])
        actions = re.findall(r"```json.*?```", out, flags=re.S)
        obs = re.findall(r"\nuser\n(.*?)\nassistant\n", out, flags=re.S)
        c = Counter(
            reasoning=sum(map(n, reasoning)),
            action=sum(map(n, actions)),
            obs_text=sum(map(n, obs)),
            images=len(obs) * FRAMES_PER_OBS * IMAGE_TOKENS,
        )
        c["template"] = max(0, n(out) - c["reasoning"] - c["action"] - c["obs_text"])
        ctx = ep.get("ctx")
        if ctx:  # managed context (loop.py): the dump holds the final managed prompt, the record the full counts
            c = Counter(reasoning=sum(ctx["reasoning"]))
        rows.append({
            "task": ep["env"]["task_id"], "trial": ep["env"]["trial_id"], "success": ep["success"],
            "end_reason": end.get("end_reason") or (r["extra_fields"].get("episode_stats") or {}).get("end_reason", "?"), "rounds": ep["num_chunks"], "steps": ep["executed_steps"],
            "prompt_tokens": n(r["input"]) + FRAMES_PER_OBS * IMAGE_TOKENS, "response_tokens": sum(c.values()),
            **c, "uid": r["uid"], "episode_uid": ep["uid"],
            **({"peak_context_tokens": ctx["peak"], "generated": sum(ctx["generated"]), "gen_capped": ctx["gen_capped"],
                "evicted_rounds": ctx["evicted_rounds"],
                # per round, for scoring the episode under a smaller budget too (score_eval.py --spend-cap)
                **{k: ctx[k] for k in ("spent_rounds", "context_rounds") if k in ctx},
                "generated_rounds": ctx["generated"], "reasoning_rounds": ctx["reasoning"],
                **{k: ctx[k] for k in ("spend_cap", "spend_capped", "think_forced", "long_stopped") if k in ctx},
                } if ctx else {}),
            **({"cum_context": sum(ctx["context"])} if ctx and "context" in ctx else {}),
            # closed-loop manager (CTX_MANAGER): its own tokens per episode, kept apart from PEAR's action rounds
            **({"mgr_prompt": sum(ctx["mgr_prompt"]), "mgr_generated": sum(ctx["mgr_generated"]),
                "mgr_calls": sum(len(m["turns"]) for m in ctx["mgr_log"]),
                "mgr_edit_rounds": sum(any(t.get("changed") for t in m["turns"]) for m in ctx["mgr_log"]),
                "mgr_over_budget_rounds": sum(bool(m.get("over_budget")) for m in ctx["mgr_log"]),
                "mgr_errors": sum("error" in t for m in ctx["mgr_log"] for t in m["turns"]),
                "mgr_rounds": len(ctx["mgr_log"])} if ctx and ctx.get("manager") else {}),
        })

    rows.sort(key=lambda x: (x["task"], x["trial"]))
    os.makedirs(os.path.join(run, "analysis"), exist_ok=True)
    json.dump(rows, open(os.path.join(run, "analysis", "episodes.json"), "w"), indent=1)
    rows.sort(key=lambda x: (x["task"], x["trial"]))
    os.makedirs(os.path.join(run, "analysis"), exist_ok=True)
    json.dump(rows, open(os.path.join(run, "analysis", "episodes.json"), "w"), indent=1)


# ---- 2. success ----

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


# ---- 3. memory ----

def rounds(e, end=None):
    c, g = e["context_rounds"][:end], e["generated_rounds"][:end]
    return [ci - gi for ci, gi in zip(c, g)], g, c


def measured(e, end=None):
    p, g, c = rounds(e, end)
    prefix = e["prompt_tokens"]
    obs = [p[i + 1] - c[i] for i in range(len(p) - 1) if p[i + 1] >= c[i]]
    o = statistics.median(obs) if obs else 0
    re = sum(max(0, p[i + 1] - prefix - o) for i in range(len(p) - 1) if p[i + 1] < c[i])
    reads = sum(gi * (pi + gi / 2) for pi, gi in zip(p, g))
    return {"peak": max(c) if c else prefix, "generated": sum(g), "reprefill": re, "reads": reads,
            "cuts": sum(p[i + 1] < c[i] for i in range(len(p) - 1))}


def early_end(e, stop_long):
    """Number of rounds kept by the early-stop rule (None: it does not fire)."""
    k, n, hits = stop_long[0], stop_long[1], 0
    for i, r in enumerate(e["reasoning_rounds"][:-1]):
        hits += r >= k
        if hits >= n:
            return i + 1
    return None


def kv_summary(name, view, eps, succ):
    n = len(eps)
    m = lambda k: sum(x[k] for x in eps) / n  # noqa: E731
    return {"view": view, "run": name, "episodes": n, "successes": succ,
            "peak_kv_gib": round(m("peak") * KV_BYTES_PER_TOKEN / 2**30, 2),
            "generated_k": round(m("generated") / 1e3, 1),
            "reprefilled_k": round(m("reprefill") / 1e3, 1),
            "decode_kv_read_tb": round(m("reads") * KV_BYTES_PER_TOKEN / 1e12, 1),
            "cuts_per_episode": round(m("cuts"), 1),
            "decode_kv_read_tb_per_success":
                round(m("reads") * n * KV_BYTES_PER_TOKEN / 1e12 / succ, 1) if succ else None}


def config(run):
    path = Path(run) / "config.json"
    return json.load(open(path)) if path.exists() else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--ref")
    ap.add_argument("--episodes", help="episode file (default: the run's config.json)")
    ap.add_argument("--model", help="model dir, for the tokenizer of step 1 (default: the run's config.json)")
    ap.add_argument("--stop-long", default="")
    ap.add_argument("--spend-cap", type=int, default=0)
    ap.add_argument("--common", action="store_true")
    args = ap.parse_args()
    cfg = config(args.run)
    for run in [args.run] + ([args.ref] if args.ref else []):
        if not (Path(run) / "analysis/episodes.json").exists():
            model = args.model or config(run).get("model")
            if not model:
                sys.exit(f"{run} has no analysis/episodes.json and no model to extract it: pass --model")
            extract(run, model)
    episodes = args.episodes or cfg.get("episodes")
    if not episodes:
        sys.exit("no episode file: pass --episodes")
    stop = tuple(map(int, args.stop_long.split("x"))) if args.stop_long else None
    keys = episode_keys(episodes)
    raw = load(args.run, keys)
    raw_ref = load(args.ref, keys) if args.ref else None
    score = lambda rows: {k: cut(e, args.spend_cap, stop) for k, e in rows.items()}  # noqa: E731
    rows, ref = score(raw), (score(raw_ref) if raw_ref is not None else None)
    if args.common and ref:
        rows = {k: rows[k] for k in rows.keys() & ref.keys()}
    out = io.StringIO()
    with redirect_stdout(out):
        name = Path(args.run).resolve().name
        print(f"# {name}" + (f" ({cfg['method']})" if cfg.get("method") else ""))
        print("\n```")
        if len(rows) < len(keys):
            print(f"WARNING: {len(keys) - len(rows)} of {len(keys)} episodes missing from the run")
        rng = random.Random(0)
        summary(rows, rng)
        if ref is not None:
            paired(rows, ref, rng)
        print("```\n")
        table = []
        runs = [(args.ref, raw_ref), (args.run, raw)] if raw_ref is not None else [(args.run, raw)]
        if not all("context_rounds" in e for _, eps in runs for e in eps.values()):
            print("memory: not available (these records have no per-round context, context_rounds)")
            runs = []
        for run, eps in runs:
            es = [eps[k] for k in sorted(eps)]
            label = Path(run).resolve().name
            table.append(kv_summary(label, "measured", [measured(e) for e in es], sum(e["success"] for e in es)))
            if stop:
                ends = [(e, early_end(e, stop)) for e in es]
                table.append(kv_summary(f"{label} + early stop {args.stop_long}", "measured, offline cut",
                                        [measured(e, end) for e, end in ends],
                                        sum(e["success"] and end is None for e, end in ends)))
        cols = list(table[0]) if table else []
        if table:
            print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
        for r in table:
            print("| " + " | ".join("" if r[k] is None else str(r[k]) for k in cols) + " |")
    text = out.getvalue()
    (Path(args.run) / "analysis" / "summary.md").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
