"""Ideal prefix reuse: for every round t >= 1 of an episode, the longest common prefix (LCP) of round t's prompt with
round t-1's prompt + response, over round t's prompt length; summed over all rounds of all episodes (token-weighted).
Round 0 has no previous round and is left out. This is what a perfect prefix cache could reuse, independent of
vLLM's runtime state (preemption, restarts, other jobs).

The per-round lengths that context_loop.py records pin down each rebuild exactly: L_t = prompt of round t
(L_t = rebuilt[t-1] for t >= 1), g_t = generated tokens of round t, R_t = reasoning tokens of round t, and every
observation adds OBS = 620 tokens (state text + 2 x 256 image tokens + template; measured, constant to +-1).
    full context (append-only)  LCP_t = L_{t-1} + g_{t-1}
    k = 0                        LCP_t = L_{t-1}                (round t-1's reasoning is removed where it starts)
    k = 1                        LCP_1 = L_0 + g_0;  LCP_t = L_{t-2} - R_{t-3}  (t >= 2; round t-2's reasoning goes)
Full-context runs without a ctx record (the official loop) are split into rounds from the dumped text instead.
Manager runs (self / clm) edit the history freely and cannot be reconstructed from these lengths: n/a.

    python ideal_reuse.py <tokenizer dir> <label>=<dump.jsonl[,...]>[@dev|@test] ...
"""
import collections, glob, gzip, json, sys

OBS = 620


def records(paths):
    for p in paths:
        for line in (gzip.open if p.endswith(".gz") else open)(p, "rt"):
            yield json.loads(line)


def ctx_rounds(c):
    """(LCP_t, L_t) for t >= 1 from a ctx record."""
    g, R, rb, k = c["generated"], c["reasoning"], c["rebuilt"], c.get("k", -1)
    if len(rb) == 0:
        return []
    if c.get("context"):
        L0 = c["context"][0] - g[0]
    else:
        L0 = rb[0] - g[0] - OBS + (R[0] if k == 0 else 0)
    L = [L0] + rb[: len(g) - 1]
    out = []
    for t in range(1, len(L)):
        if k == 0:
            lcp = L[t - 1]
        elif k == 1:
            lcp = L[0] + g[0] if t == 1 else L[t - 2] - (R[t - 3] if t >= 3 else 0)
        else:
            lcp = L[t - 1] + g[t - 1]
        out.append((min(lcp, L[t]), L[t]))
    return out


def text_rounds(r, n, L0):
    """(LCP_t, L_t) for t >= 1 of an official full-context episode, from its dumped text."""
    parts = r["output"].split("\nuser\n")
    g = [n(parts[0]) + 1] + [n(p.split("\nassistant\n<think>\n", 1)[1]) + 1 for p in parts[1:] if "\nassistant\n<think>\n" in p]
    L = [L0]
    for s in range(len(g) - 1):
        L.append(L[-1] + g[s] + OBS)
    return [(L[t - 1] + g[t - 1], L[t]) for t in range(1, len(L))]


def main():
    tok_dir, specs = sys.argv[1], sys.argv[2:]
    n = None
    for spec in specs:
        label, _, rest = spec.partition("=")
        rest, _, split = rest.partition("@")
        paths = [p for x in rest.split(",") for p in sorted(glob.glob(x))]
        acc = collections.defaultdict(lambda: [0, 0, 0, 0])  # setting -> lcp, prompt, rounds, episodes
        seen = set()
        for r in records(paths):
            ep = r["extra_fields"]["episode"]; e = ep["env"]; c = ep.get("ctx")
            if split == "dev" and e["trial_id"] >= 10 or split == "test" and e["trial_id"] < 10:
                continue
            key = json.dumps(e, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            if c is None:
                if n is None:
                    from transformers import AutoTokenizer
                    tok = AutoTokenizer.from_pretrained(tok_dir)
                    n = lambda s: len(tok(s, add_special_tokens=False).input_ids)
                setting = "full context"
                rounds = text_rounds(r, n, n(r["input"]) + 2 * 256 + 10)
            else:
                ec = e.get("ctx") or {}
                m = ec.get("manager") or c.get("manager")
                setting = f"manager {m}" if m else f"k={c['k']} summary={int(bool(c['summary']))}"
                rounds = [] if m else ctx_rounds(c)
            a = acc[setting]
            a[0] += sum(x for x, _ in rounds); a[1] += sum(y for _, y in rounds); a[2] += len(rounds); a[3] += 1
        for s, (lcp, prompt, nr, ne) in sorted(acc.items()):
            v = f"{100 * lcp / prompt:5.1f}%" if prompt else "  n/a"
            print(f"{label:6s} {s:22s} episodes {ne:4d}  rounds {nr:5d}  ideal reuse {v}")


main()
