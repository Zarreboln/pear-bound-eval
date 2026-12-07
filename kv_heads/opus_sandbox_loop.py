"""Opus as an agent in the proposer sandbox writes KV rules; ORCD scores them; N rounds. The main search run.

Same scoring as opus_loop.py (which runs Opus without tools: kept as the comparison for round 1). Here Opus runs Claude
Code inside this project's own sandbox (sandbox/Dockerfile, image kv-proposer, launcher sandbox/run_proposer_kv.py: the AR harness's recipe plus CPU torch/transformers, independent of it): it sees one fresh workspace per round
and nothing else of the host; its only network is the Anthropic API. The workspace holds the 10 search episodes only
(transcripts, token structure, attention statistics), the scores of the baselines and of its own earlier rounds (paired
per round), its earlier rules, the scorer's code and tools/kv_check.py. The 5 held-out episodes are never in it.

State in opus_sb/round<K>/ (ws/, session.log, rules/, invalid.json, jobs.json, scores.json); ORCD outputs in
kv_evals/round<K>_sb/. Rule names s<K>_<name>.

    opus_sandbox_loop.py --rounds 5
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import opus_loop as L                                           # noqa: E402

sys.path.insert(0, str(HERE / "sandbox"))
import run_proposer_kv as RP                                    # noqa: E402  (this project's own copy and image)
L.RUN = HERE / "opus_sb"
TAG = "_sb"
ACCOUNT_FILE = Path.home() / ".claude_proposer_oauth_token_2"
SHOWN_BASELINES = ["fp8_full", "kvwin1", "kvwin2", "kvwin3", "streamingllm"]   # KV level only: text-level rules are out of scope   # the primary token's organization disallows subscriptions
SESSION_TIMEOUT = 60 * 60
PROBE = HERE / "results" / "probe_success15_fp8.pt"

AGENT_TASK = """
## How this round works (you are an agent with tools in a sandbox)

You have Read, Write, Edit, Glob, Grep and Bash in a container that sees only this directory (/work). There is no
internet except the API you run on. Python 3 with CPU torch is installed.

Your workspace:

- `data/episodes/<ep>.txt` - the 10 search episodes as text: every round and segment, tagged with its type, round,
  token range and length (images are placeholders). Read some: what does a round look like, what does the end of a
  reasoning run say, how long is each segment type?
- `data/episodes/<ep>.meta.pt` - their token structure (input_ids, seg, round, action, prefix_end), what the scorer uses.
- `data/probe/attention_search10.pt` - the attention probe's raw statistics on these 10 episodes (see
  `data/probe/README.md`): attention mass per full-attention layer, query head and key class (rounds back x segment),
  by distance, and on the first positions, for action and reasoning queries.
- `data/scores/` - every scored rule so far (the baselines and your earlier rounds): `SUMMARY.md` (the tables) and one
  JSON per rule with, per episode, the paired change of each round's action block (`dlogp_by_round`, rule minus the
  full bf16 cache on the same GPU type, in the order of `rounds`) and its KV cost.
- `rules_prev/` - the code of your earlier rules.
- `tools/eval_rule.py` - the scorer (read it for the exact semantics: quantization, cost, scoring);
  `tools/kv_check.py RULE.py ...` - runs a rule on the real token structure of all 10 episodes exactly as the scorer
  does and prints its exact mean_frac / peak_frac per episode, and runs the static check. It cannot compute the
  log-probability change (that needs the 27B model on a GPU). `tools/rule_guard.py` - the static check alone.

What to deliver, before you stop:

1. Exactly 6 rule files in `out/`, named `out/<name>.py` with `<name>` new, lowercase letters, digits and underscores
   (at most 40 characters). Each with a docstring: the idea, the progress information it keeps, its measured
   mean_frac. Every one must pass `python3 tools/kv_check.py out/<name>.py`; a rule that fails the static check or
   errors is lost.
2. `out/NOTES.md`: what the data and the scores so far taught you (with the evidence you looked at), and what each rule
   of this round tests.

Rules only see the 7 arguments of `assign` (no data files at scoring time); anything you learn from the data must go
into the code as logic or constants. You have about 45 minutes.
"""


def write_probe(ws):
    r = torch.load(PROBE)
    eps = L.search_eps()
    keep = ("mass_", "keys_", "dist_", "sink_", "nq_")
    out = {"full_layers": r["full_layers"], "dmax": r["dmax"], "ndist": r["ndist"], "nsink": r["nsink"],
           "segments": ["system", "state", "image", "reasoning", "answer", "template"],
           "episodes": {e: {k: v for k, v in r["episodes"][e].items() if k.startswith(keep) or k in ("T", "rounds")}
                        for e in eps}}
    (ws / "data" / "probe").mkdir(parents=True, exist_ok=True)
    torch.save(out, ws / "data" / "probe" / "attention_search10.pt")
    (ws / "data" / "probe" / "README.md").write_text("""# attention_search10.pt

torch.load -> {"full_layers": [16 model layer indices], "dmax": 40, "ndist": 19, "nsink": 8, "segments": [...],
"episodes": {ep: {...}}}. Per episode, for kind in ("action", "reasoning") (queries = the positions predicting the action
tokens, or a sample of 32 reasoning tokens per round from round 2 on):

- mass_<kind> [16 layers, 24 query heads, 41*6]: attention probability summed over the queries, by key class
  = rounds back (0..40, 40 = 40 or more) * 6 + segment id. Divide by nq_<kind>[layer] for the mean per query.
- keys_<kind> [16, 41*6]: number of visible keys per class, summed over the queries (for "lift" = mass share / key share).
- dist_<kind> [16, 24, 19]: attention by floor(log2(query position - key position + 1)).
- sink_<kind> [16, 24, 8]: attention on positions 0..7, summed over the queries.
- nq_<kind> [16]: number of queries. T: tokens; rounds: number of rounds.
Query head q uses KV head q // 6. The 4 KV heads of a layer are what a rule's kv_head indexes.
""")


def write_scores(ws, K):
    d = ws / "data" / "scores"; d.mkdir(parents=True, exist_ok=True)
    tables = ["# Scores so far (mean over the 10 search episodes)", "",
              "act_dlogp is paired per round against the full bf16 cache on the same GPU type: 0 = no change.", "",
              "## Baselines", "", L.table({b: v for b, v in L.baseline_scores().items() if b in SHOWN_BASELINES})]

    def dump(name, res_file, gtype, summary):
        res = json.loads(res_file.read_text())[name]
        ident = L.identity_results(gtype)
        per = {}
        for e in L.search_eps():
            a, b = res[e]["act_dlogp_by_round"], ident[e]["act_dlogp_by_round"]
            per[e] = {"rounds": sorted(set(res[e]["round_tok"])), "dlogp_by_round": [round(x - y, 4) for x, y in zip(a, b)],
                      "mean_frac": res[e]["mean_frac"], "peak_frac": res[e]["peak_frac"]}
        (d / f"{name}.json").write_text(json.dumps({"rule": name, "gpu": gtype, "summary":
                                                    {k: v for k, v in summary.items() if k != "per_episode"},
                                                    "per_episode": per}, indent=1))

    bs = L.baseline_scores()
    for b in SHOWN_BASELINES:
        if b in bs and "error" not in bs[b]:
            g = bs[b].get("gpu", "a100")
            f = L.RUN / "round0" / "results" / f"{b}__{g}.json"
            dump(b, f if f.exists() else L.RUN / "round0" / f"{b}.json", g, bs[b])
    for j in range(1, K):
        sc = json.loads((L.RUN / f"round{j}" / "scores.json").read_text())
        tables += ["", f"## Your round {j}", "", L.table(sc)]
        for name, s in sc.items():
            if "error" not in s:
                fn = f"{name}__{s['gpu']}.json"
                f = L.RUN / f"round{j}{TAG}" / "results" / fn
                if not f.exists():
                    f = L.RUN / f"round{j}{TAG}" / "results" / f"{name}.json"
                dump(name, f, s["gpu"], s)
    (d / "SUMMARY.md").write_text("\n".join(tables) + "\n")


def build_ws(K, n_rounds):
    ws = L.RUN / f"round{K}" / "ws"
    if ws.exists():
        shutil.rmtree(ws)
    shutil.copytree(HERE / "ws_template", ws)
    write_probe(ws)
    write_scores(ws, K)
    (ws / "rules_prev").mkdir()
    for j in range(1, K):
        for f in (L.RUN / f"round{j}" / "rules").glob("*.py"):
            shutil.copy(f, ws / "rules_prev" / f.name)
    (ws / "out").mkdir()
    task = (HERE / "opus_task.md").read_text().strip()
    task = task.replace("Each round you write 6 rules as Python files. We score them offline and send you the scores; you then "
                        "write\nthe next 6. There are 5 rounds.",
                        f"Each round you write 6 rules as Python files; we score them offline and the scores are in your "
                        f"workspace next round. This is round {K} of {n_rounds}.")
    task = task[:task.index("## Output format")].rstrip()
    (ws / "TASK.md").write_text(task + "\n" + AGENT_TASK +
                                f"\nThis is round {K} of {n_rounds}. At least 2 of your 6 rules must try an idea that "
                                "does not follow the priors in this task.\n")
    return ws


def result_watchdog(log, stop_evt, out_dir, grace=60):
    """the agent can leave a background wait running after its final answer, which keeps `claude -p` (and the
    container) alive: once the log has the final result line, give it `grace` seconds, then stop this loop's container"""
    import os, subprocess, threading
    def watch():
        seen = None
        while not stop_evt.is_set():
            if seen is None and log.exists() and '"type":"result"' in log.read_text(errors="ignore")[-20000:] \
                    and list(out_dir.glob("*.py")):          # finished with rules (not a usage-limit stop)
                seen = time.time()
            if seen is not None and time.time() - seen > grace:
                r = subprocess.run(f"PATH=$HOME/.docker/bin:$PATH docker ps -q --filter name=proposer-{os.getpid()}-",
                                   shell=True, capture_output=True, text=True)
                for cid in r.stdout.split():
                    L.log(f"watchdog: session finished {grace}s ago but its container is still up; stopping it")
                    subprocess.run(f"PATH=$HOME/.docker/bin:$PATH docker stop -t 5 {cid}", shell=True, capture_output=True)
                return
            stop_evt.wait(10)
    t = threading.Thread(target=watch, daemon=True); t.start()
    return t


def run_session(ws, log):
    import threading
    stop_evt = threading.Event()
    result_watchdog(log, stop_evt, ws / "out")
    try:
        return _run_session(ws, log)
    finally:
        stop_evt.set()


def _run_session(ws, log):
    acct = ("token_2", "CLAUDE_CODE_OAUTH_TOKEN", ACCOUNT_FILE)
    prompt = "Follow the instructions in TASK.md (they are repeated here).\n\n" + (ws / "TASK.md").read_text()
    for attempt in range(6):
        rc = RP._run_once(ws, log, "claude-opus-5-5", SESSION_TIMEOUT, True, acct, prompt)
        outs = list((ws / "out").glob("*.py"))
        t = RP.limit_reset(log)
        if t is not None:
            import datetime as dt
            wait = (t - dt.datetime.now(dt.timezone.utc)).total_seconds() + 180
            L.log(f"usage limit; waiting {wait / 60:.0f} min"); time.sleep(max(60, wait)); continue
        if outs:
            return rc
        L.log(f"session ended without rules (rc={rc}); log tail: {log.read_text()[-400:]}")
        time.sleep(60)
    raise RuntimeError("sandbox session failed")


def session_cost(log):
    for line in reversed(log.read_text().splitlines()):
        if line.startswith("{") and '"type":"result"' in line:
            try:
                return json.loads(line).get("total_cost_usd", 0)
            except json.JSONDecodeError:
                pass
    return 0


def run_round(K, n_rounds):
    d = L.RUN / f"round{K}"
    (d / "rules").mkdir(parents=True, exist_ok=True)
    if (d / "scores.json").exists():
        return
    log = d / "session.log"
    if not (d / "rules_extracted").exists():
        ws = d / "ws"
        done = ws / "out"
        if len(list(done.glob("*.py"))) >= L.RULES_PER_ROUND and (done / "NOTES.md").exists():
            # resumed after an interruption: the session had already written its rules and notes, keep them
            L.log(f"round {K}: resuming, the earlier session's {len(list(done.glob('*.py')))} rules and notes are "
                  f"in its workspace; not starting a new session")
        else:
            ws = build_ws(K, n_rounds)
            L.log(f"round {K}: sandbox session starting")
            run_session(ws, log)
            L.log(f"round {K}: session done, cost ${session_cost(log):.2f}")
        for f in sorted((ws / "out").glob("*.py"))[:L.RULES_PER_ROUND]:
            stem = re.sub(r"^s\d+_", "", re.sub(r"[^a-z0-9_]", "_", f.stem.lower()))[:40]
            shutil.copy(f, d / "rules" / f"s{K}_{stem}.py")
        if (ws / "out" / "NOTES.md").exists():
            shutil.copy(ws / "out" / "NOTES.md", d / "NOTES.md")
        (d / "rules_extracted").write_text("ok")
    bad_f = d / "invalid.json"
    if not bad_f.exists():
        text_rules = {f.stem: "text-level rule (TEXT_WINDOW): out of scope, rules act on the KV cache only"
                      for f in (d / "rules").glob("*.py") if "TEXT_WINDOW" in f.read_text()}
        for n in text_rules:
            (d / "rules_excluded").mkdir(exist_ok=True)
            (d / "rules" / f"{n}.py").rename(d / "rules_excluded" / f"{n}.py")
        ok, bad = L.validate(f"{K}{TAG}", d / "rules")
        bad.update(text_rules)
        bad_f.write_text(json.dumps(bad, indent=1))
    bad = json.loads(bad_f.read_text())
    ok = [f for f in sorted((d / "rules").glob("*.py")) if f.stem not in bad]
    L.log(f"round {K}: {len(ok) + len(bad)} rules, {len(ok)} valid, invalid: {list(bad)}")
    jobs_f = d / "jobs.json"
    if not jobs_f.exists():
        jobs_f.write_text(json.dumps(L.submit(K, ok, tag=TAG), indent=1))
        L.log(f"round {K}: submitted {len(ok)} rules")
    jobs = json.loads(jobs_f.read_text())
    ident_jobs = L.ensure_identity_jobs()
    for attempt in range(2):
        L.wait_jobs(jobs)
        scores, retry = {}, []
        for name in [n for n in jobs if n != "__bundle__"]:
            s = L.collect(K, name, TAG)
            while s.get("error", "").startswith("waiting for identity"):
                L.wait_jobs({s["gpu"]: ident_jobs.get(s["gpu"], [])})
                s2 = L.collect(K, name, TAG)
                if s2.get("error", "").startswith("waiting for identity") and \
                        not set(ident_jobs.get(s["gpu"], [])) & set(L.ssh("engaging", "squeue -h -u $USER -o %i").stdout.split()):
                    s2 = {"error": f"identity_bf16 on {s['gpu']} failed; rule not paired"}
                s = s2
            if "error" in s and s["error"].startswith(("scored", "no output")):
                retry.append(name)
            scores[name] = s
        if not retry or attempt == 1:
            break
        L.log(f"round {K}: resubmitting incomplete {retry}")
        new = L.submit(K, [d / "rules" / f"{n}.py" for n in retry], tag=TAG)
        jobs.update(new); jobs_f.write_text(json.dumps(jobs, indent=1))
        jobs = new
    for n, why in bad.items():
        scores[n] = {"error": why}
    (d / "scores.json").write_text(json.dumps(scores, indent=1))
    L.log(f"round {K}: scores\n{L.table(scores)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    L.RUN.mkdir(exist_ok=True)
    for K in range(1, a.rounds + 1):
        run_round(K, a.rounds)
    L.log("all rounds done")


if __name__ == "__main__":
    main()
