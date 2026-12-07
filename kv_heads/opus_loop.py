"""Opus writes KV rules, ORCD scores them, for N rounds (studies/kv_heads). Runs on the Mac; resumable from its files.

Per round K (state in opus/round<K>/):
  1. prompt.md   = opus_task.md + baseline scores + every earlier round's rules with their scores (search episodes only)
  2. response.json from `claude -p` (Opus 5.5, no tools, no MCP, no settings / CLAUDE.md / memory, empty cwd)
  3. rules/<name>.py extracted from the reply; rule_guard.py (static) and eval_rule.py --check (CPU, on bath) must
     pass, else the rule is recorded as invalid with the reason
  4. one ORCD job per valid rule (eval_rule_orcd.sbatch on the 10 search episodes) -> jobs.json
  5. wait for the jobs; a job that ends without all episodes is resubmitted once; scores.json = per-rule summary
Opus never sees the 5 held-out episodes (eps_select.txt); the final choice is scored on them separately.

    opus_loop.py --rounds 5
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "opus"
ORCD_K = "~/code/pear-bound/studies/kv_heads"
ORCD_E = "~/orcd/pool/pear_work/scratch/kv_evals"
BATH_K = "~/code/pear-bound/studies/kv_heads"
# KV-level windows of 1, 2, 3 rounds form the baseline curve; textwin2 is the one text-level control (same tokens as kvwin2)
BASELINES = ["identity_bf16", "fp8_full", "kvwin1", "kvwin2", "kvwin3", "textwin2", "streamingllm"]
RULES_PER_ROUND = 6
# (partition, GPU type, count): every rule is raced over these; scores are paired with identity_bf16 on the same type
# (no L40S: 2 x 44 GB ran out of memory on GPU 0 under device_map auto, and a racing job that starts first cancels
#  the siblings that would have fit)
GPU_SPECS = [("mit_preemptable", "a100", 1), ("mit_preemptable", "h100", 1), ("mit_preemptable", "h200", 1),
             ("mit_normal_gpu", "h200", 1), ("mit_preemptable", "rtx_pro_6000", 1),
             ("mit_preemptable", "b200", 1), ("mit_normal_gpu", "b200", 1)]
GPU_TYPES = sorted({t for _, t, _ in GPU_SPECS})
MODEL = "claude-opus-5-5"
KEYS = ["act_dlogp_round", "act_dlogp_round_min", "act_frac_rounds_worse", "act_frac_rounds_better", "kl_mean",
        "top1_agree", "mean_frac", "peak_frac"]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(RUN / "loop.log", "a") as f:
        f.write(line + "\n")


def sh(cmd, check=True, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd}\n{r.stdout}\n{r.stderr}")
    return r


def ssh(host, cmd, **kw):
    return sh(f"ssh -o ConnectTimeout=30 {host} {shlex.quote(cmd)}", **kw)


def search_eps():
    return (HERE / "eps_search.txt").read_text().split()


# ---------- scores ----------

def summarize(res, rule, ident=None):
    """per-rule summary over the search episodes from an eval_rule.py output dict. With ident (identity_bf16's
    output), the executed-action scores are paired differences against identity_bf16 per round: both come from the
    same scorer, so its rounding (fused attention vs the reference pass, about -0.01 to -0.03 per action block) cancels."""
    eps = search_eps()
    per = res.get(rule, {})
    errs = [v["error"] for v in per.values() if "error" in v]
    if errs:
        return {"error": errs[0]}
    done = [e for e in eps if e in per]
    if len(done) < len(eps):
        return {"error": f"scored {len(done)} of {len(eps)} episodes"}
    out = {k: round(sum(per[e][k] for e in eps) / len(eps), 4) for k in KEYS}
    if ident is not None and rule != "identity_bf16":
        ep_mean, mins, worse, better = [], [], [], []
        for e in eps:
            a = per[e]["act_dlogp_by_round"]; b = ident[e]["act_dlogp_by_round"]
            assert len(a) == len(b), (rule, e, len(a), len(b))
            dd = [x - y for x, y in zip(a, b)]
            ep_mean.append(sum(dd) / len(dd)); mins.append(min(dd))
            worse.append(sum(x < -0.1 for x in dd) / len(dd)); better.append(sum(x > 0.1 for x in dd) / len(dd))
            per[e] = {**per[e], "act_dlogp_round": ep_mean[-1]}
        out.update(act_dlogp_round=round(sum(ep_mean) / len(eps), 4), act_dlogp_round_min=round(min(mins), 4),
                   act_frac_rounds_worse=round(sum(worse) / len(eps), 4),
                   act_frac_rounds_better=round(sum(better) / len(eps), 4))
    else:
        out["act_dlogp_round_min"] = round(min(per[e]["act_dlogp_round_min"] for e in eps), 4)
    out["per_episode"] = {e: {"act_dlogp_round": round(per[e]["act_dlogp_round"], 4),
                              "mean_frac": round(per[e]["mean_frac"], 4)} for e in eps}
    return out


def identity_name(gtype):
    return "identity_bf16.json" if gtype == "a100" else f"identity_bf16__{gtype}.json"


def identity_results(gtype="a100", fetch_missing=True):
    """identity_bf16's per-episode output on GPU type gtype, or None while it is not complete"""
    loc = RUN / "round0" / identity_name(gtype)
    if fetch_missing and (not loc.exists() or "error" in summarize(json.loads(loc.read_text()), "identity_bf16")):
        fetch(f"{ORCD_E}/round0/{identity_name(gtype)}", loc)
    if not loc.exists() or "error" in summarize(json.loads(loc.read_text()), "identity_bf16"):
        return None
    return json.loads(loc.read_text())["identity_bf16"]


def ensure_identity_jobs():
    """submit identity_bf16 once per GPU type that has none yet (a100 exists from round 0)"""
    f = RUN / "identity_jobs.json"
    jobs = json.loads(f.read_text()) if f.exists() else {}
    for t in GPU_TYPES:
        if t == "a100" or t in jobs or identity_results(t) is not None:
            continue
        ids = []
        for part, gt, n in GPU_SPECS:
            if gt != t:
                continue
            r = ssh("engaging", f"cd {ORCD_K} && sbatch -J kve_identity_bf16__{t} -p {part} --gres=gpu:{t}:{n} "
                                f"--export=ALL,RULE=$HOME/{ORCD_K[2:]}/rules/identity_bf16.py,"
                                f"OUT=$HOME/{ORCD_E[2:]}/round0/{identity_name(t)},EPS=$HOME/{ORCD_K[2:]}/eps_search.txt "
                                f"eval_rule_orcd.sbatch")
            ids.append(r.stdout.split()[-1])
        jobs[t] = ids
        log(f"identity_bf16 on {t}: submitted {ids}")
    f.write_text(json.dumps(jobs, indent=1))
    return jobs


def fetch(path_remote, local):
    local.parent.mkdir(parents=True, exist_ok=True)
    r = sh(f"scp -q engaging:{path_remote} {local}", check=False)
    return r.returncode == 0 and local.exists()


def baseline_scores():
    """the round-0 baselines, all run on A100: paired with identity_bf16 on A100"""
    out = {}
    for b in BASELINES:
        loc = RUN / "round0" / f"{b}.json"
        if loc.exists() or b in ("identity_bf16", "fp8_full", "kvwin2", "textwin2"):   # the first four: A100 only
            if not loc.exists() or "error" in summarize(json.loads(loc.read_text()), b):
                fetch(f"{ORCD_E}/round0/{b}.json", loc)
            out[b] = summarize(json.loads(loc.read_text()), b, identity_results("a100")) if loc.exists() else {"error": "not scored"}
        else:                                      # later baselines were raced over GPU types: paired by type
            s = collect(0, b)
            if "error" not in s:
                out[b] = s
    return out


# ---------- prompt ----------

def table(rows):
    head = "| rule | act_dlogp_round | worst round | rounds worse | rounds better | KL | top-1 | mean_frac | peak_frac |"
    lines = [head, "|" + "---|" * 9]
    for name, s in rows.items():
        if "error" in s:
            lines.append(f"| {name} | invalid: {s['error'][:200]} |" + " |" * 7)
        else:
            lines.append(f"| {name} | {s['act_dlogp_round']:+.4f} | {s['act_dlogp_round_min']:+.3f} | "
                         f"{s['act_frac_rounds_worse']:.3f} | {s['act_frac_rounds_better']:.3f} | {s['kl_mean']:.4f} | "
                         f"{s['top1_agree']:.4f} | {s['mean_frac']:.3f} | {s['peak_frac']:.3f} |")
    return "\n".join(lines)


def per_episode_block(scores):
    eps = search_eps()
    lines = ["| rule | " + " | ".join(eps) + " |", "|" + "---|" * (len(eps) + 1)]
    for name, s in scores.items():
        if "per_episode" in s:
            lines.append(f"| {name} | " + " | ".join(
                f"{s['per_episode'][e]['act_dlogp_round']:+.3f} @ {s['per_episode'][e]['mean_frac']:.2f}" for e in eps) + " |")
    return "\n".join(lines)


def build_prompt(K, n_rounds):
    parts = [(HERE / "opus_task.md").read_text().strip(), "",
             "## Scores of the baselines (mean over the 10 search episodes)", "",
             "`identity_bf16` keeps the whole cache in bf16: every act_dlogp score below (baselines and yours) is the paired "
             "difference against it, per round, from the same scorer, so 0 = no change from the full bf16 cache "
             "(its own row shows the scorer's raw offset against the reference pass and is not a rule score); `fp8_full` "
             "is the deployment's cache; `kvwin2` keeps the fixed prefix and the last 2 rounds in the cache; "
             "`textwin2` is the same window at text level (prompt rebuilt, positions renumbered).", "",
             table(baseline_scores()), "",
             "Per episode (act_dlogp_round @ mean_frac):", "", per_episode_block(baseline_scores())]
    for j in range(1, K):
        d = RUN / f"round{j}"
        scores = json.loads((d / "scores.json").read_text())
        parts += ["", f"## Your round {j}", ""]
        for name in scores:
            f = d / "rules" / f"{name}.py"
            if f.exists():
                parts += [f"### {name}", "", "```python", f.read_text().strip(), "```", ""]
        parts += ["Scores (mean over the 10 search episodes):", "", table(scores), "",
                  "Per episode (act_dlogp_round @ mean_frac):", "", per_episode_block(scores)]
    parts += ["", f"## Now: round {K} of {n_rounds}", "",
              f"Write {RULES_PER_ROUND} new rules (new names, lowercase letters, digits and underscores). "
              "Learn from the scores above. At least 2 of the 6 must try an idea that does not follow the priors in the "
              "task. Before the code blocks, say in a few sentences what the scores so far taught you and what you "
              "test this round."]
    return "\n".join(parts)


# ---------- Opus ----------

SYSTEM = ("You are a research engineer designing KV-cache retention and quantization rules for a long-context "
          "vision-language robot policy. You answer with analysis and Python code blocks only; you have no tools.")


def call_opus(prompt, out):
    with tempfile.TemporaryDirectory() as cwd:
        cmd = ["claude", "-p", "--model", MODEL, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
               "--disable-slash-commands", "--no-session-persistence", "--system-prompt", SYSTEM,
               "--output-format", "json"]
        for attempt in range(3):
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=1800)
            try:
                d = json.loads(r.stdout)
            except json.JSONDecodeError:
                d = {"is_error": True, "result": r.stdout[-2000:] + r.stderr[-2000:]}
            if not d.get("is_error"):
                out.write_text(json.dumps(d, indent=1))
                return d
            log(f"opus call failed (attempt {attempt + 1}): {str(d.get('result'))[:300]}")
            time.sleep(60)
    raise RuntimeError("opus call failed 3 times")


def extract_rules(text, K):
    rules = {}
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        m = re.match(r"\s*#\s*name:\s*([a-z0-9_]{1,40})\s*\n", block)
        if not m:
            continue
        name = f"o{K}_{m.group(1)}"
        if name in rules or name in BASELINES:
            continue
        rules[name] = block
        if len(rules) == RULES_PER_ROUND:
            break
    return rules


# ---------- checks and jobs ----------

def validate(K, rules_dir):
    sys.path.insert(0, str(HERE))
    from rule_guard import check_source
    bad = {}
    ok = []
    for f in sorted(rules_dir.glob("*.py")):
        why = check_source(f.read_text())
        if why:
            bad[f.stem] = f"rejected by the static check: {why}"
        else:
            ok.append(f)
    if ok:  # CPU run on a synthetic episode (bath login node)
        rd = f"{BATH_K}/opus_rules/round{K}"
        ssh("bath", f"mkdir -p {rd}")
        sh(f"scp -q {' '.join(str(f) for f in ok)} bath:{rd}/")
        for f in list(ok):
            r = ssh("bath", f"cd {BATH_K} && CUDA_VISIBLE_DEVICES= timeout 300 <bath_data>/pear_work/envs/verl/bin/python "
                            f"eval_rule.py --check {rd}/{f.name} 2>&1 | tail -3", check=False)
            if '"ok": true' not in r.stdout:
                bad[f.stem] = "failed the CPU check: " + r.stdout.strip()[-400:]
                ok.remove(f)
    return ok, bad


def submit(K, rule_files, eps_file="eps_search.txt", tag=""):
    """one job per (rule, GPU spec), same job name per rule: the first to start cancels the others still pending"""
    rd = f"{ORCD_K}/opus_rules/round{K}"
    ssh("engaging", f"mkdir -p {rd} {ORCD_E}/round{K}{tag}")
    sh(f"scp -q {' '.join(str(f) for f in rule_files)} engaging:{rd}/")
    jobs = {}
    for f in rule_files:
        ids = []
        for part, t, n in GPU_SPECS:
            r = ssh("engaging", f"cd {ORCD_K} && sbatch -J kve_{f.stem}{tag} -p {part} --gres=gpu:{t}:{n} "
                                f"--export=ALL,RULE=$HOME/{rd[2:]}/{f.name},"
                                f"OUT=$HOME/{ORCD_E[2:]}/round{K}{tag}/{f.stem}__{t}.json,EPS=$HOME/{ORCD_K[2:]}/{eps_file} "
                                f"eval_rule_orcd.sbatch")
            ids.append(r.stdout.split()[-1])
        jobs[f.stem] = ids
    # plus one bundle per B200 partition that scores every rule of the round on a single GPU (2 at a time): one
    # scheduling win covers the round; it cancels the pending single-rule jobs it covers when it starts. Its ids go
    # into every rule's list, so wait_jobs keeps waiting while it runs.
    H = "~"
    lines = [f"kve_{f.stem}{tag} {H}/{rd[2:]}/{f.name} {H}/{ORCD_E[2:]}/round{K}{tag}/{f.stem}__b200.json "
             f"{H}/{ORCD_K[2:]}/{eps_file}" for f in rule_files]
    tf = HERE / f"bundle_round{K}{tag}.txt"
    tf.write_text("\n".join(lines) + "\n")
    sh(f"scp -q {tf} engaging:{ORCD_K[2:]}/{tf.name}")
    bids = []
    for part in ("mit_preemptable", "mit_normal_gpu"):
        r = ssh("engaging", f"cd {ORCD_K} && sbatch -J kvb_round{K}{tag} -p {part} --gres=gpu:b200:1 "
                            f"--export=ALL,TASKS={H}/{ORCD_K[2:]}/{tf.name},PAR=2 eval_bundle_orcd.sbatch")
        bids.append(r.stdout.split()[-1])
    jobs["__bundle__"] = bids
    return jobs


def wait_jobs(jobs, poll=180):
    """jobs: {name: job id or [job ids]}; returns when none is in the queue any more. A "__bundle__" entry (the
    round's B200 bundle) is waited for only while it runs: once every single-rule job has left the queue, a bundle
    still pending has nothing left to do and is cancelled."""
    bundle = set(jobs.get("__bundle__", []))
    want = {j for k, v in jobs.items() if k != "__bundle__" for j in (v if isinstance(v, list) else [v])}
    while True:
        r = ssh("engaging", "squeue -h -u $USER -o '%i %t'", check=False)
        if r.returncode != 0:
            time.sleep(poll); continue
        state = dict(l.split() for l in r.stdout.splitlines() if l.strip())
        running_bundle = {j for j in bundle if state.get(j) == "R"}
        if not (want & set(state)) and not running_bundle:
            pending = [j for j in bundle if j in state]
            if pending:
                ssh("engaging", "scancel " + " ".join(pending), check=False)
                log(f"cancelled the pending bundle {pending}: every rule's own job has finished")
            return
        time.sleep(poll)


def collect(K, name, tag=""):
    """the rule's complete result over GPU types, paired with identity_bf16 on the same type"""
    r = ssh("engaging", f"cd {ORCD_E}/round{K}{tag} 2>/dev/null && ls {name}.json {name}__*.json 2>/dev/null", check=False)
    best = {"error": "no output"}
    for fn in r.stdout.split():
        gtype = fn[len(name) + 2:-5] if "__" in fn else "a100"
        loc = RUN / f"round{K}{tag}" / "results" / fn
        fetch(f"{ORCD_E}/round{K}{tag}/{fn}", loc)
        if not loc.exists():
            continue
        res = json.loads(loc.read_text())
        raw = summarize(res, name)
        if "error" in raw:
            if best.get("error", "").startswith(("no output", "scored")) and not raw["error"].startswith("scored"):
                best = raw                                  # a rule error beats "incomplete"
            elif best.get("error") == "no output":
                best = raw
            continue
        ident = identity_results(gtype)
        if ident is None:
            return {"error": f"waiting for identity_bf16 on {gtype}", "gpu": gtype}
        out = summarize(res, name, ident)
        out["gpu"] = gtype
        return out
    return best


def run_round(K, n_rounds):
    d = RUN / f"round{K}"
    (d / "rules").mkdir(parents=True, exist_ok=True)
    if (d / "scores.json").exists():
        return
    if not (d / "response.json").exists():
        prompt = build_prompt(K, n_rounds)
        (d / "prompt.md").write_text(prompt)
        log(f"round {K}: calling Opus ({len(prompt)} chars)")
        resp = call_opus(prompt, d / "response.json")
        log(f"round {K}: Opus answered, cost ${resp.get('total_cost_usd', 0):.2f}")
    text = json.loads((d / "response.json").read_text())["result"]
    (d / "response.md").write_text(text)
    rules = extract_rules(text, K)
    for name, code in rules.items():
        if not (d / "rules" / f"{name}.py").exists():
            (d / "rules" / f"{name}.py").write_text(code)
    bad_f = d / "invalid.json"
    if not bad_f.exists():
        ok, bad = validate(K, d / "rules")
        bad_f.write_text(json.dumps(bad, indent=1))
    bad = json.loads(bad_f.read_text())
    ok = [d / "rules" / f"{n}.py" for n in rules if n not in bad]
    log(f"round {K}: {len(rules)} rules, {len(ok)} valid, invalid: {list(bad)}")
    jobs_f = d / "jobs.json"
    if not jobs_f.exists():
        jobs_f.write_text(json.dumps(submit(K, ok), indent=1))
        log(f"round {K}: submitted {json.loads(jobs_f.read_text())}")
    jobs = json.loads(jobs_f.read_text())
    ident_jobs = ensure_identity_jobs()
    for attempt in range(2):
        wait_jobs(jobs)
        scores, retry = {}, []
        for name in [n for n in jobs if n != "__bundle__"]:
            s = collect(K, name)
            while s.get("error", "").startswith("waiting for identity"):
                log(f"round {K}: {name} ran on {s['gpu']}; waiting for identity_bf16 there")
                wait_jobs({s["gpu"]: ident_jobs.get(s["gpu"], [])})
                s = collect(K, name)
                if s.get("error", "").startswith("waiting for identity") and \
                        not set(ident_jobs.get(s["gpu"], [])) & set(ssh("engaging", "squeue -h -u $USER -o %i").stdout.split()):
                    s = {"error": f"identity_bf16 on {s['gpu']} failed; rule not paired"}
            if "error" in s and s["error"].startswith(("scored", "no output")):
                retry.append(name)
            scores[name] = s
        if not retry or attempt == 1:
            break
        log(f"round {K}: resubmitting incomplete {retry}")
        jobs.update(submit(K, [d / "rules" / f"{n}.py" for n in retry]))
        jobs_f.write_text(json.dumps(jobs, indent=1))
        jobs = {n: jobs[n] for n in retry}
    for n, why in bad.items():
        scores[n] = {"error": why}
    (d / "scores.json").write_text(json.dumps(scores, indent=1))
    log(f"round {K}: scores\n{table(scores)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    RUN.mkdir(exist_ok=True)
    for K in range(1, a.rounds + 1):
        run_round(K, a.rounds)
    log("all rounds done")


if __name__ == "__main__":
    main()
