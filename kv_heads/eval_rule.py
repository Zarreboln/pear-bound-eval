"""Score mixed-precision KV rules on rebuilt episodes by teacher forcing (studies/kv_heads).

A rule is a Python file defining

    def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
        # layer: 0..15 (index among PEAR's 16 full-attention layers); kv_head: 0..3
        # per key of the rounds up to the query's round, LongTensors [S]:
        #   k_seg  segment: 0 system, 1 state, 2 image, 3 reasoning, 4 answer, 5 template
        #   k_back rounds between the key's round and the query's round (0 = the round being generated)
        #   k_pos  index of the key inside its segment run (a run = consecutive tokens of one segment)
        #   k_len  length of that run
        #   k_prefix  BoolTensor: the fixed prefix (system prompt + first observation, as the context methods keep it)
        return codes  # LongTensor [S]: 0 drop, 2 int2, 4 int4, 8 fp8

A rule file may instead define TEXT_WINDOW = R: the text-level window of the context methods (no KV rule). Each round
r > R is then scored on its own forward over the rebuilt prompt: the fixed prefix + the tokens of rounds r-R..r, as
the loop would send it after a cut (positions renumbered, everything recomputed). Its KV twin, keeping the same tokens
in place, is a rule returning 8 where k_prefix | (k_back <= R).

Interface v2 (from evolution round 5; every v1 rule still runs unchanged). assign may also declare, by name or with
**extra, any of these keyword arguments; only the declared ones are computed and passed:
    k_round  LongTensor [S]: the key's absolute round;   q_round: int, the query's round
    k_abs    LongTensor [S]: the key's absolute token position
    k_para   LongTensor [S]: paragraph index of the key inside its run, counted from the run's end (0 = the last
             paragraph; paragraphs are split at tokens containing a blank line); 0 in runs without a break
    k_score  FloatTensor [S]: attention mass this KV head has given the key so far: the sum, over the action-predicting
             queries of all earlier rounds, of their attention probability under the rule's own cache (mean over the
             query heads of the group). 0 for keys of the current round and for keys not kept when those queries ran.
             Computed on the GPU only; tools that run without the model (kv_check, --check) pass a deterministic
             pseudo-random score, so a rule's cost is exact there only if it does not depend on the score's values.
and may return (k_codes, v_codes) instead of one codes tensor: K and V at separate precisions (a key is dropped only
if both are 0; one 0 and one not is an error).
A rule file that sets CURRENT_ROUND = True also controls the keys of the round being generated, except its action
block and the LOCAL tokens before it (always fp8: the tokens being written and their local window).

Keys of the round being generated (k_back == 0) otherwise always stay fp8 (the deployment's KV dtype). A key's code may change
as it ages (as a deployed cache would requantize or drop it); queries of round r see the keys as the rule sets them
for round r. The 16 full-attention layers run a reference attention under the rule (fake quantization: fp8 e4m3 at scale 1.0
with saturation, as vLLM's kv_cache_dtype=fp8_e4m3 without calibration; int4/int2 asymmetric min-max, K per channel over groups of 32 tokens and V per token over groups
of 64 channels, as KIVI); the 48 linear-attention layers are untouched.

Per rule and episode:
  KL(ref || rule) at the action tokens, both renormalized over the reference's top-256 (ref = probe.py's full-context bf16 pass),
  top-1 agreement there, and the KV the rule keeps: bytes per decoded token, averaged over the decoded tokens of
  every round, and the peak, both as a fraction of a full fp8 cache. Per action token: its KL and round (kl_tok,
  round_tok), to compare rules on the same tokens.

    eval_rule.py OUT.json PROBE.pt RULE.py [RULE.py ...] --eps EP_DIR... [--model DIR] [--chunk 128]
    eval_rule.py --check RULE.py        (CPU: runs the rule on a synthetic episode and validates its output)

Results are saved after every (rule, episode) and reused on restart.
"""
import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import torch
from transformers import AttentionInterface, AutoModelForImageTextToText
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from lm_logits import logits_at
import fp8_ref  # FP8 checkpoints: plain-torch block-FP8 linear, no hub kernel

fp8_ref.install()

CODES = (0, 2, 4, 8)
LOCAL = 64
EXTRA = ("k_round", "q_round", "k_abs", "k_para", "k_score", "k_score_max", "k_score_reason", "k_num")
SCORES = {"k_score": "mean", "k_score_max": "max", "k_score_reason": "reason"}
REASON_Q = 256          # reasoning queries per round that feed k_score_reason (evenly spaced over its reasoning)
_para_file = Path(__file__).resolve().parent / "para_ids.json"
_ids = json.loads(_para_file.read_text()) if _para_file.exists() else {}
PARA_IDS = torch.tensor(_ids["para_break_ids"]) if "para_break_ids" in _ids else None
DIGIT_IDS = torch.tensor(_ids["digit_ids"]) if "digit_ids" in _ids else None
HEAD_DIM = 256
KV_HEADS = 4
N_FULL = 16
# bytes per token per KV head (K and V): values + quantization metadata (fp16 scale and zero point)
#   int: K per channel per 32-token group -> 2*2*256/32 B per token; V per token per 64-channel group -> 2*2*4 B
def bytes_table(d):
    return {0: 0.0, 2: 2 * d * 2 / 8 + 2 * 2 * d / 32 + 2 * 2 * d / 64, 4: 2 * d * 4 / 8 + 2 * 2 * d / 32 + 2 * 2 * d / 64,
            8: 2 * d * 1.0, 16: 2 * d * 2.0}


def kv_bytes_tables(d):
    """bytes per token per KV head for K alone and V alone (their sum is bytes_table)"""
    kb = {0: 0.0, 2: d * 2 / 8 + 2 * 2 * d / 32, 4: d * 4 / 8 + 2 * 2 * d / 32, 8: d * 1.0, 16: d * 2.0}
    vb = {0: 0.0, 2: d * 2 / 8 + 2 * 2 * d / 64, 4: d * 4 / 8 + 2 * 2 * d / 64, 8: d * 1.0, 16: d * 2.0}
    return kb, vb


BYTES = bytes_table(HEAD_DIM)
STATE = {}


def load_rule(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "assign") and not hasattr(mod, "TEXT_WINDOW"):
        raise ValueError(f"{path}: defines neither assign nor TEXT_WINDOW")
    if hasattr(mod, "assign"):
        import inspect
        ps = inspect.signature(mod.assign).parameters
        anykw = any(p.kind == p.VAR_KEYWORD for p in ps.values())
        mod.WANTS = tuple(x for x in EXTRA if anykw or x in ps)
    return mod


def seg_runs(seg):
    """index of each token inside its run of equal segment labels, and the run's length"""
    T = len(seg)
    start = torch.ones(T, dtype=torch.bool)
    start[1:] = seg[1:] != seg[:-1]
    run_id = start.long().cumsum(0) - 1
    run_start = torch.nonzero(start).flatten()
    run_len = torch.diff(torch.cat([run_start, torch.tensor([T])]))
    pos = torch.arange(T) - run_start[run_id]
    return pos, run_len[run_id]


def round_bounds(rnd):
    """[start, end) of each round's tokens (rounds are contiguous)"""
    R = int(rnd.max()) + 1
    ends = torch.searchsorted(rnd.contiguous(), torch.arange(R), right=True)
    starts = torch.cat([torch.tensor([0]), ends[:-1]])
    return starts.tolist(), ends.tolist()


_MONO = {}
_RANK = {0: 0, 2: 1, 4: 2, 8: 3, 16: 4}
_CODE = torch.tensor([0, 2, 4, 8, 16])


def monotone(key, r, kc, vc):
    """a deployed cache can only lower a key's precision or drop it, never raise it or bring it back: each key's K and
    V code is capped by its code at the previous round (and a key dropped once stays dropped)"""
    if r == 0:                                   # a new pass over an episode: forget other episodes' codes
        for k in [k for k in _MONO if k[0] != key[0]]:
            del _MONO[k]
    prev = _MONO.get(key)
    if r > 0 and prev is not None and prev[0] == r - 1:
        pk, pv = prev[1], prev[2]
        n = len(pk)
        rk = torch.minimum(_RANK_T[kc[:n]], _RANK_T[pk]); rv = torch.minimum(_RANK_T[vc[:n]], _RANK_T[pv])
        gone = (rk == 0) | (rv == 0)
        rk = torch.where(gone, 0, rk); rv = torch.where(gone, 0, rv)
        kc = kc.clone(); vc = vc.clone()
        kc[:n] = _CODE[rk]; vc[:n] = _CODE[rv]
    _MONO[key] = (r, kc, vc)
    return kc, vc


_RANK_T = torch.zeros(17, dtype=torch.long)
for _c, _r in _RANK.items():
    _RANK_T[_c] = _r


def pseudo_score(layer, head, r, end, ep, salt=0):
    """stand-in for k_score where no model runs: deterministic, 0 on the current round"""
    g = torch.Generator().manual_seed(1000003 * layer + 7919 * head + r + 104729 * salt)
    s = torch.rand(end, generator=g) * 0.01
    s[ep["round"][:end] == r] = 0
    return s


def codes_for(assign, layer, head, r, ep, identity=False, score=None, mod=None):
    """the rule's (K codes, V codes) for the keys of rounds <= r as seen by queries of round r; validated.
    mod: the rule module (for WANTS / CURRENT_ROUND); score: {"mean"|"max"|"reason": [>= end]} for this layer and
    head, or None. Codes are made monotone over rounds (see monotone)."""
    end = ep["ends"][r]
    if identity:
        c = torch.full((end,), 16, dtype=torch.long)
        return c, c
    k_back = r - ep["round"][:end]
    wants = getattr(mod, "WANTS", ())
    kw = {}
    for x in wants:
        if x == "k_round":
            kw[x] = ep["round"][:end]
        elif x == "q_round":
            kw[x] = r
        elif x == "k_abs":
            kw[x] = torch.arange(end)
        elif x == "k_para":
            kw[x] = ep["para"][:end]
        elif x in SCORES:
            kw[x] = (score[SCORES[x]][:end].float().cpu() if score is not None
                     else pseudo_score(layer, head, r, end, ep, salt=list(SCORES).index(x)))
        elif x == "k_num":
            kw[x] = ep["num"][:end]
    out = assign(layer, head, ep["seg"][:end], k_back, ep["pos"][:end], ep["len"][:end], ep["prefix"][:end], **kw)
    if isinstance(out, (tuple, list)):
        if len(out) != 2:
            raise ValueError("rule must return codes or (k_codes, v_codes)")
        kc, vc = (torch.as_tensor(x).long().reshape(-1) for x in out)
    else:
        kc = torch.as_tensor(out).long().reshape(-1); vc = kc
    for c in (kc, vc):
        if c.numel() != end:
            raise ValueError(f"rule returned {c.numel()} codes for {end} keys")
        bad = ~torch.isin(c, torch.tensor(CODES))
        if bad.any():
            raise ValueError(f"rule returned codes outside {CODES}: {c[bad].unique().tolist()}")
    if ((kc == 0) != (vc == 0)).any():
        raise ValueError("K dropped but V kept (or the reverse): drop both or neither")
    if getattr(mod, "CURRENT_ROUND", False):
        forced = (k_back == 0) & (torch.arange(end) >= ep["act_start"][r] - LOCAL)
    else:
        forced = k_back == 0
    eight = torch.full_like(kc, 8)
    kc, vc = torch.where(forced, eight, kc), torch.where(forced, eight, vc)
    return monotone((id(ep["seg"]), id(mod), layer, head), r, kc, vc)


def fake_fp8(x):
    """x [Hkv, T, D] through e4m3 at scale 1.0, saturating (vLLM's fp8_e4m3 KV cache without calibration)"""
    return x.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(x.dtype)


def fake_int(x, bits, axis_group):
    """asymmetric min-max; axis_group 'k': per channel over 32-token groups; 'v': per token over 64-channel groups"""
    H, T, D = x.shape
    xf = x.float()
    if axis_group == "k":
        pad = (-T) % 32
        xp = torch.nn.functional.pad(xf, (0, 0, 0, pad)).view(H, -1, 32, D)
        lo, hi = xp.amin(2, keepdim=True), xp.amax(2, keepdim=True)
    else:
        g = min(64, D)
        xp = xf.view(H, T, D // g, g)
        lo, hi = xp.amin(3, keepdim=True), xp.amax(3, keepdim=True)
    n = 2 ** bits - 1
    s = (hi - lo).clamp(min=1e-6) / n
    q = ((xp - lo) / s).round().clamp(0, n) * s + lo
    q = q.view(H, -1, D)[:, :T] if axis_group == "k" else q.view(H, T, D)
    return q.to(x.dtype)


def score_acc(layer, Hkv, T, device):
    """the score accumulators of this layer, {"mean"|"max"|"reason": [Hkv, T]} (None when the rule reads no score)"""
    if not set(SCORES) & set(getattr(STATE.get("mod"), "WANTS", ())):
        return None
    return {k: torch.zeros(Hkv, T, dtype=torch.float32, device=device) for k in ("mean", "max", "reason")}


def rule_codes(layer, r, Hkv, acc, device):
    """K and V codes [Hkv, e0] of round r (k_score = what acc holds now: rounds < r); records their counts"""
    kv = [codes_for(STATE["assign"], layer, h, r, STATE["ep"], STATE["identity"],
                    None if acc is None else {k: v[h] for k, v in acc.items()}, STATE.get("mod")) for h in range(Hkv)]
    kcodes = torch.stack([a for a, _ in kv]).to(device)
    vcodes = torch.stack([b for _, b in kv]).to(device)
    if STATE["record"]:
        STATE["codes_count"][layer, r] = torch.stack(
            [torch.stack([(x == c).sum(1) for c in (0, 2, 4, 8, 16)], 1) for x in (kcodes, vcodes)], 1).cpu()
    return kcodes, vcodes


def accumulate(acc, h, q_group, kk, idx, r, scaling, layer=None):
    """add to acc[h] the attention mass that round r's action-predicting queries give the kept keys idx
    (explicit softmax over the kept keys, causal, mean over the group's query heads)"""
    def probs(q):
        q = q.to(kk.device)
        sc = torch.einsum("gnd,td->gnt", q_group[:, q].float(), kk.float()) * scaling
        sc.masked_fill_(~(idx[None, None, :] <= q[None, :, None]), float("-inf"))
        return sc.softmax(-1)                                # [group, n, kept]
    if acc is not None:                                      # reasoning queries: k_score_reason
        qr = STATE.get("q_reas_by_round", {}).get(r)
        if qr is not None and len(qr):
            acc["reason"][h, idx] += probs(qr).mean(0).sum(0)
    qa = STATE["q_act_by_round"].get(r)
    if qa is None or len(qa) == 0:
        return
    p = probs(qa)
    mass = p.mean(0).sum(0)
    if acc is not None:
        acc["mean"][h, idx] += mass
        acc["max"][h, idx] += p.max(0).values.sum(0)
    if STATE.get("dump") is not None and layer is not None:   # --dump-attn: per layer, round and key
        STATE["dump"][layer, r, idx.cpu()] += mass.float().cpu()


def rule_attention(module, query, key, value):
    """Same result as rule_attention_ref (the plain-math reference, --ref-attn), computed with PyTorch's fused SDPA:
    per round and KV head, gather the keys the rule keeps, each at its code's precision, and attend over just those,
    with a mask only for causality inside the round. Dropped keys cost nothing; no [queries x T] score matrix is
    materialized in fp32 (the reference's cost grows with T^2 in memory traffic: hours on a 150k-token episode)."""
    import torch.nn.functional as F
    ep = STATE["ep"]
    layer = STATE["layer_of"][module.layer_idx]
    H, T, D = query.shape[1], query.shape[2], query.shape[3]
    Hkv = key.shape[1]
    group = H // Hkv
    k, v = key[0], value[0]
    variants = {16: (k, v), 8: (fake_fp8(k), fake_fp8(v)), 4: (fake_int(k, 4, "k"), fake_int(v, 4, "v")),
                2: (fake_int(k, 2, "k"), fake_int(v, 2, "v"))}
    out = torch.empty(1, H, T, D, dtype=query.dtype, device=query.device)
    qchunk = STATE.get("qchunk", 4096)
    acc = score_acc(layer, Hkv, T, k.device)
    for r, (s0, e0) in enumerate(zip(ep["starts"], ep["ends"])):
        kcodes, vcodes = rule_codes(layer, r, Hkv, acc, k.device)  # [Hkv, e0] each
        for h in range(Hkv):
            idx = torch.nonzero(kcodes[h] != 0).flatten()    # kept key positions, ascending
            kch, vch = kcodes[h, idx], vcodes[h, idx]
            kk = torch.empty(len(idx), D, dtype=k.dtype, device=k.device)
            vv = torch.empty_like(kk)
            for c, (kc, vc) in variants.items():
                m = kch == c
                if m.any():
                    kk[m] = kc[h, idx[m]]
                m = vch == c
                if m.any():
                    vv[m] = vc[h, idx[m]]
            hs = slice(h * group, (h + 1) * group)
            if acc is not None or STATE.get("dump") is not None:
                accumulate(acc, h, query[0, hs], kk, idx, r, module.scaling, layer)
            for c0 in range(s0, e0, qchunk):
                c1 = min(c0 + qchunk, e0)
                qpos = torch.arange(c0, c1, device=k.device)
                allowed = idx[None, :] <= qpos[:, None]       # [n, kept]: keys before the round all pass
                out[0, hs, c0:c1] = F.scaled_dot_product_attention(
                    query[0, hs, c0:c1][None], kk[None, None].expand(1, group, -1, -1),
                    vv[None, None].expand(1, group, -1, -1), attn_mask=allowed[None, None],
                    scale=module.scaling)[0]
    return out.transpose(1, 2)                               # [1, T, H, D], as the reference


def rule_attention_ref(module, query, key, value):
    """query [1, H, T, D], key/value [1, Hkv, T, D] after RoPE -> output [1, T, H, D] under the current rule"""
    ep = STATE["ep"]
    layer = STATE["layer_of"][module.layer_idx]
    H, T, D = query.shape[1], query.shape[2], query.shape[3]
    Hkv = key.shape[1]
    group = H // Hkv
    k, v = key[0], value[0]
    variants = {16: (k, v), 8: (fake_fp8(k), fake_fp8(v)), 4: (fake_int(k, 4, "k"), fake_int(v, 4, "v")),
                2: (fake_int(k, 2, "k"), fake_int(v, 2, "v"))}
    out = torch.empty(T, H, D, dtype=query.dtype, device=query.device)
    chunk = STATE["chunk"]
    acc = score_acc(layer, Hkv, T, k.device)
    for r, (s0, e0) in enumerate(zip(ep["starts"], ep["ends"])):
        kcodes, vcodes = rule_codes(layer, r, Hkv, acc, k.device)
        keff = torch.zeros(Hkv, e0, D, dtype=k.dtype, device=k.device)
        veff = torch.zeros_like(keff)
        for c, (kc, vc) in variants.items():
            m = kcodes == c
            if m.any():
                keff[m] = kc[:, :e0][m]
            m = vcodes == c
            if m.any():
                veff[m] = vc[:, :e0][m]
        keep = (kcodes != 0)                                 # [Hkv, e0]
        if acc is not None:
            for h in range(Hkv):
                idx = torch.nonzero(keep[h]).flatten()
                accumulate(acc, h, query[0, h * group:(h + 1) * group], keff[h, idx], idx, r, module.scaling)
        keff = keff.repeat_interleave(group, 0); veff = veff.repeat_interleave(group, 0)
        keep_h = keep.repeat_interleave(group, 0)            # [H, e0]
        kpos = torch.arange(e0, device=k.device)
        for c0 in range(s0, e0, chunk):
            c1 = min(c0 + chunk, e0)
            q = query[0][:, c0:c1]                           # [H, n, D]
            sc = torch.einsum("hnd,htd->hnt", q, keff).float() * module.scaling
            allowed = keep_h[:, None, :] & (kpos[None, None, :] <= torch.arange(c0, c1, device=k.device)[None, :, None])
            sc.masked_fill_(~allowed, float("-inf"))
            p = sc.softmax(-1).to(veff.dtype)
            out[c0:c1] = torch.einsum("hnt,htd->nhd", p, veff)
    return out[None]


INNER_NAME = ["flash_attention_2"]


def make_attention(inner):
    def attn(module, query, key, value, attention_mask, **kw):
        if STATE.get("on") and getattr(module, "layer_idx", None) in STATE.get("layer_of", {}):
            with torch.no_grad():
                f = rule_attention_ref if STATE.get("ref_attn") else rule_attention
                return f(module, query, key, value), None
        # transformers looks the flash kernel up by config._attn_implementation ("rule" here): name the real one
        cfg = module.config
        saved, cfg._attn_implementation = cfg._attn_implementation, INNER_NAME[0]
        try:
            return inner(module, query, key, value, attention_mask, **kw)
        finally:
            cfg._attn_implementation = saved
    return attn


def prepare(d, prefix_end=None):
    """per-token labels; prefix_end: tokens [0, prefix_end) are the fixed prefix (system prompt + first user turn)"""
    seg, rnd = d["seg"].long(), d["round"].long()
    pos, ln = seg_runs(seg)
    starts, ends = round_bounds(rnd)
    T = len(seg)
    if prefix_end is None:
        prefix_end = int(torch.nonzero((seg == 3) | (seg == 4))[0]) if ((seg == 3) | (seg == 4)).any() else T
    prefix = torch.arange(T) < prefix_end
    # paragraph index from the end of the run: number of paragraph-break tokens after the key inside its run
    para = torch.zeros(T, dtype=torch.long)
    if PARA_IDS is not None and "input_ids" in d:
        brk = torch.isin(d["input_ids"].long(), PARA_IDS).long()
        run_start = torch.arange(T) - pos
        csum = brk.cumsum(0)                                 # breaks in [0, i]
        run_end = run_start + ln - 1
        para = csum[run_end] - csum                          # breaks in (i, run end]
    # first action-block token of each round (its end if none): the current round's always-kept part starts LOCAL before
    act_start = []
    for s0, e0 in zip(starts, ends):
        a = torch.nonzero(seg[s0:e0] == 4).flatten()
        act_start.append(s0 + int(a[0]) if len(a) else e0)
    num = (torch.isin(d["input_ids"].long(), DIGIT_IDS) if DIGIT_IDS is not None and "input_ids" in d
           else torch.zeros(T, dtype=torch.bool))
    return {"seg": seg, "round": rnd, "pos": pos, "len": ln, "starts": starts, "ends": ends, "prefix": prefix,
            "prefix_end": prefix_end, "para": para, "act_start": act_start, "num": num}


def prefix_end_of(ids, seg, im_end_id):
    """end of the first user message: its <|im_end|>, before round 0's generation prompt and reasoning"""
    first_gen = int(torch.nonzero((seg == 3) | (seg == 4))[0])
    ends = torch.nonzero(ids[:first_gen] == im_end_id).flatten()
    return int(ends[-1]) + 1


def kv_cost(codes_count, ep):
    """KV bytes the rule keeps, per decoded token (mean over the rounds' decoded tokens) and peak, vs full fp8.
    codes_count [layers, R, heads, 5] (K and V alike) or [layers, R, heads, 2, 5] (K counts, V counts)"""
    gen = torch.tensor([int(((ep["round"] == r) & ((ep["seg"] == 3) | (ep["seg"] == 4))).sum())
                        for r in range(len(ep["ends"]))], dtype=torch.float)
    if codes_count.dim() == 4:
        w = torch.tensor([BYTES[c] for c in (0, 2, 4, 8, 16)])
        per_round = (codes_count.float() * w).sum((0, 2, 3))  # [R] bytes over layers, heads
    else:
        kb, vb = kv_bytes_tables(HEAD_DIM)
        w = torch.tensor([[kb[c] for c in (0, 2, 4, 8, 16)], [vb[c] for c in (0, 2, 4, 8, 16)]])
        per_round = (codes_count.float() * w).sum((0, 2, 3, 4))
    full8 = torch.tensor(ep["ends"], dtype=torch.float) * codes_count.shape[0] * codes_count.shape[2] * BYTES[8]
    return {"mean_frac": float((per_round * gen).sum() / (full8 * gen).sum()),
            "peak_frac": float(per_round.max() / full8.max()),
            "mean_kv_bytes": float((per_round * gen).sum() / gen.sum())}


def kl_tokens(logits, ref_ids, ref_lp, target):
    """per-token KL(ref || model) over the reference's top-K, both renormalized; top-1 agreement; and the log-prob
    the model gives the token that was actually executed (target), which may go up as well as down"""
    logp = logits.float().log_softmax(-1)
    tlp = logp.gather(1, target.long().to(logp.device)[:, None]).squeeze(1)
    ref_p = ref_lp.float().to(logp.device).exp()
    ref_p = ref_p / ref_p.sum(-1, keepdim=True)
    lp = logp.gather(1, ref_ids.long().to(logp.device))
    lp = lp - lp.logsumexp(-1, keepdim=True)
    kl = (ref_p * (ref_p.log() - lp)).sum(-1)
    agree = (logp.argmax(-1) == ref_ids[:, 0].long().to(logp.device)).float()
    return kl.cpu(), agree.cpu(), tlp.cpu()


def act_summary(tlp, ref_tlp, rounds):
    """executed-action score: log-prob of the recorded action tokens under the rule minus under full context.
    Positive = the rule makes the action that succeeded more likely. Per round = the whole action block (sum)."""
    dl = tlp - ref_tlp.float()
    rr = rounds.long()
    per_round = torch.stack([dl[rr == x].sum() for x in rr.unique()])
    return {"act_dlogp_tok": float(dl.mean()), "act_dlogp_round": float(per_round.mean()),
            "act_dlogp_round_min": float(per_round.min()),
            "act_frac_rounds_worse": float((per_round < -0.1).float().mean()),
            "act_frac_rounds_better": float((per_round > 0.1).float().mean()),
            "act_nll": float(-tlp.mean()), "act_nll_full": float(-ref_tlp.float().mean()),
            "act_dlogp_by_round": [round(float(x), 5) for x in per_round]}


def kl_summary(kl, agree, rounds):
    return {"kl_mean": float(kl.mean()), "kl_p90": float(kl.quantile(0.9)), "kl_max": float(kl.max()),
            "top1_agree": float(agree.mean()), "n_action": int(kl.numel()),
            "kl_tok": [round(float(x), 6) for x in kl], "round_tok": rounds.tolist()}


def text_window(model, d, ep, R, rec, q_action, dev):
    """TEXT_WINDOW = R: rounds <= R from one forward of their (uncut) prompt; each later round from its own forward
    over the prefix + rounds r-R..r, as the loop sends it after a cut. Returns per-token KL, agreement, KV counts."""
    ids, seg = d["input_ids"], ep["seg"]
    img = seg == 2
    img_start = torch.nonzero(img & torch.cat([torch.tensor([True]), ~img[:-1]])).flatten()
    grid = d["image_grid_thw"]
    assert len(img_start) == len(grid), (len(img_start), len(grid))
    rows = grid.prod(-1)
    row_off = torch.cat([torch.tensor([0]), rows.cumsum(0)])
    act_round = ep["round"][q_action + 1]
    kl_all, agree_all, tlp_all = (torch.zeros(len(q_action)) for _ in range(3))
    nR = len(ep["ends"])
    counts = torch.zeros(N_FULL, nR, KV_HEADS, 5, dtype=torch.long)

    def run(keep, rounds):
        sel = torch.isin(act_round, torch.tensor(rounds))
        if not sel.any():
            return
        newpos = torch.full((len(ids),), -1, dtype=torch.long)
        newpos[keep] = torch.arange(len(keep))
        qp = newpos[q_action[sel]]
        assert (qp >= 0).all(), "a query position fell outside the kept tokens"
        im = torch.nonzero(torch.isin(img_start, keep)).flatten()
        pix = torch.cat([d["pixel_values"][row_off[i]:row_off[i + 1]] for i in im]) if len(im) else None
        with torch.no_grad():
            logits = logits_at(model, qp, input_ids=ids[keep][None].to(dev),
                        pixel_values=None if pix is None else pix.to(dev, model.dtype),
                        image_grid_thw=None if pix is None else grid[im].to(dev),
                        mm_token_type_ids=(seg[keep] == 2).long()[None].to(dev), use_cache=False)
        kl, ag, tl = kl_tokens(logits, rec["ref_top_ids"][sel], rec["ref_top_logp"][sel],
                               ids[q_action[sel] + 1])
        kl_all[sel], agree_all[sel], tlp_all[sel] = kl, ag, tl

    last_uncut = min(R, nR - 1)
    run(torch.arange(ep["ends"][last_uncut]), list(range(last_uncut + 1)))
    for r in range(nR):
        if r <= R:
            kept = ep["ends"][r]
        else:
            keep = torch.cat([torch.arange(ep["prefix_end"]), torch.arange(ep["starts"][r - R], ep["ends"][r])])
            kept = len(keep)
            run(keep, [r])
        counts[:, r, :, 3] = kept  # every kept token at fp8, the deployment's KV dtype
    return kl_all, agree_all, tlp_all, counts, act_round


def synthetic_episode(rounds=6):
    """a small token layout with every segment, for --check"""
    seg, rnd = [], []
    for r in range(rounds):
        parts = ([(0, 40)] if r == 0 else []) + [(5, 3), (1, 20), (5, 1), (2, 64), (5, 1), (2, 64), (5, 3),
                                                 (3, 50 + 10 * r), (4, 12), (5, 2)]
        for s, n in parts:
            seg += [s] * n; rnd += [r] * n
    return prepare({"seg": torch.tensor(seg), "round": torch.tensor(rnd)})


def check(rule_path):
    mod = load_rule(rule_path)
    if hasattr(mod, "TEXT_WINDOW"):
        print(json.dumps({"ok": True, "text_window": mod.TEXT_WINDOW})); return None
    assign = mod.assign
    ep = synthetic_episode()
    counts = torch.zeros(N_FULL, len(ep["ends"]), KV_HEADS, 2, 5, dtype=torch.long)
    for layer in range(N_FULL):
        for r in range(len(ep["ends"])):
            for h in range(KV_HEADS):
                kc, vc = codes_for(assign, layer, h, r, ep, mod=mod)
                counts[layer, r, h] = torch.stack([torch.stack([(c == x).sum() for x in (0, 2, 4, 8, 16)]) for c in (kc, vc)])
    cost = kv_cost(counts, ep)
    print(json.dumps({"ok": True, **cost}))
    return cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("probe", nargs="?")
    ap.add_argument("rules", nargs="*")
    ap.add_argument("--eps", nargs="+", default=[])
    ap.add_argument("--model", default="<bath_data>/pear_work/models/Qwen3.8-27B-PEAR-LIBERO_only")
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--ref-attn", action="store_true", help="plain-math reference attention (slow; tests)")
    ap.add_argument("--qchunk", type=int, default=4096, help="queries per fused attention call")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--check")
    ap.add_argument("--dump-attn", help="dir: save, per episode, the action queries' attention on every key "
                                         "(per full-attention layer and round, mean over heads; fused path only)")
    a = ap.parse_args()
    if a.check:
        check(a.check); return
    INNER_NAME[0] = a.attn
    AttentionInterface.register("rule", make_attention(ALL_ATTENTION_FUNCTIONS[a.attn]))
    t0 = time.time()
    model, load_info = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=getattr(torch, a.dtype), device_map="auto" if torch.cuda.is_available() else None,
        attn_implementation={"text_config": "rule", "vision_config": a.attn}, output_loading_info=True)
    model.eval()
    print(f"FP8 linear layers: {fp8_ref.check_loaded(model, a.model, load_info)}", flush=True)
    tc = model.config.text_config
    full = [i for i, t in enumerate(tc.layer_types) if t == "full_attention"]
    global N_FULL, KV_HEADS, HEAD_DIM, BYTES
    N_FULL, KV_HEADS, HEAD_DIM = len(full), tc.num_key_value_heads, tc.head_dim
    BYTES = bytes_table(HEAD_DIM)
    print(f"full-attention layers {full}, {KV_HEADS} KV heads of {HEAD_DIM}", flush=True)
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    probe = torch.load(a.probe)["episodes"]
    res = json.load(open(a.out)) if Path(a.out).exists() else {}
    dev = model.get_input_embeddings().weight.device
    from transformers import AutoTokenizer
    im_end_id = AutoTokenizer.from_pretrained(a.model).convert_tokens_to_ids("<|im_end|>")
    for rule in a.rules:
        name = Path(rule).stem
        identity = name == "identity_bf16"
        mod = None if identity else load_rule(rule)
        text_R = getattr(mod, "TEXT_WINDOW", None)
        assign = getattr(mod, "assign", None)
        for e in a.eps:
            epn = Path(e).name
            if epn in res.get(name, {}):
                continue
            d = torch.load(Path(e) / "tokens.pt")
            ep = prepare(d, prefix_end_of(d["input_ids"], d["seg"].long(), im_end_id))
            rec = probe[epn]
            act = d["action"].bool()
            q_action = torch.nonzero(act).flatten() - 1
            STATE.clear()
            q_act_round = ep["round"][q_action + 1]
            q_reas = torch.nonzero(ep["seg"][1:] == 3).flatten()           # queries that predict a reasoning token
            q_reas_round = ep["round"][q_reas + 1]
            q_reas_by_round = {}
            for x in q_reas_round.unique():
                qq = q_reas[q_reas_round == x]
                q_reas_by_round[int(x)] = qq[torch.linspace(0, len(qq) - 1, min(REASON_Q, len(qq))).long()]
            STATE.update(on=text_R is None, layer_of={l: i for i, l in enumerate(full)}, ep=ep, assign=assign, identity=identity,
                         chunk=a.chunk, qchunk=a.qchunk, ref_attn=a.ref_attn, record=True, mod=mod,
                         q_act_by_round={int(x): q_action[q_act_round == x] for x in q_act_round.unique()},
                         q_reas_by_round=q_reas_by_round,
                         codes_count=torch.zeros(N_FULL, len(ep["ends"]), KV_HEADS, 2, 5, dtype=torch.long),
                         dump=(torch.zeros(N_FULL, len(ep["ends"]), len(ep["seg"])) if a.dump_attn else None))
            t1 = time.time()
            try:
                if text_R is not None:
                    kl, agree, tlp, counts, act_round = text_window(model, d, ep, int(text_R), rec, q_action, dev)
                else:
                    with torch.no_grad():
                        logits = logits_at(model, q_action, input_ids=d["input_ids"][None].to(dev),
                                    pixel_values=d["pixel_values"].to(dev, model.dtype),
                                    image_grid_thw=d["image_grid_thw"].to(dev),
                                    mm_token_type_ids=(ep["seg"] == 2).long()[None].to(dev), use_cache=False)
                    kl, agree, tlp = kl_tokens(logits, rec["ref_top_ids"], rec["ref_top_logp"],
                                               d["input_ids"][q_action + 1])
                    counts, act_round = STATE["codes_count"], ep["round"][q_action + 1]
                r = {**act_summary(tlp, rec["ref_target_logp"], act_round), **kl_summary(kl, agree, act_round),
                     **kv_cost(counts, ep),
                     "seconds": round(time.time() - t1, 1)}
            except (ValueError, TypeError, IndexError, RuntimeError) as err:
                if isinstance(err, torch.cuda.OutOfMemoryError):
                    raise
                r = {"error": f"{type(err).__name__}: {err}"[:500]}
            STATE["on"] = False
            if a.dump_attn and "error" not in r:
                nq = torch.tensor([len(STATE["q_act_by_round"].get(x, [])) for x in range(len(ep["ends"]))]).clamp(min=1)
                att = STATE["dump"] / (KV_HEADS * nq[None, :, None])          # each round's queries: sums to 1 per layer
                Path(a.dump_attn).mkdir(parents=True, exist_ok=True)
                torch.save({"attn": att.half(), "seg": ep["seg"].to(torch.int8), "round": ep["round"].to(torch.int16),
                            "ends": ep["ends"], "rule": name}, Path(a.dump_attn) / f"{epn}__{name}.attn.pt")
            res.setdefault(name, {})[epn] = r
            print(name, epn, json.dumps(r), flush=True)
            Path(a.out + ".tmp").write_text(json.dumps(res, indent=1))
            Path(a.out + ".tmp").replace(a.out)
            if "error" in r:
                break  # a broken rule: skip its other episodes
    print("done", flush=True)


if __name__ == "__main__":
    main()
