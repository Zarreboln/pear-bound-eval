"""Closed-loop PEAR under a KV cache rule: a small inference engine for PEAR (Qwen3.5 hybrid, 16 full-attention layers)
that keeps, per episode, its own KV store of the 16 full-attention layers and applies a rule file of
studies/kv_heads (the interface of eval_rule.py) while the policy generates.

What it reproduces from the offline scorer (eval_rule.py):
  - the rule's per-(layer, KV head) codes for K and V (0 drop, 2 int2, 4 int4, 8 fp8, 16 bf16), with the same token
    labels (system / state / image / reasoning / answer / template), rounds, run positions, paragraphs, prefix;
  - the same fake quantization (fp8 e4m3 at scale 1, saturating; int4/int2 asymmetric min-max, K per channel over
    32-token groups, V per token over 64-channel groups, as KIVI), applied to the bf16 keys after RoPE;
  - keys of the round being generated are fp8 unless the rule sets CURRENT_ROUND; the action block being written and
    the LOCAL tokens before it stay fp8; codes only go down over time (a dropped key never comes back);
  - k_score: per KV head, the attention mass that earlier rounds' action-predicting queries gave each key under the
    rule's own cache (mean over the group's query heads).
What differs, because generation is causal: the rule is re-applied every REFRESH generated tokens (and at each new
observation), so a quantity such as the length of the current reasoning run is its length so far, not its final length.

The 48 linear-attention layers run as in HF transformers (fla kernels), their states kept per episode. Episodes that
decode at the same time share each forward pass (one token each).
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

SEGMENTS = ["system", "state", "image", "reasoning", "answer", "template"]
SYS, STATE, IMAGE, REASON, ANSWER, TEMPLATE = range(6)
CODES = (0, 2, 4, 8)
LOCAL = 64
EXTRA = ("k_round", "q_round", "k_abs", "k_para", "k_score", "k_num")
_RANK = torch.zeros(17, dtype=torch.long)
for _c, _r in {0: 0, 2: 1, 4: 2, 8: 3, 16: 4}.items():
    _RANK[_c] = _r
_CODE = torch.tensor([0, 2, 4, 8, 16])

_ids = json.loads((Path(__file__).resolve().parent / "para_ids.json").read_text())
PARA_IDS = torch.tensor(_ids["para_break_ids"])
DIGIT_IDS = torch.tensor(_ids["digit_ids"])


# ----------------------------------------------------------------------------------------------------------- rules
def load_rule(path):
    """a rule file of studies/kv_heads: assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, ...)"""
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "assign"):
        raise ValueError(f"{path}: no assign (a TEXT_WINDOW rule is a context method, not a KV rule)")
    ps = inspect.signature(mod.assign).parameters
    anykw = any(p.kind == p.VAR_KEYWORD for p in ps.values())
    other = {"k_score_max", "k_score_reason"} & set(ps)
    if other:
        raise ValueError(f"{path}: reads {sorted(other)}, which this engine does not compute")
    mod.WANTS = tuple(x for x in EXTRA if anykw or x in ps)
    return mod


def fake_fp8(x):
    return x.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(x.dtype)


def fake_int(x, bits, axis_group):
    """as eval_rule.fake_int: x [H, T, D]; 'k': per channel over 32-token groups (from token 0); 'v': per token over
    64-channel groups"""
    H, T, D = x.shape
    xf = x.float()
    if axis_group == "k":
        pad = (-T) % 32
        xp = F.pad(xf, (0, 0, 0, pad)).view(H, -1, 32, D)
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


def seg_runs(seg):
    """index of each token inside its run of equal labels, and the run's length (seg on any device)"""
    T = len(seg)
    start = torch.ones(T, dtype=torch.bool, device=seg.device)
    start[1:] = seg[1:] != seg[:-1]
    run_id = start.long().cumsum(0) - 1
    run_start = torch.nonzero(start).flatten()
    run_len = torch.diff(torch.cat([run_start, torch.tensor([T], device=seg.device)]))
    pos = torch.arange(T, device=seg.device) - run_start[run_id]
    return pos, run_len[run_id]


# ------------------------------------------------------------------------------------------------------- KV store
class LayerKV:
    """one full-attention layer of one episode: original K/V (bf16, after RoPE), their effective (fake-quantized)
    values, codes and the keep mask; [Hkv, capacity, D]"""

    def __init__(self, hkv, d, device, dtype, cap=8192):
        self.hkv, self.d, self.device, self.dtype = hkv, d, device, dtype
        self.n = 0
        self._alloc(cap)

    def _alloc(self, cap):
        z = lambda: torch.zeros(self.hkv, cap, self.d, dtype=self.dtype, device=self.device)
        self.Ko, self.Vo, self.Ke, self.Ve = z(), z(), z(), z()
        self.kc = torch.zeros(self.hkv, cap, dtype=torch.uint8, device=self.device)
        self.vc = torch.zeros_like(self.kc)
        self.cap = cap

    def _grow(self, need):
        if need <= self.cap:
            return
        cap = max(need, int(self.cap * 1.5) + 1024)
        old = (self.Ko, self.Vo, self.Ke, self.Ve, self.kc, self.vc)
        self._alloc(cap)
        n = self.n
        for new, o in zip((self.Ko, self.Vo, self.Ke, self.Ve, self.kc, self.vc), old):
            new[:, :n] = o[:, :n]
        del old

    def append(self, k, v, code):
        """k, v [Hkv, L, D]: new keys at code (8: fp8, 16: bf16)"""
        L = k.shape[1]
        self._grow(self.n + L)
        s = slice(self.n, self.n + L)
        self.Ko[:, s] = k
        self.Vo[:, s] = v
        self.Ke[:, s] = fake_fp8(k) if code == 8 else k
        self.Ve[:, s] = fake_fp8(v) if code == 8 else v
        self.kc[:, s] = code
        self.vc[:, s] = code
        self.n += L

    def set_codes(self, kc, vc):
        """kc, vc [Hkv, T] (T = self.n) long: capped by the current codes (codes only go down; a drop is final), then
        the effective values are recomputed from the originals"""
        T = self.n
        rk = torch.minimum(_RANK.to(kc.device)[kc], _RANK.to(kc.device)[self.kc[:, :T].long()])
        rv = torch.minimum(_RANK.to(kc.device)[vc], _RANK.to(kc.device)[self.vc[:, :T].long()])
        gone = (rk == 0) | (rv == 0)
        rk = torch.where(gone, 0, rk)
        rv = torch.where(gone, 0, rv)
        code = _CODE.to(kc.device)
        self.kc[:, :T] = code[rk].to(torch.uint8)
        self.vc[:, :T] = code[rv].to(torch.uint8)
        for codes, orig, eff, ax in ((self.kc, self.Ko, self.Ke, "k"), (self.vc, self.Vo, self.Ve, "v")):
            c = codes[:, :T]
            o = orig[:, :T]
            e = torch.where((c == 8)[..., None], fake_fp8(o), o)
            for bits in (4, 2):
                m = c == bits
                if m.any():
                    e = torch.where(m[..., None], fake_int(o, bits, ax), e)
            eff[:, :T] = e

    def keep(self):
        return self.kc[:, :self.n] != 0

    def nbytes(self):
        return 4 * self.Ko.numel() * self.Ko.element_size() + 2 * self.kc.numel()


# ----------------------------------------------------------------------------------------------------------- cache
class StepCache:
    """what HF's Qwen3.5 layers read and write for one forward: the linear-attention states of the episodes in it
    (stacked); the full-attention layers' K/V go through rule_attention, not through this cache"""

    def __init__(self, conv, rec, prev):
        self.layers = {i: SimpleNamespace(conv_states=conv[i], recurrent_states=rec[i]) for i in conv}
        self.prev = prev

    def has_previous_state(self, layer_idx=None):
        return self.prev

    def update_conv_state(self, conv_states, layer_idx, **kw):
        self.layers[layer_idx].conv_states = conv_states
        return conv_states

    def update_recurrent_state(self, recurrent_states, layer_idx, **kw):
        self.layers[layer_idx].recurrent_states = recurrent_states
        return recurrent_states

    def update(self, key_states, value_states, layer_idx, *a, **kw):
        return key_states, value_states

    def get_seq_length(self, layer_idx=0):
        return 0


# --------------------------------------------------------------------------------------------------------- session
class Session:
    """one episode: its tokens with labels, its KV store, linear states, positions and k_score accumulators"""

    def __init__(self, sid):
        self.sid = sid
        self.ids, self.seg, self.rnd = [], [], []
        self.round = -1
        self.prefix_end = None
        self.act_start = None           # first answer token of the current round (None: none yet)
        self.kv = None                  # [LayerKV] x 16
        self.conv, self.rec = {}, {}    # linear layer idx -> state [1, ...]
        self.images = []                # image_grid_thw rows of every image so far
        self.next_pos = 0
        self.acc = None                 # [16][Hkv, cap] k_score (rounds before the current one)
        self.pending = None             # the current round's action mass, added to acc when the round ends
        self.step_probs = None          # [16] -> [Hkv, n]: the last decode step's attention (answer mode only)
        self.in_answer = False
        self.in_json = False
        self.pending_tok = None         # the last sampled token, not fed yet (the next prompt starts with it)
        self.ans_ids = []
        self.last_used = time.time()
        self.since_refresh = 0
        self.stats = {"rounds": 0, "generated": 0, "refreshes": 0}

    @property
    def n(self):
        return len(self.ids)


# ---------------------------------------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, model_dir, rule=None, mode="rule", refresh=256, device_map="cuda:0", dtype=torch.bfloat16,
                 fp8_weights=False):
        """mode: 'rule' (rule file), 'fp8' (every key fp8: the deployment's cache), 'bf16' (no quantization).
        fp8_weights: model_dir is a block-FP8 checkpoint, run with the offline scorer's plain-torch FP8 linear"""
        from transformers import AttentionInterface, AutoModelForImageTextToText, AutoProcessor
        if fp8_weights:
            from kvloop import fp8_ref
            fp8_ref.install()

        self.mode = mode
        self.rule = load_rule(rule) if mode == "rule" else None
        self.default_code = 16 if mode == "bf16" else 8
        self.refresh_every = refresh
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.tok = self.proc.tokenizer
        AttentionInterface.register("rulekv", self._attention)
        kw = {} if device_map == "cpu" else {"device_map": device_map}
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=dtype, attn_implementation={"text_config": "rulekv", "vision_config": "sdpa"}, **kw)
        self.model.eval()
        self.core = self.model.model
        self.lm = self.core.language_model
        cfg = self.lm.config
        self.full_layers = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
        self.lin_layers = [i for i, t in enumerate(cfg.layer_types) if t == "linear_attention"]
        self.layer_of = {i: j for j, i in enumerate(self.full_layers)}
        self.hkv, self.d = cfg.num_key_value_heads, cfg.head_dim
        self.group = cfg.num_attention_heads // cfg.num_key_value_heads
        self.layer_dev = {i: next(self.lm.layers[i].parameters()).device for i in range(len(self.lm.layers))}
        self.dev0 = self.lm.embed_tokens.weight.device
        self.dtype = dtype
        t = self.tok
        self.IM_START = t.convert_tokens_to_ids("<|im_start|>")
        self.IM_END = t.convert_tokens_to_ids("<|im_end|>")
        self.V_START = t.convert_tokens_to_ids("<|vision_start|>")
        self.V_END = t.convert_tokens_to_ids("<|vision_end|>")
        self.IMG = self.model.config.image_token_id
        self.THINK_END = t.convert_tokens_to_ids("</think>")
        self.THINK = t.convert_tokens_to_ids("<think>")
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) | {self.IM_END}
        self.ctx = None   # what rule_attention needs during a forward
        self.timing = {"decode_steps": 0, "decode_tokens": 0, "decode_sec": 0.0, "prefill_tokens": 0,
                       "prefill_sec": 0.0, "refresh_sec": 0.0}

    # ------------------------------------------------------------------------------------------------- labelling
    def _label_prompt(self, toks, first):
        """labels of a prompt piece: the first prompt (system + first user turn + generation prompt) or a later
        user turn ('\\n<|im_start|>user\\n' ... '<|im_end|>\\n<|im_start|>assistant\\n<think>\\n')"""
        n = len(toks)
        lab = [STATE] * n
        starts = [i for i, x in enumerate(toks) if x == self.IM_START]
        ends = [i for i, x in enumerate(toks) if x == self.IM_END]
        # the user turn's opening: <|im_start|> 'user' '\n' (and a leading '\n' in a later turn)
        u = None
        for i in starts:
            if self.tok.decode(toks[i + 1:i + 2]).strip() == "user":
                u = i
                break
        if u is None:
            raise ValueError("no user turn in the prompt piece")
        h = u + 1
        while h < n and "\n" not in self.tok.decode(toks[h:h + 1]):
            h += 1
        for i in range(0, u):
            lab[i] = SYS if first else TEMPLATE
        for i in range(u, h + 1):
            lab[i] = TEMPLATE
        last_end = ends[-1]
        for i in range(last_end, n):
            lab[i] = TEMPLATE
        for i in range(h + 1, last_end):
            x = toks[i]
            if x == self.IMG:
                lab[i] = IMAGE
            elif x in (self.V_START, self.V_END):
                lab[i] = TEMPLATE
        return lab, last_end

    def _gen_label(self, s, tok):
        if not s.in_answer:
            if tok == self.THINK_END:
                s.in_answer = True
                s.act_start = s.n
                return ANSWER
            return REASON
        return TEMPLATE if tok in self.eos else ANSWER

    # -------------------------------------------------------------------------------------------------- positions
    def _positions(self, s, new_ids, n_new_images):
        """3D RoPE positions [3, L] of new_ids appended to s (images among them registered already)"""
        if n_new_images == 0:
            p = torch.arange(s.next_pos, s.next_pos + len(new_ids), device=self.dev0)
            return p[None].expand(3, -1)
        ids = torch.tensor(s.ids + new_ids, device=self.dev0)[None]
        mm = (ids == self.IMG).int()
        grid = torch.tensor(s.images, device=self.dev0)
        pos, _ = self.core.get_rope_index(ids, mm_token_type_ids=mm, image_grid_thw=grid)
        return pos[:, 0, -len(new_ids):]

    # -------------------------------------------------------------------------------------------------- the rule
    def refresh(self, s):
        """apply the rule to every key of s as queries of the current round see them"""
        if self.mode != "rule" or s.n == 0:
            return
        t0 = time.time()
        dev = s.kv[0].device
        T = s.n
        ids = torch.tensor(s.ids, device=dev)
        seg = torch.tensor(s.seg, device=dev, dtype=torch.long)
        rnd = torch.tensor(s.rnd, device=dev, dtype=torch.long)
        pos, ln = seg_runs(seg)
        k_back = s.round - rnd
        ar = torch.arange(T, device=dev)
        prefix = ar < s.prefix_end
        wants = self.rule.WANTS
        kw = {}
        if "k_para" in wants:
            brk = torch.isin(ids, PARA_IDS.to(dev)).long()
            csum = brk.cumsum(0)
            run_end = ar - pos + ln - 1
            kw["k_para"] = csum[run_end] - csum
        if "k_round" in wants:
            kw["k_round"] = rnd
        if "q_round" in wants:
            kw["q_round"] = s.round
        if "k_abs" in wants:
            kw["k_abs"] = ar
        if "k_num" in wants:
            kw["k_num"] = torch.isin(ids, DIGIT_IDS.to(dev))
        act = s.act_start if s.act_start is not None else T
        if getattr(self.rule, "CURRENT_ROUND", False):
            forced = (k_back == 0) & (ar >= act - LOCAL)
        else:
            forced = k_back == 0
        for j in range(len(self.full_layers)):
            L = s.kv[j]
            ks, vs = [], []
            for h in range(self.hkv):
                if "k_score" in wants:
                    kw["k_score"] = s.acc[j][h, :T].to(dev)
                out = self.rule.assign(j, h, seg, k_back, pos, ln, prefix, **kw)
                if isinstance(out, (tuple, list)):
                    kc, vc = (torch.as_tensor(x, device=dev).long().reshape(-1) for x in out)
                else:
                    kc = torch.as_tensor(out, device=dev).long().reshape(-1)
                    vc = kc
                for c in (kc, vc):
                    if c.numel() != T:
                        raise ValueError(f"rule returned {c.numel()} codes for {T} keys")
                if ((kc == 0) != (vc == 0)).any():
                    raise ValueError("rule drops K but keeps V (or the reverse)")
                kc = torch.where(forced, 8, kc)
                vc = torch.where(forced, 8, vc)
                ks.append(kc)
                vs.append(vc)
            L.set_codes(torch.stack(ks).to(L.device), torch.stack(vs).to(L.device))
        s.since_refresh = 0
        s.stats["refreshes"] += 1
        self.timing["refresh_sec"] += time.time() - t0

    def kept_bytes(self, s):
        """KV bytes the codes keep now, as a fraction of every key in fp8 (eval_rule's per-token table)"""
        d = self.d
        kb = {0: 0.0, 2: d * 2 / 8 + 4 * d / 32, 4: d * 4 / 8 + 4 * d / 32, 8: d * 1.0, 16: d * 2.0}
        vb = {0: 0.0, 2: d * 2 / 8 + 4 * d / 64, 4: d * 4 / 8 + 4 * d / 64, 8: d * 1.0, 16: d * 2.0}
        tot = 0.0
        for L in s.kv:
            kc, vc = L.kc[:, :L.n], L.vc[:, :L.n]
            for c in (0, 2, 4, 8, 16):
                tot += float((kc == c).sum()) * kb[c] + float((vc == c).sum()) * vb[c]
        full = len(s.kv) * self.hkv * s.n * 2 * d
        return tot / max(full, 1)

    # ------------------------------------------------------------------------------------------------- attention
    def _attention(self, module, query, key, value, attention_mask, **kw):
        """query [B, H, L, D], key/value [B, Hkv, L, D] after RoPE (the new tokens) -> [B, L, H, D]"""
        ctx = self.ctx
        j = self.layer_of[module.layer_idx]
        B, H, Lq, D = query.shape
        g = self.group
        out = torch.empty(B, Lq, H, D, dtype=query.dtype, device=query.device)
        for b, s in enumerate(ctx["sessions"]):
            L = s.kv[j]
            L.append(key[b], value[b], self.default_code)
            n = L.n
            keep = L.keep()
            if Lq == 1:
                if ctx.get("probs") and s.in_answer:
                    qg = query[b, :, 0].view(self.hkv, g, D)
                    sc = torch.matmul(qg, L.Ke[:, :n].transpose(1, 2)).float() * module.scaling
                    sc.masked_fill_(~keep[:, None, :], float("-inf"))
                    p = sc.softmax(-1)
                    s.step_probs[j] = p.mean(1)
                    o = torch.matmul(p.to(L.Ve.dtype), L.Ve[:, :n])          # [Hkv, g, D]
                    out[b, 0] = o.reshape(H, D)
                else:
                    mask = keep.repeat_interleave(g, 0)[None, :, None, :]     # [1, H, 1, n]
                    o = F.scaled_dot_product_attention(
                        query[b:b + 1], L.Ke[None, :, :n], L.Ve[None, :, :n], attn_mask=mask,
                        scale=module.scaling, enable_gqa=True)
                    out[b, 0] = o[0, :, 0]
            else:
                q0 = n - Lq
                score_q = ctx.get("score_q")        # positions (absolute) of action queries in this chunk
                if score_q is not None:
                    score_q = score_q.to(query.device)
                for h in range(self.hkv):
                    idx = torch.nonzero(keep[h]).flatten()
                    kk, vv = L.Ke[h, idx], L.Ve[h, idx]
                    hs = slice(h * g, (h + 1) * g)
                    if score_q is not None and len(score_q):
                        qq = query[b, hs][:, score_q - q0]                     # [g, nq, D]
                        sc = torch.einsum("gnd,td->gnt", qq.float(), kk.float()) * module.scaling
                        sc.masked_fill_(~(idx[None, None, :] <= score_q[None, :, None]), float("-inf"))
                        s.pending[j][h, idx] += sc.softmax(-1).mean(0).sum(0)
                    # 256 queries at a time: the masked SDPA materializes [g, queries, keys] fp32 scores (an observation's
                    # 1024 queries x 27k keys x 6 heads was 0.67 GB, and ran an 80 GB GPU out of memory)
                    for c0 in range(0, Lq, 256):
                        c1 = min(c0 + 256, Lq)
                        qpos = torch.arange(q0 + c0, q0 + c1, device=idx.device)
                        allowed = idx[None, :] <= qpos[:, None]
                        out[b, c0:c1, hs] = F.scaled_dot_product_attention(
                            query[b, hs, c0:c1][None], kk[None, None].expand(1, g, -1, -1),
                            vv[None, None].expand(1, g, -1, -1), attn_mask=allowed[None, None],
                            scale=module.scaling)[0].transpose(0, 1)
        return out, None

    # --------------------------------------------------------------------------------------------------- forward
    def _forward(self, sessions, ids, pos3, pixel=None, grid=None, logits_at=None, probs=False, score_q=None):
        """ids [B, L] (dev0), pos3 [3, B, L]; returns logits [B, V] at the last position, or at logits_at (B = 1)"""
        prev = bool(sessions[0].conv)          # linear states exist once the episode has had a forward
        if prev:
            conv = {i: torch.cat([s.conv[i] for s in sessions]) for i in self.lin_layers}
            rec = {i: torch.cat([s.rec[i] for s in sessions]) for i in self.lin_layers}
        else:
            conv = {i: None for i in self.lin_layers}
            rec = {i: None for i in self.lin_layers}
        cache = StepCache(conv, rec, prev)
        self.ctx = {"sessions": sessions, "probs": probs, "score_q": score_q}
        emb = self.lm.embed_tokens(ids)
        if pixel is not None:
            feats = self.core.get_image_features(pixel, grid, return_dict=True).pooler_output
            feats = torch.cat(feats).to(emb.device, emb.dtype)
            m = (ids == self.IMG)[..., None].expand_as(emb)
            emb = emb.masked_scatter(m, feats)
        h = emb
        pe = None
        for i, layer in enumerate(self.lm.layers):
            dev = self.layer_dev[i]
            if h.device != dev:
                h = h.to(dev)
            if pe is None or pe[0].device != dev:
                pe = self.lm.rotary_emb(h, pos3.to(dev))
            h = layer(h, position_embeddings=pe, attention_mask=None, past_key_values=cache)
        if logits_at is None:
            h = h[:, -1:]
        else:
            h = h[:, logits_at.to(h.device)]
        h = self.lm.norm(h)
        logits = self.model.lm_head(h.to(self.model.lm_head.weight.device)).float()
        for b, s in enumerate(sessions):
            for i in self.lin_layers:
                s.conv[i] = cache.layers[i].conv_states[b:b + 1].clone()
                s.rec[i] = cache.layers[i].recurrent_states[b:b + 1].clone()
        self.ctx = None
        return logits[:, -1] if logits_at is None else logits[0]

    # ---------------------------------------------------------------------------------------------------- feeding
    def _new_store(self, s):
        s.kv = [LayerKV(self.hkv, self.d, self.layer_dev[i], self.dtype) for i in self.full_layers]
        s.acc = [torch.zeros(self.hkv, 0, device=self.layer_dev[i]) for i in self.full_layers]
        s.pending = [torch.zeros(self.hkv, 0, device=self.layer_dev[i]) for i in self.full_layers]
        s.step_probs = [None] * len(self.full_layers)

    def _grow_acc(self, s):
        for j in range(len(s.acc)):
            n = s.n
            if s.acc[j].shape[1] < n:
                pad = n - s.acc[j].shape[1] + 4096
                s.acc[j] = F.pad(s.acc[j], (0, pad))
                s.pending[j] = F.pad(s.pending[j], (0, pad))

    def end_round(self, s):
        """the round's action mass joins k_score (the next rounds' codes see it)"""
        if s.acc is None:
            return
        for j in range(len(s.acc)):
            s.acc[j] += s.pending[j]
            s.pending[j].zero_()

    @torch.no_grad()
    def feed_prompt(self, s, toks, images, pixels=None):
        """append a prompt piece (the first prompt, or the observation turn after a generated answer): labels it,
        starts a new round for a later turn, applies the rule for the new round, prefills the piece"""
        first = s.kv is None
        if first:
            self._new_store(s)
        carry = None
        if not first:
            # the token that ended the last answer (sampled, not yet fed) opens the piece: it belongs to that round
            if s.pending_tok is None or toks[0] != s.pending_tok:
                raise ValueError("the prompt does not continue this episode's last answer")
            carry = toks[0]
        lab, last_end = self._label_prompt(toks, first)
        if carry is not None:
            lab[0] = TEMPLATE if carry in self.eos else (ANSWER if s.in_answer else REASON)
        if not first:
            self.end_round(s)
        s.round += 1
        s.act_start = None
        s.in_answer = s.in_json = False
        s.ans_ids = []
        if first:
            s.prefix_end = last_end + 1
        if not first:
            self.refresh(s)                    # older keys as this round's queries see them
        n_img = sum(1 for x in toks if x == self.V_START)
        pixel = grid = None
        if n_img:
            if pixels is not None:                 # (pixel_values, image_grid_thw) of exactly these images
                out = {"pixel_values": pixels[0], "image_grid_thw": pixels[1]}
            else:
                out = self.proc.image_processor(images=images[-n_img:], return_tensors="pt")
            pixel = out["pixel_values"].to(self.dev0, self.dtype)
            grid = out["image_grid_thw"].to(self.dev0)
            s.images.extend(out["image_grid_thw"].tolist())
            merge = self.proc.image_processor.merge_size ** 2
            if int((torch.tensor(toks) == self.IMG).sum()) != int((out["image_grid_thw"].prod(-1) // merge).sum()):
                raise ValueError("image tokens in the prompt do not match the processor's grids")
        pos = self._positions(s, toks, n_img)
        t0 = time.time()
        ids = torch.tensor(toks, device=self.dev0)[None]
        s.ids.extend(toks)
        s.seg.extend(lab)
        s.rnd.extend([s.round] * len(toks))
        if carry is not None:
            s.rnd[-len(toks)] = s.round - 1
        s.pending_tok = None
        self._grow_acc(s)
        lg = self._forward([s], ids, pos[:, None], pixel, grid)
        s.next_pos = int(pos.max()) + 1
        self.timing["prefill_tokens"] += len(toks)
        self.timing["prefill_sec"] += time.time() - t0
        self.refresh(s)                        # the new tokens' own codes
        s.last_used = time.time()
        return lg

    def append_generated(self, s, tok):
        lab = self._gen_label(s, tok)          # before the append: act_start is this token's index
        s.ids.append(tok)
        s.seg.append(lab)
        s.rnd.append(s.round)
        if s.in_answer and tok not in self.eos:
            s.ans_ids.append(tok)

    @torch.no_grad()
    def feed_generated(self, s, toks, logits_rel=None, score_rel=None):
        """teacher forcing: append a chunk of the current round's generated tokens in one forward (prefill path).
        logits_rel: chunk-relative positions whose next-token logits to return; score_rel: chunk-relative positions
        of action-predicting queries (their attention joins this round's k_score mass)"""
        n0 = s.n
        lab = []
        for i, t in enumerate(toks):
            if not s.in_answer and t == self.THINK_END:
                s.in_answer = True
                s.act_start = n0 + i
                lab.append(ANSWER)
            elif not s.in_answer:
                lab.append(REASON)
            else:
                lab.append(TEMPLATE if t in self.eos else ANSWER)
        s.ids.extend(toks)
        s.seg.extend(lab)
        s.rnd.extend([s.round] * len(toks))
        self._grow_acc(s)
        L = len(toks)
        pos = torch.arange(s.next_pos, s.next_pos + L, device=self.dev0)[None].expand(3, -1)
        ids = torch.tensor(toks, device=self.dev0)[None]
        sq = None if score_rel is None else torch.as_tensor(score_rel, device=s.kv[0].device) + n0
        la = None if logits_rel is None else torch.as_tensor(logits_rel, device=self.dev0)
        lg = None
        if la is not None and len(la) == 0:
            la = None
        out = self._forward([s], ids, pos[:, None], logits_at=la, score_q=sq)
        if la is not None:
            lg = out
        s.next_pos += L
        s.since_refresh += L
        if self.mode == "rule" and s.since_refresh >= self.refresh_every and not s.in_answer:
            self.refresh(s)
        return lg

    def _gen_start(self, toks, i):
        """index of the first generated token after the assistant header at i ('<|im_start|>assistant\n<think>\n')"""
        j = toks.index(self.THINK, i)
        k = j + 1
        while k < len(toks) and "\n" not in self.tok.decode(toks[k:k + 1]):
            k += 1
        return k + 1

    def _json_start(self, gen):
        """index in gen of the first token of the ```json block of the answer (None: none)"""
        if self.THINK_END not in gen:
            return None
        a = gen.index(self.THINK_END)
        text = ""
        for i in range(a, len(gen)):
            text = self.tok.decode(gen[a:i + 1])
            if "```json" in text:
                return i
        return None

    @torch.no_grad()
    def feed_history(self, s, toks, images, chunk=None):
        """a prompt that holds earlier rounds (an episode resumed after its server was restarted): its rounds are
        replayed by teacher forcing with the rule applied as during generation (every REFRESH tokens), the action
        queries adding to k_score; then the last observation is fed. Returns the logits of the next token."""
        chunk = chunk or self.refresh_every
        asst = [i for i, x in enumerate(toks)
                if x == self.IM_START and self.tok.decode(toks[i + 1:i + 2]).strip() == "assistant"]
        cur = 0
        img = 0

        def piece_images(piece):
            nonlocal img
            n = piece.count(self.V_START)
            out = images[img:img + n]
            img += n
            return out
        first_end = self._gen_start(toks, asst[0])
        piece = toks[:first_end]
        lg = self.feed_prompt(s, piece, piece_images(piece))
        pos = first_end
        for k in range(len(asst) - 1):
            end = toks.index(self.IM_END, pos)
            gen = toks[pos:end]
            js = self._json_start(gen)
            c0 = 0
            while c0 < len(gen):
                c = gen[c0:c0 + chunk]
                rel = [q - c0 for q in range(c0, c0 + len(c)) if js is not None and q + 1 >= js and q + 1 < len(gen)]
                self.feed_generated(s, c, score_rel=rel or None)
                c0 += len(c)
            s.pending_tok = toks[end]
            nxt = self._gen_start(toks, asst[k + 1])
            piece = toks[end:nxt]
            lg = self.feed_prompt(s, piece, piece_images(piece))
            pos = nxt
        if pos != len(toks):
            raise ValueError(f"history replay ended at {pos} of {len(toks)} tokens")
        return lg

    # ---------------------------------------------------------------------------------------------------- decoding
    @torch.no_grad()
    def decode_step(self, sessions, last_tokens):
        """feed one token to each session (last_tokens[b], sampled from its last logits); returns logits [B, V]"""
        for s, t in zip(sessions, last_tokens):
            self.append_generated(s, t)
        for s in sessions:
            self._grow_acc(s)
        ids = torch.tensor(last_tokens, device=self.dev0)[:, None]
        pos = torch.tensor([s.next_pos for s in sessions], device=self.dev0)
        pos3 = pos[None, :, None].expand(3, -1, 1)
        t0 = time.time()
        probs = any(s.in_answer for s in sessions)
        lg = self._forward(sessions, ids, pos3, probs=probs)
        for s in sessions:
            s.next_pos += 1
            s.since_refresh += 1
            s.stats["generated"] += 1
        self.timing["decode_steps"] += 1
        self.timing["decode_tokens"] += len(sessions)
        self.timing["decode_sec"] += time.time() - t0
        return lg

    def after_sample(self, s, tok):
        """bookkeeping once the token that the last step predicted is known: k_score of action-predicting queries"""
        if s.in_answer and s.step_probs[0] is not None:
            if not s.in_json:
                text = self.tok.decode(s.ans_ids + [tok])
                s.in_json = "```json" in text
            if s.in_json and tok not in self.eos:
                for j, p in enumerate(s.step_probs):
                    s.pending[j][:, :p.shape[1]] += p
        s.step_probs = [None] * len(s.step_probs)
        if self.mode == "rule" and s.since_refresh >= self.refresh_every and not s.in_answer:
            self.refresh(s)


def sample(logits, params, gen=None):
    """logits [V] float; params: temperature, top_p, top_k (vLLM's meaning; temperature 0 = greedy)"""
    t = float(params.get("temperature", 1.0) or 0.0)
    if t <= 0:
        tok = int(logits.argmax())
        return tok, float(logits.log_softmax(-1)[tok])
    x = logits / t
    k = int(params.get("top_k", -1) or -1)
    if 0 < k < x.numel():
        v, _ = torch.topk(x, k)
        x = x.masked_fill(x < v[-1], float("-inf"))
    p = float(params.get("top_p", 1.0) or 1.0)
    if p < 1.0:
        sx, si = torch.sort(x, descending=True)
        cp = sx.softmax(-1).cumsum(-1)
        drop = cp - sx.softmax(-1) > p
        sx = sx.masked_fill(drop, float("-inf"))
        x = torch.full_like(x, float("-inf")).scatter(0, si, sx)
    lp = x.log_softmax(-1)
    probs = lp.exp()
    if gen is not None and probs.device.type != gen.device.type:   # the server's generator is a CPU one
        probs = probs.to(gen.device)
    tok = int(torch.multinomial(probs, 1, generator=gen))
    return tok, float(lp[tok])
