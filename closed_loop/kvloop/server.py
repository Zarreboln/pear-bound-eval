"""Ray actor serving PEAR's agent loop in place of a vLLM server (the generate() of verl's vLLM server), on the engine
of engine.py. Episodes are matched by token prefix: a request continues the episode whose tokens (and its last sampled
token) its prompt starts with. Settings from the environment:

    RULEKV_MODEL    model directory
    RULEKV_MODE     rule | fp8 | bf16
    RULEKV_RULE     rule file (mode rule)
    RULEKV_REFRESH  generated tokens between two applications of the rule (256)
    RULEKV_LOG_DIR  where each replica writes rounds.jsonl (one line per answered request)
    RULEKV_IDLE     seconds after which an episode with no request is dropped (1800)

A round that a job's time limit cuts is not lost: every 256 generated reasoning tokens the round's tokens so far are
saved under RULEKV_LOG_DIR/partial (by a hash of the prompt), and a later request with the same prompt replays them by
teacher forcing (the rule applied at the same token counts as during generation) and samples on from there.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import queue
import threading
import time
import traceback
import uuid

import torch


class RuleKVServer:
    def __init__(self, replica_rank: int = 0):
        from kvloop.engine import Engine

        self.rank = replica_rank
        n = torch.cuda.device_count()
        device_map = "cuda:0" if n == 1 else "auto"
        self.engine = Engine(os.environ["RULEKV_MODEL"], rule=os.environ.get("RULEKV_RULE"),
                             mode=os.environ.get("RULEKV_MODE", "rule"),
                             refresh=int(os.environ.get("RULEKV_REFRESH", "256")), device_map=device_map)
        self.idle = float(os.environ.get("RULEKV_IDLE", "1800"))
        log_dir = os.environ.get("RULEKV_LOG_DIR")
        self.log = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log = open(os.path.join(log_dir, f"rounds_replica{replica_rank}_{os.getpid()}.jsonl"), "a")
        self.part_dir = os.path.join(log_dir, "partial") if log_dir else None
        if self.part_dir:
            os.makedirs(self.part_dir, exist_ok=True)
        self.sessions = []
        self.q = queue.Queue()
        self.gen = torch.Generator(device="cpu").manual_seed(1234 + replica_rank)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------------------------------------- the API
    async def ready(self) -> bool:
        return True

    async def generate(self, prompt_ids, sampling_params, request_id, image_data=None, video_data=None,
                       audio_data=None, mm_processor_kwargs=None, priority=0, kv_transfer_params=None):
        from verl.workers.rollout.replica import TokenOutput

        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self.q.put((list(prompt_ids), dict(sampling_params), list(image_data or []), fut, loop))
        res = await fut
        return TokenOutput(token_ids=res["tokens"], log_probs=res["logprobs"] if res["want_lp"] else None,
                           stop_reason="completed", num_preempted=0, extra_fields={})

    async def wake_up(self):
        return None

    async def sleep(self):
        return None

    async def clear_kv_cache(self):
        return None

    async def release_kv_cache(self):
        return None

    async def resume_kv_cache(self):
        return None

    async def abort_all_requests(self, reject_request: bool = False):
        return None

    async def resume_generation(self):
        return None

    async def start_profile(self, **kwargs):
        return None

    async def stop_profile(self):
        return None

    # ------------------------------------------------------------------------------------------------- engine
    def _match(self, prompt):
        for s in self.sessions:
            if s.pending_tok is not None and len(prompt) > s.n and prompt[s.n] == s.pending_tok \
                    and prompt[:s.n] == s.ids:
                return s
        return None

    def _gc(self):
        now = time.time()
        keep = []
        for s in self.sessions:
            if s.pending_tok is not None and now - s.last_used > self.idle:
                continue
            keep.append(s)
        if len(keep) != len(self.sessions):
            self.sessions = keep
            torch.cuda.empty_cache()

    def _start(self, req):
        prompt, params, images, fut, loop = req
        e = self.engine
        s = self._match(prompt)
        t0 = time.time()
        if s is None:
            from kvloop.engine import Session
            s = Session(uuid.uuid4().hex[:8])
            self.sessions.append(s)
            piece = prompt
            n_asst = sum(1 for i, x in enumerate(prompt) if x == e.IM_START
                         and e.tok.decode(prompt[i + 1:i + 2]).strip() == "assistant")
            if n_asst > 1:                     # a resumed episode: replay its earlier rounds
                s.stats["replayed_rounds"] = n_asst - 1
                logits = e.feed_history(s, prompt, images)
            else:
                logits = e.feed_prompt(s, piece, images)
        else:
            piece = prompt[s.n:]
            logits = e.feed_prompt(s, piece, images)
        max_tokens = int(params.get("max_tokens") or params.get("max_new_tokens") or 32768)
        key = hashlib.sha1(json.dumps(prompt).encode()).hexdigest()[:16]
        out, lps = self._load_partial(key)
        if out:                                # a round cut by a time limit: replay what it had generated
            c0 = 0
            while c0 < len(out):
                c = out[c0:c0 + e.refresh_every]
                logits = e.feed_generated(s, c, logits_rel=[len(c) - 1])
                c0 += len(c)
            print(f"rulekv: session {s.sid} resumed a cut round at {len(out)} generated tokens", flush=True)
        tok, lp = _sample(logits[0], params, self.gen)
        return {"s": s, "params": params, "fut": fut, "loop": loop, "max": max_tokens, "out": list(out),
                "lp": list(lps), "next": tok, "next_lp": lp, "t0": t0, "prompt_len": len(prompt), "piece": len(piece),
                "key": key, "resumed": len(out),
                "want_lp": params.get("logprobs") is not None and params.get("logprobs") is not False}

    def _load_partial(self, key):
        path = self.part_dir and os.path.join(self.part_dir, key + ".json")
        if not path or not os.path.exists(path):
            return [], []
        d = json.load(open(path))
        return d["tokens"], d["logprobs"]

    def _save_partial(self, a):
        """the round's generated tokens so far: only reasoning, at a multiple of the refresh interval"""
        if not self.part_dir:
            return
        path = os.path.join(self.part_dir, a["key"] + ".json")
        with open(path + ".tmp", "w") as f:
            json.dump({"tokens": a["out"], "logprobs": a["lp"], "session": a["s"].sid, "t": time.time()}, f)
        os.replace(path + ".tmp", path)

    def _drop_partial(self, a):
        if self.part_dir:
            try:
                os.remove(os.path.join(self.part_dir, a["key"] + ".json"))
            except FileNotFoundError:
                pass

    def _finish(self, a, err=None):
        s = a["s"]
        if err is None:
            s.pending_tok = a["out"][-1]
            s.last_used = time.time()
            s.stats["rounds"] += 1
            rec = {"t": time.time(), "session": s.sid, "round": s.round, "prompt_len": a["prompt_len"],
                   "piece": a["piece"], "generated": len(a["out"]), "sec": round(time.time() - a["t0"], 2),
                   "context": s.n + 1, "kv_kept_frac": round(self.engine.kept_bytes(s), 4),
                   "refreshes": s.stats["refreshes"], "replayed_rounds": s.stats.get("replayed_rounds", 0),
                   "resumed_tokens": a["resumed"],
                   "mode": self.engine.mode,
                   "rule": os.path.basename(os.environ.get("RULEKV_RULE", "")) if self.engine.mode == "rule" else "",
                   "gpu_mem_gb": round(torch.cuda.memory_allocated() / 2**30, 1), "sessions": len(self.sessions)}
            if self.log:
                self.log.write(json.dumps(rec) + "\n")
                self.log.flush()
            res = {"tokens": a["out"], "logprobs": a["lp"], "want_lp": a["want_lp"]}
            self._drop_partial(a)
            a["loop"].call_soon_threadsafe(a["fut"].set_result, res)
        else:
            if s in self.sessions:
                self.sessions.remove(s)
            a["loop"].call_soon_threadsafe(a["fut"].set_exception, err)

    def _run(self):
        e = self.engine
        active = []
        while True:
            try:
                # new requests: block only when nothing decodes
                while True:
                    try:
                        req = self.q.get(block=not active, timeout=None if not active else 0)
                    except queue.Empty:
                        break
                    try:
                        self._gc()
                        active.append(self._start(req))
                    except Exception as exc:  # noqa: BLE001
                        traceback.print_exc()
                        req[3] and req[4].call_soon_threadsafe(req[3].set_exception, RuntimeError(repr(exc)))
                    if not self.q.qsize():
                        break
                feed = []
                for a in list(active):
                    tok = a["next"]
                    a["out"].append(tok)
                    a["lp"].append(a["next_lp"])
                    if tok in e.eos or len(a["out"]) >= a["max"]:
                        active.remove(a)
                        self._finish(a)
                    else:
                        # out[:-1] is fed; out[-1] is fed by the next step. Saved: reasoning only (no </think>),
                        # at a multiple of the refresh interval, so a replay refreshes where generation did
                        if len(a["out"]) % e.refresh_every == 0 and e.THINK_END not in a["out"]:
                            self._save_partial(a)
                        feed.append(a)
                if not feed:
                    continue
                logits = e.decode_step([a["s"] for a in feed], [a["next"] for a in feed])
                for b, a in enumerate(feed):
                    tok, lp = _sample(logits[b], a["params"], self.gen)
                    e.after_sample(a["s"], tok)
                    a["next"], a["next_lp"] = tok, lp
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                for a in active:
                    self._finish(a, RuntimeError(repr(exc)))
                active = []


def _sample(logits, params, gen):
    from kvloop.engine import sample
    return sample(logits, params, gen)
