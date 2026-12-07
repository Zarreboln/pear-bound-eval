# Round 1: Opus 5.5 session (sandbox)

```
[Bash] cd /work; ls -R | head -50; cat data/scores/SUMMARY.md; ls rules_prev; cat data/probe/README.md | head -60
```

```
[Bash] cd /work; sed -n 1,400p tools/eval_rule.py | grep -n "def \|frac\|cost\|bytes\|TEXT_WINDOW" | head -60; wc -l tools/*.py; ls -la data/episodes | head; head -c 3000 data/episodes/$(ls data/episodes | grep txt | head -1)
```

```
[Bash] cd /work; sed -n 1,112p tools/eval_rule.py; sed -n 236,265p tools/eval_rule.py; cat tools/rule_guard.py | head -40
```

```
[Bash] cd /work; cat tools/kv_check.py | sed -n 1,30p; python3 - <<'E'
import torch,glob
for f in sorted(glob.glob('data/episodes/*.meta.pt')):
    d=torch.load(f); s=d['seg']; r=d['round']
    T=len(s); print(f.split('/')[-1], T, int(r.max())+1, [round(float((s==i).float().mean()),3) for i in range(6)], d.keys() if 't0' in f else '')
E
```

```
[Bash] cd /work; grep -n "^\[" data/episodes/t1_r3.txt | sed -n 20,45p; awk '/round 5 \| tokens/{p=1} p' data/episodes/t1_r3.txt | grep -n "" | sed -n 1,5p
```

```
[Bash] cd /work; python3 - <<'E'
import re
t=open('data/episodes/t1_r3.txt').read()
blocks=re.split(r'\n(?=\[(?:reasoning|answer|state|image|template|system) \|)',t)
for b in blocks:
    if b.startswith('[reasoning') and ' 10 |' in b.split('\n')[0] or b.startswith('[reasoning | round 20'):
        print(b.split('\n')[0]); print('...',b[-1500:]); 
    if b.startswith('[answer | round 10'): print(b)
E
```

```
[Bash] cd /work; python3 - <<'E'
import re
t=open('data/episodes/t1_r5.txt').read()
blocks=re.split(r'\n(?=\[(?:reasoning|answer|state|image|template|system) \|)',t)
L=[int(re.search(r'\| (\d+) tokens',b).group(1)) for b in blocks if b.startswith('[reasoning')]
print(L)
rs=[b for b in blocks if b.startswith('[reasoning')]
b=rs[12]; print(b[:700]); print('.....'); print(b[-1200:])
E
```

```
[Bash] cd /work; python3 - <<'E'
import torch
P=torch.load('data/probe/attention_search10.pt')
M=0;K=0
for ep,d in P['episodes'].items():
    M=M+d['mass_action']/d['nq_action'][:,None,None]; 
M=M/len(P['episodes'])
M=M.reshape(16,24,41,6)
kv=M.reshape(16,4,6,41,6).mean(2)  # per kv head avg over its query heads
old=kv[:,:,3:].sum(2) # [16,4,6]
rec=kv[:,:,1:3].sum(2)
torch.set_printoptions(precision=3,linewidth=200,sci_mode=False)
print("old reasoning (3+ back) mass per layer x kvhead"); print(old[:,:,3])
print("old answer"); print(old[:,:,4])
print("old image"); print(old[:,:,2])
print("rounds1-2 image"); print(rec[:,:,2])
print("rounds1-2 reasoning"); print(rec[:,:,3])
E
```

```
[Bash] mkdir -p /work/out /work/scratch; cd /work; cat > out/prog_tail512_i4.py <<'E'
"""Progress-tail rule (follows the priors).

Idea: keep everything small and highly read at fp8 (system prompt, fixed prefix, every round's arm state, every
past action block, template tokens); keep the previous round (k_back == 1) whole, its images and reasoning int4;
for older rounds keep only the last 512 tokens of each reasoning run at int4 (where the model writes its progress
summary and next plan, e.g. "the butter is placed. Next, do the cream cheese") and drop the rest of the reasoning;
old images: int4 at k_back 2, dropped beyond.
Progress information kept: the full action history, the full arm-state history, and each round's reasoning tail
(the stated progress and plan).
Measured mean_frac: see NOTES.md (kv_check).
"""
import torch

TAIL = 512


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.full_like(k_seg, 8)
    reason = k_seg == 3
    img = k_seg == 2
    tail = reason & (k_pos >= k_len - TAIL)
    old = k_back >= 2
    c = torch.where(reason & (k_back == 1), torch.full_like(c, 4), c)
    c = torch.where(reason & old, torch.where(tail, torch.full_like(c, 4), torch.zeros_like(c)), c)
    c = torch.where(img & (k_back <= 2), torch.full_like(c, 4), c)
    c = torch.where(img & (k_back > 2), torch.zeros_like(c), c)
    c = torch.where(k_prefix, torch.full_like(c, 8), c)
    return c
E
time python3 tools/kv_check.py out/prog_tail512_i4.py
```

```
[Bash] cd /work; cat > scratch/floor.py <<'E'
import torch
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    return torch.zeros_like(k_seg)
E
cat > scratch/small8.py <<'E'
import torch
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    keep = k_prefix | (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    return torch.where(keep, torch.full_like(c, 8), c)
E
python3 tools/kv_check.py scratch/floor.py scratch/small8.py 2>&1 | grep -E "==|MEAN|t1_r3|t1_r5"
```

```
[Bash] cd /work; cat > scratch/cost.py <<'E'
import sys, torch, importlib.util
sys.path.insert(0,'tools')
import eval_rule as E
from pathlib import Path
EPS=[]
for f in sorted(Path('data/episodes').glob('*.meta.pt')):
    d=torch.load(f); EPS.append((f.name, E.prepare(d, d['prefix_end'])))
B=torch.tensor([E.BYTES[c] for c in range(9)])  # index by code
def cost(assign, layers=(0,), heads=(0,)):
    res=[]
    for name,ep in EPS:
        nR=len(ep['ends'])
        gen=torch.tensor([int(((ep["round"]==r)&((ep["seg"]==3)|(ep["seg"]==4))).sum()) for r in range(nR)],dtype=torch.float)
        pr=torch.zeros(nR)
        for l in layers:
            for h in heads:
                for r in range(nR):
                    c=E.codes_for(assign,l,h,r,ep)
                    pr[r]+=B[c].sum()
        pr/= len(layers)*len(heads)
        full=torch.tensor(ep['ends'],dtype=torch.float)*512
        res.append(float((pr*gen).sum()/(full*gen).sum()))
    return sum(res)/len(res), res
E
cat > scratch/explore.py <<'E'
import torch, sys
sys.path.insert(0,'scratch')
from cost import cost
def mk(pre=8, ans=8, st=0, tmpl=0, tail=0, tailc=4, tailback=99, img1=0, rb1=0):
    def a(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
        c=torch.zeros_like(k_seg)
        f=lambda v: torch.full_like(c,v)
        c=torch.where(k_seg==4, f(ans), c)
        c=torch.where(k_seg==1, f(st), c)
        c=torch.where(k_seg==5, f(tmpl), c)
        c=torch.where((k_seg==3)&(k_back==1), f(rb1), c)
        c=torch.
```

```
[Bash] cd /work; sed -i 's/B=torch.tensor(\[E.BYTES\[c\] for c in range(9)\])/B=torch.tensor([E.BYTES.get(c,0.0) for c in range(9)])/' scratch/cost.py; time python3 scratch/explore.py
```

```
[Bash] cd /work; cat > scratch/explore2.py <<'E'
import torch, sys
sys.path.insert(0,'scratch')
from cost import cost
def mk(sysc=8, preimg=0, prest=8, ans=4, st=0, tmpl=0, tail=0, tailc=4, img1=0, img1cam=None):
    def a(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
        c=torch.zeros_like(k_seg)
        f=lambda v: torch.full_like(c,v)
        c=torch.where(k_seg==4, f(ans), c)
        c=torch.where(k_seg==1, f(st), c)
        c=torch.where(k_seg==5, f(tmpl), c)
        c=torch.where((k_seg==3)&(k_pos>=k_len-tail), f(tailc), c)
        c=torch.where((k_seg==2)&(k_back==1), f(img1), c)
        c=torch.where(k_prefix&(k_seg==2), f(preimg), c)
        c=torch.where(k_prefix&(k_seg!=2), f(prest), c)
        c=torch.where(k_seg==0, f(sysc), c)
        return c
    return a
for kw in [dict(), dict(ans=2), dict(ans=2,prest=4), dict(ans=4,st=2), dict(ans=2,st=2), dict(ans=8), dict(ans=8,st=8,tmpl=8),dict(ans=8,st=8,tmpl=8,preimg=8),
           dict(ans=8,st=8,tmpl=8,tail=128), dict(ans=8,st=8,tmpl=8,tail=128,img1=2)]:
    m,res=cost(mk(**kw)); print(kw, round(m,4))
E
python3 scratch/explore2.py
```

```
[Bash] cd /work; cat >> scratch/explore2.py <<'E'
print('---')
for kw in [dict(sysc=8,prest=0,ans=0), dict(sysc=4,prest=0,ans=0), dict(sysc=4,prest=0,ans=2), dict(sysc=8,prest=0,ans=2), dict(sysc=4,prest=0,ans=4),dict(sysc=2,prest=0,ans=2)]:
    m,res=cost(mk(**kw)); print(kw, round(m,4))
E
sed -i 's/^for kw in \[dict(), dict(ans=2).*$/for kw in []:/' scratch/explore2.py; python3 scratch/explore2.py
```

```
[Bash] cd /work; sed -i '19d' scratch/explore2.py; python3 scratch/explore2.py
```

```
[Bash] cd /work/out; rm -f prog_tail512_i4.py
cat > floor_sys_i4_ans2.py <<'E'
"""Near-floor rule (target: mean_frac <= 0.25).

Idea: the round being generated is always fp8 and is ~0.24 of the full cache by itself (gen-weighted), so a rule
under 0.25 can keep almost nothing else. Keep the system prompt (the task text) at int4 and the action blocks of
the last 2 rounds at int4; drop everything else (old reasoning, old images, old states, the prefix observation).
Progress information kept: only the last two executed actions (no long-range progress record; a probe of how far
the action logprob falls when the memory is reduced to the task plus the most recent actions).
Measured mean_frac: 0.249 (kv_check, 10 search episodes).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    c = torch.where((k_seg == 4) & (k_back <= 2), torch.full_like(c, 4), c)
    c = torch.where(k_seg == 0, torch.full_like(c, 4), c)
    return c
E
cat > memo_ans_state_fp8.py <<'E'
"""Tiny-memory rule: every past action block and arm state, nothing else.

Idea: the attention probe shows past action blocks (lift 5-33) and arm states (lift 1.2-14) are the most-read
memory per token, while old images (lift 0.1-0.2) and old reasoning (0.2-0.4) are under-read. Keep at fp8: the
fixed prefix text (system prompt with the task, first arm state), every round's arm state and action block, and the
chat template tokens (round delimiters); drop all old reasoni
```

Five rules pass. Now the per-head-role rule (driven by the probe's old-reasoning mass per KV head) with separate camera treatment.

```
[Bash] cd /work/out; cat > headrole_reason_cam.py <<'E'
"""Per-head roles and per-camera images (does NOT follow the priors: per-layer/head roles, cameras treated apart).

Idea: the attention probe (action queries, 10 search episodes) gives each of the 64 KV heads its share of attention
on reasoning 3+ rounds back (0.03 to 0.29). The 14 heads at >= 0.17 ("reasoning-memory heads", table READ_OLD)
keep ALL past reasoning at int2; the other 50 keep only the last 128 tokens of each reasoning run at int4.
Images: layers 0-7 read images almost not at all (old-image mass <= 2.4%, recent <= 1.5%) and drop every past image
including the prefix's; layers 8-15 keep the previous round's wrist image at int4 (close-range view of the
grasp/placement) and its agentview at int2. Action blocks, arm states, templates and the prefix text at fp8.
Progress information kept: action and arm-state history, each round's closing progress/plan, and in 14 heads the
whole reasoning record at low precision.
Measured mean_frac: see NOTES.md.
"""
import torch

# 1 = KV head whose action-query attention on reasoning >= 3 rounds back is >= 0.17 (probe, search episodes)
READ_OLD = [
    [1, 1, 1, 1],
    [0, 0, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [1, 1, 1, 0],
    [1, 1, 0, 0],
    [1, 0, 1, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
]
TAIL = 128


def camera_index(k_seg, k_back, k_pos)
```

Camera indexing is verified (agentview = 1, wrist = 2 in every round). Running the full check on all six rules.

```
[Bash] cd /work; python3 tools/kv_check.py out/*.py 2>&1 | grep -vE "^   t[0-9]"; ls out
```

```
[Bash] cd /work; rm -rf out/__pycache__; python3 tools/rule_guard.py out/*.py; echo rc=$?
sed -i 's/^Measured mean_frac: see NOTES.md.$/Measured mean_frac: 0.508 (peak 0.429, kv_check)./' out/allreason_i2_noimg.py
sed -i 's/^Measured mean_frac: see NOTES.md.$/Measured mean_frac: 0.378 (peak 0.328, kv_check)./' out/headrole_reason_cam.py
grep -h "Measured" out/*.py
```

```
[Write] /work/out/NOTES.md
```

The cost table in my notes mixes two different setups, so I'm fixing it.

```
[Edit] /work/out/NOTES.md
```

I've written 6 rules and `NOTES.md` in `out/`. All 6 pass `tools/kv_check.py` and the static check. I could only measure their memory cost here; how much each one changes the action log-probability needs your GPU scoring.

**Main finding:** the ≤ 0.25 target leaves almost no room. The round being generated always stays fp8 and counts toward its own cost. A rule that drops every older key still measures **mean_frac 0.240**, and short episodes cost 0.39–0.43 by themselves. Keeping just the system prompt (the task) at int4 brings it to 0.247. So in practice the frontier to compare against is the −0.05 point.

**Other evidence:**
- The two scored windows are both poor: kvwin2 is −0.35 and textwin2 −0.26, at 0.43 each, with 39–40% of rounds worse (fp8_full: 11%). Both also drop the old action blocks and arm states, which the probe says are the most-read memory.
- The end of a reasoning run states progress and the next step ("the butter is placed. Next, do the cream cheese"). The start often describes what the robot sees right now.
- Layers 0–7 hardly look at images.
- Old reasoning is read most by a few early-layer heads (up to 0.29 of their attention). The two cameras can be told apart in code: in every round the agentview image comes first and the wrist image second.

| rule | mean_frac | what it tests |
|---|---|---|
| `floor_sys_i4_ans2` | 0.249 | The ≤ 0.25 point: task text plus the last 2 action blocks, both int4, nothing else |
| `memo_ans_state_fp8` | 0.317 | Every action block and arm state kept at fp8, no old reasoning or images |
| `memo_tail128_i4` | 0.349 | The above plus the last 128 reasoning tokens of each round (int4) and the previous round's images (int2) |
| `memo_headtail64_i4` ✱ | 0.349 | Same cost, but keeps the first 64 and last 64 reasoning tokens of each round |
| `headrole_reason_cam` ✱ | 0.378 | The 14 heads that read old reasoning most keep all of it at int2; the other heads keep 128-token tails. Images only in layers 8–15: wrist int4, agentview int2 |
| `allreason_i2_noimg` ✱ | 0.508 | All past reasoning kept at int2 instead of dropped (previous round int4), old images dropped |

✱ = the 3 rules that go against the priors (the task required at least 2).

All rules except `floor_sys_i4_ans2` keep the full history of actions and arm states, which is the progress record. Each docstring says what progress information that rule keeps.

I didn't include a `TEXT_WINDOW` rule. It can only express "prefix plus the last R rounds", which can't keep a log of all past actions and states. If the action/state-log rules score well, testing them in the closed loop would need a new context method that rebuilds the prompt from that log.


*Session end: 22 turns, $0.90*
