# Round 6: Opus 5.5 session (sandbox)

```
[Bash] cd /work; ls; ls out rules_prev data/scores | head -80; cat data/scores/SUMMARY.md
```

```
[Bash] cd /work; for f in rules_prev/s5_*.py rules_prev/s4_r4_age4_tails_dropmid.py rules_prev/s4_r4_tokwin6k_plan_notes.py; do echo "=== $f"; cat $f; done
```

```
[Bash] cd /work; ls data/episodes data/probe; sed -n 1,200p tools/kv_check.py | head -150; grep -n "def \|frac\|bytes" tools/eval_rule.py | head -60
```

```
[Bash] cd /work; sed -n 75,180p tools/eval_rule.py; sed -n 345,396p tools/eval_rule.py
```

```
[Bash] cd /work; python3 - <<'EOF'
import json,glob
for f in sorted(glob.glob('data/scores/*.json')):
    d=json.load(open(f))
    print(f.split('/')[-1], list(d.keys())[:10]); break
EOF
```

```
[Bash] mkdir -p /work/scratch; cat > /work/scratch/breakdown.py <<'EOF'
import sys,torch
sys.path.insert(0,'/work/tools')
import eval_rule as E
from pathlib import Path
B=E.BYTES; kb,vb=E.kv_bytes_tables(E.HEAD_DIM)
eps=sorted(p.name[:-8] for p in Path('/work/data/episodes').glob('*.meta.pt'))
data={e:E.prepare(torch.load(f'/work/data/episodes/{e}.meta.pt'),None) for e in eps}
for e in eps:
    d=torch.load(f'/work/data/episodes/{e}.meta.pt'); data[e]=E.prepare(d,d['prefix_end'])
segn=['sys','state','img','reas','ans','tmpl']
def bk(b): return 'b0' if b==0 else 'b1' if b==1 else 'b2-4' if b<=4 else 'b5+'
for rule in sys.argv[1:]:
    mod=E.load_rule(rule)
    tot={}; full=0
    for e in eps:
        ep=data[e]; nR=len(ep['ends'])
        for r in range(nR):
            gen=int(((ep['round']==r)&((ep['seg']==3)|(ep['seg']==4))).sum())
            kc,vc=E.codes_for(mod.assign,8,1,r,ep,mod=mod)
            end=ep['ends'][r]
            by=torch.tensor([kb[int(x)] for x in kc])+torch.tensor([vb[int(x)] for x in vc])
            kback=r-ep['round'][:end]
            full+=gen*end*B[8]
            for s in range(6):
                for b in ['b0','b1','b2-4','b5+']:
                    lo,hi={'b0':(0,0),'b1':(1,1),'b2-4':(2,4),'b5+':(5,999)}[b]
                    m=(ep['seg'][:end]==s)&(kback>=lo)&(kback<=hi)
                    tot[(s,b)]=tot.get((s,b),0)+gen*float(by[m].sum())
                    tot[('ALL',s,b)]=tot.get(('ALL',s,b),0)+gen*float(m.sum())*B[8]
    print('==',rule)
    f
```

```
[Bash] cd /work; python3 - <<'EOF'
import re
s=open('scratch/breakdown.py').read()
s=s.replace("    tot={}; full=0\n    for e in eps:\n        ep=data[e]; nR=len(ep['ends'])",
"    TOT={}\n    for e in eps:\n        tot={}; full=0\n        ep=data[e]; nR=len(ep['ends'])")
s=s.replace("    print('==',rule)","        for k,v in tot.items(): TOT[k]=TOT.get(k,0)+v/full/len(eps)\n    tot=TOT; full=1\n    print('==',rule)")
open('scratch/breakdown.py','w').write(s)
EOF
python3 scratch/breakdown.py rules_prev/s5_r5_age4_cur_i4.py
```

```
[Bash] cd /work; python3 - <<'EOF'
import json,glob
import numpy as np
names=['fp8_full','s5_r5_age4_cur_i4','s5_r5_age4_cur_h2o_mid','s5_r5_lossless_cur_i4','s5_r5_age4_cur_v2split','s4_r4_age4_tails_dropmid','s5_r5_cheap_age2_cur_paranotes','s5_r5_h2o_budget_cheap','kvwin1']
D={n:json.load(open(f'data/scores/{n}.json')) for n in names}
pe=D['fp8_full']['per_episode']
print(type(pe), (list(pe.keys()) if isinstance(pe,dict) else pe[0].keys()))
EOF
```

```
[Bash] cd /work; python3 - <<'EOF'
import json
import numpy as np
names=['fp8_full','s5_r5_age4_cur_i4','s5_r5_age4_cur_h2o_mid','s5_r5_lossless_cur_i4','s5_r5_age4_cur_v2split','s4_r4_age4_tails_dropmid','s5_r5_cheap_age2_cur_paranotes','s5_r5_h2o_budget_cheap','kvwin1']
D={n:json.load(open(f'data/scores/{n}.json')) for n in names}
print(D['fp8_full']['per_episode']['t1_r5'].keys())
eps=list(D['fp8_full']['per_episode'])
for e in eps:
    print(e, len(D['fp8_full']['per_episode'][e]['rounds']), ' '.join(f"{n[-14:]}:{np.mean(D[n]['per_episode'][e]['dlogp_by_round']):+.3f}/{np.mean(np.array(D[n]['per_episode'][e]['dlogp_by_round'])<-0.1):.2f}" for n in names))
EOF
```

```
[Bash] cd /work; cat data/probe/README.md | head -60; python3 -c "
import torch;d=torch.load('data/probe/attention_search10.pt');print(type(d)); print({k:(v.shape if hasattr(v,'shape') else type(v)) for k,v in d.items()} if isinstance(d,dict) else '')"
```

```
[Bash] cd /work; python3 - <<'EOF'
import torch
d=torch.load('data/probe/attention_search10.pt')
M=0;K=0;N=0
for e,v in d['episodes'].items():
    M=M+v['mass_action'].double(); K=K+v['keys_action'].double(); N=N+v['nq_action'].double()
m=M.reshape(16,24,41,6)/N[:,None,None,None]  # mean per query
mk=m.reshape(16,4,6,41,6).mean(2)  # per kv head
def cls(x,b0,b1,s): return x[...,b0:b1+1,s].sum(-1)
print("layer: per KV head: old(b2+) reasoning mass | b0 reas | b2+ ans | b2+ state | b1+ img")
for l in range(16):
    print(l, ' '.join(f"[{cls(mk[l,h],2,40,3):.2f} {cls(mk[l,h],0,0,3):.2f} {cls(mk[l,h],2,40,4):.2f} {cls(mk[l,h],2,40,1):.2f} {cls(mk[l,h],1,40,2):.2f}]" for h in range(4)))
EOF
```

```
[Bash] cd /work; python3 - <<'EOF'
import sys,torch
sys.path.insert(0,'tools'); import eval_rule as E
for e in ['t2_r5','t1_r0','t5_r1']:
    d=torch.load(f'data/episodes/{e}.meta.pt'); ep=E.prepare(d,d['prefix_end'])
    out=[]
    for r in range(len(ep['ends'])):
        m=(ep['round']==r)&(ep['seg']==3)
        n=int(m.sum()); p=int(ep['para'][m].max()) if n else 0
        out.append(f"{n}/{p}")
    print(e,' '.join(out))
EOF
```

```
[Bash] cd /work; python3 - <<'EOF'
import torch
d=torch.load('data/probe/attention_search10.pt')
M=0;N=0
for e,v in d['episodes'].items():
    M=M+v['mass_action'].double(); N=N+v['nq_action'].double()
m=(M.reshape(16,24,41,6)/N[:,None,None,None]).reshape(16,4,6,41,6)
# old reasoning mass b2+, take max over query heads in group (a key needed by any query head)
mx=m[...,2:,3].sum(-1).max(2).values
mean=m[...,2:,3].sum(-1).mean(2)
print([[round(float(x),2) for x in row] for row in mx])
print(float(mx.mean()), float(mean.mean()))
EOF
```

```
[Bash] cd /work; sed -n 1,60p tools/rule_guard.py | grep -v "^$" | head -50
```

```
[Bash] mkdir -p /work/scratch/gen; cat > /work/scratch/template.py <<'EOF'
import torch

CURRENT_ROUND = True
WFULL = 4            # reasoning of rounds 1..WFULL back kept whole (int4)
HEAD = 32            # older runs: first HEAD tokens
TAIL = 128           # older runs: last TAIL tokens
MID_SHARE = 0.20     # older runs' middle: top share by k_score (per head), int4
PLAN_HEAD = 0        # 0 = round-0 plan kept whole; else its first PLAN_HEAD / last PLAN_TAIL tokens
PLAN_TAIL = 0
RUN_HEAD = 0         # 0 = off; else every reasoning run longer than RUN_HEAD + RUN_WIN keeps only its first RUN_HEAD
RUN_WIN = 0          #   and last RUN_WIN tokens (in every round, the current one included: monotone)
CUR_FP8_PARAS = 3
CUR_IMG = 8
PREFIX_IMG = 4
OLD_K = 4            # K / V codes of kept reasoning 2+ rounds back
OLD_V = 4
HEAD_TABLE = None    # optional [16][4] per-head multiplier of MID_SHARE


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, k_para=None, k_score=None):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    allowed = reason
    if RUN_WIN > 0:
        allowed = reason & ((k_pos < RUN_HEAD) | (k_pos >= k_len - RUN_WIN))
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    if PLAN_HEAD > 0:
        plan = (absr == 0) & ((k_pos < PLAN_HEAD) | (k_pos >= k_len - PLAN_TAIL))
    else:
        plan = ab
```

```
[Bash] cd /work; python3 - <<'EOF'
import torch
d=torch.load('data/probe/attention_search10.pt')
M=0;N=0
for e,v in d['episodes'].items():
    M=M+v['mass_action'].double(); N=N+v['nq_action'].double()
m=(M.reshape(16,24,41,6)/N[:,None,None,None]).reshape(16,4,6,41,6)
# old reasoning beyond 4 rounds back: mass per KV head (mean over its 6 query heads)
x=m[...,5:,3].sum(-1).mean(2)
t=(x/x.mean()).clamp(0.25,2.5)
t=t/t.mean()
print('[' + ',\n '.join('['+', '.join(f'{float(v):.2f}' for v in row)+']' for row in t)+']')
EOF
```

```
[Bash] sleep 100; cat /tmp/claude-1001/-work/73acca0e-507e-475e-a293-a1dfce34d462/tasks/bgi233n40.output
```

```
[Read] /tmp/claude-1001/-work/73acca0e-507e-475e-a293-a1dfce34d462/tasks/bgi233n40.output
```

```
[Bash] cd /work/scratch; python3 - <<'EOF'
s=open('breakdown.py').read()
s=s.replace("by=torch.tensor([kb[int(x)] for x in kc])+torch.tensor([vb[int(x)] for x in vc])",
"KT=torch.zeros(17);VT=torch.zeros(17)\n            for c_ in (0,2,4,8,16): KT[c_]=kb[c_]; VT[c_]=vb[c_]\n            by=KT[kc]+VT[vc]")
open('breakdown2.py','w').write(s)
EOF
cd /work; timeout 100 python3 scratch/breakdown2.py scratch/gen/base.py | grep -E "total"
```

```
[Bash] pkill -f "scratch/breakdown.py"; cd /work; python3 scratch/breakdown2.py scratch/gen/*.py | grep -E "==|total|reas|img"
```

```
[Bash] cd /work/scratch; python3 - <<'EOF'
s=open('template.py').read()
s=s.replace("""HEAD_TABLE = None""","""OWN_SHARE = 0.0      # >0: the current run is kept whole; once it is 1+ rounds back, the part of a long run outside its
                     #   head/window keeps its top OWN_SHARE by k_score (what its own action queries read)
HEAD_TABLE = None""")
s=s.replace("""        allowed = reason & ((k_pos < RUN_HEAD) | (k_pos >= k_len - RUN_WIN))
""","""        win = (k_pos < RUN_HEAD) | (k_pos >= k_len - RUN_WIN)
        allowed = reason & win
        if OWN_SHARE > 0:
            out = reason & ~win & (k_back >= 1)
            n0 = int(out.sum())
            k0 = int(n0 * OWN_SHARE)
            if k0 > 0:
                idx0 = torch.nonzero(out).flatten()
                o0 = torch.sort(k_score[idx0].float(), descending=True, stable=True).indices[:k0]
                sel0 = torch.zeros_like(out)
                sel0[idx0[o0]] = True
                allowed = allowed | sel0
            allowed = allowed | (reason & (k_back == 0))
""")
open('template.py','w').write(s)
EOF
rm gen/*; 
python3 mk.py A_w4_rw4k RUN_HEAD=256 RUN_WIN=4096
python3 mk.py B_w4_rw8k RUN_HEAD=256 RUN_WIN=8192
python3 mk.py C_w4_own30 RUN_HEAD=256 RUN_WIN=2048 OWN_SHARE=0.3
python3 mk.py D_w4_rw4k_k2v4 RUN_HEAD=256 RUN_WIN=4096 OLD_K=2 OLD_V=4
python3 mk.py E_w2_plan_rw2k WFULL=2 PLAN_HEAD=512 PLAN_TAIL=512 RUN_HEAD=256 RUN_WIN=2048 MID_SHARE=0.3 CUR_IMG=4
python3 mk.py F_w1_headtab_rw4k WFULL=1 RUN_HEAD=256 R
```

```
[Bash] cd /work/scratch && python3 - <<'EOF'
s=open('template.py').read()
s=s.replace("""HEAD_TABLE = None""","""OWN_SHARE = 0.0      # >0: the current run is kept whole; once it is 1+ rounds back, the part of a long run outside its
                     #   head/window keeps its top OWN_SHARE by k_score (what its own action queries read)
HEAD_TABLE = None""")
s=s.replace("""        allowed = reason & ((k_pos < RUN_HEAD) | (k_pos >= k_len - RUN_WIN))
""","""        win = (k_pos < RUN_HEAD) | (k_pos >= k_len - RUN_WIN)
        allowed = reason & win
        if OWN_SHARE > 0:
            out = reason & ~win & (k_back >= 1)
            n0 = int(out.sum())
            k0 = int(n0 * OWN_SHARE)
            if k0 > 0:
                idx0 = torch.nonzero(out).flatten()
                o0 = torch.sort(k_score[idx0].float(), descending=True, stable=True).indices[:k0]
                sel0 = torch.zeros_like(out)
                sel0[idx0[o0]] = True
                allowed = allowed | sel0
            allowed = allowed | (reason & (k_back == 0))
""")
s=s.replace("open(f'/work/scratch/gen/","open(f'/work/scratch/gen/")
open('template.py','w').write(s)
m=open('mk.py').read().replace("/work/scratch/gen/","/work/scratch/gen2/")
open('mk.py','w').write(m)
EOF
```

```
[Bash] mkdir -p gen2 && python3 mk.py A_w4_rw4k RUN_HEAD=256 RUN_WIN=4096 && python3 mk.py B_w4_rw8k RUN_HEAD=256 RUN_WIN=8192 && python3 mk.py C_w4_own30 RUN_HEAD=256 RUN_WIN=2048 OWN_SHARE=0.3 && python3 mk.py D_w4_rw4k_k2v4 RUN_HEAD=256 RUN_WIN=4096 OLD_K=2 OLD_V=4 && python3 mk.py E_w2_plan_rw2k WFULL=2 PLAN_HEAD=512 PLAN_TAIL=512 RUN_HEAD=256 RUN_WIN=2048 MID_SHARE=0.3 CUR_IMG=4 && python3 mk.py F_w1_headtab_rw4k WFULL=1 RUN_HEAD=256 RUN_WIN=4096 MID_SHARE=0.35 && cd /work && python3 scratch/breakdown2.py scratch/gen2/*.py | grep -E "==|total|reas"
```

```
[Bash] cd /work/scratch && python3 mk.py F_w1_headtab_rw4k WFULL=1 RUN_HEAD=256 RUN_WIN=4096 MID_SHARE=0.45 && python3 - <<'EOF'
p='/work/scratch/gen2/F_w1_headtab_rw4k.py'
s=open(p).read()
tab="""[[1.54, 1.75, 1.41, 1.68],
              [0.96, 0.73, 0.85, 2.21],
              [1.33, 1.60, 0.62, 0.25],
              [0.84, 0.42, 0.87, 0.38],
              [1.23, 0.50, 0.66, 0.67],
              [1.79, 1.68, 1.29, 1.11],
              [1.59, 1.30, 0.74, 0.62],
              [1.29, 0.93, 1.34, 1.00],
              [1.26, 1.08, 1.21, 0.72],
              [1.27, 1.14, 0.73, 1.21],
              [0.99, 1.03, 0.99, 0.58],
              [0.94, 0.78, 0.92, 0.83],
              [0.90, 0.80, 0.88, 0.79],
              [1.11, 1.19, 0.95, 1.04],
              [0.83, 1.01, 1.03, 0.57],
              [0.87, 0.41, 0.25, 0.52]]"""
s=s.replace("HEAD_TABLE = None    # optional [16][4] per-head multiplier of MID_SHARE","HEAD_TABLE = "+tab+"   # per KV head: its action queries' mass on reasoning 5+ rounds back / mean (probe)")
open(p,'w').write(s)
EOF
cd /work && python3 scratch/breakdown2.py scratch/gen2/F_w1_headtab_rw4k.py | grep -E "total|reas"
```

Costs: A 0.320, B 0.381, C 0.391, D 0.294, E 0.236, F 0.317. Now I'll write the final files with docstrings and check them with `kv_check`.

```
[Bash] python3 - <<'EOF'
G='/work/scratch/gen2/'
docs={
'r6_age4_h2o_runwin4k':('A_w4_rw4k',"""r5_age4_cur_h2o_mid + a per-run self-window: every reasoning run keeps only its first 256 and last 4096 tokens.

Idea: cost is weighted by the tokens each round generates, so long reasoning rounds (4k-22k tokens) dominate mean_frac;
in r5_age4_cur_i4 (-0.0003 at 0.444) the current round's own reasoning alone is 0.13 of the 0.44. Here the middle of a
long run (beyond its first 256 tokens and its last 4096) is dropped from the moment it is written and stays dropped
(monotone: a deployable cache could do this during generation; runs under 4352 tokens are untouched, i.e. most rounds).
The current round: last 3 paragraphs fp8, the rest of the window int4. Older rounds as r5_age4_cur_h2o_mid: reasoning
1-4 rounds back int4, the round-0 plan int4, older runs' first 32 / last 128 tokens int4 + per head the top 20% of
their middle by k_score; previous-round and prefix images int4; all text fp8.
Progress information kept: every action block and arm state (fp8), the round-0 plan, every round's opening situation
and closing progress note / decision (the end of each run is always kept), the last 4 rounds of reasoning (their last
4k tokens each), and the old reasoning each head actually read.
Measured mean_frac: MF (peak PF, kv_check).
"""),
'r6_age4_h2o_runwin8k':('B_w4_rw8k',"""r6_age4_h2o_runwin4k with a wider per-run self-window (first 256 + last 8192 tokens of every reasoning run).

Idea: the gentl
```

The rules are written to `out/`, and the full `kv_check` (exact cost over all layers and heads) is running in the background. Meanwhile I'm writing NOTES.md.

```
[Write] /work/out/NOTES.md
```

```
[Read] /tmp/claude-1001/-work/73acca0e-507e-475e-a293-a1dfce34d462/tasks/bn1d9llfn.output
```

```
[Edit] /work/out/r6_age4_h2o_runwin8k.py
```

```
[Bash] until [ -s /tmp/claude-1001/-work/73acca0e-507e-475e-a293-a1dfce34d462/tasks/bn1d9llfn.output ]; do sleep 5; done; cat /tmp/claude-1001/-work/73acca0e-507e-475e-a293-a1dfce34d462/tasks/bn1d9llfn.output
```

All six rules pass the static check and run on all 10 episodes. Now I'll fill in the measured costs.

```
[Bash] python3 - <<'EOF'
v={'r6_age4_h2o_runwin4k':('0.320','0.272'),'r6_age4_h2o_runwin8k':('0.381','0.332'),'r6_age4_ownread_h2o':('0.391','0.320'),
'r6_cheap_age2_runwin2k':('0.236','0.203'),'r6_headbudget_runwin4k':('0.314','0.270'),'r6_runwin4k_k2v4':('0.294','0.246')}
for n,(m,p) in v.items():
    f=f'out/{n}.py'; s=open(f).read(); assert 'MF' in s
    open(f,'w').write(s.replace('MF',m,1).replace('PF',p,1))
s=open('out/NOTES.md').read()
s=s.replace('| r6_headbudget_runwin4k | 0.317 |','| r6_headbudget_runwin4k | 0.314 |')
s=s.replace("All rules this round are monotone (int4 rules may\n  go fp8 -> int4 -> drop only).","All rules this round are monotone by position and age (fp8 -> int4 -> drop). The\n  k_score selections are only nearly monotone, because a key's score rank can change between rounds.")
s=s.replace("(mean_frac values are from kv_check; the exact numbers and peaks are in each docstring.)","(mean_frac from kv_check; peaks: 0.332, 0.272, 0.320, 0.246, 0.270, 0.203.)")
open('out/NOTES.md','w').write(s)
EOF
grep -n "Measured" out/*.py; python3 tools/rule_guard.py out/*.py; ls out
```

I've delivered the six round-6 rules and `out/NOTES.md`. All six pass the static check and `kv_check` on all 10 episodes. Their scores (log-probability change) still need the GPU scorer, so none of these rules has a result yet.

**What I found:** mean_frac weights each round by how many tokens it generates, so the few very long reasoning rounds (4k–22k tokens) dominate the cost. In the best rule so far (`r5_age4_cur_i4`, −0.0003 at 0.444), the current round's own reasoning is 0.13 of the 0.44, and the round-0 plan is kept whole even when it is 22k tokens long (t5_r1).

**The new lever, a per-run self-window:** every reasoning run keeps only its first 256 and last W tokens, from the moment it is written. Short rounds are untouched and the closing progress note of every run is always kept. A dropped key never comes back, so a real cache could do this while decoding. On top of `r5_age4_cur_h2o_mid` (0.461), it cuts the cost to 0.381 with W=8192 and to 0.320 with W=4096.

| rule | mean_frac | what it tests |
|---|---|---|
| `r6_age4_h2o_runwin8k` | 0.381 | Gentle self-window: a candidate for a new cheapest lossless point |
| `r6_age4_h2o_runwin4k` | 0.320 | How far the window can shrink |
| `r6_age4_ownread_h2o` *(not a prior)* | 0.391 | Current round kept whole; once a long round is past, it keeps the part its own action block attended to (top 30% by k_score, per head) |
| `r6_runwin4k_k2v4` *(not a prior)* | 0.294 | K int2 / V int4 on old reasoning; the mirror of round 5's V-int2 test, which lost 0.034 |
| `r6_headbudget_runwin4k` *(not a prior)* | 0.314 | Each head keeps a share of old reasoning set by how much it reads it in the attention probe, instead of an age window; same cost as runwin4k |
| `r6_cheap_age2_runwin2k` | 0.236 | Cheap point: 2-round window, plan capped at its first and last 512 tokens, 256+2048 self-window |

All six keep every action block and arm state at fp8, the opening and closing of every reasoning run, the round-0 plan (whole or capped), and the previous round's images.

**Risks:**
- Five of the six rules (all but `r6_age4_ownread_h2o`) cut the middle of the current round's long reasoning. The teacher-forced score can't see whether reasoning written under that window would drift. NOTES.md asks for a closed-loop check of this first.
- The k_score-based selections are only nearly monotone, because a key's score rank can change between rounds.
- Several earlier rules (e.g. current round at int4, the previous round at fp8) raised a key's precision as it aged, which a deployed cache can't do. I listed a monotonicity check under "Interface wishes".

`out/` also contains a `__pycache__` folder that the check tools created. I didn't delete it.


*Session end: 31 turns, $1.42*
