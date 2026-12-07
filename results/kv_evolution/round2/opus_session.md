# Round 2: Opus 5.5 session (sandbox)

```
[Bash] cd /work; ls; ls rules_prev out data/scores; cat data/scores/SUMMARY.md
```

```
[Bash] cd /work; for f in rules_prev/*.py; do echo "=== $f"; cat $f; done
```

```
[Bash] cd /work; wc -l tools/*.py; sed -n 1,400p tools/eval_rule.py | grep -n "def \|frac\|gen\|weight" | head -80; cat data/probe/README.md | head -60
```

```
[Bash] cd /work; sed -n 55,112p tools/eval_rule.py; sed -n 236,266p tools/eval_rule.py; cat tools/kv_check.py
```

```
[Bash] cd /work; python3 -c "
import json
for n in ['fp8_full','kvwin2','s1_allreason_i2_noimg','s1_headrole_reason_cam','s1_memo_headtail64_i4','s1_memo_tail128_i4','s1_memo_ans_state_fp8']:
  d=json.load(open('data/scores/%s.json'%n))
  print(n, list(d.keys()) if n=='fp8_full' else '')
  eps=d.get('episodes',d.get('per_episode'))
  if isinstance(eps,dict):
    for e,v in eps.items():
      dl=v['dlogp_by_round']; print('  ',e[:30], len(dl), round(sum(dl)/len(dl),3), round(v.get('mean_frac',0),3))
"
```

```
[Bash] cd /work; python3 -c "
import json
import numpy as np
for n in ['fp8_full','kvwin2','s1_allreason_i2_noimg','s1_headrole_reason_cam','s1_memo_tail128_i4','s1_memo_ans_state_fp8']:
  d=json.load(open('data/scores/%s.json'%n))
  b={}
  for e,v in d['per_episode'].items():
    for r,x in zip(v['rounds'],v['dlogp_by_round']):
      k=min(r,8); b.setdefault(k,[]).append(x)
  print(n.ljust(26),' '.join('%d:%+.3f'%(k,np.mean(b[k])) for k in sorted(b)))
"; python3 -c "
import json;d=json.load(open('/work/data/scores/kvwin2.json'));print(d['rule'] if 'rule' in d else '');print(d['summary'])"
```

```
[Bash] cd /work; python3 -c "
import torch
d=torch.load('data/episodes/t1_r5.meta.pt'); print(d.keys()); 
r=d['round'];s=d['seg'];print(d['prefix_end'], r[:d['prefix_end']].unique(), r.min())
" ; python3 -c "
import json
for n in ['fp8_full','s1_allreason_i2_noimg','s1_headrole_reason_cam','s1_memo_ans_state_fp8']:
  d=json.load(open('data/scores/%s.json'%n))
  print(n, {e[:6]:[round(x,2) for r,x in zip(v['rounds'],v['dlogp_by_round']) if r in (0,5)] for e,v in d['per_episode'].items()})
"
```

```
[Bash] cd /work; ls -la data/episodes | head; grep -n "round 5\|round=5\|\[.*5\]" data/episodes/t0_r8.txt | head -20; head -c 1500 data/episodes/t0_r8.txt
```

```
[Bash] cd /work; sed -n 250,380p data/episodes/t0_r8.txt
```

```
[Bash] cd /work; cat > /tmp/cost.py <<'EOF'
import sys,torch
sys.path.insert(0,'tools'); import eval_rule as E
from pathlib import Path
tot={}
for p in sorted(Path('data/episodes').glob('*.meta.pt')):
    d=torch.load(p); ep=E.prepare(d,d['prefix_end'])
    nR=len(ep['ends']); seg=ep['seg']; rnd=ep['round']
    gen=torch.tensor([int(((rnd==r)&((seg==3)|(seg==4))).sum()) for r in range(nR)],dtype=torch.float)
    den=(torch.tensor(ep['ends'],dtype=torch.float)*gen).sum()
    acc={}
    for r in range(nR):
        e=ep['ends'][r]; b=r-rnd[:e]; s=seg[:e]; pf=ep['prefix'][:e]
        for k in range(e) if False else []: pass
        bb=torch.clamp(b,max=3)
        key=torch.where(pf, 6*10+s*0, s*10+bb)  # prefix bucket 60
        u,c=key.unique(return_counts=True)
        for uu,cc in zip(u.tolist(),c.tolist()):
            acc[uu]=acc.get(uu,0)+cc*gen[r].item()
    for k,v in acc.items(): tot[k]=tot.get(k,0)+v/den.item()/10
names={0:'sys',1:'state',2:'img',3:'reas',4:'ans',5:'tmpl'}
for k in sorted(tot):
    print(('prefix' if k==60 else f'{names[k//10]} back{k%10}{"+" if k%10==3 else ""}').ljust(14), f'{tot[k]:.3f}')
EOF
python3 /tmp/cost.py
```

```
[Bash] cd /work; cat > /tmp/probe.py <<'EOF'
import torch
P=torch.load('data/probe/attention_search10.pt')
M=0;K=0
for e,v in P['episodes'].items():
    m=v['mass_action']/v['nq_action'][:,None,None]  # 16,24,246
    M=M+m
M=M/len(P['episodes'])
M=M.view(16,24,41,6)
def cls(backlo,backhi,seg):
    return M[:,:,backlo:backhi+1,seg].sum(2)
r3=cls(3,40,3); r12=cls(1,2,3); i1=cls(1,40,2); a=cls(1,40,4)
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for name,x in [('reas3+',r3),('reas1-2',r12),('img1+',i1),('ans1+',a)]:
    kv=x.view(16,4,6)
    print(name,'mean per KV head (rows=layer)'); print(kv.mean(2).numpy())
EOF
python3 /tmp/probe.py
```

```
[Bash] cd /work; python3 -c "
import torch,glob
for p in sorted(glob.glob('data/episodes/*.meta.pt')):
  d=torch.load(p); s=d['seg'].long(); r=d['round'].long()
  R=int(r.max())+1
  L=[int(((r==i)&(s==3)).sum()) for i in range(R)]
  print(p.split('/')[-1][:6], len(s), R, L[:6], 'median',sorted(L)[R//2])
"
```

```
[Bash] cd /work; awk '/reasoning \| round 0/{f=1} /answer \| round 0/{f=0} f' data/episodes/t0_r8.txt | tail -c 2500; echo; awk '/reasoning \| round 7/{f=1} /answer \| round 7/{f=0} f' data/episodes/t1_r5.txt | tail -c 1200
```

```
[Bash] cd /work; mkdir -p /tmp/tw; for R in 3 4 6 8; do echo "TEXT_WINDOW = $R" > /tmp/tw/tw$R.py; done; python3 tools/kv_check.py /tmp/tw/tw*.py 2>&1 | grep -E "==|MEAN"
```

Window costs: TEXT_WINDOW 4 → 0.529, 6 → 0.619. Now writing the six rules.

```
[Bash] cd /work/out; cat > s2_reas_i4_img1_lossless.py <<'EOF'
"""Lossless attempt: all reasoning kept at int4 or better, previous images at int4.

Idea: round 1's s1_allreason_i2_noimg (all past reasoning, int4 for the previous round and int2 for older ones, no old
images) scored -0.056 at 0.508, the best of round 1, but 20% of its rounds got worse (fp8_full: 11%). Every rule that
dropped old reasoning lost more (-0.08 to -0.27), so at KV level old reasoning is needed. This rule spends more bits
to find the cheapest lossless point: the previous round's reasoning at fp8, all older reasoning at int4, the previous
round's two images and the prefix (first observation) images at int4, all text (system, arm states, action blocks,
template) at fp8. Images 2+ rounds back are dropped (lift 0.1-0.2 in the probe).
Progress information kept: everything textual: the whole reasoning record (the round-0 plan, each round's progress
notes), every action block and arm state; the newest and first camera views.
Measured mean_frac: 0.616 (peak 0.556, kv_check).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    c = torch.where(reason, torch.where(k_back <= 1, torch.full_like(c, 8), torch.full_like(c, 4)), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.fu
```

All six pass. The cheap rule came out at 0.401, so I'll shorten its tail to 128 tokens to get it under 0.4.

```
[Bash] cd /work; sed -i 's/^TAIL = 160/TAIL = 128/; s/last 160 tokens/last 128 tokens/' out/s2_cheap_anchor_tails_i2.py; python3 tools/kv_check.py out/s2_cheap_anchor_tails_i2.py | grep MEAN
```

```
[Bash] cd /work/out; sed -i 's/Measured mean_frac: 0.382 (peak 0.334/Measured mean_frac: 0.398 (peak 0.340/' s2_cheap_anchor_tails_i2.py
sed -i 's/Measured mean_frac: 0.461 (peak 0.395/Measured mean_frac: 0.490 (peak 0.409/' s2_anchor_r0_layerrole.py
sed -i 's/Measured mean_frac: 0.536 (peak 0.474/Measured mean_frac: 0.538 (peak 0.454/' s2_late_layer_old_images_i2.py
sed -i 's/Measured mean_frac: 0.546 (peak 0.475/Measured mean_frac: 0.550 (peak 0.482/' s2_reas_i2_b1fp8_img1_i4.py
sed -i 's/Measured mean_frac: 0.616 (peak 0.556/Measured mean_frac: 0.652 (peak 0.569/' s2_reas_i4_img1_lossless.py
grep -h "Measured" *.py
```

```
[Write] /work/out/NOTES.md
```

```
[Bash] cd /work; ls out; for f in out/*.py; do python3 tools/rule_guard.py $f; done; python3 tools/kv_check.py out/*.py 2>&1 | grep -cE "MEAN"
```

```
[Bash] cd /work; rm -rf out/__pycache__; ls out
```

Round 2 is ready: six rule files and `NOTES.md` are in `out/`. All six pass the static check and run cleanly in `kv_check`. The costs below come from `kv_check`; the log-probability scores only come back next round from the GPU scorer.

**What round 1 showed:**
- **Old reasoning is needed at the cache level.** Keeping every past reasoning token at low precision (`s1_allreason_i2_noimg`) scored −0.056 at 0.508, well ahead of `kvwin2` and `textwin2` (−0.35 and −0.26 at 0.43). Every rule that dropped old reasoning did worse, falling as low as −0.27.
- **It is not lossless yet:** it made 20% of rounds worse, against 11% for `fp8_full`.
- **Cost:** the round being generated is a fixed 0.24. Old reasoning is 0.48 at fp8, about 0.16 at int2 and 0.28 at int4. Old images are 0.19. All the text (states, action blocks, prefix) together is about 0.06, so keeping it at full precision is nearly free.
- **Single rounds are very noisy:** round 0 can't be changed by any rule, yet its score moves by up to ±0.8 nats between runs. One round in `t0_r8` costs every reduced rule 2 to 4.8 nats.
- **Round 0's reasoning is long and holds the plan:** 1k to 22k tokens, against about 100 to 600 for later rounds. It sets the camera conventions, picks out the objects, and plans ("first the tomato can, then the red box").

**This round's rules:**

| rule | mean_frac | what it tests |
|---|---|---|
| `s2_reas_i4_img1_lossless` | 0.652 | Lossless attempt: previous round's reasoning at fp8, older reasoning at int4, previous-round and first-observation images at int4 |
| `s2_reas_i2_b1fp8_img1_i4` | 0.550 | Was round 1's best rule losing in the previous round? Here that round is kept complete, and older reasoning stays int2 |
| `s2_late_layer_old_images_i2` (doesn't follow the priors) | 0.538 | Layers 8–15 keep all past images at int2, layers 0–7 none, because the attention probe shows old images are read almost only in the late layers |
| `s2_anchor_r0_layerrole` (doesn't follow the priors) | 0.490 | Round 0's reasoning always kept at int4. Early layers keep all reasoning; late layers keep the last 2 rounds plus the end of each older round's reasoning |
| `s2_cheap_anchor_tails_i2` | 0.398 | Cheap option that keeps more tokens at lower precision: round 0, the previous round, and the first and last tokens of every older round's reasoning, all at int2; no images |
| `s2_textwin4` | 0.529 | 4-round text window, which can be tested in the closed loop, at about the same cost as the low-precision full-history rules |

Every cache-level rule keeps the full log of action blocks and arm states at fp8. Each also keeps the closing progress note of every round's reasoning at some precision. The two round-0 rules (`s2_anchor_r0_layerrole` and `s2_cheap_anchor_tails_i2`) also keep the episode plan.


*Session end: 21 turns, $0.79*
