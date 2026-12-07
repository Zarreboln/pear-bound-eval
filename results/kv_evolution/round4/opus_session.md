# Round 4: Opus 5.5 session (sandbox)

```
[Bash] cd /work; ls; ls out rules_prev data/scores; cat data/scores/SUMMARY.md
```

```
[Bash] cd /work; for f in rules_prev/s2_s2_reas_i4_img1_lossless.py rules_prev/s3_r3_age_mix_tails_i4.py rules_prev/s3_r3_headmix_reas_i4_i2.py rules_prev/s3_r3_reas_all_i4_img1.py rules_prev/s2_s2_anchor_r0_layerrole.py rules_prev/s3_r3_cheap_headmix_tails.py; do echo "=== $f"; cat $f; done
```

```
[Bash] cd /work; for f in rules_prev/s2_s2_cheap_anchor_tails_i2.py rules_prev/s2_s2_late_layer_old_images_i2.py rules_prev/s1_allreason_i2_noimg.py rules_prev/s1_headrole_reason_cam.py; do echo "=== $f"; cat $f; done; python3 -c "
import json;d=json.load(open('data/scores/fp8_full.json'));print(list(d.keys()));
e=d['episodes'] if 'episodes' in d else None; print(type(e)); 
import pprint; k=list(e)[0] if isinstance(e,dict) else 0; print(str(e[k] if isinstance(e,dict) else e[0])[:800])"
```

```
[Bash] cd /work; python3 -c "
import json;d=json.load(open('data/scores/fp8_full.json'));pe=d['per_episode'];print(type(pe), len(pe)); x=pe[0] if isinstance(pe,list) else pe[list(pe)[0]]; print({k:(v if not isinstance(v,list) else v[:5]) for k,v in x.items()})"
```

```
[Bash] cd /work; python3 -c "
import json,glob
rows=[]
for f in sorted(glob.glob('data/scores/*.json')):
    d=json.load(open(f)); pe=d['per_episode']
    if not rows: eps=sorted(pe); print(' '*34+' '.join(e[:9].rjust(9) for e in eps))
    rows.append(1)
    print(d['rule'][:33].ljust(34)+' '.join(('%.3f/%.2f'%(sum(pe[e]['dlogp_by_round'])/len(pe[e]['dlogp_by_round']),pe[e]['mean_frac'])).rjust(9) if e in pe else ' '*9 for e in eps))
print({e:len(pe[e]['rounds']) for e in eps})
"
```

```
[Bash] cd /work; sed -n 1,200p tools/kv_check.py | head -150; ls data/episodes | head; cat data/probe/README.md | head -60
```

```
[Bash] cd /work; head -c 3000 data/episodes/t2_r5.txt; echo; grep -n "reasoning" data/episodes/t2_r5.txt | head -40
```

Reasoning runs range from about 60 to 13.7k tokens, so a few huge runs drive most of the cost. I'll write candidates and measure them.

```
[Bash] mkdir -p /tmp/c; cd /work; cat > /tmp/c/a.py <<'EOF'
import torch
HEAD=32; TAIL=128
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    ht = (k_pos < HEAD) | (k_pos >= k_len - TAIL)
    hi = (k_back <= 4) | (absr == 0) | ht
    c = torch.where(reason & hi, torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c
EOF
time python3 tools/kv_check.py /tmp/c/a.py rules_prev/s3_r3_age_mix_tails_i4.py 2>&1 | grep -E "MEAN|==|REJ"
```

```
[Bash] cd /work; grep -n "def kv_cost" -A40 tools/eval_rule.py; grep -n "def codes_for" -A30 tools/eval_rule.py
```

```
[Bash] cd /work; sed -n 125,255p tools/eval_rule.py
```

```
[Bash] mkdir -p /tmp/s; cd /work; cat > /tmp/s/brk.py <<'EOF'
import sys, torch, importlib.util
sys.path.insert(0,'/work/tools'); import eval_rule as E
from pathlib import Path
spec=importlib.util.spec_from_file_location('r',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
B={0:0,2:E.BYTES[2],4:E.BYTES[4],8:E.BYTES[8]}
tot={}; allm=[]
for p in sorted(Path('/work/data/episodes').glob('*.meta.pt')):
    d=torch.load(p); ep=E.prepare(d,d['prefix_end']); nR=len(ep['ends'])
    gen=torch.tensor([int(((ep["round"]==r)&((ep["seg"]==3)|(ep["seg"]==4))).sum()) for r in range(nR)],dtype=torch.float)
    full=sum(gen[r]*ep['ends'][r]*512 for r in range(nR))
    acc={}
    heads=[(l,h) for l in range(16) for h in range(4)] if len(sys.argv)>2 else [(0,0)]
    for r in range(nR):
        for (l,h) in heads:
            c=E.codes_for(m.assign,l,h,r,ep)
            e=ep['ends'][r]; kb=r-ep['round'][:e]; sg=ep['seg'][:e]
            by=torch.zeros(e)
            for k,v in B.items(): by[c==k]=v
            age=torch.clamp(kb,max=5); age=torch.where(kb>=5,torch.full_like(kb,5),age)
            for a in range(6):
              for s in range(6):
                mk=(age==a)&(sg==s)
                if mk.any():
                  key=(a,s); acc[key]=acc.get(key,0)+float(by[mk].sum())*gen[r]/len(heads)
    for k,v in acc.items(): tot[k]=tot.get(k,0)+v/full/10
    allm.append(sum(acc.values())/full)
print('mean_frac %.3f'%(sum(allm)/len(allm)))
names=['sys','state','img','r
```

```
[Bash] cd /work; cat > /tmp/c/b.py <<'EOF'
import torch
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    absr = k_back.max() - k_back
    c = torch.where((k_seg==3)&(absr==0)&(k_back>=5), torch.full_like(c, 4), c)
    return c
EOF
cat > /tmp/c/t.py <<'EOF'
import torch
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    absr = k_back.max() - k_back
    ht = (k_pos < 32) | (k_pos >= k_len - 128)
    c = torch.where((k_seg==3)&(absr>0)&(k_back>=5)&ht, torch.full_like(c, 4), c)
    return c
EOF
python3 /tmp/s/brk.py /tmp/c/b.py | grep -E "mean|5\+"; python3 /tmp/s/brk.py /tmp/c/t.py | grep -E "mean|5\+"
```

```
[Bash] cd /work; sed -n 1,20p rules_prev/s3_r3_layer_split_reason_image.py; sed -n 1,15p rules_prev/s3_r3_reas_i4_imgheads_i2.py
```

```
[Bash] cd /work/out; 
HDR='import torch
'
cat > r4_age4_tails_dropmid.py <<'EOF'
"""Age-graded reasoning, int4 everywhere it is kept, with the int2 middle of old runs DROPPED instead of kept.

Idea: s3_r3_age_mix_tails_i4 (-0.0136 at 0.581, worse 0.122) kept the middle of reasoning runs 5+ rounds back at
int2. Two scores suggest that int2 old reasoning is worth about as much as dropping it: s2_s2_cheap_anchor_tails_i2
(middle of old runs dropped) -0.056 at 0.399, the same as s1_allreason_i2_noimg (middle at int2) -0.056 at 0.508.
Also, adding int2 keys (late-layer old images) made some rules worse, so noisy int2 keys may distract.
This rule keeps age_mix and drops that middle (it costs 0.05 of mean_frac): reasoning of rounds 1-4 back int4,
round 0's reasoning (the plan) int4, and the first 32 / last 128 tokens of every older run int4. The previous round's
and the prefix images int4, older images dropped, all text (system, arm states, action blocks, template) fp8.
Progress information kept: every action block and arm state, the round-0 plan, the last 4 rounds of reasoning in
full, and each older round's opening situation and closing progress note / next step.
Measured mean_frac: 0.531 (peak 0.448, kv_check).
"""
import torch

HEAD = 32
TAIL = 128


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg 
```

```
[Bash] cd /work; for v in "keep2=(k_back==1)" "keep2=(k_back==1)&(k_pos<k_len-512)"; do cat > /tmp/c/x.py <<EOF
import torch
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    ht = (k_pos < 32) | (k_pos >= k_len - 128)
    $v
    c = torch.where(reason & keep2, torch.full_like(c, 2), c)
    c = torch.where(reason & (ht | ((k_back==1)&(k_pos>=k_len-512))), torch.full_like(c, 4), c)
    c = torch.where((k_seg == 2) & (k_back == 1), torch.full_like(c, 2), c)
    return c
EOF
python3 /tmp/s/brk.py /tmp/c/x.py | head -1; done
```

```
[Bash] cd /work; for T in 512 1024 2048; do cat > /tmp/c/x.py <<EOF
import torch
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    ht = (k_pos < 32) | (k_pos >= k_len - 128)
    c = torch.where(reason & (ht | ((k_back==1)&(k_pos>=k_len-$T))), torch.full_like(c, 4), c)
    c = torch.where((k_seg == 2) & (k_back == 1), torch.full_like(c, 2), c)
    return c
EOF
python3 /tmp/s/brk.py /tmp/c/x.py | head -1; done
```

```
[Bash] cd /work; for W in 4096 8192; do cat > /tmp/c/w.py <<EOF
import torch
W=$W
def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    idx = torch.arange(k_seg.numel())
    npast = int((k_back > 0).sum())
    near = (npast - idx) <= W
    ht = (k_pos < 32) | (k_pos >= k_len - 128)
    plan = (absr == 0) & ((k_pos < 256) | (k_pos >= k_len - 512))
    c = torch.where(reason & (near | ht | plan), torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & (near | k_prefix), torch.full_like(c, 4), c)
    return c
EOF
python3 /tmp/s/brk.py /tmp/c/w.py | head -1; done
```

```
[Bash] cd /work/out; python3 - <<'EOF'
import re
s=open('r4_cheap_prev_i4_notes.py').read()
s=s.replace('''and the closing progress note / next step), the middles dropped. Images: only the previous round's wrist and
agentview at int2... no: images dropped except the previous round's at int2 (cheap). All text fp8.''','''and the closing progress note / next step), the previous round's run only its first 32 and last 1024 tokens (its
conclusion and the plan being executed) at int4, the middles dropped. Images dropped except the previous round's at
int2 (cheap). All text fp8.''').replace('''Idea: below 0.40, the best so far are s2_s2_cheap_anchor_tails_i2 (-0.056 at 0.399) and s1_memo_tail128_i4
(-0.110 at 0.349). Combine: the previous round's reasoning in full at int4 (what the model just concluded and is
executing), every older run''','''Idea: below 0.40, the best so far are s2_s2_cheap_anchor_tails_i2 (-0.056 at 0.399) and s1_memo_tail128_i4
(-0.110 at 0.349). Combine: every older run''').replace("previous round's full reasoning.","previous round's conclusion (last 1024 tokens).").replace("0.358 (peak 0.315","0.363 (peak 0.32")
s=s.replace("TAIL = 128\n","TAIL = 128\nPREV_TAIL = 1024\n").replace("keep = (k_back <= 1) | ht","keep = ht | ((k_back == 1) & (k_pos >= k_len - PREV_TAIL))")
open('r4_cheap_prev_i4_notes.py','w').write(s)
EOF
cat > r4_tokwin6k_plan_notes.py <<'EOF'
"""Recency measured in TOKENS, not rounds (does NOT follow the priors' round-based windows).

Idea: reasoning run
```

All six pass. Fixing the measured numbers in the docstrings, then writing the notes.

```
[Bash] cd /work/out; sed -i 's/0.437 (peak 0.375/0.448 (peak 0.380/' r4_age2_plan_ht_dropmid.py; sed -i 's/0.443 (peak 0.371/0.442 (peak 0.369/' r4_tokwin6k_plan_notes.py; sed -i 's/0.462 (peak 0.390/0.462 (peak 0.386/' r4_headrole_full_vs_notes.py; sed -i 's/Measured mean_frac: 0.49 (kv_check)/Measured mean_frac: 0.496 (peak 0.415, kv_check)/' r4_layer_split_allreason_notes.py; sed -i 's/0.363 (peak 0.32,/0.363 (peak 0.322,/' r4_cheap_prev_i4_notes.py; grep -h "Measured" *.py; sed -n 1,14p r4_cheap_prev_i4_notes.py
```

```
[Bash] cd /work/out; sed -i '1s/.*/"""Near the floor: the previous round'"'"'s conclusion and every older run'"'"'s notes at int4; nothing else of the reasoning./' r4_cheap_prev_i4_notes.py; head -1 r4_cheap_prev_i4_notes.py; python3 ../tools/rule_guard.py r4_cheap_prev_i4_notes.py; echo $?
```

```
[Bash] cd /work; python3 tools/kv_check.py out/r4_cheap_prev_i4_notes.py | tail -1; cat tools/rule_guard.py | head -20 | grep -i usage
```

```
[Write] /work/out/NOTES.md
```

```
[Bash] ls /work/out
```

```
[Bash] rm -rf /work/out/__pycache__; ls /work/out
```

The six round-4 rules and `out/NOTES.md` are in `out/`. All six pass `tools/kv_check.py`, so their costs below are exact. How much they change the action log-probability is still unknown until you score them on the GPU.

**What earlier rounds showed:**
- **Cost:** I broke down the cost of the best near-lossless rule so far, `s3_r3_age_mix_tails_i4` (-0.0136 at 0.581). The round being generated is a fixed floor of 0.24. Above that, old reasoning is the only real cost left: the round-0 plan alone costs 0.06, as much as all the old text. Images cost only about 0.03.
- **int2 looks no better than dropping for old reasoning:** two earlier rules scored the same (-0.056) whether the middle of old reasoning runs was kept at int2 (cost 0.508) or dropped (cost 0.399). Also, adding int2 old images made some rules slightly worse. My guess is that noisy int2 keys distract attention.
- **int4 seems to be enough:** int4 against fp8 for recent reasoning made no clear difference.

**This round's rules** (all keep every action block and arm state at fp8, plus the first 32 and last 128 tokens of every past reasoning run at int4, as the progress record):

| rule | mean_frac | what it tests |
|---|---|---|
| `r4_age4_tails_dropmid` | 0.531 | The best near-lossless rule with the int2 middle dropped. My candidate for the cheapest lossless rule. |
| `r4_age2_plan_ht_dropmid` | 0.448 | At kvwin2's cost: the last 2 rounds of reasoning, plus the plan cut to its first 256 and last 512 tokens. Aims to beat -0.053 at 0.43. |
| `r4_cheap_prev_i4_notes` | 0.363 | Close to the floor: only the run openings and endings, plus the previous round's last 1024 tokens. Aims to beat -0.110 at 0.349. |
| `r4_tokwin6k_plan_notes` | 0.442 | Not from the priors: counts recency in tokens (the last 6144) instead of rounds. Same cost as the 2-round rule, so it's a direct comparison. |
| `r4_headrole_full_vs_notes` | 0.462 | Not from the priors: the 36 KV heads that read old reasoning most keep the fuller memory; the other 28 keep only the openings and endings. |
| `r4_layer_split_allreason_notes` | 0.496 | Not from the priors: layers 0–7 keep all reasoning at int4; layers 8–15 keep only the openings and endings. |

The notes also list interface wishes. The main ones are:
- a separate cache view for reasoning tokens and action-block tokens;
- a signal marking where the last paragraph of a reasoning run starts;
- eviction based on attention scores;
- separate precision for K and V.


*Session end: 25 turns, $1.07*
