# Round 3: Opus 5.5 session (sandbox)

```
[Bash] cd /work; cat data/scores/SUMMARY.md; ls rules_prev out data/scores 2>&1 | head -50
```

```
[Bash] cd /work; for f in rules_prev/s2*.py rules_prev/s1_allreason* rules_prev/s1_headrole*; do echo "=== $f"; cat $f; done
```

```
[Bash] cd /work; cat data/probe/README.md; sed -n 1,400p tools/eval_rule.py | grep -n -i -E "int2|int4|group|bytes|def " | head -40
```

```
[Bash] cd /work; sed -n 97,180p tools/eval_rule.py
```

```
[Bash] cd /work; python3 -c "
import json
r=json.load(open('data/scores/s2_s2_reas_i4_img1_lossless.json'));print(list(r.keys()));e=list(r['episodes'].keys()) if 'episodes' in r else None;print(e)
k=e[0];print({a:(type(b),str(b)[:200]) for a,b in r['episodes'][k].items()})
"
```

```
[Bash] cd /work; python3 -c "
import json
r=json.load(open('data/scores/s2_s2_reas_i4_img1_lossless.json'));p=r['per_episode'];print(type(p))
x=p[0] if isinstance(p,list) else p[list(p)[0]];print({a:str(b)[:150] for a,b in x.items()})
"
```

```
[Bash] cd /work; python3 -c "
import json,glob,numpy as np
for f in sorted(glob.glob('data/scores/*.json')):
    r=json.load(open(f));p=r['per_episode']
    eps=sorted(p)
    em=[np.mean(p[e]['dlogp_by_round']) for e in eps]
    # by round bucket
    b={0:[],1:[],2:[],3:[]}
    for e in eps:
        d=p[e]['dlogp_by_round'];n=len(d)
        for i,v in enumerate(d): b[min(3,int(4*i/n))].append(v)
    print(f.split('/')[-1][:34].ljust(34),' '.join('%6.2f'%x for x in em),' | quart', ' '.join('%6.3f'%np.mean(b[q]) for q in range(4)))
print(eps)
"
```

```
[Bash] cd /work; python3 -c "
import json,glob,numpy as np
for f in sorted(glob.glob('data/scores/*.json')):
    r=json.load(open(f));p=r['per_episode']
    eps=sorted(p)
    b={}
    for e in eps:
        d=p[e]['dlogp_by_round']
        for i,v in enumerate(d): b.setdefault(min(i,8),[]).append(v)
    print(f.split('/')[-1][:34].ljust(34),' '.join('%6.3f'%np.mean(b[q]) for q in range(9)))
"
```

```
[Bash] cd /work; python3 -c "
import json,glob,numpy as np
for f in sorted(glob.glob('data/scores/*.json')):
    r=json.load(open(f));p=r['per_episode']
    eps=sorted(p)
    print(f.split('/')[-1][:34].ljust(34),' '.join('%6.2f'%(p[e]['dlogp_by_round'][5]) for e in eps), ' r3:',' '.join('%6.2f'%(p[e]['dlogp_by_round'][3]) for e in eps))
"
```

```
[Bash] cd /work; ls data/episodes | head; wc -c data/episodes/t0_r8.txt; grep -n -E "^\[|round" data/episodes/t0_r8.txt | head -80
```

```
[Bash] cd /work; python3 -c "
import torch
d=torch.load('data/probe/attention_search10.pt',weights_only=False)
tot=torch.zeros(16,24,41*6)
for ep,x in d['episodes'].items():
    m=x['mass_action']; n=x['nq_action']
    tot+=m/n[:,None,None]
tot/=len(d['episodes'])
t=tot.view(16,24,41,6)
oldre=t[:,:,2:,3].sum(-1).view(16,4,6).mean(-1)
oldimg=t[:,:,2:,2].sum(-1).view(16,4,6).mean(-1)
torch.set_printoptions(precision=3,sci_mode=False)
print('old reasoning (2+ back) per kv head'); print(oldre)
print('old image 2+ back'); print(oldimg)
print('quantile', oldre.flatten().sort().values)
"
```

```
[Bash] mkdir -p /work/out /work/scratch; cd /work/out
cat > r3_reas_i4_noimg.py <<'EOF'
"""Lossless-level reasoning, no past images at all: is the cost of the lossless rule's images needed?

Idea: s2_s2_reas_i4_img1_lossless (-0.006 at 0.652, worse share 0.105 = fp8_full's) kept the previous round's two
images and the prefix images at int4. The probe puts 0.9% of the action queries' mass on the previous round's images
and 2-3% on all older images together; in short episodes images are half the cache. Here every past image (the
prefix's included) is dropped, everything else as the lossless rule: previous round's reasoning fp8, older
reasoning int4, all text (system, arm states, action blocks, template) fp8.
Progress information kept: the full textual record: the round-0 plan, every round's reasoning (progress notes,
what was grasped/placed), every action block and arm state. Only pixels of past rounds are gone (the current
round's images are always kept).
Measured mean_frac: see NOTES.md (kv_check).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    c = torch.where(reason, torch.where(k_back <= 1, torch.full_like(c, 8), torch.full_like(c, 4)), c)
    return c
EOF
cat > r3_reas_i4_imgheads_i2.py <<'EOF'
"""Lossless rule plus old images at int2 in the image-reading KV heads
```

```
[Bash] cd /work/out; rm r3_reas_i4_noimg.py
cat > r3_reas_all_i4_img1.py <<'EOF'
"""All past reasoning at int4, the previous round's included: is fp8 for the previous round needed?

Idea: the lossless rule s2_s2_reas_i4_img1_lossless (-0.006 at 0.652, worse share 0.105 = fp8_full's) keeps the
previous round's reasoning at fp8 and older at int4. kv_check shows images are cheap (dropping every past image
saves only 0.015 of mean_frac): reasoning drives the cost, and the previous round is its largest single piece.
Here the previous round's reasoning is int4 too; everything else as the lossless rule (previous round's and prefix
images int4, older images dropped, all text fp8). If it stays lossless, it is the new cheapest lossless point.
Progress information kept: the full textual record: the round-0 plan, every round's reasoning (progress notes,
what was grasped/placed), every action block and arm state; the newest and first camera views.
Measured mean_frac: see NOTES.md (kv_check).
"""
import torch


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    c = torch.where(k_seg == 3, torch.full_like(c, 4), c)
    img = k_seg == 2
    c = torch.where(img & ((k_back == 1) | k_prefix), torch.full_like(c, 4), c)
    return c
EOF
cat > r3_cheap_headmix_tails.py <<'EOF'
"""Cheap frontier point (~0.4): progress notes at int4, co
```

```
[Bash] cd /work; sed -e 's/c = torch.where(reason \& (ht | (k_back == 1)), torch.full_like(c, 4), c)/c = torch.where(reason \& (k_back == 1), torch.full_like(c, 2), c)\n    c = torch.where(reason \& ht \& (absr > 0), torch.full_like(c, 4), c)/' out/r3_cheap_headmix_tails.py > scratch/v1.py; grep -n "where(reason" scratch/v1.py; python3 tools/kv_check.py scratch/v1.py | tail -1
```

```
[Bash] cd /work; sed -e 's/if IMG_HEAD\[layer\]\[kv_head\]:/if False:/' scratch/v1.py > scratch/v2.py; python3 tools/kv_check.py scratch/v2.py | tail -1; sed -e 's/TAIL = 128/TAIL = 64/' scratch/v1.py > scratch/v3.py; python3 tools/kv_check.py scratch/v3.py | tail -1
```

```
[Bash] cd /work; python3 - <<'EOF'
s=open('scratch/v3.py').read()
s=s.replace('"""Cheap frontier point (~0.4): progress notes at int4, coverage at int2, image memory in the image heads.',
 '"""At kvwin2\'s cost (0.43): progress notes at int4, coverage at int2, image memory in the image heads.')
s=s.replace("""Here, at about the same cost:
the previous round's reasoning and every run's head/tail at int4 (the progress notes at better precision), round
0's reasoning (the plan) at int2, other old reasoning dropped;""","""Here, at kvwin2's cost:
the previous round's reasoning and round 0's (the plan) at int2, the first 32 / last 64 tokens of every older run
at int4 (the progress notes at better precision), other old reasoning dropped;""")
s=s.replace("Measured mean_frac: see NOTES.md (kv_check).","Measured mean_frac: 0.430 (peak 0.365, kv_check).")
open('out/r3_cheap_headmix_tails.py','w').write(s)
EOF
cat out/r3_cheap_headmix_tails.py | head -40; python3 tools/kv_check.py out/r3_cheap_headmix_tails.py | tail -1
```

```
[Bash] cd /work; python3 - <<'EOF'
p='out/r3_age_mix_tails_i4.py'; s=open(p).read()
s=s.replace("    c = torch.where(reason & (k_back == 1), torch.full_like(c, 8), c)\n","")
s=s.replace("""Reasoning of the previous
round fp8; 2-4 rounds back int4""","""Reasoning of the previous
round and 2-4 rounds back int4""")
open(p,'w').write(s)
EOF
grep -n "fp8\|int4" out/r3_age_mix_tails_i4.py | head; python3 tools/kv_check.py out/r3_age_mix_tails_i4.py | tail -1
```

```
[Bash] cd /work; for f in out/r3_*.py; do m=$(python3 tools/kv_check.py $f | tail -1 | sed -E 's/.*mean_frac ([0-9.]+) peak_frac ([0-9.]+).*/\1 (peak \2, kv_check)/'); sed -i "s/Measured mean_frac: see NOTES.md (kv_check)./Measured mean_frac: $m./" $f; echo "$f: $(grep Measured $f)"; python3 tools/rule_guard.py $f 2>&1 | tail -1; done
```

Five rules pass so far; the last one (`r3_reas_i4_imgheads_i2`) is still being checked in the background. While that runs, I'll write the notes.

```
[Write] /work/out/NOTES.md
```

```
[Bash] cd /work; tail -2 /tmp/claude-1001/-work/0012e26b-1500-4fb8-be65-8991a1e51468/tasks/b4q62vong.output; ls out; grep -c "" out/*.py | head; for f in out/*.py; do python3 tools/kv_check.py $f 2>&1 | grep -i -E "error|fail|MEAN"; done
```

```
[Bash] cd /work; grep Measured out/r3_reas_i4_imgheads_i2.py; python3 tools/rule_guard.py out/r3_reas_i4_imgheads_i2.py; sed -i 's/| r3_reas_i4_imgheads_i2 (not the priors: old images kept per head) | see file |/| r3_reas_i4_imgheads_i2 (not the priors: old images kept per head) | 0.675 |/' out/NOTES.md; grep imgheads out/NOTES.md; rm -rf out/__pycache__; ls out
```

I've written the 6 round-3 rules and `out/NOTES.md`. All 6 pass `tools/kv_check.py` and the static check; their log-probability scores won't exist until the GPU scoring run.

**What the earlier scores showed:**
- **One lossless rule so far.** `s2_s2_reas_i4_img1_lossless` scored -0.006 at mean_frac 0.652, with a worse-round share of 0.105 (fp8_full: 0.113). It keeps all old reasoning at int4 or better.
- **Old reasoning at int2 is what loses.** Every rule that did this lost 0.03–0.07 nats and had about twice fp8_full's share of worse rounds. Putting the previous round at fp8 didn't help, so it's the precision of the *old* reasoning that matters.
- **Images are cheap.** Dropping every past image from the lossless rule saves only 0.015 of mean_frac, because the cost is dominated by long, reasoning-heavy episodes. Reasoning precision is the cost lever.
- **Old images matter in a few places.** The one round nearly every rule failed (t0_r8 round 5, a short image-heavy episode) was nearly fixed only by keeping old images in layers 8–15 (-0.18 instead of -1 to -3). The probe agrees: old images get 4–17% of attention in late-layer heads and under 3% in early layers.

**This round's rules:**

| rule | mean_frac | what it tests |
|---|---|---|
| `r3_reas_all_i4_img1` | 0.618 | The lossless rule with the previous round's reasoning at int4 instead of fp8. Could be a cheaper lossless point. |
| `r3_age_mix_tails_i4` | 0.581 | Reasoning at int4 for the last 4 rounds, round 0's plan, and each run's first and last tokens; the middle of older runs at int2. |
| `r3_headmix_reas_i4_i2` | 0.609 | Old reasoning at int4 only in the 36 KV heads that read it most, int2 elsewhere. Departs from the priors (per-head roles). |
| `r3_layer_split_reason_image` | 0.628 | Early layers keep old reasoning at int4; late layers keep it at int2 plus every past image at int2. Departs from the priors (per-layer roles, old images kept). |
| `r3_reas_i4_imgheads_i2` | 0.675 | The lossless rule plus all past images at int2 in the 25 heads that read images. Aims to beat fp8_full on the hard rounds. Departs from the priors. |
| `r3_cheap_headmix_tails` | 0.430 | At kvwin2's cost: each round's opening and closing reasoning at int4, the previous round and round 0 at int2, old images in the image-reading heads. Aims to clearly beat kvwin2's -0.35 at the same cost. |

Every rule keeps all action blocks and arm states at fp8. All but the cheap one keep the whole reasoning record, so the plan and each round's progress notes stay available. The cheap one keeps the plan, the previous round, and each round's opening situation and closing progress note.

`NOTES.md` also lists what to try in round 4 depending on which of these come back lossless.


*Session end: 22 turns, $0.95*
