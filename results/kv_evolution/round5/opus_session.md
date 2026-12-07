# Round 5: Opus 5.5 session (sandbox)

```
[Bash] cd /work; ls; ls out rules_prev data/scores; cat data/scores/SUMMARY.md
```

```
[Bash] cd /work; cat rules_prev/s4_r4_age4_tails_dropmid.py rules_prev/s4_r4_tokwin6k_plan_notes.py rules_prev/s2_s2_reas_i4_img1_lossless.py; ls tools data/probe; ls data/episodes | head
```

```
[Bash] cd /work; grep -n "CURRENT_ROUND\|k_para\|k_score\|64\b\|def \|bytes\|BYTES" tools/eval_rule.py | head -60
```

```
[Bash] cd /work; sed -n 137,180p tools/eval_rule.py; sed -n 236,280p tools/eval_rule.py; sed -n 376,392p tools/eval_rule.py
```

```
[Bash] cd /work; time python3 tools/kv_check.py rules_prev/s4_r4_age4_tails_dropmid.py 2>&1 | tail -15; sed -n 1,60p data/probe/README.md | head -80
```

Baseline measured (age4_tails_dropmid: 0.531). Next I'm checking the paragraph structure (`k_para`) and how much of the cost the current round accounts for, since `CURRENT_ROUND` is the new lever.

```
[Bash] cd /work; cat > /tmp/stats.py <<'EOF'
import sys; sys.path.insert(0,'tools')
import torch, eval_rule as E, glob
for f in sorted(glob.glob('data/episodes/*.meta.pt')):
    d=torch.load(f); ep=E.prepare(d) if hasattr(E,'prepare') else None
    seg,rnd,para,ln,pos=ep['seg'],ep['round'],ep['para'],ep['len'],ep['pos']
    r=seg==3
    # paragraphs per reasoning run: max para at pos 0
    starts=r&(pos==0)
    np_=para[starts]+1
    lens=ln[starts]
    # tokens in last paragraph
    lastp=(r&(para==0)).sum().item()/starts.sum().item()
    last2=(r&(para<=1)).sum().item()/starts.sum().item()
    print(f.split('/')[-1][:6], 'T',len(seg),'R',len(ep['ends']),'runs',starts.sum().item(),'para/run med',np_.median().item(),'max',np_.max().item(),'runlen med',lens.median().item(),'mean last para tok %.0f last2 %.0f'%(lastp,last2))
EOF
python3 tools/../tools/kv_check.py --help 2>&1 | head -5; grep -n "def prepare" -A25 tools/eval_rule.py | head -30
```

```
[Bash] cd /work; grep -n "PARA_IDS\s*=" -A3 tools/eval_rule.py tools/kv_check.py | head; grep -n "prepare\|PARA" tools/kv_check.py | head
```

```
[Bash] cd /work; sed -i 's/ep=E.prepare(d) if hasattr(E,.prepare.) else None/ep=E.prepare(d,d["prefix_end"])/' /tmp/stats.py; python3 /tmp/stats.py
```

```
[Bash] cd /work; grep -n "reasoning" data/episodes/t2_r5.txt | head -5; awk 'NR>=1 && NR<=400' data/episodes/t2_r5.txt | tail -60 | cut -c1-300
```

```
[Bash] mkdir -p /work/out; cd /work/out
cat > r5_age4_cur_i4.py <<'EOF'
"""age4_tails_dropmid + the current round's earlier reasoning at int4 (CURRENT_ROUND).

Idea: r4_age4_tails_dropmid (-0.0104 at 0.531, worse 0.129) is the best near-lossless rule. Its cost floor is the
current round kept fp8. Older reasoning at int4 has looked nearly free (s2 lossless kept rounds 2+ at int4), so here
the current round's own reasoning is also int4, except its last 3 paragraphs (k_para <= 2) which stay fp8 (plus the
forced fp8 action block and the 64 tokens before it). Current images, state and template stay fp8.
Past rounds: exactly as age4_tails_dropmid (rounds 1-4 back reasoning int4, round-0 plan int4, the first 32 / last 128
tokens of older runs int4, the previous round's and the prefix images int4, all text fp8).
Progress information kept: every action block and arm state (fp8), the round-0 plan, the last 4 rounds of reasoning in
full, each older round's opening situation and closing progress note; the current round's recent paragraphs in fp8.
Measured mean_frac: see NOTES (kv_check).
"""
import torch

CURRENT_ROUND = True
HEAD = 32
TAIL = 128
CUR_FP8_PARAS = 3


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, k_para=None):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    absr = k_back.max() - k_back
    ht = (k_pos < HEAD) | (k_pos >= k_len - 
```

Current-round compression cuts about 0.09 of `mean_frac` on both bases (0.531→0.444, 0.652→0.566). Next: the K/V-split rule and the two score-based rules.

```
[Bash] cd /work/out
cat > r5_age4_cur_v2split.py <<'EOF'
"""r5_age4_cur_i4 with old reasoning stored K int4 / V int2 (separate K and V precisions; not a prior of the task).

Idea: int2 for both K and V of old reasoning has scored about like dropping it (s1_allreason_i2_noimg vs
s2_cheap_anchor_tails_i2, both -0.056). KIVI's own results say V per token survives 2 bits better than K does,
so the int2 loss may be mostly K. Here reasoning 2+ rounds back (the int4 part of age4: rounds 2-4 back in full,
older runs' first 32 / last 128 tokens, the round-0 plan) keeps K at int4 and puts V at int2
(160 + 80 = 240 B per token instead of 304). The previous round's reasoning and the current round's earlier paragraphs
stay K4/V4. If this matches r5_age4_cur_i4, V int2 is a free 20% on old reasoning.
Everything else as r5_age4_cur_i4: text fp8, previous and prefix images int4, the current round's last 3 paragraphs
and current images fp8.
Progress information kept: as r5_age4_cur_i4 (every action block and arm state, the round-0 plan, the last 4 rounds of
reasoning, each older round's opening and closing note), with old values coarser.
Measured mean_frac: see NOTES (kv_check).
"""
import torch

CURRENT_ROUND = True
HEAD = 32
TAIL = 128
CUR_FP8_PARAS = 3


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, k_para=None):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = 
```

While kv_check runs, I'm checking the earlier cheap rule so the new cheap point differs from it in a useful way.

```
[Bash] cd /work; sed -n 1,20p rules_prev/s4_r4_cheap_prev_i4_notes.py; grep -A12 "^def" rules_prev/s4_r4_cheap_prev_i4_notes.py
```

```
[Bash] cd /work; sed -n 1,18p rules_prev/s4_r4_age2_plan_ht_dropmid.py; grep -A16 "^def" rules_prev/s4_r4_age2_plan_ht_dropmid.py
```

```
[Bash] cd /work/out
cat > r5_cheap_age2_cur_paranotes.py <<'EOF'
"""Cheap point: 2-round reasoning window, paragraph-defined progress notes, current round compressed (CURRENT_ROUND).

Idea: aim below kvwin1's cost (0.369, -0.42) with a near-lossless score. r4_age2_plan_ht_dropmid (-0.044 at 0.448)
+ the current round's earlier reasoning at int4 (its last 3 paragraphs fp8), and two changes that cut cost:
(1) each older run's closing note is now its last paragraph (k_para == 0, capped at 192 tokens; mean ~50 tokens on
the search episodes), a content boundary instead of a fixed 128-token tail, plus its first 32 tokens;
(2) prefix (first observation) images dropped; only the previous round's images int4.
The round-0 plan keeps its first 256 tokens and its last 2 paragraphs (capped at 512).
Progress information kept: every action block and arm state (fp8), the plan's opening and its final paragraphs, the
last 2 rounds of reasoning in full, every older round's opening sentence and closing paragraph (the progress note /
next step), the current round's latest paragraphs in fp8.
Measured mean_frac: see NOTES (kv_check).
"""
import torch

CURRENT_ROUND = True
HEAD = 32
NOTE_CAP = 192
PLAN_HEAD = 256
PLAN_CAP = 512
CUR_FP8_PARAS = 3


def assign(layer, kv_head, k_seg, k_back, k_pos, k_len, k_prefix, k_para=None):
    c = torch.zeros_like(k_seg)
    text = (k_seg == 0) | (k_seg == 1) | (k_seg == 4) | (k_seg == 5)
    c = torch.where(text, torch.full_like(c, 8), c)
    reason = k_seg == 3
    ab
```

```
[Bash] sleep 100; cat /tmp/claude-1001/-work/*/tasks/b3wpdty3l.output /tmp/claude-1001/-work/*/tasks/buiwd7a28.output
```

```
[Bash] cd /work; python3 - <<'EOF'
import json
for n in ['fp8_full','s4_r4_age4_tails_dropmid','s2_s2_reas_i4_img1_lossless','s4_r4_age2_plan_ht_dropmid','s4_r4_tokwin6k_plan_notes']:
    d=json.load(open(f'data/scores/{n}.json'))
    eps=d.get('episodes',d)
    out=[]
    for e,v in sorted(eps.items()) if isinstance(eps,dict) else []:
        if isinstance(v,dict) and 'dlogp_by_round' in v:
            x=v['dlogp_by_round']; out.append(f"{e}:{sum(x)/len(x):+.3f}")
    print(n,' '.join(out))
EOF
```

```
[Bash] cd /work; python3 -c "
import json;d=json.load(open('data/scores/fp8_full.json'));print(list(d.keys())[:10]);k=[k for k in d if isinstance(d[k],(dict,list))][0];print(k,str(d[k])[:400])"
```

```
[Bash] cd /work; python3 - <<'EOF'
import json
for n in ['fp8_full','s4_r4_age4_tails_dropmid','s2_s2_reas_i4_img1_lossless','s4_r4_age2_plan_ht_dropmid','s4_r4_cheap_prev_i4_notes']:
    d=json.load(open(f'data/scores/{n}.json'))['per_episode']
    it=d.items() if isinstance(d,dict) else [(x.get('episode'),x) for x in d]
    out=[]
    for e,v in sorted(it):
        x=v['dlogp_by_round']; w=sum(1 for t in x if t<-0.1)
        out.append(f"{e}:{sum(x)/len(x):+.3f}/{w}")
    print(n[:28].ljust(28),' '.join(out))
EOF
cat /tmp/claude-1001/-work/*/tasks/b3wpdty3l.output /tmp/claude-1001/-work/*/tasks/buiwd7a28.output | grep -v "^   t"
```

```
[Bash] cd /work; until grep -q "r5_h2o_budget_cheap" -A12 /tmp/claude-1001/-work/*/tasks/b3wpdty3l.output && grep -c MEAN /tmp/claude-1001/-work/*/tasks/b3wpdty3l.output | grep -q 3 && grep -q MEAN /tmp/claude-1001/-work/*/tasks/buiwd7a28.output; do sleep 5; done; cat /tmp/claude-1001/-work/*/tasks/b3wpdty3l.output /tmp/claude-1001/-work/*/tasks/buiwd7a28.output | grep -v "^   t[0-9]"
```

```
[Bash] cd /work; cat /tmp/claude-1001/-work/*/tasks/b3wpdty3l.output /tmp/claude-1001/-work/*/tasks/buiwd7a28.output
```

Three costs are in: v2split 0.413, h2o_mid 0.461, h2o_budget_cheap 0.341. The cheap paranotes check was killed by its timeout, so I'm rerunning it alone.

```
[Bash] cd /work; python3 tools/kv_check.py out/r5_cheap_age2_cur_paranotes.py 2>&1 | tail -4
```

```
[Bash] cd /work; for f in out/*.py; do python3 tools/rule_guard.py $f 2>&1 | tail -1; done; head -3 /tmp/claude-1001/-work/*/tasks/b3wpdty3l.output
```

Now fill the measured costs into the docstrings and write NOTES.md.

```
[Bash] cd /work/out; for p in "r5_age4_cur_i4 0.444 0.392" "r5_lossless_cur_i4 0.566 0.545" "r5_age4_cur_v2split 0.413 0.357" "r5_age4_cur_h2o_mid 0.461 0.403" "r5_h2o_budget_cheap 0.341 0.294" "r5_cheap_age2_cur_paranotes 0.335 0.294"; do set -- $p; sed -i "s/Measured mean_frac: see NOTES (kv_check)./Measured mean_frac: $2 (peak $3, kv_check; h2o rules: amount kept is score-independent, so exact)./" $1.py; grep -H "Measured" $1.py; done
```

```
[Write] /work/out/NOTES.md
```

```
[Bash] cd /work/out; sed -i "s/KIVI's own results say V per token survives 2 bits better than K does,/K drives which keys are attended (errors change the attention pattern), V errors only average out in the output,/" r5_age4_cur_v2split.py; grep -n "K drives" r5_age4_cur_v2split.py; cd /work; python3 tools/rule_guard.py out/r5_age4_cur_v2split.py | tail -1; ls out
```

```
[Bash] rm -rf /work/out/__pycache__; ls /work/out
```

The six round-5 rules and `out/NOTES.md` are in `out/`. All six pass the static check and ran through `kv_check` on all 10 episodes. Their `act_dlogp` scores won't exist until you run them on the GPU, so the table only shows cost.

| rule | mean_frac | what it tests |
|---|---|---|
| `r5_age4_cur_i4` | 0.444 | Takes my best cheap near-lossless rule from round 4 (`age4_tails_dropmid`: −0.010 at 0.531) and stores the current round's earlier reasoning at int4. The last 3 paragraphs stay fp8, and the action block plus the 64 tokens before it are always fp8. |
| `r5_lossless_cur_i4` | 0.566 | The same change applied to the only rule that has passed the lossless bar (−0.006 at 0.652), so the effect can be compared on both bases. |
| `r5_age4_cur_v2split` | 0.413 | Breaks the priors: old reasoning stored with K at int4 and V at int2. It tests whether int2's damage comes from K. |
| `r5_age4_cur_h2o_mid` | 0.461 | Breaks the priors: each KV head brings back the 20% of the dropped middle of old reasoning that it attended to most (`k_score`). |
| `r5_h2o_budget_cheap` | 0.341 | Breaks the priors: pure attention-score selection. All text is fp8 and the previous round is kept whole. Of older reasoning and images, each head keeps only its top 15% by score. |
| `r5_cheap_age2_cur_paranotes` | 0.335 | Cheap point below kvwin1's cost (0.369). It keeps the last 2 rounds of reasoning, plus the first 32 tokens and the last paragraph of each older round, and compresses the current round. |

- **Current round:** compressing the current round's earlier reasoning cuts about 0.09 of `mean_frac` on both bases. If that loses nothing, the cheapest lossless point drops from about 0.53 to 0.44.
- **Noise:** even `fp8_full` varies by about ±0.04 nats from one episode to another. The round-4 rule (0.53) and the lossless one (0.65) differ by less than that, which is why I built mostly on the cheaper one.
- **Score-based rules:** `kv_check` has no model, so it uses a stand-in for the attention score. Both rules keep a fixed share, so their costs above are exact, but whether they pick the right tokens only shows up in your scoring.
- **Paragraphs:** the last paragraph of a reasoning round averages 35–62 tokens and usually states the decision, about half the size of the old fixed 128-token tail. The cheap rule uses it as each older round's progress note.
- **Untestable risk:** the score can't see whether reasoning written over a compressed current round stays on track. To limit that, all four rules that compress the current round keep its last 3 paragraphs at fp8 and never drop current-round tokens.

The notes also list three interface wishes:
- an attention score that also counts the reasoning tokens' attention, not only the action block's;
- that score per query head, or the max over the group, instead of the mean;
- a flag for numbers inside reasoning (coordinates, estimates).


*Session end: 27 turns, $0.94*
