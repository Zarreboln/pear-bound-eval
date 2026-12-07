#!/bin/bash
# Test set for the KV rules (2026-12-07): the first 2 successful trials of each task of the Test-100 run
# (ctxtest_full_9456, trials 10-19; search/held-out episodes are trials 0-9 of libonly_long100_9100). CPU only.
set -uo pipefail
cd ~/code/pear-bound/studies/kv_heads
RUN=<bath_data>/pear_work/runs/ctxtest_full_9456
OUT=<bath_data>/pear_work/scratch/tf_test
PY=<bath_data>/pear_work/envs/verl/bin/python
mkdir -p $OUT
python3 ~/code/pear-bound/tools/video_specs.py $RUN
python3 - $RUN > eps_test.txt <<"PY"
import json, sys
ok = {}
for l in open(sys.argv[1] + "/val_dumps/eval_0.jsonl"):
    e = json.loads(l)["extra_fields"]["episode"]
    if e["success"]:
        ok.setdefault(e["env"]["task_id"], []).append(e["env"]["trial_id"])
for t in sorted(ok):
    for r in sorted(ok[t])[:2]:
        print(f"t{t}_r{r}")
PY
echo "[$(date -Is)] test episodes: $(cat eps_test.txt | tr "\n" " ")"
build_one() {
  ep=$1; t=${ep#t}; t=${t%_r*}; r=${ep#*_r}
  [ -f $OUT/$ep/tokens.pt ] && { echo "$ep done before"; return; }
  [ -f $OUT/$ep/meta.json ] || ./build.sh $RUN $t $r $OUT/$ep 2>&1 | grep -E "user turns|mismatch|differs|Error|Traceback"
  CUDA_VISIBLE_DEVICES= nice $PY assemble.py $OUT/$ep 2>&1 | tail -2
  echo "[$(date -Is)] $ep built"
}
export -f build_one; export RUN OUT PY
cat eps_test.txt | xargs -P 3 -I{} bash -c "build_one {}"
echo "[$(date -Is)] ALL_DONE"
