#!/bin/bash
# Test set, run once (user 2026-12-07): wait for bath to rebuild the test episodes, pull them, probe, then score the
# 12 held-out rules (6 rounds best + 6 baselines) on them by teacher forcing. Driver for the ORCD login node.
set -uo pipefail
K=$HOME/code/pear-bound/studies/kv_heads; W=$HOME/orcd/pool/pear_work; D=$W/scratch/kv_probe; E=$W/scratch/kv_evals/test
B="ssh -i $HOME/.ssh/id_ecdsa -o BatchMode=yes <user>@<bath-host>"; BK=~/code/pear-bound/studies/kv_heads
log() { echo "[$(date -Is)] $*"; }
until $B "grep -q ALL_DONE $BK/build_test.log"; do sleep 120; done; log "bath build done"
$B "cat $BK/eps_test.txt" > $K/eps_test.txt; log "eps: $(tr "\n" " " < $K/eps_test.txt)"
rsync -a -e "ssh -i $HOME/.ssh/id_ecdsa -o BatchMode=yes" <user>@<bath-host>:<bath_data>/pear_work/scratch/tf_test/ $W/scratch/tf_test/
for e in $(cat $K/eps_test.txt); do [ -f $W/scratch/tf_test/$e/tokens.pt ] || { log "MISSING $e tokens.pt"; exit 1; }; done; log "pulled"
cd $K
if [ ! -f $D/probe_test14_fp8.DONE ]; then
  for spec in "mit_preemptable b200" "mit_normal_gpu b200" "mit_preemptable h200" "mit_normal_gpu h200" "mit_preemptable h100"; do
    set -- $spec; sbatch -J kvp_test -p $1 --gres=gpu:$2:1 probe_test_orcd.sbatch; done
  until [ -f $D/probe_test14_fp8.DONE ]; do sleep 120; [ -z "$(squeue -h -u $USER -n kvp_test)" ] && [ ! -f $D/probe_test14_fp8.DONE ] && { log "probe jobs gone without DONE"; exit 1; }; done
fi
log "probe done"
mkdir -p $E
for g in b200 h200; do f=$K/tasks_test_$g.txt; : > $f
  for r in $K/heldout_rules/*.py; do n=$(basename $r .py); echo "kvt_$n $r $E/${n}__$g.json $K/eps_test.txt" >> $f; done; done
for spec in "mit_preemptable b200 2" "mit_normal_gpu b200 2" "mit_preemptable h200 1" "mit_normal_gpu h200 1"; do
  set -- $spec; sbatch -J kvb_test -p $1 --gres=gpu:$2:1 --export=ALL,TASKS=$K/tasks_test_$2.txt,PAR=$3,PROBE=$D/probe_test14_fp8.pt,TFDIR=$W/scratch/tf_test eval_bundle_orcd.sbatch; done
log "test scoring submitted"
