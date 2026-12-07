#!/bin/bash
# ORCD: score several KV rules on ONE GPU (a B200 has room for PAR scorers at once), so a single scheduling win
# covers a whole round. Each task writes the same OUT a single-rule job would ({rule}__{gputype}.json), so the loop
# collects it unchanged. On start it cancels the still-pending single-rule jobs of its tasks (same job names).
#   sbatch -J kvb_<tag> -p <partition> --gres=gpu:b200:1 --export=ALL,TASKS=<tasks file>,PAR=2 eval_bundle_orcd.sbatch
# TASKS: one task per line: JOBNAME RULE_PATH OUT_PATH EPS_FILE [EXTRA ARGS...]
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=node4500,node4301,node2104,node2906
#SBATCH --output=~/orcd/pool/pear_work/logs/%x_%j.out
set -uo pipefail
TASKS=${TASKS:?tasks file}; PAR=${PAR:-2}
W=$HOME/orcd/pool/pear_work; K=$HOME/code/pear-bound/studies/kv_heads; PY=$W/envs/verl/bin/python
M=$W/models/Qwen3.8-27B-PEAR-LIBERO_only-FP8native; TF=${TFDIR:-$W/scratch/tf}; P=${PROBE:-$W/scratch/kv_probe/probe_success15_fp8.pt}
export HF_HOME=$HOME/orcd/scratch/hf_cache HF_HUB_OFFLINE=1
# the allocated cores split between the PAR scorers (torch would otherwise size each pool to the whole node:
# 2 x 67 threads on 32 cores left the GPU idle)
NT=$(( ${SLURM_CPUS_PER_TASK:-32} / PAR )); [ $NT -lt 1 ] && NT=1
echo "[$(date -Is)] $(hostname) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} tasks=$TASKS par=$PAR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# sibling bundles (same job name) and the single-rule jobs of these tasks: cancel the pending ones
for j in $(squeue -h -u $USER -n $SLURM_JOB_NAME -t PD -o %i); do [ "$j" != "$SLURM_JOB_ID" ] && scancel $j; done
while read -r name rule out eps extra; do
  [ -z "$name" ] && continue
  for j in $(squeue -h -u $USER -n "$name" -t PD -o %i); do scancel $j; done
done < $TASKS
run_task() {
  local name=$1 rule=$2 out=$3 eps=$4; shift 4
  mkdir -p $(dirname $out)
  echo "[$(date -Is)] start $name"
  OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT $PY $K/eval_rule.py $out $P $rule --eps $(sed "s#^#$TF/#" $eps) --model $M --attn sdpa "$@" > ${out%.json}.log 2>&1
  echo "[$(date -Is)] end $name rc=$?"
}
while read -r name rule out eps extra; do
  [ -z "$name" ] && continue
  while [ $(jobs -rp | wc -l) -ge $PAR ]; do sleep 20; done
  if squeue -h -u $USER -n "$name" -t R | grep -q .; then echo "[$(date -Is)] skip $name: already running elsewhere"; continue; fi
  if [ -f "$out" ] && $PY -c "import json,sys; d=json.load(open('$out')); r=list(d.values())[0]; sys.exit(0 if len(r)>=len(open('$eps').read().split()) and not any('error' in v for v in r.values()) else 1)" 2>/dev/null; then echo "[$(date -Is)] skip $name: complete"; continue; fi
  run_task "$name" "$rule" "$out" "$eps" $extra &
  sleep 60   # stagger model loads
done < $TASKS
wait
echo "[$(date -Is)] all tasks done"
