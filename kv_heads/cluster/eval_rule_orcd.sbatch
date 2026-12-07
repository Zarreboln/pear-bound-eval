#!/bin/bash
# ORCD (Engaging): score one KV rule (eval_rule.py) with the FP8 weights + sdpa on one GPU type. A rule is raced over
# GPU types (opus_loop.py submits one job per type, same job name, OUT named by type); the first to start cancels the
# siblings still pending. Scores are paired with identity_bf16 run on the same GPU type, so rounding cancels.
# Requeued on preemption (it keeps its GPU type); eval_rule.py resumes per (rule, episode).
#   sbatch -J kve_<name> -p <partition> --gres=gpu:<type>:<n> --export=ALL,RULE=<rule.py>,OUT=<out.json>,EPS=<list> eval_rule_orcd.sbatch
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=01:15:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=node4500,node4301,node2104,node2906
#SBATCH --output=~/orcd/pool/pear_work/logs/%x_%j.out
set -uo pipefail
RULE=${RULE:?rule file}; OUT=${OUT:?output json}; EPS=${EPS:?episode list}
W=$HOME/orcd/pool/pear_work; K=$HOME/code/pear-bound/studies/kv_heads; PY=$W/envs/verl/bin/python
M=$W/models/Qwen3.8-27B-PEAR-LIBERO_only-FP8native; TF=$W/scratch/tf; P=$W/scratch/kv_probe/probe_success15_fp8.pt
export HF_HOME=$HOME/orcd/scratch/hf_cache HF_HUB_OFFLINE=1
# one torch thread per allocated core (torch would otherwise size its pools to the whole node)
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
echo "[$(date -Is)] $(hostname) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} rule=$RULE"
for j in $(squeue -h -u $USER -n $SLURM_JOB_NAME -t PD -o %i); do [ "$j" != "$SLURM_JOB_ID" ] && scancel $j; done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p $(dirname $OUT)
$PY $K/eval_rule.py $OUT $P $RULE --eps $(sed "s#^#$TF/#" $EPS) --model $M --attn sdpa ${EXTRA:-}; rc=$?
echo "[$(date -Is)] rc=$rc"; exit $rc
