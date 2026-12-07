#!/bin/bash
# ORCD: full-context reference pass (probe.py) on the 14 rebuilt test episodes; raced over GPU types under one job
# name, the first to start cancels the pending siblings. Resumes per episode on requeue.
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=node4500,node4301,node2104,node2906
#SBATCH --output=~/orcd/pool/pear_work/logs/%x_%j.out
set -uo pipefail
W=$HOME/orcd/pool/pear_work; K=$HOME/code/pear-bound/studies/kv_heads; PY=$W/envs/verl/bin/python
M=$W/models/Qwen3.8-27B-PEAR-LIBERO_only-FP8native; TF=$W/scratch/tf_test; D=$W/scratch/kv_probe
export HF_HOME=$HOME/orcd/scratch/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16
for j in $(squeue -h -u $USER -n $SLURM_JOB_NAME -t PD -o %i); do [ "$j" != "$SLURM_JOB_ID" ] && scancel $j; done
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); echo "[$(date -Is)] $(hostname) $G job=$SLURM_JOB_ID"
case "$G" in *H100*|*H200*) ATTN=flash_attention_2;; *) ATTN=sdpa;; esac
$PY $K/probe.py $D/probe_test14_fp8.pt $(sed "s#^#$TF/#" $K/eps_test.txt) --model $M --attn $ATTN; rc=$?
echo "[$(date -Is)] rc=$rc"; [ $rc -eq 0 ] && touch $D/probe_test14_fp8.DONE
