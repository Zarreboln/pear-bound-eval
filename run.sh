#!/bin/bash
# KV cache rules: check, rebuild episodes, probe, score, and print the table.
#
#   ./run.sh table [SCORE_DIR]            the test table of the README, from the stored scores (no GPU, no data;
#                                         default results/kv_evolution/test_scores)
#   ./run.sh check [RULE.py ...]          static check of each rule, then the rule run on a small synthetic 6-round
#                                         layout: it loads and returns valid codes (CPU, no model, about 10 s per rule;
#                                         default: every rule in kv_heads/rules). The KV share printed there is of that
#                                         layout, not the reported one, which needs the real episodes (score)
#   ./run.sh build RUN_DIR EPS_FILE       rebuild the listed episodes of a recorded PEAR run in the LIBERO simulator and
#                                         tokenize them (CPU) -> $WORK_DIR/tf/<episode>/tokens.pt
#   ./run.sh probe EPS_FILE               full-context reference pass: attention and log-probabilities at the action
#                                         tokens (GPU) -> $WORK_DIR/kv_probe/<eps name>.pt
#   ./run.sh score EPS_FILE [RULE.py ...] score each rule by teacher forcing against the reference (GPU; default: the
#                                         baselines and the best rule of each round) -> $WORK_DIR/kv_scores/<eps name>/
#   ./run.sh all RUN_DIR EPS_FILE         build, probe, score and table in one go
#
# EPS_FILE is one of kv_heads/eps_{search,select,test}.txt (one episode per line, t<task>_r<trial>). The search and
# held-out episodes are trials 0-9 of a LIBERO-Long run with the full context, the test episodes trials 10-19 of a
# second one; RUN_DIR is that run's directory (val_dumps/eval_0.jsonl and sim/actions_*.jsonl).
#
# Settings (environment variables):
#   WORK_DIR   where episodes, probes and scores go                      (default ~/pear_work)
#   MODEL      the PEAR checkpoint (Qwen3.8-27B-PEAR, LIBERO only)       (default $WORK_DIR/models/Qwen3.8-27B-PEAR-LIBERO_only)
#   PY         Python with torch and transformers, for probe and score  (default python3)
#   PEAR_DIR   a PEAR checkout, for its LIBERO environment (build only)
#   LIBERO_PY  Python of the LIBERO simulator (build only)               (default $WORK_DIR/envs/libero/bin/python)
#   MESA_DIR   Mesa for software rendering, if there is no GPU display    (default $WORK_DIR/envs/mesa, if present)
#   ATTN       attention kernel: flash_attention_2 or sdpa               (default sdpa)
#   DRY_RUN=1  print the commands instead of running them
# Our numbers come from FP8 block-quantized weights on one B200 (README); MODEL may be the bf16 checkpoint, which
# needs about 60 GB of GPU memory and is spread over the visible GPUs.
set -euo pipefail
CALLER=$(pwd)
abs() { case $1 in /*) echo "$1" ;; *) echo "$CALLER/$1" ;; esac; }
cd "$(dirname "$0")"
ROOT=$(pwd); K=$ROOT/kv_heads
WORK_DIR=${WORK_DIR:-$HOME/pear_work}
MODEL=${MODEL:-$WORK_DIR/models/Qwen3.8-27B-PEAR-LIBERO_only}
PY=${PY:-python3}; ATTN=${ATTN:-sdpa}
LIBERO_PY=${LIBERO_PY:-$WORK_DIR/envs/libero/bin/python}
MESA_DIR=${MESA_DIR:-$WORK_DIR/envs/mesa}
BEST="baselines/identity_bf16 baselines/fp8_full baselines/kvwin1 baselines/kvwin2 baselines/kvwin3 baselines/streamingllm
      round1/s1_headrole_reason_cam round2/s2_s2_cheap_anchor_tails_i2 round3/s3_r3_cheap_headmix_tails
      round4/s4_r4_tokwin6k_plan_notes round5/s5_r5_age4_cur_i4 round6/s6_r6_age4_h2o_runwin4k"

run() { echo "+ $*"; [ -n "${DRY_RUN:-}" ] || "$@"; }
eps_dirs() { sed "s#^#$WORK_DIR/tf/#" "$1"; }
need() { [ -e "$1" ] || { echo "missing $1${2:+: $2}" >&2; exit 1; }; }
probe_of() { echo "$WORK_DIR/kv_probe/$(basename "$1" .txt).pt"; }

table() {
  run python3 "$K/summarize.py" "${1:-$ROOT/results/kv_evolution/test_scores}"
}

check() {
  local rules=() r
  for r in "$@"; do rules+=("$(abs "$r")"); done
  [ ${#rules[@]} -gt 0 ] || rules=($(ls "$K"/rules/*/*.py))
  # identity_bf16 is not a rule: the scorer recognizes it by name and runs the full bf16 cache
  rules=($(printf '%s\n' "${rules[@]}" | grep -v '/identity_bf16\.py$'))
  run "$PY" "$K/rule_guard.py" "${rules[@]}"
  for r in "${rules[@]}"; do
    printf '%-40s ' "$(basename "$r" .py)"; [ -n "${DRY_RUN:-}" ] && echo || (cd "$K" && "$PY" eval_rule.py --check "$r")
  done
}

build() {
  local run_dir=$1 eps=$2
  need "$run_dir/val_dumps/eval_0.jsonl" "RUN_DIR must be a recorded PEAR run"
  : "${PEAR_DIR:?set PEAR_DIR to a PEAR checkout (for its LIBERO environment)}"; need "$LIBERO_PY" "set LIBERO_PY"
  run python3 "$K/video_specs.py" "$run_dir"
  for e in $(cat "$eps"); do
    local t=${e#t}; t=${t%_r*}; local r=${e#*_r} out=$WORK_DIR/tf/$e
    [ -f "$out/tokens.pt" ] && { echo "$e: built before"; continue; }
    if [ -d "$MESA_DIR" ]; then
      run env LIBERO_CONFIG_PATH="$WORK_DIR/envs/libero/etc/libero" PYTHONPATH="$PEAR_DIR" CUDA_VISIBLE_DEVICES= \
        LD_LIBRARY_PATH="$MESA_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        __EGL_VENDOR_LIBRARY_FILENAMES="$MESA_DIR/share/glvnd/egl_vendor.d/50_mesa.json" \
        LIBGL_DRIVERS_PATH="$MESA_DIR/lib/dri" GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 \
        "$LIBERO_PY" "$K/build_episode.py" "$run_dir" "$t" "$r" "$out"
    else
      run env PYTHONPATH="$PEAR_DIR" "$LIBERO_PY" "$K/build_episode.py" "$run_dir" "$t" "$r" "$out"
    fi
    run env CUDA_VISIBLE_DEVICES= "$PY" "$K/assemble.py" "$out" "$MODEL"
  done
}

probe() {
  local eps=$1 out; out=$(probe_of "$1")
  for d in $(eps_dirs "$eps"); do need "$d/tokens.pt" "run ./run.sh build first"; done
  mkdir -p "$(dirname "$out")"
  [ -f "$out" ] && { echo "probe exists: $out"; return; }
  (cd "$K" && run "$PY" probe.py "$out" $(eps_dirs "$eps") --model "$MODEL" --attn "$ATTN")
}

score() {
  local eps=$1; shift
  local probe_pt out_dir rules=() r
  for r in "$@"; do rules+=("$(abs "$r")"); done
  probe_pt=$(probe_of "$eps"); out_dir=$WORK_DIR/kv_scores/$(basename "$eps" .txt)
  need "$probe_pt" "run ./run.sh probe $eps first"
  [ ${#rules[@]} -gt 0 ] || rules=($(for r in $BEST; do echo "$K/rules/$r.py"; done))
  case " ${rules[*]} " in *identity_bf16*) ;; *) rules=("$K/rules/baselines/identity_bf16.py" "${rules[@]}") ;; esac
  mkdir -p "$out_dir"
  # one output file per rule; eval_rule.py resumes per (rule, episode), so a cut run can be started again
  for r in "${rules[@]}"; do
    (cd "$K" && run "$PY" eval_rule.py "$out_dir/$(basename "$r" .py).json" "$probe_pt" "$r" \
        --eps $(eps_dirs "$eps") --model "$MODEL" --attn "$ATTN")
  done
  table "$out_dir"
}

cmd=${1:-help}; shift || true
case $cmd in
  table) table "$(abs "${1:-$ROOT/results/kv_evolution/test_scores}")" ;;
  check) check "$@" ;;
  build) [ $# -eq 2 ] || { echo "./run.sh build RUN_DIR EPS_FILE" >&2; exit 1; }; build "$(abs "$1")" "$(abs "$2")" ;;
  probe) [ $# -eq 1 ] || { echo "./run.sh probe EPS_FILE" >&2; exit 1; }; probe "$(abs "$1")" ;;
  score) [ $# -ge 1 ] || { echo "./run.sh score EPS_FILE [RULE.py ...]" >&2; exit 1; }; e=$(abs "$1"); shift; score "$e" "$@" ;;
  all)   [ $# -eq 2 ] || { echo "./run.sh all RUN_DIR EPS_FILE" >&2; exit 1; }
         d=$(abs "$1"); e=$(abs "$2"); build "$d" "$e"; probe "$e"; score "$e" ;;
  *)     awk 'NR > 1 && !/^#/ {exit} NR > 1' "$0" | sed 's/^# \{0,1\}//' ;;
esac
