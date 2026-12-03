#!/bin/bash
# Run one method of methods.txt on an episode file, as a Slurm job (tools/eval_job.sbatch).
#   ./run.sh list                                          the methods
#   ./run.sh <method> <episode file> <run name> [sbatch options, e.g. --gres=gpu:8 --partition=...]
#   DRY_RUN=1 ./run.sh ...                                 print what would be submitted
# The run lands in $WORK_DIR/runs/<run name>_<job id>; its config.json names the method, the settings, the episode
# file and the commits of this repository and of PEAR. Then: python score.py <run dir> [--ref <full-context run>].
set -euo pipefail
cd "$(dirname "$0")"
source tools/env.sh
if [ "${1:-list}" = list ]; then
  grep -v '^#' methods.txt | awk 'NF {printf "%-18s", $1; for (i = 2; i <= NF; i++) if ($i !~ /=/ && $i != "-") printf " %s", $i; print ""}'
  exit 0
fi
METHOD=$1 EPISODES=$(realpath "$2") TAG=$3; shift 3
LINE=$(grep -v '^#' methods.txt | awk -v m="$METHOD" '$1 == m')
[ -n "$LINE" ] || { echo "unknown method $METHOD: ./run.sh list" >&2; exit 1; }
[ -f "$EPISODES" ] || { echo "no episode file $EPISODES" >&2; exit 1; }
# the line's settings as exported variables, so the job sees them; paths are relative to this repository
SETTINGS=""
for kv in $LINE; do
  case $kv in
    TOOL_CONFIG=*) v=$PEAR_BOUND/${kv#*=} ;;
    *=*) v=${kv#*=} ;;
    *) continue ;;
  esac
  export "${kv%%=*}=$v"; SETTINGS="${SETTINGS:+$SETTINGS }${kv%%=*}=$v"
done
export METHOD EPISODES TAG SETTINGS
mkdir -p "$WORK_DIR/logs"
if [ -n "${DRY_RUN:-}" ]; then echo "$METHOD: ${SETTINGS:-PEAR unchanged}"; echo "sbatch $* tools/eval_job.sbatch"; exit 0; fi
sbatch --export=ALL --output="$WORK_DIR/logs/%x_%j.out" --job-name="pear_$TAG" "$@" tools/eval_job.sbatch
