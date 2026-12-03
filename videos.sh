#!/bin/bash
# Replay a run's episodes as videos (both cameras), from the recorded actions, in the LIBERO simulator on CPU.
#   ./videos.sh <run dir> [episode, e.g. libero_10_t3_r12]   -> <run dir>/videos/<episode>_<ok|fail>.mp4
# All episodes replay in parallel (JOBS at a time, default 8): use a compute node.
set -euo pipefail
cd "$(dirname "$0")"
source tools/sim_env.sh
RUN=$(realpath "$1"); ONLY=${2:-}
[ -d "$RUN/videos/specs" ] || python3 tools/video_specs.py "$RUN"
export LIBERO_PY REPLAY=$PEAR_BOUND/tools/replay_video.py
ls "$RUN"/videos/specs/${ONLY:-*}.args | xargs -P "${JOBS:-8}" -I{} bash -c '"$LIBERO_PY" "$REPLAY" $(cat {}) > {}.log 2>&1; echo "{} rc=$?"'
