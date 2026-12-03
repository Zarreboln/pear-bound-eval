#!/bin/bash
# Runs a script of studies/failure_analysis in the LIBERO simulator environment (CPU rendering): run_libero_py.sh <script> <args...>
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../run/sim_env.sh"
exec "$LIBERO_PY" "$PEAR_BOUND/studies/failure_analysis/$1" "${@:2}"
