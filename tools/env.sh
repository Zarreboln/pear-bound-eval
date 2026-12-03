# source me: paths and cluster settings shared by every script.
#   PEAR_BOUND  this repository (found from this file's location)
#   PEAR_DIR    the pinned PEAR checkout (the submodule third_party/pear by default)
#   WORK_DIR    environments, model weights and runs (set it for your machine)
export PEAR_BOUND=${PEAR_BOUND:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PEAR_DIR=${PEAR_DIR:-$PEAR_BOUND/third_party/pear}
export WORK_DIR=${WORK_DIR:-$HOME/pear_work}
export MODEL_FILE=${MODEL_FILE:-$PEAR_BOUND/configs/qwen3_8_27b_pear_libonly.sh}
export GPU=${GPU:-h100} CUDA_ARCH=${CUDA_ARCH:-9.0}

# PEAR's Ray workers and simulator processes import from the PEAR checkout only: one link there makes pear_bound
# importable (the loop, its methods and the environments). The submodule ignores untracked files, so it stays clean.
link_into_pear() {
  [ -e "$PEAR_DIR/pear_bound" ] || ln -s "$PEAR_BOUND/pear_bound" "$PEAR_DIR/pear_bound"
}
