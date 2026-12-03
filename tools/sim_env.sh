# source me: the LIBERO simulator's Python with software rendering (Mesa llvmpipe), CPU only, as PEAR's LiberoEnv
# sets it up. Used by the render scripts and the spatial oracle's checks. Needs Mesa under $WORK_DIR/envs/mesa.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
link_into_pear
MESA_DIR=$WORK_DIR/envs/mesa
export LIBERO_CONFIG_PATH=$WORK_DIR/envs/libero/etc/libero
export LD_LIBRARY_PATH=$MESA_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export __EGL_VENDOR_LIBRARY_FILENAMES=$MESA_DIR/share/glvnd/egl_vendor.d/50_mesa.json
export LIBGL_DRIVERS_PATH=$MESA_DIR/lib/dri GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1
export LP_NUM_THREADS=${LP_NUM_THREADS:-4} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_RUNTIME_DIR=${TMPDIR:-/tmp}/xdg_$USER CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$PEAR_DIR
LIBERO_PY=$WORK_DIR/envs/libero/bin/python
