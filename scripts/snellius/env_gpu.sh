# Environment for the CUDA build of siesta_kokkos on Snellius (gpu_a100 / gpu_h100). Source it:
#   SKK_GPU_BUILD=<abs build dir> SKK_GPU_ARCH=AMPERE80|HOPPER90 source scripts/snellius/env_gpu.sh
# The genoa environment (GCC 14.2, OpenBLAS, Libxc, spglib, Python) plus CUDA 12.8 (supports GCC 14).
source "$(dirname "${BASH_SOURCE[0]}")/env_genoa.sh"
module load CUDA/12.8.0
export SKK_GPU_ARCH="${SKK_GPU_ARCH:-AMPERE80}"
export SKK_BUILD="${SKK_GPU_BUILD:-$SKK_ROOT/build/gpu-a100}"
export SIESTA_KOKKOS_RUN="$SKK_BUILD/siesta_kokkos_run"
# Kokkos compiles CUDA through its nvcc_wrapper with GCC as the host compiler.
export NVCC_WRAPPER_DEFAULT_COMPILER=g++
