#!/bin/bash -l
# Configure a CUDA build on a login node (after configure_genoa.sh has fetched Kokkos into _deps).
#   bash -l scripts/snellius/configure_gpu.sh <abs build dir> [AMPERE80|HOPPER90]
# Host code is compiled for Zen 2 (A100 nodes: EPYC Rome; H100 nodes: Zen 4 runs it too).
set -euo pipefail
[ $# -ge 1 ] && export SKK_GPU_BUILD="$(realpath -m "$1")"
[ $# -ge 2 ] && export SKK_GPU_ARCH="$2"
source "$(dirname "${BASH_SOURCE[0]}")/env_gpu.sh"
cd "$SKK_ROOT"
wrapper="$SKK_ROOT/_deps/kokkos-src/bin/nvcc_wrapper"
[ -x "$wrapper" ] || { echo "missing $wrapper: run configure_genoa.sh first"; exit 1; }
rpath="-Wl,-rpath,${LD_LIBRARY_PATH}"
cmake -S . -B "$SKK_BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=20 \
    -DCMAKE_CXX_COMPILER="$wrapper" \
    -DCMAKE_CXX_FLAGS="-march=znver2" \
    -DCMAKE_EXE_LINKER_FLAGS="$rpath" -DCMAKE_SHARED_LINKER_FLAGS="$rpath" \
    -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=ON \
    -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_CUDA_LAMBDA=ON "-DKokkos_ARCH_${SKK_GPU_ARCH}=ON" \
    -DSIESTA_KOKKOS_USE_LIBXC=ON -DSIESTA_KOKKOS_BUILD_TESTS=ON
