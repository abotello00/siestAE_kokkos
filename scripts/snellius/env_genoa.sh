# Environment for siesta_kokkos on Snellius genoa nodes (AMD EPYC 9654, Zen 4). Source it:
#   source scripts/snellius/env_genoa.sh
# 2025 stack: GCC 14.2, OpenBLAS 0.3.29, Libxc 7.0.0 (the version the test suite expects, B6).
module purge
module load 2025
module load GCC/14.2.0 OpenBLAS/0.3.29-GCC-14.2.0 libxc/7.0.0-GCC-14.2.0 \
    CMake/3.31.3-GCCcore-14.2.0 Ninja/1.12.1-GCCcore-14.2.0 git/2.49.0-GCCcore-14.2.0 \
    Python/3.13.1-GCCcore-14.2.0 SciPy-bundle/2025.06-gfbf-2025a
export OPENBLAS_ROOT="$EBROOTOPENBLAS"
export LIBXC_ROOT="$EBROOTLIBXC"
# spglib C library built by install_deps.sh (no module in the 2025 stack).
export SPGLIB_ROOT="${SPGLIB_ROOT:-$HOME/wdir/opt/spglib}"
# simple-dftd3 (optional, DFT-D3) built by install_deps.sh.
export SDFTD3_ROOT="${SDFTD3_ROOT:-$HOME/wdir/opt/s-dftd3}"
export CMAKE_PREFIX_PATH="$SPGLIB_ROOT:$SDFTD3_ROOT${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export LD_LIBRARY_PATH="$SPGLIB_ROOT/lib64:$SPGLIB_ROOT/lib:$SDFTD3_ROOT/lib64:$SDFTD3_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
SKK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export SKK_ROOT
# Build directory; override (e.g. SKK_BUILD=$SKK_ROOT/build/genoa-spg) to build/test beside a running one.
export SKK_BUILD="${SKK_BUILD:-$SKK_ROOT/build/genoa-spg}"
export SIESTA_KOKKOS_RUN="$SKK_BUILD/siesta_kokkos_run"
# No OMP_PROC_BIND/OMP_PLACES: the Python driver loads an OpenMP BLAS (numpy), which would pin
# its main thread to one core, and the engine subprocess would inherit that one-core mask.
unset OMP_PROC_BIND OMP_PLACES
# One OpenMP thread per allocated core; BLAS single-threaded inside the OpenMP regions.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1
if [ -x "$SKK_ROOT/.venv-genoa/bin/python" ]; then
    export SKK_PY="$SKK_ROOT/.venv-genoa/bin/python"
fi
