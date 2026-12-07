#!/bin/bash -l
# Configure the genoa build on a login node (FetchContent downloads Kokkos, nlohmann_json and
# Catch2; compute nodes may have no internet) and create the Python venv. Then submit
# build_test_genoa.sbatch.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env_genoa.sh"
cd "$SKK_ROOT"
# Embed the module library directories (GCC 14 libstdc++, OpenBLAS, Libxc, FFTW, spglib) so the
# engine also runs from a stripped environment (subprocesses, other shells).
rpath="-Wl,-rpath,${LD_LIBRARY_PATH}"
cmake -S . -B "$SKK_BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=20 \
    -DCMAKE_CXX_FLAGS="-march=znver4" \
    -DCMAKE_EXE_LINKER_FLAGS="$rpath" -DCMAKE_SHARED_LINKER_FLAGS="$rpath" \
    -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=ON \
    -DSIESTA_KOKKOS_USE_LIBXC=ON -DSIESTA_KOKKOS_BUILD_TESTS=ON
# Serial-backend engine for the tests that run build/cpu-serial (test_genoa.sbatch links it).
cmake -S . -B "$SKK_ROOT/build/genoa-serial" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=20 \
    -DCMAKE_CXX_FLAGS="-march=znver4" \
    -DCMAKE_EXE_LINKER_FLAGS="$rpath" -DCMAKE_SHARED_LINKER_FLAGS="$rpath" \
    -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=OFF \
    -DSIESTA_KOKKOS_USE_LIBXC=ON -DSIESTA_KOKKOS_BUILD_TESTS=OFF
if [ ! -x .venv-genoa/bin/python ]; then
    python3 -m venv --system-site-packages .venv-genoa
fi
.venv-genoa/bin/python -m pip install --quiet --no-deps --no-build-isolation -e .
.venv-genoa/bin/python -c "import siesta_kokkos, numpy; print('python ok', numpy.__version__)"
