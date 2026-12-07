#!/bin/bash -l
# Login node, once: build the spglib and simple-dftd3 C libraries into ~/wdir/opt (the 2025 module stack has
# none; without it symmetry is the identity and the [symmetry]/[spglib] tests fail) and install the
# Python test dependencies (pyscf, spglib, dftd3) into .venv-genoa.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env_genoa.sh"
prefix="$SPGLIB_ROOT"
src="$(dirname "$prefix")/src/spglib"
if [ ! -f "$prefix/include/spglib.h" ]; then
    mkdir -p "$(dirname "$src")"
    [ -d "$src" ] || git clone --depth 1 --branch v2.5.0 https://github.com/spglib/spglib.git "$src"
    cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$prefix" -DSPGLIB_WITH_Fortran=OFF -DSPGLIB_WITH_TESTS=OFF \
        -DSPGLIB_WITH_Python=OFF
    cmake --build "$src/build" -j 8
    cmake --install "$src/build"
fi
# simple-dftd3 C API (OPEN_ISSUES B4; v1.7.0: earlier releases do not export dftd3_get_dispersion
# with recent gfortran). Optional: the engine builds without it and D3 tests are skipped.
d3_prefix="$SDFTD3_ROOT"
d3_src="$(dirname "$d3_prefix")/src/simple-dftd3"
if [ ! -f "$d3_prefix/include/dftd3.h" ]; then
    [ -d "$d3_src" ] || git clone --depth 1 --branch v1.7.0 https://github.com/dftd3/simple-dftd3.git "$d3_src"
    cmake -S "$d3_src" -B "$d3_src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$d3_prefix" -DBUILD_SHARED_LIBS=ON -DWITH_OpenMP=OFF -DWITH_API=ON \
        -DWITH_TESTS=OFF
    cmake --build "$d3_src/build" -j 8
    cmake --install "$d3_src/build"
fi
"$SKK_ROOT/.venv-genoa/bin/python" -m pip install --quiet pyscf spglib dftd3
"$SKK_ROOT/.venv-genoa/bin/python" -c "import pyscf, spglib, dftd3; print('python deps ok')"
ls "$prefix"/lib*/libsymspg*
