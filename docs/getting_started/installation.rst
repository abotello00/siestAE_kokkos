Installation
============

Requirements
------------

.. list-table::
   :header-rows: 1
   :widths: 26 20 54

   * - Dependency
     - Version
     - Notes
   * - C++ compiler
     - C++20
     - GCC 11+, Clang 15+ or AppleClang 15+
   * - CMake, Ninja
     - CMake 3.22+
     - Ninja is optional but faster
   * - OpenMP
     -
     - On macOS: ``brew install libomp``
   * - BLAS/LAPACK
     -
     - Required. OpenBLAS recommended (``brew install openblas``, ``apt install libopenblas-dev``, or
       ``conda install -c conda-forge openblas``; ``OPENBLAS_ROOT`` for other places). Other LAPACKs through
       ``-DBLA_VENDOR=...`` (``Intel10_64lp_seq`` for MKL, ``Apple`` for Accelerate)
   * - spglib
     - 2.x
     - crystal and magnetic symmetry
   * - Libxc
     - 6 or 7.0
     - reference and extra functionals; see the note on Libxc 7.1 in :doc:`../user_guide/troubleshooting`
   * - FFTW3
     - optional
     - needed only for rVV10
   * - Python
     - 3.11+
     - with ``numpy``; ``matplotlib`` and ``scipy`` for the tutorials

Kokkos 4.5, Catch2 and nlohmann_json are fetched by CMake on first configure into ``_deps/``, shared by all
build presets (``-DSIESTA_KOKKOS_DEPS_DIR=...`` puts them elsewhere, e.g. for a read-only source tree).

Building the engine
-------------------

On macOS with Homebrew, the CMake presets know where everything is:

.. code-block:: bash

   git clone <repository-url> siesta_kokkos && cd siesta_kokkos
   make build-openmp            # = cmake --preset cpu-openmp && cmake --build --preset cpu-openmp -j

This produces ``build/cpu-openmp/siesta_kokkos_run``. On Linux, configure without the macOS OpenMP flags and
point CMake at your libraries, for example with a conda environment:

.. code-block:: bash

   conda create -p ./env -c conda-forge cmake ninja spglib openblas "libxc=7.0" fftw
   export OPENBLAS_ROOT=$PWD/env SPGLIB_ROOT=$PWD/env LIBXC_ROOT=$PWD/env CMAKE_PREFIX_PATH=$PWD/env
   cmake -S . -B build/cpu-openmp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ \
         -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=ON -DSIESTA_KOKKOS_USE_LIBXC=ON
   cmake --build build/cpu-openmp -j

On a compute node without ``git`` add ``-DFETCHCONTENT_FULLY_DISCONNECTED=ON`` (the sources are in ``_deps``).

GPU builds use the presets ``gpu-cuda`` (set ``Kokkos_ARCH_*`` for your card, e.g. ``AMPERE80`` for A100,
``AMPERE86`` for A16/A40, ``HOPPER90`` for H100), ``gpu-hip`` and ``gpu-sycl``; see
:doc:`../user_guide/performance` for what currently runs on the GPU.

Installing the Python package
-----------------------------

From the repository root:

.. code-block:: bash

   python -m pip install -e ".[plot]"      # or: uv pip install -e ".[plot]"

This installs the ``siesta_kokkos`` package and the ``siesta-kokkos`` command. The package finds the engine in
``build/cpu-openmp`` (then ``build/gpu-cuda``, ``build/gpu-hip``, ``build/gpu-sycl``, ``build/cpu-serial``), or
wherever ``SIESTA_KOKKOS_RUN`` points:

.. code-block:: bash

   export SIESTA_KOKKOS_RUN=/path/to/siesta_kokkos_run

Checking the installation
-------------------------

.. code-block:: bash

   siesta-kokkos --version
   cd examples/si_bulk && siesta-kokkos si.fdf > si.out && tail -5 si.out

The first command prints the version and the engine that will be used; the second runs bulk silicon in a few
seconds and should end with ``Files: si.json si.FA si.EIG si.XV si.bands``.

For development (tests, documentation, the knowledge graph) see :doc:`../development/contributing`.
