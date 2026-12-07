Performance
===========

Symmetry
--------

Symmetry (on by default) reduces the k-points and the integration-grid points to irreducible sets and is exact:
energies with and without it agree to 1e-10 eV. For an 8-atom silicon cell it is about 6x faster
(tutorial 9); for supercells the gain grows with the number of operations.

Threads
-------

The engine uses OpenMP through Kokkos and by default all cores. Set the number with ``--threads``,
``run(threads=n)`` or ``OMP_NUM_THREADS``; keep ``OMP_PROC_BIND`` unset or ``false`` on laptops (the Python
layer sets ``false`` if it is unset). Dense linear algebra (the eigensolver, density matrix) uses OpenBLAS
threads in the serial sections for matrices of dimension 256 and above.

Measured on 20 cores (Xeon E5-2640 v4), Si supercells, DZP, Gamma point (``docs/design/known_bottlenecks.md``):

.. list-table::
   :header-rows: 1

   * - System
     - Orbitals
     - Wall time
   * - Si-64
     - 576
     - 5.8 s
   * - Si-128
     - 1152
     - 13.2 s
   * - Si-216
     - 1944
     - 22.9 s

Profiling
---------

``siesta-kokkos --profile`` or ``run(profile=True)`` reports the time of each stage (free atoms, symmetry,
two-centre integrals, grid, Hartree, XC, potential matrix, eigensolver, mixer, forces and stress). Typical
balance: two-centre integrals and the Hartree solver dominate small cells, the eigensolver large ones, forces
and stress a single point with forces.

Memory
------

Orbital values on the grid are cached (up to 1 GiB by default). Beyond that the engine re-evaluates them in
chunks (``siesta_kokkos_run --grid-cache-mb N``); ``--force-stream`` forces this mode, with results identical to
the cached ones.

GPUs
----

The engine builds for NVIDIA (``gpu-cuda``), AMD (``gpu-hip``) and Intel (``gpu-sycl``) GPUs and gives the same
results as on the CPU (checked on an NVIDIA A16 to 3e-12 Ha). In the current version only the
exchange-correlation kernels run on the device; grid operations, the Hartree solver and the eigensolver run on
the host. **A GPU build is therefore not yet faster than a CPU build.** Moving the grid and Hartree loops to the
device is the next step of the development.
