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
and stress a single point with forces. The Hartree time is further split into the multipole projection, the
point loops and the back-projection (on GPU builds also upload, kernel and download), and the forces into
two-centre terms, density and XC, Hartree, orbital-grid terms and partition weights (``Results.timings``).

Memory
------

Orbital values on the grid are cached (up to 1 GiB by default). Beyond that the engine re-evaluates them in
chunks (``siesta_kokkos_run --grid-cache-mb N``); ``--force-stream`` forces this mode, with results identical to
the cached ones.

GPUs
----

The engine builds for NVIDIA (``gpu-cuda``), AMD (``gpu-hip``) and Intel (``gpu-sycl``) GPUs and gives the same
results as on the CPU. On the device run the exchange-correlation kernels and the **multipole Hartree point
loops**, both in the SCF and in the forces and stress: the potential of every atom at every grid point, the
periodic Ewald sum and their derivatives. The multipole projection and the radial Poisson solves (milliseconds)
stay on the host, and so do the other grid operations (density, potential matrix, partition-weight forces), the
two-centre integrals and the eigensolver.

``SK.HartreeBackend`` (Python ``Settings(hartree_backend=...)``) chooses where the Hartree loops run: ``auto``
(default: the GPU in GPU builds, the host otherwise), ``host`` or ``device``. GPU and host results agree to
1e-15 relative in the total energy and to 1e-16 in forces and stress.

Measured on Snellius GPU nodes, CUDA build, 18 host cores (Zen 4 with the H100, Zen 2 with the A100); Si-64, DZP,
Gamma, **no symmetry**, 11 SCF iterations, one single point with forces and stress
(``docs/design/bench_hartree_device.py``, D-028):

.. list-table::
   :header-rows: 1

   * - Stage
     - Host only (H100 node)
     - H100
     - Host only (A100 node)
     - A100
   * - SCF Hartree
     - 75.4 s
     - 9.9 s
     - 99.5 s
     - 15.4 s
   * - Hartree forces (point loops)
     - 23.6 s
     - 0.9 s
     - 26.8 s
     - 1.5 s
   * - Whole run
     - 155 s
     - 61 s
     - 193 s
     - 76 s

The Hartree solver is then no longer the largest cost of a low-symmetry cell. In the 61 s on the H100 the
largest stages are the partition-weight force derivatives (24 s, host), the SCF Hartree (10 s), the Becke grid
(7 s), the potential matrix (6 s) and the density (3 s); moving these to the device is the next step. Small or
symmetric cells gain little (H2O 1.8 -> 1.7 s, Si-8 13.8 -> 11.0 s), because the Hartree work there is small.
GPU builds have been run on NVIDIA A16, A100 and H100; HIP and SYCL builds are untested on hardware.
