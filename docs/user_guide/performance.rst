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
threads in the serial sections for matrices of dimension 256 and above, about one thread per 128 rows and at most
48 (more threads make the eigensolver slower).

Measured on 20 cores (Xeon E5-2640 v4), Si supercells, SZ, ``light`` grid, symmetry on, Gamma point
(``docs/design/known_bottlenecks.md``):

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

On a full Snellius genoa node (2 x 96 cores), Si-216 with one displaced atom (no symmetry), DZP, Gamma, single
point with forces and stress, against SIESTA 5.4 (pseudopotentials, 200 Ry, MPI) (``docs/design/bench_scaling.py``,
D-030):

.. list-table::
   :header-rows: 1

   * - Cores
     - siesta_kokkos
     - SIESTA
   * - 12
     - 1111 s
     - 85 s
   * - 24
     - 618 s
     - 53 s
   * - 48
     - 398 s
     - 36 s
   * - 96
     - 324 s
     - 32 s
   * - 192
     - 431 s
     - 44 s

Both codes are fastest on one socket (96 cores); beyond 48 cores the Hartree point sums (SCF and forces) stop
scaling, and on both sockets the eigensolver slows down. Results are identical for every number of threads.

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

Orbital values on the grid are cached, by default in up to a quarter of the memory the job may use (the physical
memory or a lower Slurm/cgroup limit, at least 1 GiB). Beyond that the engine re-evaluates them in chunks in every
density and potential-matrix call, which is slower and keeps those stages on the host in GPU builds.
``SK.GridCacheMB`` (Python ``grid_cache_mb``, ``siesta_kokkos_run --grid-cache-mb N``) sets the size;
``--force-stream`` forces chunking, with results identical to the cached ones. Si-64 (SZ, no symmetry) needs 3.8 GB.

GPUs
----

The engine builds for NVIDIA (``gpu-cuda``), AMD (``gpu-hip``) and Intel (``gpu-sycl``) GPUs and gives the same
results as on the CPU. On the device run the exchange-correlation kernels, the **multipole Hartree point loops**
(in the SCF and in the forces and stress: the potential of every atom at every grid point, the periodic Ewald
sum and their derivatives) and the **grid density and potential matrix** (collinear spin, LDA/GGA, when the
orbital values fit the grid cache, see Memory), and in CUDA builds the **dense eigensolver** (cuSOLVER, with
the generalized problem of each k-point solved on the GPU, see below). The multipole projection and the radial
Poisson solves (milliseconds), the Becke grid build, the partition-weight forces and the two-centre integrals
stay on the host.

``SK.HartreeBackend`` (Python ``Settings(hartree_backend=...)``) and ``SK.GridBackend`` (``grid_backend``) choose
where the Hartree loops and the grid density and potential matrix run: ``auto`` (default: the GPU in GPU builds,
the host otherwise), ``host`` or ``device``. GPU and host results agree to 1e-15 relative in the total energy and
to 1e-16 in forces and stress.

Where each stage actually ran is in ``Results.backends`` (``hartree``, ``grid``, ``eigen`` and, with bands,
``bands_eigen``: the requested value and ``on_device``; also the execution space and thread count) and on the
report's ``Backends:`` line. ``on_device`` is true only when an accelerator ran the stage. ``hartree`` and ``grid``
also give ``device_kernels`` (the device implementation was used) and ``execution_space`` (where it ran), and
``grid`` gives ``orbitals_cached``: ``device`` on a CPU build runs the device kernels on host threads, reported
as ``on_device: false, device_kernels: true`` and ``grid host (device kernels)`` on the report line; the eigen
stages give ``solver`` (``LAPACK`` or ``cuSOLVER``). When a requested device stage stays on the host the engine
warns; the warning reaches Python as an :class:`~siesta_kokkos.runner.EngineWarning`,
``Results.engine_warnings`` and the CLI's standard error. Do not take timings of a CPU build with
``device`` requested as GPU results.

``SIESTA_KOKKOS_WG_GROUP_WIDTH`` (1, 2, 4 or 6; default 6) sets how many consecutive reciprocal vectors one
device job of the periodic Hartree adjoint (W_G) handles; 1 evaluates every phase directly and serves as the
reference (results agree to about 1e-11 Ha). With ``--profile-scf`` the band stage reports ``bands.stage_s``
(overlap preparation, Bloch assembly, triangular solves, time in the dense eigensolver, cuSOLVER copies and
solve; with k-points in parallel these are summed over threads) and the profile the ``eigen_*_s`` stages of
the SCF.

``SIESTA_KOKKOS_EIGEN_ROUTE`` chooses how the generalized eigenproblems of the SCF and the band stage are
solved:

- ``base``: host Cholesky factor of S(k) and host triangular solves around the dense eigensolver;
- ``cpu``: the same, but large problems are factored and reduced one k-point per thread (single-threaded
  LAPACK), and with cuSOLVER the host work of one k-point overlaps the GPU solve of another;
- ``gpu``: S(k) stays dense and cuSOLVER solves the generalized problem (``sygvd``/``hegvd``) on the GPU,
  for collinear runs without a frozen core whose dense problems go to the device;
- ``both`` (default): ``cpu`` and ``gpu`` together. On host-only runs it acts as ``cpu``.

If S(k) is not positive definite on the GPU the engine warns and factors it on the host. ``backends.eigen``
and ``backends.bands_eigen`` report ``route``, ``device_factor`` and ``parallel_k``. On an H100 (16 host
threads), Si-64 DZP with 200 band k-points, the band stage takes 24.3 s with ``base``, 18.4 s with ``cpu``,
9.8 s with ``gpu`` and 5.0 s with ``both``; with the host eigensolver, 44.9 s (``base``) and 18.5 s (``cpu``).
Eigenvalues agree within 1e-12 Ha.

Measured on a Snellius H100 node, CUDA build, 18 Zen 4 host cores; Si-64, SZ, Gamma, **no symmetry**, 11 SCF
iterations, one single point with forces and stress (``docs/design/bench_hartree_device.py``, D-028, D-029,
D-030). "Host only" keeps everything on the 18 cores (orbitals streamed):

.. list-table::
   :header-rows: 1

   * - Stage
     - Host only
     - H100
   * - SCF Hartree
     - 42.2 s
     - 6.4 s
   * - Hartree forces (point loops)
     - 25.1 s
     - 0.6 s
   * - Potential matrix
     - 5.5 s
     - 2.4 s
   * - Density
     - 3.4 s
     - 0.3 s
   * - Whole run (wall)
     - 95 s
     - 25 s

On the first GPU version (D-028) the same run took 155 s on the host only and 61 s with the H100. Since then the
partition-weight force derivatives went from 24 s to 3 s (host), a retuned Ewald parameter made the Hartree
solver about 1.5x faster on both sides (``SK.EwaldEta`` overrides it; results do not depend on it), and the
density and potential matrix moved to the GPU. In the remaining 25 s the largest stages are forces and stress
(7 s, of which 3 s partition weights on the host), the SCF Hartree (6 s), the Becke grid (3 s, host) and the
potential matrix (2 s). Small or symmetric cells gain little (Si-8: 3.8 s with the grid on the host, 3.7 s on
the GPU), because their grid and Hartree work is small. On an A100 node the D-028 run took 76 s with the GPU and
193 s on the host. GPU builds have been run on NVIDIA A16, A100 and H100; HIP and SYCL builds are untested on
hardware.
