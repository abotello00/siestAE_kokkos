Features
========

What siesta_kokkos computes, with which physics, and on which hardware. Each entry links to the page that
documents it; :doc:`../user_guide/siesta_differences` lists what is not implemented.

Calculations
------------

.. list-table::
   :widths: 28 72

   * - Single points
     - Total energy, atomic forces, stress tensor and pressure, Kohn-Sham eigenvalues (core levels included),
       Fermi level, Mulliken populations and magnetic moments (:doc:`../user_guide/running`)
   * - Band structures
     - Along ``BandLines`` or a Python k-path with known high-symmetry points for fcc, bcc, sc and hcp cells;
       band gaps and Gaussian-broadened densities of states (``Results.dos``) (:doc:`../user_guide/python_interface`, tutorial 4)
   * - Geometry optimisation
     - From Python with the analytic forces and stress (tutorial 5); equations of state and other series with
       :func:`~siesta_kokkos.run_many`
   * - Systems
     - Periodic solids and free molecules and clusters, the latter in free space without a vacuum box

All electrons and relativity
----------------------------

.. list-table::
   :widths: 28 72

   * - All electrons
     - Core shells are part of the basis; no pseudopotential files. Free-atom energies agree with NIST
       SRD 141 to 1e-6 Ha (:doc:`../user_guide/basis_and_relativity`)
   * - Relativity
     - Non-relativistic, scalar-relativistic atomic ZORA, and two-component ZORA with spin-orbit coupling in
       the Hamiltonian
   * - Frozen-core reference
     - The all-electron frozen-core calculation for a pseudopotential with the same core
       (``frozen_core_electrons``), the reference for tuning basis sets of pseudopotential codes
   * - Basis files for SIESTA
     - ``.ion.nc`` species files whose basis is optimised against the frozen-core reference
       (:doc:`../user_guide/siesta_export`)

Electronic structure
--------------------

.. list-table::
   :widths: 28 72

   * - Spin
     - Unpolarised, collinear, non-collinear and spin-orbit; initial moments per atom
   * - Exchange-correlation
     - LDA (PW92, PZ81, VWN5), GGA (PBE, PBEsol) and meta-GGA (r2SCAN) as native Kokkos kernels verified
       against Libxc; any other Libxc functional; the rVV10 non-local correlation
   * - Dispersion
     - Grimme DFT-D3 with Becke-Johnson damping and the three-body term (energy, forces, stress) through
       simple-dftd3
   * - SCF
     - Pulay, Broyden and ADIIS mixing of the Hamiltonian or the density matrix; Fermi-Dirac smearing;
       convergence on the density-matrix and Hamiltonian changes (:doc:`../user_guide/fdf_reference`)
   * - Ab initio tight binding
     - The converged H(T) and S(T) as a model that gives bands and Bloch matrices at any k
       (:func:`~siesta_kokkos.load_tight_binding`)

Basis sets and numerics
-----------------------

.. list-table::
   :widths: 28 72

   * - Basis sets
     - Confined all-electron numerical atomic orbitals, SZ to TZP, with SIESTA's energy shift and split norm;
       defaults chosen per element class; basis-enthalpy optimisation of the radii
       (``Calculation.optimize_basis``)
   * - Integration
     - Atom-centred radial x Lebedev grids with Becke partition weights, in four tiers (``SK.Grid``) in place
       of a uniform mesh
   * - Hartree potential
     - Atom-centred multipole expansion with Ewald sums for periodic cells; no FFT
   * - Symmetry
     - Space and magnetic groups (spglib): irreducible k-points and grid points, symmetrised matrices, forces
       and stress; exact to 1e-10 eV (:doc:`../user_guide/performance`)

Interfaces and files
--------------------

.. list-table::
   :widths: 28 72

   * - Command line
     - ``siesta-kokkos input.fdf`` with SIESTA-style keywords; ``--check`` lists the keywords that are not used
       (:doc:`../user_guide/running`, :doc:`../user_guide/fdf_reference`)
   * - Python
     - ``Calculation``, ``Settings`` and ``Results`` for scripts and notebooks; structures from a few lines or
       from ``.fdf`` files (:func:`~siesta_kokkos.read_fdf`) (:doc:`../user_guide/python_interface`)
   * - Output files
     - ``.json`` (summary and complete engine output) and SIESTA-format ``.EIG``, ``.FA``, ``.XV`` and
       ``.bands`` (readable by ``gnubands``)

Hardware and performance
------------------------

.. list-table::
   :widths: 28 72

   * - CPUs
     - Multi-threaded through Kokkos and OpenMP, all cores by default; threaded LAPACK, with k-points solved in
       parallel when there are enough of them
   * - GPUs
     - CUDA, HIP and SYCL builds through Kokkos, with the same results as on the CPU. On the GPU run the
       exchange-correlation kernels, the multipole Hartree point loops (SCF, forces and stress), the grid
       density and potential matrix (collinear spin, LDA/GGA) and, in CUDA builds, the dense eigensolver
       (cuSOLVER), including the generalized problem of each k-point. Run on NVIDIA A16, A100 and H100
   * - Backend choice
     - ``SK.HartreeBackend``, ``SK.GridBackend`` and ``SK.EigenBackend`` (``auto``, ``host``, ``device``);
       every run reports where each stage ran (:doc:`../user_guide/performance`)
   * - Profiling
     - ``siesta-kokkos --profile`` or ``run(profile=True)`` times every stage: free atoms, symmetry, grids,
       SCF, forces and band structure

Validation
----------

.. list-table::
   :widths: 28 72

   * - Atoms
     - Free-atom total energies against NIST SRD 141
   * - Solids
     - Equations of state of 15 elemental crystals against the all-electron WIEN2k/FLEUR reference (ACWF): DZP
       volumes within 0-5 % (:doc:`../user_guide/accuracy`)
   * - Functionals
     - Native kernels against Libxc
   * - SIESTA
     - Cost and results against SIESTA 5.4.2 on the same systems (:doc:`../user_guide/cost_and_scope`)
