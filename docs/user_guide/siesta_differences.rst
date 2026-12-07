Differences from SIESTA
=======================

siesta_kokkos follows SIESTA's method - strictly localised numerical atomic orbitals, sparse matrices, a
SIESTA-style input - but is a different program, written from the published method.

What is different
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 37 37

   * -
     - SIESTA
     - siesta_kokkos
   * - Electrons
     - Valence only, norm-conserving pseudopotentials
     - All electrons; no pseudopotentials
   * - Relativity
     - In the pseudopotential
     - Atomic ZORA (scalar) and two-component ZORA-SOC in the Hamiltonian
   * - Integration
     - Uniform real-space mesh (``MeshCutoff``)
     - Atom-centred radial x Lebedev grids with Becke weights (``SK.Grid``)
   * - Hartree potential
     - FFT on the mesh
     - Atom-centred multipoles + Ewald sums
   * - Molecules
     - In a periodic box
     - Free space, no box
   * - Energies
     - Valence energies
     - Total all-electron energies (much larger in magnitude)
   * - Symmetry
     - (see the SIESTA manual)
     - Full space / magnetic group: k-points, grid points, matrices, forces, stress

Not implemented
---------------

* Geometry relaxation and molecular dynamics inside the program (``MD.*``): relax from Python with forces
  (tutorial 5).
* Restart files (``DM.UseSaveDM``, ``.DM`` input), ``PAO.Basis`` blocks, ghost atoms, external fields,
  LDA+U, hybrid functionals, TranSIESTA, NEB.
* The ``.fdf`` keywords listed as "not used" by ``--check``.
