Theory
======

The equations that are implemented, with the conventions and units of the code. Each page belongs to one stage
of a calculation and names the source files and tests that implement and check it.

.. list-table::
   :widths: 34 66

   * - :doc:`../_generated/theory_units_and_geometry`
     - Atomic units, lattice and reciprocal-lattice conventions, k-points
   * - :doc:`../_generated/theory_ae_nao_and_zora`
     - All-electron radial solver, confined numerical atomic orbitals, atomic ZORA and spin-orbit
   * - :doc:`../_generated/theory_becke_grid_and_batching`
     - Becke/SSF multi-centre grids, batching, orbital evaluation
   * - :doc:`../_generated/theory_multipole_hartree_and_ewald`
     - Neutral-atom decomposition, multipole Hartree solver, Ewald sums
   * - :doc:`../_generated/theory_xc_and_dispersion`
     - Exchange-correlation functionals, rVV10, DFT-D3
   * - :doc:`../_generated/theory_native_symmetry`
     - Space and magnetic groups, Wigner D-matrices, symmetrisation
   * - :doc:`../_generated/theory_adaptive_scf_and_dm_out`
     - Generalised eigenproblem, occupations, mixing, the adaptive SCF controller, post-SCF energy
   * - :doc:`../_generated/theory_variational_forces_and_stress`
     - Analytical forces and stress, including grid-weight and multipole terms

.. toctree::
   :hidden:
   :maxdepth: 1

   ../_generated/theory_units_and_geometry
   ../_generated/theory_ae_nao_and_zora
   ../_generated/theory_becke_grid_and_batching
   ../_generated/theory_multipole_hartree_and_ewald
   ../_generated/theory_xc_and_dispersion
   ../_generated/theory_native_symmetry
   ../_generated/theory_adaptive_scf_and_dm_out
   ../_generated/theory_variational_forces_and_stress
