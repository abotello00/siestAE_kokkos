Troubleshooting
===============

``siesta_kokkos_run not found``
   Build the engine (:doc:`../getting_started/installation`) or set ``SIESTA_KOKKOS_RUN`` to its path.
   ``siesta-kokkos --version`` shows which engine is used.

A keyword seems to have no effect
   Run ``siesta-kokkos input.fdf --check``: misspelt keywords and SIESTA keywords without meaning here are
   listed as unused.

The SCF does not converge
   ``Results.converged`` is false, the report says ``NOT converged`` and Python raises a ``RuntimeWarning``.
   In order:

   * Spin-polarised systems with an empty spin channel (an isolated H atom) are handled automatically: the
     engine mixes the density matrix (``raw["mixing_mode"]``). With GGA correlation (PBE, PBEsol) the potential
     of an empty spin channel is singular - the spin-scaling function of PBE correlation has a divergent
     derivative at full polarisation - so mixing the Hamiltonian is ill-posed there. If a similar system still
     fails, set ``mixing="density"`` (``SCF.Mix density``) yourself.
   * Metals: raise ``temperature_k`` (1000 K is common for transition metals) and use a denser k-mesh.
   * Lower ``mixing_weight`` (0.05) or try ``mixer="broyden"``.
   * Magnetic systems: check the starting moments (tutorial 6).

Large forces at an experimental geometry
   The equilibrium geometry of a finite basis differs from experiment (water with DZP: O-H 0.99 Angstrom;
   O\ :sub:`2`: 1.27 Angstrom). Relax with the basis you use, or improve the basis (tutorials 5 and 8).

A crystal comes out too compressed
   Lower the energy shift (``energy_shift_ev``, ``PAO.EnergyShift``) and watch the pressure (tutorials 6 and
   8). The defaults (0.02 eV main group, 0.136 eV d block, 0.05 eV 4f/5f) were chosen from all-electron
   equations of state but are not right for every element (:doc:`accuracy`). Check the basis size too (TZP).

The pressure changes with the grid
   ``light`` is not accurate enough for the stress; use ``intermediate`` or ``tight`` (tutorial 2).

Γ-centred k-meshes converge slowly
   For fcc and diamond lattices use shifted meshes (``kshift=(0.5, 0.5, 0.5)``, fourth column of
   ``kgrid.MonkhorstPack``; the default for even meshes). Hexagonal lattices need a Gamma-centred mesh in the
   plane, which the default keeps.

Two tests fail with Libxc 7.1
   ``test_xc.cpp`` compares the native kernels with Libxc to 1e-14; Libxc 7.1.2 changed PBE ``v_sigma`` at very
   low density (1e-10) by a relative 1e-13, and sets the r2SCAN ``v_tau`` of an empty spin channel to zero, so
   these two comparisons fail. Results are unaffected; use Libxc 7.0 to run the test suite.
