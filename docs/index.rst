siesta_kokkos
=============

**siesta_kokkos** is an all-electron implementation of the SIESTA method for Kohn-Sham density-functional
theory, written in C++20 with Kokkos for CPUs and GPUs. It computes total energies, atomic forces, the stress
tensor, band structures and magnetic moments of molecules and solids with confined numerical atomic orbitals -
**including the core electrons, with no pseudopotentials**, and with scalar-relativistic and spin-orbit ZORA.

You can use it in two ways:

.. code-block:: bash

   siesta-kokkos si.fdf > si.out       # like SIESTA: a SIESTA-style .fdf input file

.. code-block:: python

   import siesta_kokkos as sk          # or from Python, in scripts and notebooks

   si = sk.bulk("diamond", 5.43, symbols=["Si"])
   res = sk.Calculation(si, sk.Settings(kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5))).run()
   print(res.energy_ev, res.pressure_gpa, res.band_gap())

Where to start
--------------

.. list-table::
   :widths: 28 72

   * - :doc:`getting_started/index`
     - Build the engine, install the Python package, run a first calculation in five minutes.
   * - :doc:`features/index`
     - What it computes, with which physics, on which hardware, and how it is validated.
   * - :doc:`user_guide/index`
     - How to run calculations: the ``siesta-kokkos`` command and its input keywords, the Python interface,
       basis sets and relativity, performance, differences from SIESTA, troubleshooting.
   * - :doc:`tutorials/index`
     - Worked examples with exercises, as notebooks and Python scripts: convergence, lattice constants, band
       structures, molecules, magnetism, relativity, basis sets, and the internals of a calculation.
   * - :doc:`api/index`
     - Reference of the Python interface and of the C++ engine, organised by the stage of the calculation.
   * - :doc:`theory/index`
     - The equations that are implemented, with the conventions and units used in the code.
   * - :doc:`development/index`
     - Validation status, decision log, performance ledger, architecture and how to contribute.

What it can do
--------------

.. list-table::
   :widths: 25 75

   * - Calculations
     - Static single points: total energy, forces, stress, eigenvalues and band structures, Mulliken populations
       and moments; geometry optimisation through Python (tutorial 5)
   * - Electrons
     - All electrons: core shells are part of the basis; free-atom energies agree with NIST SRD 141 to 1e-6 Ha
   * - Relativity
     - Non-relativistic, scalar-relativistic atomic ZORA, two-component ZORA with spin-orbit coupling
   * - Spin
     - Unpolarised, collinear, non-collinear and spin-orbit
   * - Functionals
     - LDA (PW92, PZ81, VWN5), GGA (PBE, PBEsol), meta-GGA (r2SCAN) as native Kokkos kernels verified against
       Libxc; any Libxc functional; rVV10
   * - Basis sets
     - Confined all-electron numerical orbitals, SZ to TZP, with SIESTA's energy shift and split norm; basis
       enthalpy optimiser
   * - Geometry
     - Periodic solids and free (non-periodic) molecules - no vacuum box
   * - Symmetry
     - Space and magnetic groups (spglib): irreducible k-points and grid points, symmetrised matrices, forces
       and stress
   * - Files
     - SIESTA-style ``.fdf`` input; ``.XV``, ``.FA``, ``.EIG``, ``.bands`` and ``.json`` output
   * - Hardware
     - Multi-threaded CPU (OpenMP); CUDA, HIP and SYCL builds through Kokkos

It does **not** read pseudopotentials or do molecular dynamics; see :doc:`user_guide/siesta_differences`. On
GPUs it runs the exchange-correlation and Hartree kernels, the grid density and potential matrix and (CUDA) the
eigensolver (:doc:`user_guide/performance`). The full list is under :doc:`features/index`.

What all-electron costs, and when it is worth it
------------------------------------------------

Measured against SIESTA 5.4.2 (PseudoDojo pseudopotentials) on the same laptop, systems and basis size
(:doc:`user_guide/cost_and_scope`):

.. list-table::
   :header-rows: 1
   :widths: 46 18 36

   * - System
     - Time vs SIESTA
     - Why
   * - Small molecules (H\ :sub:`2`\ O)
     - 0.8-0.9x
     - no vacuum box to integrate
   * - Symmetric crystals of light elements (Si, 2-64 atoms)
     - 0.7-5x
     - full space group reduces the grid; core electrons add 30-40 % orbitals
   * - Transition and heavy metals (Fe, Pt)
     - 2.3-14x
     - 1.6-4x more electrons, up to 2.6x more orbitals per atom
   * - Low-symmetry supercells (Si-64 without symmetry)
     - about 80x
     - the atom-centred Hartree solver; the main limitation today (23x with the shorter 0.136 eV orbitals)

**Use it** when you need core levels, want results free of pseudopotential approximations (validation, high
pressure, semicore chemistry), study relativistic effects of heavy elements in the Hamiltonian, or work with
molecules, clusters and high-symmetry crystals, where it costs about as much as SIESTA. **Use SIESTA** for large
low-symmetry systems, molecular dynamics, and heavy-element materials where only valence properties matter.
The accuracy is limited by the basis in both codes; the all-electron basis needs the same care with the energy
shift as SIESTA's, and the defaults are chosen per element class (:doc:`user_guide/basis_and_relativity`). Against
the all-electron WIEN2k/FLEUR equations of state of 15 elemental crystals, DZP volumes are within 0-5 %
(:doc:`user_guide/accuracy`).

.. toctree::
   :hidden:

   getting_started/index
   features/index
   user_guide/index
   tutorials/index
   api/index
   theory/index
   development/index
