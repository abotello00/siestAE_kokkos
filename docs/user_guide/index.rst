User guide
==========

This section is the reference for running calculations. A calculation is defined by:

* the **structure**: lattice vectors and atoms, or just atoms for a molecule;
* the **species**: for each one only the atomic number - all electrons are included, so there are no
  pseudopotential files - and a basis of numerical atomic orbitals generated from the free atom;
* the **settings**: functional, spin, relativity, basis, integration grid, k-points, electronic temperature,
  SCF options.

They can come from a SIESTA-style input file or from Python objects; both routes build the same
:class:`~siesta_kokkos.Calculation` and return the same :class:`~siesta_kokkos.Results`.

.. list-table::
   :widths: 30 70

   * - :doc:`running`
     - The ``siesta-kokkos`` command, its output and the files it writes
   * - :doc:`fdf_reference`
     - Input keywords that are understood, their defaults, and what happens with the rest
   * - :doc:`python_interface`
     - ``Calculation``, ``Settings``, ``Results``, structures, band structures, series of calculations
   * - :doc:`basis_and_relativity`
     - All-electron basis sets, energy shift and split norm, relativistic treatments
   * - :doc:`performance`
     - Symmetry, threads, memory, profiling, GPU builds
   * - :doc:`accuracy`
     - All-electron equations of state against WIEN2k/FLEUR (ACWF verification)
   * - :doc:`cost_and_scope`
     - Measured cost relative to SIESTA, and when an all-electron calculation is worth it
   * - :doc:`siesta_differences`
     - What is different from SIESTA and what is not implemented
   * - :doc:`troubleshooting`
     - Common problems and their fixes

Units: inputs follow SIESTA (units are written in the ``.fdf`` file); the text output and ``Results`` use eV,
Angstrom, eV/Angstrom and GPa; the engine and ``Results.raw`` use Hartree atomic units (Bohr, Hartree).

.. toctree::
   :maxdepth: 1

   running
   fdf_reference
   python_interface
   basis_and_relativity
   siesta_export
   performance
   accuracy
   cost_and_scope
   siesta_differences
   troubleshooting
