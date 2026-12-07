API reference
=============

Two layers: the Python interface (start here), and the C++ engine, organised by the stage of a calculation in
the order in which a calculation uses them. Each C++ page lists the documented classes, structs and functions of
one namespace, generated from the Doxygen comments of the headers (``include/siesta_kokkos``).

.. code-block:: text

   Structure (+ atomic numbers only)
         |  species      confined all-electron free atoms -> radial basis, free-atom density and potential
         v
     BasisData  -->  SparsePattern            (symmetry: irreducible k-points and grid points, P_sym)
         |  integrals    overlap and kinetic matrices on the pattern
         v
     SCFDriver  <--  grid (density, potential matrix), hartree (multipoles, Ewald), xc
         |  scf          diagonalise, mix, repeat; post-SCF energy from D_out
         v
     Observables
         |  observables  forces and stress
         v
     siesta_kokkos_run (JSON)  -->  siesta_kokkos.Results (Python)

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Section
     - Contents
   * - :doc:`python`
     - ``Calculation``, ``Settings``, ``Results``, structures, the ``.fdf`` reader, the command
   * - :doc:`cpp`
     - The engine: core, io, species, integrals, symmetry, grid, hartree, xc, scf, observables

.. toctree::
   :hidden:
   :maxdepth: 1

   python
   cpp
