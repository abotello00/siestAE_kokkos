Quickstart
==========

Bulk silicon, first as SIESTA users run it and then from Python.

With an input file
------------------

Write ``si.fdf``:

.. code-block:: text

   SystemName   Bulk silicon
   SystemLabel  si

   %block ChemicalSpeciesLabel
     1  14  Si                         # index, atomic number, label: no pseudopotential file needed
   %endblock ChemicalSpeciesLabel

   LatticeConstant  5.43 Ang
   %block LatticeVectors
     0.0  0.5  0.5
     0.5  0.0  0.5
     0.5  0.5  0.0
   %endblock LatticeVectors

   AtomicCoordinatesFormat  Fractional
   %block AtomicCoordinatesAndAtomicSpecies
     0.00  0.00  0.00  1
     0.25  0.25  0.25  1
   %endblock AtomicCoordinatesAndAtomicSpecies

   XC.Functional  GGA
   XC.Authors     PBE
   PAO.BasisSize  DZP

   %block kgrid.MonkhorstPack
     4  0  0  0.5
     0  4  0  0.5
     0  0  4  0.5
   %endblock kgrid.MonkhorstPack

and run

.. code-block:: bash

   siesta-kokkos si.fdf > si.out

``si.out`` lists the basis (core 1s, 2s, 2p and valence 3s, 3p, 3d functions), the SCF iterations, the energy
terms, the band gap on the k-mesh, forces, stress and Mulliken populations. ``si.json`` has all results in
machine-readable form; ``si.FA``, ``si.EIG``, ``si.XV`` are SIESTA-format files. ``siesta-kokkos si.fdf --check``
reads the input without running and lists keywords that were not used (typos, or SIESTA features this code
does not have).

From Python
-----------

.. code-block:: python

   import siesta_kokkos as sk

   calc = sk.Calculation.from_fdf("si.fdf")          # or build it directly:
   calc = sk.Calculation(sk.bulk("diamond", 5.43, symbols=["Si"]),
                         sk.Settings(basis="DZP", kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5)))
   res = calc.run()
   print(res.converged, res.energy_ev, res.pressure_gpa, res.band_gap())

   bands = calc.run(bands=sk.BandPath.from_labels("fcc", "L-G-X-W-K-G")).bands
   bands.plot()                                       # needs matplotlib

``Results`` uses eV, Angstrom, eV/Angstrom and GPa. Next: :doc:`../tutorials/01_first_calculation` explains the
output line by line.
