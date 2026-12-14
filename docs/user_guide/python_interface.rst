The Python interface
====================

.. code-block:: python

   import siesta_kokkos as sk

Structures
----------

:class:`~siesta_kokkos.Structure` holds symbols, Cartesian positions (Angstrom), lattice vectors (rows,
Angstrom), periodicity and optional starting moments. Builders:

.. code-block:: python

   si = sk.bulk("diamond", 5.43, symbols=["Si"])          # also zincblende, rocksalt, fcc, bcc, sc, hcp
   gaas = sk.bulk("zincblende", 5.65, symbols=["Ga", "As"])
   water = sk.molecule(["O", "H", "H"], [[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])
   fe = sk.bulk("bcc", 2.83, symbols=["Fe"]).with_moments([2.5])

Copies with changes: ``with_positions``, ``with_moments``, ``scaled`` (homogeneous strain), ``displaced``
(one atom), ``repeat`` (supercell).

Settings and calculations
-------------------------

:class:`~siesta_kokkos.Settings` collects every option, with the defaults of the input keywords
(:doc:`fdf_reference`). :class:`~siesta_kokkos.Calculation` pairs a structure with settings; both are
immutable:

.. code-block:: python

   calc = sk.Calculation(si, sk.Settings(basis="DZP", kmesh=(6, 6, 6), kshift=(0.5, 0.5, 0.5)))
   calc_tzp = calc.with_settings(basis="TZP")
   calc_strained = calc.with_structure(si.scaled(1.01))
   calc_from_file = sk.Calculation.from_fdf("si.fdf")

``run(threads=None, profile=False, bands=None, tight_binding=None)`` runs the calculation and returns
:class:`~siesta_kokkos.Results`; a :class:`RuntimeWarning` is raised if the SCF did not converge.

Results
-------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Attribute / method
     - Content
   * - ``converged``, ``outcome``, ``n_iterations``, ``scf_history``
     - Convergence and the per-iteration table
   * - ``energy_ev``, ``free_energy_ev``, ``energies_ev``
     - Kohn-Sham energy, free energy (with ``-TS``), and the energy terms
   * - ``forces_ev_ang``, ``stress_gpa``, ``pressure_gpa``
     - Forces ``(n_atoms, 3)``, stress tensor, :math:`P = -\mathrm{tr}\,\sigma / 3`; ``None`` when not
       computed (``forces=False`` or a numerical breakdown), see ``forces_computed``
   * - ``fermi_level_ev``, ``eigenvalues_ev``, ``kpoints``, ``kweights``
     - Eigenvalues ``(spin, k, band)`` on the irreducible k-points, core levels included
   * - ``band_gap()``, ``band_edges()``, ``is_insulator()``, ``dos(energies, sigma)``
     - Gap on the k-mesh, density of states
   * - ``mulliken_charges``, ``magnetic_moments``, ``total_magnetic_moment``
     - Populations and moments
   * - ``n_orbitals``, ``n_electrons``, ``basis``, ``n_grid_points``, ``timings``
     - Size, basis description, wall times
   * - ``bands``
     - :class:`~siesta_kokkos.BandStructure` when ``run(bands=...)`` was given
   * - ``summary()``, ``save_json(path)``, ``raw``
     - Machine-readable summary; the unconverted engine output

Band structures
---------------

.. code-block:: python

   path = sk.BandPath.from_labels("fcc", "L-G-X-W-K-G", n_points=120)
   res = calc.run(bands=path)
   ax = res.bands.plot(window_ev=(-13, 6))

High-symmetry points are known for ``fcc``, ``bcc``, ``sc`` and ``hcp`` with the cells built by
:func:`~siesta_kokkos.bulk`; any path can be given as ``BandPath(labels, fractional_corners, n_points)``.

Bands and ``tight_binding`` are computed only when the SCF converges: otherwise ``res.bands`` is ``None``,
``res.exports_skipped`` names what was skipped and a ``RuntimeWarning`` says so.
``run(..., provisional_exports=True)`` computes them anyway (never after a numerical breakdown), sets
``res.exports_provisional`` and writes the tight-binding file with the suffix ``.provisional``.

Other functions
---------------

* :func:`~siesta_kokkos.free_atom`: the spherical all-electron free atom (LDA), relativistic or not.
* ``Calculation.optimize_basis(pressure_gpa=..., max_evaluations=...)``: basis-enthalpy optimisation of the
  cut-off radii; reuse ``res["optimal_radii_ang"]`` as ``Settings(valence_radii_ang=...)``.
* ``Settings(dispersion="d3")``: Grimme DFT-D3 with Becke-Johnson damping (simple-dftd3; energy, forces,
  stress) when the engine is built with it.
* ``Settings(frozen_core_electrons={"W": 60})``: the all-electron frozen-core reference for a pseudopotential
  with the same core (:doc:`basis_and_relativity`); ``frozen_core=True`` freezes every core shell.
* ``run(tight_binding="model.json")`` and :func:`~siesta_kokkos.load_tight_binding`: the converged H(T), S(T)
  as an ab initio tight-binding model; ``tb.eigenvalues(k)`` gives the bands (Hartree) at any fractional k,
  ``tb.bloch(k)`` the matrices (collinear spin; with a frozen core, the core-projected valence bands).
* :func:`siesta_kokkos.ion.make_ion_nc`: a SIESTA ``.ion.nc`` species file whose basis is generated from the
  pseudo-atom with radii optimised against the all-electron frozen-core reference (:doc:`siesta_export`).
* :func:`~siesta_kokkos.run_many`: run a list of calculations.
* :func:`~siesta_kokkos.read_fdf`: parse an input file into a calculation, a band path and the unused keywords.

Series of calculations
----------------------

Everything is plain Python; for example an equation of state:

.. code-block:: python

   import numpy as np

   s = sk.Settings(kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5))
   for a in np.linspace(5.36, 5.56, 7):
       r = sk.Calculation(sk.bulk("diamond", a, symbols=["Si"]), s).run()
       print(a, r.energy_ev, r.pressure_gpa)
