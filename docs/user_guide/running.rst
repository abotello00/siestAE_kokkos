Running calculations
====================

The command
-----------

.. code-block:: text

   siesta-kokkos [-h] [--check] [--threads N] [--out-dir DIR] [--profile] [--version] input.fdf

``python -m siesta_kokkos`` is the same program.

.. list-table::
   :widths: 22 78

   * - ``--check``
     - Read the input, print what was understood and the unused keywords, and stop; fails (exit 1) on the
       errors a run would report before starting, such as band lines for a molecule
   * - ``--threads N``
     - Number of host threads (default: all cores, or ``OMP_NUM_THREADS``)
   * - ``--out-dir DIR``
     - Directory for the output files (default: the current directory)
   * - ``--provisional-exports``
     - Compute the band structure also when the SCF does not converge (``<label>.bands.provisional``)
   * - ``--profile``
     - Print a per-stage timing breakdown
   * - ``--version``
     - Print the version and the path of the engine that will be used

Exit status: 0 converged, 1 input or engine error, 2 SCF not converged, 3 ``--check`` found unused or repeated keywords.

The report
----------

The report written to standard output has these parts, in order:

* **Warnings** for input keywords that were not used, with a hint when the keyword is a SIESTA feature that
  has another form here (``MeshCutoff`` -> ``SK.Grid``), and warnings from the engine (``WARNING: engine:``).
* **Structure**: lattice vectors and atoms in Angstrom, as understood.
* **Settings**: functional, spin, relativistic treatment, basis, grid, k-mesh, temperature, symmetry.
* **Species and basis**: for each species the radial functions (core shells, valence zetas, polarisation)
  with their cut-off radii.
* **Size**: orbitals, electrons (all of them), irreducible k-points, grid points.
* **SCF table**: energy, energy change, largest density-matrix change, largest Hamiltonian change per
  iteration.
* **Final energy**: the energy terms (kinetic, neutral-atom, Hartree, one-centre, exchange-correlation,
  dispersion, entropy), the total and free energies, the Fermi level, and the band edges or HOMO/LUMO.
* **Forces** and, for periodic systems, the **stress tensor** and **pressure**.
* **Mulliken populations** (and moments for spin-polarised runs).
* **Backends** where the Hartree terms, the grid work and the eigensolver ran, and **Time**: the SCF driver
  (setup, SCF, forces and stress), the band structure and tight-binding export when requested, the engine
  process (from its start to its output) and the elapsed time of the whole run, with the thread count.

Output files
------------

All named after ``SystemLabel``:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - File
     - Content
   * - ``<label>.json``
     - Summary in eV/Angstrom/GPa and the complete engine output (``raw``, atomic units)
   * - ``<label>.FA``
     - Forces in eV/Angstrom (SIESTA format); not written when forces were not computed (``SK.Forces F``, or a
       numerical breakdown), and a ``.FA`` left from an earlier run then gives a warning
   * - ``<label>.EIG``
     - Fermi level and eigenvalues in eV for every k-point, core levels included (SIESTA format)
   * - ``<label>.XV``
     - Lattice vectors and positions in Bohr (SIESTA format)
   * - ``<label>.bands``
     - Band energies along ``BandLines`` (SIESTA format, readable by ``gnubands``); only from a converged run.
       With ``--provisional-exports`` an unconverged run writes ``<label>.bands.provisional`` instead

The engine
----------

The Python layer writes a JSON input (``case.json``) and runs the compiled engine on it. The engine can be run
directly:

.. code-block:: bash

   siesta_kokkos_run --run-scf case.json [--profile-scf] [--force-stream] [--grid-cache-mb N]
   siesta_kokkos_run --eval-atom 82 --zora          # free all-electron atom (LDA)
   siesta_kokkos_run --optimize-basis case.json     # basis-enthalpy optimisation
   siesta_kokkos_run --info                         # backend and linked libraries

``Calculation.to_case()`` shows the JSON for any calculation; tutorial 9 walks through it.
