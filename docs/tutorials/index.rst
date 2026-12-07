Tutorials
=========

Worked examples that take you from a first calculation to the internals of the code. Each tutorial is a
notebook shown here with its output, and ends with exercises; solutions to selected exercises are in the last
notebook.

How to use them
---------------

The tutorials live in ``docs/tutorials`` of the repository, each in two forms with the same content:

* ``NN_name.ipynb``: a Jupyter notebook. Start ``jupyter lab`` in ``docs/tutorials`` (``pip install jupyterlab``
  in the environment) and run the cells.
* ``NN_name.py``: a plain Python script with the same cells, for those who prefer an editor and a terminal:
  ``python 01_first_calculation.py``.

They need the engine built and the package installed (:doc:`../getting_started/installation`), plus
``matplotlib`` and ``scipy``. No pseudopotentials are needed. All tutorials run on a laptop CPU in one to three
minutes each.

.. list-table::
   :header-rows: 1
   :widths: 6 34 44 16

   * -
     - Tutorial
     - What you learn
     - Script
   * - 1
     - :doc:`01_first_calculation`
     - Input file, the ``siesta-kokkos`` command, reading the output, the same from Python
     - :download:`py <01_first_calculation.py>`
   * - 2
     - :doc:`02_convergence`
     - Integration grid, k-points (and why to shift them), basis; differences converge faster than totals
     - :download:`py <02_convergence.py>`
   * - 3
     - :doc:`03_lattice_constant`
     - Equation of state, bulk modulus, the stress tensor as a check
     - :download:`py <03_lattice_constant.py>`
   * - 4
     - :doc:`04_bands_and_dos`
     - Band structure, indirect gaps, density of states, core levels
     - :download:`py <04_bands_and_dos.py>`
   * - 5
     - :doc:`05_molecular_geometry`
     - Molecules without a box, forces, relaxation with an external optimiser, vibrations
     - :download:`py <05_molecular_geometry.py>`
   * - 6
     - :doc:`06_magnetism`
     - Collinear and non-collinear spin, starting moments, a magnetic metal
     - :download:`py <06_magnetism.py>`
   * - 7
     - :doc:`07_all_electron_and_relativity`
     - Free atoms against NIST, scalar relativity, spin-orbit splittings
     - :download:`py <07_all_electron_and_relativity.py>`
   * - 8
     - :doc:`08_basis_sets`
     - What a basis is made of, energy shift, split norm, basis optimisation
     - :download:`py <08_basis_sets.py>`
   * - 9
     - :doc:`09_under_the_hood`
     - The engine input, the stages of a calculation, profiling, threads, symmetry, GPUs
     - :download:`py <09_under_the_hood.py>`
   * -
     - :doc:`10_solutions`
     - Worked solutions: basis size, LDA lattice constant, diamond bands, water atomisation energy, nickel,
       relativistic gold
     - :download:`py <10_solutions.py>`

Suggested paths
---------------

* **New to SIESTA-type codes:** 1, 2, 3, 4 in order, then 8.
* **SIESTA user:** 1 for the differences in input and output, 7 for what all-electron adds, then
  :doc:`../user_guide/siesta_differences`.
* **Developer:** 9, then the :doc:`../api/index`.

A note on the numbers
---------------------

The outputs shown were produced on a laptop CPU (4 cores). Your numbers should agree to the digits shown, up to
small differences in the last digits between machines and thread counts. The tutorials use parameters chosen to
run quickly; tutorial 2 shows how to check whether they are converged enough for your purpose.

.. toctree::
   :hidden:
   :maxdepth: 1

   01_first_calculation
   02_convergence
   03_lattice_constant
   04_bands_and_dos
   05_molecular_geometry
   06_magnetism
   07_all_electron_and_relativity
   08_basis_sets
   09_under_the_hood
   10_solutions
