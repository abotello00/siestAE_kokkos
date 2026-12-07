Development
===========

siesta_kokkos is developed so that anyone can pick it up without the history of how it got here: the design is
written down, every decision is logged with its reason and its measured effect, and every physics term is tied
to a test against an external reference. This section collects that material.

.. list-table::
   :widths: 30 70

   * - :doc:`contributing`
     - Set-up, checks to run, conventions for code, docstrings and tests
   * - :doc:`../_generated/dev_status`
     - Current state: what is validated and by which test, open issues, next steps
   * - :doc:`../_generated/dev_decisions`
     - Decision log: why each choice was made and what it changed
   * - :doc:`../_generated/dev_bottlenecks`
     - Performance ledger: measured timings, diagnosed bottlenecks and their fixes
   * - :doc:`../_generated/dev_work_log`
     - Chronological work log
   * - :doc:`../_generated/dev_architecture`
     - Dependency, lineage and validation-coverage diagrams generated from the knowledge graph
   * - :doc:`../_generated/dev_tools_api`
     - API of the reference fixtures, parity helpers and the knowledge graph

The specification is in ``docs/design/IMPLEMENTATION_PLAN.md`` of the repository.

How results are validated
-------------------------

A term counts as *validated* only when a test compares it with an independent reference - NIST atomic data,
PySCF all-electron calculations, Libxc, Quantum ESPRESSO, ``simple-dftd3`` - and the reference is named in the
status page. A test of the code against itself (finite differences of the energy, symmetry identities,
idempotence of projections) is a self-consistency test and is reported as ``self_consistent_only``.

.. toctree::
   :hidden:
   :maxdepth: 1

   contributing
   ../_generated/dev_status
   ../_generated/dev_decisions
   ../_generated/dev_bottlenecks
   ../_generated/dev_work_log
   ../_generated/dev_architecture
   ../_generated/dev_tools_api
