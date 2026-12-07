Contributing
============

Set-up
------

.. code-block:: bash

   make venv                    # .venv with the pinned development tools (uv)
   make build                   # cpu-serial and cpu-openmp builds
   .venv/bin/python -m pip install -e ".[plot]"

Checks
------

``make check`` runs everything a change must pass: both builds with ``-Wall -Wextra -Wpedantic``,
``clang-format``, ``clang-tidy``, ``ruff``, ``mypy --strict``, Doxygen (warnings are errors), Sphinx ``-W``, the
Catch2 suites on Serial and OpenMP, the pytest parity suite, and the knowledge-graph rebuild with test results.
Individual targets: ``make lint``, ``make docs``, ``make test``, ``make kg``.

``make tutorials`` converts ``docs/tutorials/*.py`` to notebooks and executes them, so that the documentation
shows real output. Commit the ``.py`` and the ``.ipynb`` together.

Conventions
-----------

* **C++**: C++20, Kokkos for every parallel loop, ``clang-format`` style of the repository. Every public class,
  struct and function has a Doxygen comment with ``@par Theory``, ``@par Algorithm``, ``@par Invariants`` and
  ``@par SIESTA/AE Mapping`` (and ``@param``/``@return``); the knowledge graph lists any public entity without
  them.
* **Python**: typed (``mypy --strict``), ``ruff``-clean; module docstrings and public top-level functions and
  classes carry ``Theory:``, ``Algorithm:``, ``Invariants:`` and ``SIESTA/AE Mapping:`` sections.
* **Tests**: physics claims need a test against an external reference; mark self-consistency tests
  ``self_consistent_only``.
* **Decisions and measurements** go to ``logs/DECISIONS.md`` and ``docs/design/known_bottlenecks.md``, the
  session record to ``logs/WORK_LOG.md``, the live status to ``MEMORY.md``.
