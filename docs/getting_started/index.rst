Getting started
===============

This section takes you from a fresh clone to a first result. siesta_kokkos has two parts: the compiled engine
``siesta_kokkos_run`` (C++20, Kokkos) that does the work, and the Python package ``siesta_kokkos`` with the
``siesta-kokkos`` command and the ``Calculation``/``Results`` interface. Both are built from the repository;
there is no binary distribution yet.

1. :doc:`installation`: dependencies, building the engine, installing the package, checking that it works.
2. :doc:`quickstart`: bulk silicon with the ``siesta-kokkos`` command and from Python.

After that, the :doc:`../tutorials/index` cover typical calculations step by step, and the
:doc:`../user_guide/index` is the reference for inputs and outputs.

.. toctree::
   :maxdepth: 1

   installation
   quickstart
