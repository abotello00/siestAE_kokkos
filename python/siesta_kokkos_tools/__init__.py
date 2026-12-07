"""Python tooling and external-reference adapters for ``siesta_kokkos``.

Theory:
    Provides clean-room external-reference fixture management, CLI runners,
    and parity adapters comparing ``siesta_kokkos`` against NIST atomic tables,
    PySCF all-electron DFT, ``simple-dftd3``, Quantum ESPRESSO ``rVV10``, and
    SIESTA/``jsiesta``.

Algorithm:
    Exposes typed helpers for loading frozen reference caches in
    ``tests/fixtures/`` and resolving machine-local paths in
    ``tests/external_refs.toml``.

Invariants:
    - Never fabricates external-reference numbers; every fixture carries explicit provenance.
    - All energies and lengths exposed to tests follow Hartree atomic units (or document conversions explicitly).

SIESTA/AE Mapping:
    Mirrors ``jax_siesta.testing`` reference orchestration for the C++20/Kokkos engine.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
