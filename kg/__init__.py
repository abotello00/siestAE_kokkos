"""Schema-v2 progressive Knowledge Graph and read-only MCP server for ``siesta_kokkos``.

Theory:
    Unifies C++20/Kokkos entities, Python tooling modules, mathematical derivations,
    external-reference validation results, and engineering decision logs in one
    revision-bound SQLite/FTS5 database.

Algorithm:
    Ingests Doxygen XML, Python AST, Markdown theory/log files, and Catch2/pytest
    JUnit XML into atomic generation snapshots under ``kg/generations/`` linked by
    ``kg/current``.

Invariants:
    - Read-only MCP queries never mutate source files or database state.
    - Failed builds never overwrite an existing ``kg/current`` database.

SIESTA/AE Mapping:
    Adapts ``jsiesta``'s schema-v2 progressive Knowledge Graph for C++20 + Kokkos.
"""

from __future__ import annotations

__all__ = ["SCHEMA_VERSION"]

SCHEMA_VERSION = "2"
