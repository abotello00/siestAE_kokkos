"""Frozen external-reference fixture loader and provenance validator.

Theory:
    Enforces ``siesta_kokkos``'s strict external-reference rule (D-008):
    self-consistency tests never establish physical validity; every subsystem
    must be checked against an independent external code or published reference.

Algorithm:
    Loads JSON and NPZ fixtures under ``tests/fixtures/`` and resolves local
    external binary/cache overrides from ``tests/external_refs.toml`` /
    ``tests/external_refs.local.toml`` / ``SIESTA_KOKKOS_<KEY>`` environment variables.

Invariants:
    - Raises ``FileNotFoundError`` or ``ValueError`` on missing fixtures or missing provenance keys.

SIESTA/AE Mapping:
    Adapts ``jsiesta``'s ``tests/external_refs.toml`` and ``tests/fixtures/`` contract.
"""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    """Return the repository root path.

    Theory:
        Resolves the top-level workspace directory deterministically from module location.

    Algorithm:
        Walks three parent levels above ``python/siesta_kokkos_tools/fixtures.py``.

    Returns:
        Absolute ``Path`` to the repository root.

    Invariants:
        - Contains ``CMakeLists.txt`` and ``tests/fixtures/``.

    SIESTA/AE Mapping:
        Replaces ad-hoc relative path lookups in test runners.
    """
    return Path(__file__).resolve().parent.parent.parent


def load_json_fixture(relative_path: str) -> dict[str, Any]:
    """Load a frozen JSON external-reference fixture and verify provenance fields.

    Theory:
        Every frozen reference artifact must document its generator code, version,
        and physical conventions.

    Algorithm:
        Reads ``tests/fixtures/<relative_path>``, parses JSON, and checks that a
        non-empty ``provenance`` mapping is present.

    Parameters:
        relative_path: Path relative to ``tests/fixtures/``.

    Returns:
        Parsed JSON dictionary.

    Invariants:
        - Requires ``isinstance(data["provenance"], dict)`` and non-empty ``source``.

    SIESTA/AE Mapping:
        Provides deterministic offline reference data for GPU nodes lacking PySCF/QE/SIESTA.
    """
    path = repo_root() / "tests" / "fixtures" / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Missing fixture file: {path}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    prov = data.get("provenance")
    if not isinstance(prov, dict) or not prov.get("source"):
        raise ValueError(f"Fixture {path} is missing required provenance.source metadata.")
    return data


def load_external_refs() -> dict[str, str]:
    """Load machine-local external reference paths from TOML and environment variables.

    Theory:
        Separates portable tests from machine-specific external binaries and caches.

    Algorithm:
        Reads ``tests/external_refs.toml``, overlays ``tests/external_refs.local.toml``
        if present, and overlays ``SIESTA_KOKKOS_<KEY_UPPER>`` environment variables.

    Returns:
        Dictionary mapping reference keys to expanded path strings.

    Invariants:
        - Missing optional files return empty strings rather than failing.

    SIESTA/AE Mapping:
        Direct analogue of ``jsiesta`` ``tests/external_refs.toml`` resolution.
    """
    tests_dir = repo_root() / "tests"
    merged: dict[str, str] = {}
    for fname in ("external_refs.toml", "external_refs.local.toml"):
        fpath = tests_dir / fname
        if fpath.is_file():
            raw = tomllib.loads(fpath.read_text(encoding="utf-8"))
            refs = raw.get("refs", {})
            if isinstance(refs, dict):
                for key, val in refs.items():
                    if isinstance(val, str):
                        merged[key] = os.path.expanduser(val) if val else ""
    for key in list(merged.keys()):
        env_key = f"SIESTA_KOKKOS_{key.upper()}"
        if env_key in os.environ:
            merged[key] = os.path.expanduser(os.environ[env_key])
    return merged
