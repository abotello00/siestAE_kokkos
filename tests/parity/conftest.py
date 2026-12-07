"""Pytest configuration and ``--require-refs`` option for ``siesta_kokkos`` parity tests."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register ``--require-refs`` CLI option to make missing external references fatal."""
    parser.addoption(
        "--require-refs",
        action="store_true",
        default=False,
        help="Fail instead of skipping when external reference binaries/caches are missing.",
    )
