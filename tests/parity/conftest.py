"""Pytest configuration and ``--require-refs`` option for ``siesta_kokkos`` parity tests."""

from __future__ import annotations

from collections.abc import Generator

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register ``--require-refs`` CLI option to make missing external references fatal."""
    parser.addoption(
        "--require-refs",
        action="store_true",
        default=False,
        help="Fail instead of skipping when external reference binaries/caches are missing.",
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Generator[None, None, None]:
    """Under ``--require-refs`` a skipped test (engine or reference missing) is reported as a failure."""
    outcome = yield
    report = outcome.get_result()
    if report.skipped and item.config.getoption("--require-refs") and not hasattr(report, "wasxfail"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        report.outcome = "failed"
        report.longrepr = f"--require-refs: skipped test treated as a failure ({reason})"
