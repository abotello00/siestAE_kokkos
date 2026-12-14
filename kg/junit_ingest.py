"""Ingest pytest and Catch2 CTest JUnit XML into per-suite verification status.

Theory:
    Maps executed test cases from both C++ Catch2 suites (``reports/ctest_*.junit.xml``)
    and Python pytest parity suites (``reports/pytest.junit.xml``) to ``ValidationNode``
    verification statuses in the Knowledge Graph.

Algorithm:
    Parses standard JUnit XML (``testsuite`` / ``testcase`` elements), extracts
    ``resid:`` / ``tol:`` properties when present, and aggregates per-suite status
    (``pass | fail | partial | skip | never-run``).

Invariants:
    - Worst-case status ordering (``error < fail < skip < pass``) across platforms.
    - Never marks a suite ``pass`` if any test failed or errored.

SIESTA/AE Mapping:
    Extends ``jsiesta/kg/junit_ingest.py`` to support Catch2 C++ JUnit XML alongside pytest.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

_SEVERITY = {"error": 0, "fail": 1, "skip": 2, "pass": 3}
#: Suite properties written by ``kg/provenance.py`` (OPEN_ISSUES S-9).
PROVENANCE_KEYS = (
    "source_fingerprint",
    "git_dirty",
    "recorded_at",
    "source_changed_during_run",
    "executable_older_than_sources",
    "command",
)


@dataclass
class TestResult:
    """One executed testcase from a pytest or Catch2 JUnit XML file.

    Theory:
        Captures test identity, pass/fail/skip outcome, runtime, platform label,
        and recorded numerical residuals/tolerances.

    Algorithm:
        Populated by :func:`parse_junit` and consumed by :func:`suite_summary`.

    Invariants:
        - ``status`` is one of ``{"pass", "fail", "error", "skip"}``.

    SIESTA/AE Mapping:
        Direct analogue of ``jsiesta.kg.junit_ingest.TestResult``.
    """

    __test__ = False

    suite: str
    kind: str  # "pytest" or "ctest"
    name: str
    status: str
    time_s: float
    message: str
    platform: str
    properties: dict[str, str] = field(default_factory=dict)

    def residuals(self) -> dict[str, dict[str, float]]:
        """Return ``{key: {"resid": r, "tol": t}}`` from ``resid:``/``tol:`` properties.

        Theory:
            Preserves quantitative numerical accuracy evidence inside the Knowledge Graph.

        Algorithm:
            Parses float-valued properties prefixed with ``resid:`` or ``tol:``.

        Returns:
            Dictionary mapping residual metric keys to ``{"resid": ..., "tol": ...}``.

        Invariants:
            - Non-numeric property values are ignored safely.

        SIESTA/AE Mapping:
            Supports external-reference residual tracking from ``tests/parity/``.
        """
        out: dict[str, dict[str, float]] = {}
        for prop, value in self.properties.items():
            for tag, label in (("resid:", "resid"), ("tol:", "tol")):
                if prop.startswith(tag):
                    try:
                        out.setdefault(prop[len(tag) :], {})[label] = float(value)
                    except ValueError:
                        pass
        return out


@dataclass
class JunitRun:
    """Parsed content and provenance of one JUnit XML file.

    Theory:
        Binds test execution results to platform, git commit SHA, and file mtime
        for staleness detection.

    Algorithm:
        Created by :func:`parse_junit`.

    Invariants:
        - ``mtime`` is the filesystem modification timestamp of ``path``.
        - ``provenance`` holds the stamp written by ``kg/provenance.py`` (``source_fingerprint``,
          ``git_dirty``, ``recorded_at``, ``source_changed_during_run``, ``executable_older_than_sources``,
          ``command``); empty for an unstamped report (OPEN_ISSUES S-9).

    SIESTA/AE Mapping:
        Direct analogue of ``jsiesta.kg.junit_ingest.JunitRun``.
    """

    path: str
    platform: str
    git_commit: str
    mtime: float
    results: list[TestResult]
    provenance: dict[str, str] = field(default_factory=dict)


def suite_of(classname: str) -> str | None:
    """Return the pytest module stem (``test_foo``) from a JUnit ``classname``, or ``None``.

    Theory:
        Maps dotted Python classnames (e.g. ``tests.parity.test_phase0_scaffold``)
        to their test module stem.

    Algorithm:
        Splits ``classname`` on ``.`` and returns the first component starting with ``test_``.

    Parameters:
        classname: JUnit ``classname`` attribute.

    Returns:
        Module stem string or ``None`` if not a pytest module classname.

    Invariants:
        - Returns ``None`` for Catch2 C++ testcases so they route to CTest suite grouping.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.junit_ingest.suite_of``.
    """
    for part in classname.split("."):
        if part.startswith("test_"):
            return part
    return None


def parse_junit(path: Path, platform: str = "local") -> JunitRun:
    """Parse a pytest or Catch2 JUnit XML file.

    Theory:
        Unifies Python and C++ test reports under a single ``TestResult`` model.

    Algorithm:
        Walks ``testsuite`` and ``testcase`` nodes, classifying pytest suites via
        :func:`suite_of` and Catch2 suites via the enclosing ``testsuite`` name.

    Parameters:
        path: Path to the JUnit XML file.
        platform: Platform/backend identifier (e.g., ``cpu-serial``, ``cpu-openmp``, ``local``).

    Returns:
        Populated :class:`JunitRun`.

    Invariants:
        - Preserves ``resid:``/``tol:`` properties on every testcase.

    SIESTA/AE Mapping:
        Extends ``jsiesta.kg.junit_ingest.parse_junit`` with Catch2 XML support.
    """
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    suite_props: dict[str, str] = {}
    for ts in suites:
        for prop in ts.findall("properties/property"):
            suite_props[prop.get("name", "")] = prop.get("value", "")

    results: list[TestResult] = []
    for ts in suites:
        ts_name = ts.get("name", "") or path.stem
        for tc in ts.findall("testcase"):
            classname = tc.get("classname", "")
            py_stem = suite_of(classname)
            if py_stem is not None:
                kind = "pytest"
                suite_name = py_stem
            else:
                kind = "ctest"
                suite_name = ts_name
            status, message = "pass", ""
            for tag, label in (("error", "error"), ("failure", "fail"), ("skipped", "skip")):
                el = tc.find(tag)
                if el is not None:
                    status = label
                    message = (el.get("message") or el.text or "").strip()[:500]
                    break
            props = {p.get("name", ""): p.get("value", "") for p in tc.findall("properties/property")}
            results.append(
                TestResult(
                    suite=suite_name,
                    kind=kind,
                    name=tc.get("name", ""),
                    status=status,
                    time_s=float(tc.get("time", "0") or 0.0),
                    message=message,
                    platform=platform,
                    properties=props,
                )
            )
    return JunitRun(
        path=str(path),
        platform=suite_props.get("platform", platform),
        git_commit=suite_props.get("git_commit", ""),
        mtime=path.stat().st_mtime,
        results=results,
        provenance={k: suite_props[k] for k in PROVENANCE_KEYS if k in suite_props},
    )


def aggregate_status(statuses: list[str]) -> str:
    """Collapse a list of test statuses into a single suite status.

    Theory:
        Implements conservative worst-case aggregation across test cases and platforms.

    Algorithm:
        Returns ``never-run`` if empty, ``fail`` if any error/fail, ``skip`` if all skipped,
        ``partial`` if mixed pass/skip, and ``pass`` if all pass.

    Parameters:
        statuses: List of per-testcase status strings.

    Returns:
        Aggregated suite status string.

    Invariants:
        - Output is one of ``{"never-run", "fail", "skip", "partial", "pass"}``.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.junit_ingest.aggregate_status``.
    """
    if not statuses:
        return "never-run"
    if any(s in ("fail", "error") for s in statuses):
        return "fail"
    if all(s == "skip" for s in statuses):
        return "skip"
    if any(s == "skip" for s in statuses):
        return "partial"
    return "pass"


def suite_summary(results: list[TestResult]) -> dict[tuple[str, str], dict[str, object]]:
    """Group results by ``(kind, suite)`` with overall counts and per-platform status.

    Theory:
        Distinguishes Python ``pytest`` suites and C++ ``ctest`` suites cleanly even across
        multiple Kokkos execution backends.

    Algorithm:
        Buckets ``TestResult`` entries by ``(r.kind, r.suite)`` and applies :func:`aggregate_status`.

    Parameters:
        results: List of parsed :class:`TestResult` records.

    Returns:
        Mapping ``(kind, suite) -> {"status", "counts", "by_platform"}``.

    Invariants:
        - Counts sum to the total number of test cases in each suite.

    SIESTA/AE Mapping:
        Extends ``jsiesta.kg.junit_ingest.suite_summary`` to multi-backend Catch2 + pytest suites.
    """
    by_suite: dict[tuple[str, str], list[TestResult]] = {}
    for r in results:
        by_suite.setdefault((r.kind, r.suite), []).append(r)
    out: dict[tuple[str, str], dict[str, object]] = {}
    for key, rs in by_suite.items():
        platforms = sorted({r.platform for r in rs})
        counts = {s: sum(1 for r in rs if r.status == s) for s in _SEVERITY}
        out[key] = {
            "status": aggregate_status([r.status for r in rs]),
            "counts": counts,
            "by_platform": {
                p: aggregate_status([r.status for r in rs if r.platform == p]) for p in platforms
            },
        }
    return out
