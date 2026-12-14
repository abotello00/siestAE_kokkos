"""Knowledge-graph freshness at entry (OPEN_ISSUES S-9).

Theory:
    The KG's verification states are evidence about the sources the tests ran against. Each case
    below changes one thing (a source file, a new test, the report's revision) and checks that the
    freshness block reports exactly that.

Algorithm:
    Builds a KG over a small synthetic repository in ``tmp_path`` with a stamped JUnit report, then
    edits the tree and queries :class:`kg.server_mcp.ProgressiveKG`.

Invariants:
    - Never touches the real repository or its ``kg/current``.

SIESTA/AE Mapping:
    Not applicable (project infrastructure).
"""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from kg.build_kg import build_kg
from kg.provenance import provenance, run_and_stamp, source_fingerprint, stamp_junit
from kg.server_mcp import ProgressiveKG, startup_instructions

_JUNIT = (
    '<?xml version="1.0"?><testsuites><testsuite name="pytest">'
    '<testcase classname="tests.parity.test_a" name="test_a" time="0.1"/></testsuite></testsuites>'
)


def _repo(root: Path) -> Path:
    for rel, text in {
        "include/a.hpp": "/// @brief A.\nstruct A {};\n",
        "src/a.cpp": "int f() { return 1; }\n",
        "python/siesta_kokkos/__init__.py": '"""Pkg."""\n',
        "tests/parity/test_a.py": "def test_a():\n    assert True\n",
        "reports/pytest.junit.xml": _JUNIT,
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def _kg(root: Path, *, stamp: dict[str, str] | None = None, stamped: bool = True) -> ProgressiveKG:
    if stamped:
        stamp_junit(root / "reports" / "pytest.junit.xml", stamp or provenance(root))
    return ProgressiveKG(build_kg(root))


def _props(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p in ET.parse(path).getroot().iter("property"):
        out.setdefault(p.get("name", ""), []).append(p.get("value", ""))
    return out


def test_fresh_snapshot_reports_current(tmp_path: Path) -> None:
    """A KG built right after a stamped run is current, and says so at entry and in each result."""
    root = _repo(tmp_path)
    kg = _kg(root)
    f = kg.freshness()
    assert f["sources"]["up_to_date"] and not f["results"]["stale"], f
    assert f["refresh"] == []
    assert f["indexed"]["source_fingerprint"] == f["current"]["source_fingerprint"] == source_fingerprint(root)
    assert kg.resume_session_context()["freshness"] == f
    assert kg.trace_physics_lineage("A")["freshness"] == f
    assert "Test results current" in startup_instructions(kg.db_path)
    # Touching a file (new mtime, same content) changes nothing (E8).
    os.utime(root / "src" / "a.cpp", (1.0e9, 1.0e9))
    assert not kg.freshness()["results"]["stale"]


def test_modified_source_file(tmp_path: Path) -> None:
    """Editing a source after the run marks the index and the results stale, and names the file."""
    root = _repo(tmp_path)
    kg = _kg(root)
    (root / "src" / "a.cpp").write_text("int f() { return 2; }\n")
    st = kg.check_staleness()
    assert st["stale_files"] == ["src/a.cpp"] and st["untracked_files"] == []
    f = st["freshness"]
    assert f["sources"] == {"up_to_date": False, "changed": 1, "new": 0, "removed": 0}
    assert any("sources changed since the tests ran" in r for r in f["results"]["reasons"])
    assert f["refresh"] == ["make kg", "make test kg-results"]
    assert kg.trace_physics_lineage("A")["freshness"]["results"]["stale"]


def test_newly_added_test(tmp_path: Path) -> None:
    """A test file added after the build is reported as new, and the results no longer cover it."""
    root = _repo(tmp_path)
    kg = _kg(root)
    (root / "tests" / "parity" / "test_b.py").write_text("def test_b():\n    assert True\n")
    st = kg.check_staleness()
    assert st["untracked_files"] == ["tests/parity/test_b.py"] and st["stale_files"] == []
    assert st["freshness"]["sources"]["new"] == 1
    assert st["results_stale"]["stale"]


def test_mismatched_report_revision(tmp_path: Path) -> None:
    """A report from other sources than the index is stale even when the index itself is current."""
    root = _repo(tmp_path)
    other = {**provenance(root), "source_fingerprint": "0" * 64, "git_commit": "deadbeef" * 5}
    kg = _kg(root, stamp=other)
    f = kg.freshness()
    assert f["sources"]["up_to_date"]
    assert any("deadbeef" in r and "different sources" in r for r in f["results"]["reasons"]), f
    assert f["refresh"] == ["make test kg-results"]


def test_unstamped_report_is_unknown(tmp_path: Path) -> None:
    """A report without provenance (made outside make test) cannot vouch for any revision."""
    root = _repo(tmp_path)
    f = _kg(root, stamped=False).freshness()
    assert f["results"]["stale"]
    assert f["results"]["reasons"] == ["local: report has no source fingerprint, revision unknown"]


def test_run_and_stamp(tmp_path: Path) -> None:
    """The wrapper keeps the exit code, stamps once per name, and notices edits made during the run."""
    root = _repo(tmp_path)
    junit = root / "reports" / "pytest.junit.xml"
    fp = source_fingerprint(root)
    write = f"open({str(junit)!r}, 'w').write({_JUNIT!r}); raise SystemExit(3)"
    assert run_and_stamp(root, junit, [sys.executable, "-c", write]) == 3
    assert run_and_stamp(root, junit, [sys.executable, "-c", "pass"]) == 0  # restamp the same file
    props = _props(junit)
    assert props["source_fingerprint"] == [fp]
    assert props["source_changed_during_run"] == ["false"]
    assert "executable_older_than_sources" not in props  # the interpreter is not a test executable
    edit = f"open({str(root / 'src' / 'a.cpp')!r}, 'a').write('// edited\\n')"
    run_and_stamp(root, junit, [sys.executable, "-c", edit])
    assert _props(junit)["source_changed_during_run"] == ["true"]
    assert _props(junit)["source_fingerprint"] == [fp]  # the state before the run
