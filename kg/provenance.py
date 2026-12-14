#!/usr/bin/env python3
"""Source provenance for test reports and Knowledge Graph snapshots (OPEN_ISSUES S-9).

Theory:
    A test result is evidence about the code that produced it. The KG can only say whether its
    results still apply if each report records which sources it was run against. A content
    fingerprint of the sources does that independently of commits: committing or checking out
    unchanged code keeps the results valid (OPEN_ISSUES E8), any edit invalidates them.

Algorithm:
    :func:`source_fingerprint` hashes every source file under :data:`SOURCE_SCOPE`. ``run`` records
    the fingerprint, commit and dirty state before a test command, runs it, and stamps the JUnit
    file it wrote; ``stamp`` stamps an existing report with the current state.

Invariants:
    - The fingerprint depends on file content and path only, not on commit SHA or modification time.
    - ``run`` returns the test command's exit code, so a Makefile still fails on failing tests.

SIESTA/AE Mapping:
    Not applicable (project infrastructure).
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: Paths, relative to the repository root, whose content can change a test result.
SOURCE_SCOPE = (
    "include",
    "src",
    "apps",
    "python",
    "tests",
    "kg",
    "cmake",
    "CMakeLists.txt",
    "CMakePresets.json",
    "pyproject.toml",
)
_SKIP_DIRS = {"__pycache__", "generations", "builds", "current"}
_CPP_SCOPE = ("include", "src", "apps")


def _included(rel: Path) -> bool:
    if rel.suffix == ".pyc" or any(p in _SKIP_DIRS or p.startswith(".") for p in rel.parts):
        return False
    return not any(p.endswith(".egg-info") for p in rel.parts)


def source_files(root: Path) -> dict[str, str]:
    """Return the SHA-256 of every source file that can change a test result.

    Theory:
        The scope is the compiled engine, the Python package, the tests with their fixtures, the KG
        tooling and the build description; documentation and hand-off notes are excluded.

    Algorithm:
        Walks :data:`SOURCE_SCOPE`, skipping caches, hidden entries and KG generations.

    Parameters:
        root: Repository root.

    Returns:
        ``{repository-relative POSIX path: SHA-256}``.

    Invariants:
        - Missing scope entries are ignored, so the function works on partial trees.

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """
    root = Path(root).resolve()
    out: dict[str, str] = {}
    for entry in SOURCE_SCOPE:
        base = root / entry
        paths = [base] if base.is_file() else sorted(base.rglob("*")) if base.is_dir() else []
        for p in paths:
            rel = p.relative_to(root)
            if p.is_file() and _included(rel):
                out[rel.as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def source_fingerprint(root: Path) -> str:
    """Content fingerprint of the sources under :data:`SOURCE_SCOPE`.

    Theory:
        Two trees with the same fingerprint produce the same test results (for the same build).

    Algorithm:
        SHA-256 over the sorted ``path:sha256`` lines of :func:`source_files`.

    Parameters:
        root: Repository root.

    Returns:
        Hex digest.

    Invariants:
        - Independent of commit SHA, file order and modification times.

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """
    files = source_files(root)
    return hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(files.items())).encode()).hexdigest()


def git_state(root: Path) -> dict[str, Any]:
    """Return the HEAD commit and whether the work tree differs from it.

    Theory:
        The commit is a readable label for a fingerprint; ``dirty`` says the label is not exact.

    Algorithm:
        ``git rev-parse HEAD`` and ``git status --porcelain --untracked-files=no``.

    Parameters:
        root: Repository root.

    Returns:
        ``{"commit": str, "dirty": bool}``; ``commit`` is empty outside a git repository.

    Invariants:
        - Never raises when git is missing.

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """

    def git(*args: str) -> str | None:
        try:
            p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
        except OSError:
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    commit = git("rev-parse", "HEAD") or ""
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status)}


def newest_cpp_source_mtime(root: Path) -> float:
    """Modification time of the newest C++ source, for the stale-executable check.

    Theory:
        A test executable older than the C++ sources was built from other code than the fingerprint
        describes.

    Algorithm:
        Maximum ``st_mtime`` over ``.hpp``, ``.h`` and ``.cpp`` files under ``include``, ``src``, ``apps``.

    Parameters:
        root: Repository root.

    Returns:
        Seconds since the epoch, 0 when there are no C++ sources.

    Invariants:
        - Read-only.

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """
    times = [
        p.stat().st_mtime
        for sub in _CPP_SCOPE
        if (Path(root) / sub).is_dir()
        for p in (Path(root) / sub).rglob("*")
        if p.is_file() and p.suffix in (".hpp", ".h", ".cpp")
    ]
    return max(times, default=0.0)


def provenance(root: Path) -> dict[str, str]:
    """Snapshot of the source state, as JUnit property strings.

    Theory:
        What a report needs to say which code it tested.

    Algorithm:
        Combines :func:`source_fingerprint` and :func:`git_state` with a UTC time stamp.

    Parameters:
        root: Repository root.

    Returns:
        ``{"source_fingerprint", "git_commit", "git_dirty", "recorded_at"}``.

    Invariants:
        - All values are strings (JUnit properties).

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """
    g = git_state(root)
    return {
        "source_fingerprint": source_fingerprint(root),
        "git_commit": g["commit"],
        "git_dirty": "true" if g["dirty"] else "false",
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def stamp_junit(path: Path, props: dict[str, str]) -> None:
    """Write provenance properties into every ``testsuite`` of a JUnit file.

    Theory:
        The report then carries its own revision into the KG (OPEN_ISSUES S-9).

    Algorithm:
        Parses the XML, replaces same-named ``property`` elements under each ``testsuite``'s
        ``properties`` (created when absent) and writes the file back.

    Parameters:
        path: JUnit XML file (pytest or Catch2).
        props: Property names and string values.

    Invariants:
        - Test cases and other properties are left unchanged; stamping twice keeps one value per name.

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """
    tree = ET.parse(path)
    top = tree.getroot()
    suites = [top] if top.tag == "testsuite" else list(top.iter("testsuite"))
    for ts in suites:
        holder = ts.find("properties")
        if holder is None:
            holder = ET.Element("properties")
            ts.insert(0, holder)
        for old in [p for p in holder.findall("property") if p.get("name") in props]:
            holder.remove(old)
        for name, value in props.items():
            ET.SubElement(holder, "property", {"name": name, "value": value})
    tree.write(path, encoding="utf-8", xml_declaration=True)


def run_and_stamp(root: Path, junit: Path, cmd: list[str]) -> int:
    """Run a test command and stamp the JUnit file it writes with the sources it ran against.

    Theory:
        The fingerprint is taken before the run, so edits made while the tests run are detected
        (``source_changed_during_run``) instead of silently attributed to the report.

    Algorithm:
        :func:`provenance` before; run ``cmd``; fingerprint after; when ``cmd[0]`` is an existing file
        (a test executable), compare its time with :func:`newest_cpp_source_mtime`; stamp ``junit``.

    Parameters:
        root: Repository root.
        junit: The JUnit file ``cmd`` writes.
        cmd: Test command.

    Returns:
        The exit code of ``cmd``.

    Invariants:
        - A missing JUnit file (the command crashed before writing it) is reported, not created.

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """
    props = provenance(root)
    code = subprocess.run(cmd, check=False).returncode
    props["source_changed_during_run"] = "true" if source_fingerprint(root) != props["source_fingerprint"] else "false"
    exe = Path(cmd[0])
    if exe.is_file() and exe.suffix not in (".py",) and "python" not in exe.name:
        older = exe.stat().st_mtime < newest_cpp_source_mtime(root)
        props["executable_older_than_sources"] = "true" if older else "false"
    props["command"] = " ".join(cmd)
    if junit.is_file():
        stamp_junit(junit, props)
    else:
        print(f"provenance: {junit} was not written; nothing stamped", file=sys.stderr)
    return code


def main(argv: list[str] | None = None) -> int:
    """Command line: ``run --junit F -- cmd ...``, ``stamp F ...`` or ``show``.

    Theory:
        Entry point for the Makefile ``test`` targets.

    Algorithm:
        Dispatches to :func:`run_and_stamp`, :func:`stamp_junit` or prints :func:`provenance`.

    Parameters:
        argv: Arguments without the program name (default ``sys.argv[1:]``).

    Returns:
        Process exit code.

    Invariants:
        - ``stamp`` asserts that the current tree produced the report; use it only right after a run.

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run", help="run a test command and stamp its JUnit file")
    r.add_argument("--junit", type=Path, required=True)
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("stamp", help="stamp existing JUnit files with the current source state")
    s.add_argument("files", type=Path, nargs="+")
    sub.add_parser("show", help="print the current source state")
    args = p.parse_args(argv)
    if args.action == "run":
        cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        if not cmd:
            p.error("run needs a command after --")
        return run_and_stamp(args.repo_root, args.junit, cmd)
    if args.action == "stamp":
        props = provenance(args.repo_root)
        for f in args.files:
            stamp_junit(f, props)
        return 0
    for k, v in provenance(args.repo_root).items():
        print(f"{k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
