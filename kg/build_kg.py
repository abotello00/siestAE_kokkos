#!/usr/bin/env python3
"""Deterministic schema-v2 progressive Knowledge Graph builder for ``siesta_kokkos``.

Theory:
    Constructs a unified, revision-bound graph linking:
    - ``TheoryNode`` (``docs/theory/*.md``)
    - ``CodeEntity`` (Doxygen XML over ``include/``, ``src/``, ``apps/`` + Python ``ast``
      over ``python/siesta_kokkos/``, ``python/siesta_kokkos_tools/`` and ``kg/``)
    - ``LegacySIESTANode`` (optional SIESTA ``docs.db`` cross-references)
    - ``ValidationNode`` (Catch2 CTest suites + pytest parity suites + JUnit XML results)
    - ``DecisionAndTaskNode`` (``MEMORY.md``, ``logs/DECISIONS.md``, ``logs/WORK_LOG.md``)

Algorithm:
    1. Parse Python modules via ``ast`` and C++20/Kokkos entities from Doxygen XML.
    2. Parse theory derivations, live memory, decisions, and work logs.
    3. Ingest Catch2 and pytest JUnit XML reports into ``ValidationNode`` records.
    4. Emit SQLite/FTS5 database, JSON export, and Mermaid diagrams into a staging dir.
    5. Verify SQLite integrity and atomically swap the ``kg/current`` symlink.

Invariants:
    - Previous valid ``kg/current`` is preserved if any build step fails.
    - Every ``CodeEntity`` carries exact file path, SHA256 digest, and line span.

SIESTA/AE Mapping:
    Adapts ``jsiesta/kg/build_kg.py`` for a C++20 + Kokkos all-electron engine.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kg import SCHEMA_VERSION
from kg.junit_ingest import JunitRun, TestResult, aggregate_status, parse_junit, suite_summary
from kg.provenance import source_fingerprint

REQUIRED_SECTIONS = ("Theory", "Algorithm", "Invariants", "SIESTA/AE Mapping")

THEORY_MAP: dict[str, tuple[str, ...]] = {
    "siesta_kokkos::core": ("theory.units_and_geometry",),
    "siesta_kokkos::io": ("theory.units_and_geometry",),
    "siesta_kokkos::species": ("theory.ae_nao_and_zora",),
    "siesta_kokkos::symmetry": ("theory.native_symmetry",),
    "siesta_kokkos::grid": ("theory.becke_grid_and_batching",),
    "siesta_kokkos::hartree": ("theory.multipole_hartree_and_ewald",),
    "siesta_kokkos::xc": ("theory.xc_and_dispersion",),
    "siesta_kokkos::scf": ("theory.adaptive_scf_and_dm_out",),
    "siesta_kokkos::observables": ("theory.variational_forces_and_stress",),
    "siesta_kokkos_tools": ("theory.units_and_geometry",),
    "siesta_kokkos": ("theory.units_and_geometry",),
    "kg": ("theory.units_and_geometry",),
}


def digest(path: Path) -> str:
    """Compute SHA256 hex digest of a file.

    Theory:
        Provides content-addressed provenance for every tracked source, theory, and test file.

    Algorithm:
        Reads raw file bytes and computes ``hashlib.sha256(...).hexdigest()``.

    Parameters:
        path: File path to hash.

    Returns:
        Lowercase 64-character hexadecimal SHA256 string.

    Invariants:
        - Deterministic for identical file contents.

    SIESTA/AE Mapping:
        Matches ``jsiesta.knowledge.digest``.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_results_relevant(rel_path: str) -> bool:
    """Whether a tracked file can change test results (OPEN_ISSUES E8).

    Theory:
        Hand-off documents (``MEMORY.md``, ``logs/*.md``) and generated reports do not affect results.

    Algorithm:
        Path-prefix test.

    Parameters:
        rel_path: Repository-relative POSIX path.

    Returns:
        False for hand-off documents and ``reports/``.

    Invariants:
        - Pure function of the path.

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """
    handoff = rel_path == "MEMORY.md" or (rel_path.startswith("logs/") and rel_path.endswith(".md"))
    return not handoff and not rel_path.startswith("reports/")


def code_fingerprint(hashes: dict[str, str]) -> str:
    """Content fingerprint of the result-relevant tracked files (OPEN_ISSUES E8).

    Theory:
        Test results stay valid while the code that produced them is unchanged; a commit or a checkout
        changes the commit SHA and file times but not the content.

    Algorithm:
        SHA-256 over the sorted ``path:sha256`` lines of the files selected by :func:`is_results_relevant`.

    Parameters:
        hashes: ``{repository-relative path: file SHA-256}``.

    Returns:
        Hex digest.

    Invariants:
        - Independent of dictionary order, commit SHA and file modification times.

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """
    lines = "".join(f"{k}:{v}\n" for k, v in sorted(hashes.items()) if is_results_relevant(k))
    return hashlib.sha256(lines.encode()).hexdigest()


def git_identity(root: Path) -> dict[str, str | None]:
    """Return current git HEAD commit SHA and porcelain dirty status.

    Theory:
        Binds KG snapshots and JUnit test results to repository revision state.

    Algorithm:
        Invokes ``git -C <root> rev-parse HEAD`` and ``git status --porcelain``.

    Parameters:
        root: Repository root directory.

    Returns:
        Dictionary with ``commit`` and ``dirty_status`` keys.

    Invariants:
        - Returns ``None`` values gracefully if no commits exist yet.

    SIESTA/AE Mapping:
        Matches ``jsiesta.knowledge.git_identity``.
    """

    def _git(*args: str) -> str | None:
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty_status": _git("status", "--porcelain", "--untracked-files=normal"),
    }


def _parse_docstring_sections(doc: str | None) -> dict[str, str]:
    if not doc:
        return {}
    sections: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    known = {"Theory", "Algorithm", "Parameters", "Returns", "Invariants", "SIESTA/AE Mapping"}
    for line in doc.splitlines():
        stripped = line.strip()
        matched: str | None = None
        rest = ""
        for sec in known:
            if stripped == f"{sec}:" or stripped.startswith(f"{sec}: "):
                matched = sec
                rest = stripped[len(sec) + 1 :].strip()
                break
        if matched is not None:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = matched
            buf = [rest] if rest else []
        elif current is not None:
            buf.append(stripped)
    if current is not None:
        sections[current] = "\n".join(buf).strip()
    return sections


def _doxygen_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return " ".join("".join(elem.itertext()).split())


def _extract_siesta_tokens(mapping_text: str) -> list[str]:
    tokens = re.findall(r"`{1,2}([A-Za-z0-9_./]+)`{1,2}", mapping_text)
    cleaned: list[str] = []
    for tok in tokens:
        base = Path(tok).stem
        if base and base not in cleaned:
            cleaned.append(base)
    return cleaned


def extract_python_entities(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Deterministically extract ``CodeEntity`` nodes from Python tooling and KG via ``ast``.

    Theory:
        Inspects the Python AST so symbol spans, signatures, and multi-layer
        docstring contracts are exact without fragile regex heuristics.

    Algorithm:
        Walks ``.py`` files under ``python/siesta_kokkos/``, ``python/siesta_kokkos_tools/`` and ``kg/``,
        computing SHA256 digests and emitting module, class, and function entities.

    Parameters:
        repo_root: Workspace root directory.

    Returns:
        Tuple of ``(entities_list, file_hashes_dict)``.

    Invariants:
        - Every entity includes valid ``file``, ``sha256``, ``line_start``, ``line_end``.

    SIESTA/AE Mapping:
        Adapts ``jsiesta.kg.build_kg.extract_python_entities`` for ``python/`` and ``kg/``.
    """
    entities: list[dict[str, Any]] = []
    file_hashes: dict[str, str] = {}
    roots = [
        (repo_root / "python" / "siesta_kokkos_tools", repo_root / "python"),
        (repo_root / "python" / "siesta_kokkos", repo_root / "python"),
        (repo_root / "kg", repo_root),
    ]
    for pkg_dir, mod_base in roots:
        if not pkg_dir.is_dir():
            continue
        for py_path in sorted(pkg_dir.rglob("*.py")):
            rel = py_path.relative_to(repo_root).as_posix()
            sha = digest(py_path)
            file_hashes[rel] = sha
            source = py_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel)
            lines = source.splitlines()
            mod_parts = list(py_path.relative_to(mod_base).with_suffix("").parts)
            if mod_parts[-1] == "__init__":
                mod_parts = mod_parts[:-1]
            mod_name = ".".join(mod_parts)
            mod_doc = ast.get_docstring(tree) or ""
            mod_sec = _parse_docstring_sections(mod_doc)
            mod_id = f"py:{mod_name}"
            entities.append(
                {
                    "id": mod_id,
                    "kind": "module",
                    "name": mod_parts[-1],
                    "qualname": mod_name,
                    "parent_id": f"py:{'.'.join(mod_parts[:-1])}" if len(mod_parts) > 1 else "",
                    "language": "python",
                    "file": rel,
                    "sha256": sha,
                    "line_start": 1,
                    "line_end": max(1, len(lines)),
                    "signature": f"module {mod_name}",
                    "docstring": mod_doc,
                    "sections_json": json.dumps(mod_sec, sort_keys=True),
                    "is_public": True,
                    "has_required_docs": all(s in mod_sec for s in REQUIRED_SECTIONS),
                }
            )
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name.startswith("_"):
                        continue
                    doc = ast.get_docstring(node) or ""
                    sec = _parse_docstring_sections(doc)
                    kind = "class" if isinstance(node, ast.ClassDef) else "function"
                    qual = f"{mod_name}.{node.name}"
                    entities.append(
                        {
                            "id": f"py:{qual}",
                            "kind": kind,
                            "name": node.name,
                            "qualname": qual,
                            "parent_id": mod_id,
                            "language": "python",
                            "file": rel,
                            "sha256": sha,
                            "line_start": int(node.lineno),
                            "line_end": int(getattr(node, "end_lineno", node.lineno) or node.lineno),
                            "signature": f"{kind} {node.name}",
                            "docstring": doc,
                            "sections_json": json.dumps(sec, sort_keys=True),
                            "is_public": True,
                            "has_required_docs": all(s in sec for s in REQUIRED_SECTIONS),
                        }
                    )
    return entities, file_hashes


def extract_cpp_entities(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Extract C++20/Kokkos ``CodeEntity`` nodes from Doxygen XML in ``docs/_doxygen/xml``.

    Theory:
        Captures compiled C++20 namespaces, structs, classes, concepts, and functions
        with exact header/source line locations and Doxygen ``@par`` sections.

    Algorithm:
        Hashes all ``.hpp``, ``.h``, and ``.cpp`` files under ``include/``, ``src/``, and
        ``apps/``, then reads Doxygen XML compounds and members.

    Parameters:
        repo_root: Workspace root directory.

    Returns:
        Tuple of ``(entities_list, file_hashes_dict)``.

    Invariants:
        - File paths are normalized relative to ``repo_root``.

    SIESTA/AE Mapping:
        Adapts ``jsiesta.kg.build_kg.extract_cpp_entities`` for the C++20 + Kokkos tree.
    """
    entities: list[dict[str, Any]] = []
    file_hashes: dict[str, str] = {}
    for sub in ("include", "src", "apps"):
        sub_dir = repo_root / sub
        if sub_dir.is_dir():
            for src in sorted(sub_dir.rglob("*")):
                if src.is_file() and src.suffix in (".hpp", ".h", ".cpp"):
                    file_hashes[src.relative_to(repo_root).as_posix()] = digest(src)

    xml_dir = repo_root / "docs" / "_doxygen" / "xml"
    if not xml_dir.is_dir():
        return entities, file_hashes

    seen_ids: set[str] = set()
    for xml_file in sorted(xml_dir.glob("*.xml")):
        if xml_file.name in ("index.xml", "Doxyfile.xml"):
            continue
        root = ET.parse(xml_file).getroot()
        for comp in root.iter("compounddef"):
            kind = comp.get("kind", "")
            if kind in ("dir", "page", "group"):
                continue
            cname = comp.findtext("compoundname", "")
            if cname == "std" or cname.startswith("@") or "::@" in cname:
                continue
            loc = comp.find("location")
            raw_file = loc.get("file", "") if loc is not None else ""
            rel_file = ""
            if raw_file:
                p = Path(raw_file)
                resolved = p.resolve() if p.is_absolute() else (repo_root / p).resolve()
                if resolved.is_relative_to(repo_root):
                    rel_file = resolved.relative_to(repo_root).as_posix()
            if rel_file and rel_file not in file_hashes and (repo_root / rel_file).is_file():
                file_hashes[rel_file] = digest(repo_root / rel_file)

            brief = _doxygen_text(comp.find("briefdescription"))
            detail = _doxygen_text(comp.find("detaileddescription"))
            doc_combined = f"{brief}\n{detail}".strip()
            comp_id = f"cpp:{comp.get('id', cname)}"
            is_header_or_class = kind in ("struct", "class", "file")
            has_docs = (
                True
                if not is_header_or_class or rel_file.startswith("src/") or rel_file.startswith("apps/")
                else all(s in doc_combined for s in ("Theory", "Algorithm", "Invariants", "SIESTA/AE Mapping"))
            )
            if comp_id not in seen_ids and rel_file:
                seen_ids.add(comp_id)
                entities.append(
                    {
                        "id": comp_id,
                        "kind": f"cpp_{kind}",
                        "name": cname.split("::")[-1],
                        "qualname": cname,
                        "parent_id": "",
                        "language": "cpp",
                        "file": rel_file,
                        "sha256": file_hashes.get(rel_file, ""),
                        "line_start": int(loc.get("line", 1) or 1) if loc is not None else 1,
                        "line_end": int((loc.get("bodyend", 0) or loc.get("line", 1) or 1) if loc is not None else 1),
                        "signature": f"{kind} {cname}",
                        "docstring": doc_combined,
                        "sections_json": json.dumps({"brief": brief, "detail": detail}, sort_keys=True),
                        "is_public": True,
                        "has_required_docs": has_docs,
                    }
                )

            for mem in comp.iter("memberdef"):
                mkind = mem.get("kind", "")
                if mkind in ("define", "typedef"):
                    continue
                mname = mem.findtext("name", "")
                args_str = mem.findtext("argsstring", "") or ""
                if not mname or mname.startswith("_") or mname.startswith("~") or "=delete" in args_str:
                    continue
                mloc = mem.find("location")
                mfile_raw = (mloc.get("bodyfile") or mloc.get("file", "")) if mloc is not None else ""
                mfile = rel_file
                if mfile_raw:
                    mp = Path(mfile_raw)
                    mres = mp.resolve() if mp.is_absolute() else (repo_root / mp).resolve()
                    if mres.is_relative_to(repo_root):
                        mfile = mres.relative_to(repo_root).as_posix()
                mbrief = _doxygen_text(mem.find("briefdescription"))
                mdetail = _doxygen_text(mem.find("detaileddescription"))
                mdoc = f"{mbrief}\n{mdetail}".strip()
                qual = mem.findtext("qualifiedname", "") or f"{cname}::{mname}"
                sig = (mem.findtext("definition", "") or qual) + (mem.findtext("argsstring", "") or "")
                mid = f"cpp:{mem.get('id', qual)}"
                if mid in seen_ids:
                    continue
                seen_ids.add(mid)
                dedup_key = f"cpp_member:{mkind}:{qual}"
                existing_idx = next(
                    (i for i, e in enumerate(entities) if e.get("_dedup_key") == dedup_key),
                    None,
                )
                is_pub = mem.get("prot", "public") == "public"
                # Public free functions and non-trivial methods require brief; top-level functions require full sections
                mem_has_docs = bool(mbrief)
                entry: dict[str, Any] = {
                    "_dedup_key": dedup_key,
                    "id": mid,
                    "kind": f"cpp_{mkind}",
                    "name": mname,
                    "qualname": qual,
                    "parent_id": comp_id,
                    "language": "cpp",
                    "file": mfile,
                    "sha256": file_hashes.get(mfile, ""),
                    "line_start": int(mloc.get("line", 1) or 1) if mloc is not None else 1,
                    "line_end": int((mloc.get("bodyend", 0) or mloc.get("line", 1) or 1) if mloc is not None else 1),
                    "signature": sig.strip(),
                    "docstring": mdoc,
                    "sections_json": json.dumps({"brief": mbrief, "detail": mdetail}, sort_keys=True),
                    "is_public": is_pub,
                    "has_required_docs": mem_has_docs,
                }
                if existing_idx is not None:
                    if len(str(entry["docstring"])) > len(str(entities[existing_idx]["docstring"])):
                        entities[existing_idx] = entry
                else:
                    entities.append(entry)
    for ent in entities:
        ent.pop("_dedup_key", None)
    return entities, file_hashes


def extract_theory_nodes(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Extract ``TheoryNode`` definitions from ``docs/theory/*.md``.

    Theory:
        Indexes mathematical derivations, unit conventions, and physical equations
        as first-class graph nodes.

    Algorithm:
        Scans Markdown files under ``docs/theory/`` for ``## TheoryNode: <id>`` headings.

    Parameters:
        repo_root: Workspace root directory.

    Returns:
        Tuple of ``(theory_nodes, file_hashes)``.

    Invariants:
        - Node IDs are globally unique across ``docs/theory/``.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.build_kg.extract_theory_nodes``.
    """
    theory_dir = repo_root / "docs" / "theory"
    nodes: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    if not theory_dir.is_dir():
        return nodes, hashes

    for md in sorted(theory_dir.glob("*.md")):
        rel = md.relative_to(repo_root).as_posix()
        sha = digest(md)
        hashes[rel] = sha
        lines = md.read_text(encoding="utf-8").splitlines()
        doc_title = lines[0].lstrip("# ").strip() if lines else md.stem
        current_id: str | None = None
        start_line = 1
        buf: list[str] = []
        for idx, line in enumerate(lines, start=1):
            m = re.match(r"^##\s+TheoryNode:\s*(\S+)\s*$", line)
            if m:
                if current_id is not None:
                    nodes.append(
                        {
                            "id": current_id,
                            "title": doc_title,
                            "file": rel,
                            "sha256": sha,
                            "line_start": start_line,
                            "line_end": idx - 1,
                            "summary": "\n".join(buf).strip(),
                        }
                    )
                current_id = m.group(1)
                start_line = idx
                buf = []
            elif current_id is not None:
                buf.append(line)
        if current_id is not None:
            nodes.append(
                {
                    "id": current_id,
                    "title": doc_title,
                    "file": rel,
                    "sha256": sha,
                    "line_start": start_line,
                    "line_end": len(lines),
                    "summary": "\n".join(buf).strip(),
                }
            )
    return nodes, hashes


def extract_decisions_and_tasks(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Extract ``DecisionAndTaskNode`` records from ``MEMORY.md`` and ``logs/``.

    Theory:
        Preserves architectural rationale and resumable milestone status inside
        the same queryable graph as code and validation evidence.

    Algorithm:
        Parses structured headings from ``logs/DECISIONS.md``, ``logs/WORK_LOG.md``,
        and ``MEMORY.md``.

    Parameters:
        repo_root: Workspace root directory.

    Returns:
        Tuple of ``(nodes, file_hashes)``.

    Invariants:
        - Record IDs uniquely identify each decision, log entry, or memory snapshot.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.build_kg.extract_decisions_and_tasks``.
    """
    nodes: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}

    memory_path = repo_root / "MEMORY.md"
    if memory_path.is_file():
        rel = "MEMORY.md"
        sha = digest(memory_path)
        hashes[rel] = sha
        text = memory_path.read_text(encoding="utf-8")
        nodes.append(
            {
                "id": "task:memory_state",
                "kind": "memory",
                "title": "Live Project Memory",
                "status": "active",
                "file": rel,
                "sha256": sha,
                "content": text,
            }
        )

    for fname, kind, prefix in [
        ("logs/DECISIONS.md", "decision", "decision"),
        ("logs/WORK_LOG.md", "work_log", "worklog"),
    ]:
        fpath = repo_root / fname
        if not fpath.is_file():
            continue
        sha = digest(fpath)
        hashes[fname] = sha
        lines = fpath.read_text(encoding="utf-8").splitlines()
        cur_title: str | None = None
        buf: list[str] = []
        idx_num = 0
        for line in lines:
            if line.startswith("## "):
                if cur_title is not None:
                    idx_num += 1
                    slug = re.sub(r"[^a-z0-9]+", "_", cur_title.lower()).strip("_")[:48]
                    nodes.append(
                        {
                            "id": f"{prefix}:{idx_num:03d}_{slug}",
                            "kind": kind,
                            "title": cur_title,
                            "status": "recorded",
                            "file": fname,
                            "sha256": sha,
                            "content": "\n".join(buf).strip(),
                        }
                    )
                cur_title = line[3:].strip()
                buf = []
            elif cur_title is not None:
                buf.append(line)
        if cur_title is not None:
            idx_num += 1
            slug = re.sub(r"[^a-z0-9]+", "_", cur_title.lower()).strip("_")[:48]
            nodes.append(
                {
                    "id": f"{prefix}:{idx_num:03d}_{slug}",
                    "kind": kind,
                    "title": cur_title,
                    "status": "recorded",
                    "file": fname,
                    "sha256": sha,
                    "content": "\n".join(buf).strip(),
                }
            )
    return nodes, hashes


def _declared_py_tests(tree: ast.AST) -> tuple[list[str], list[str]]:
    names: list[str] = []
    external: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            names.append(node.name)
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if isinstance(target, ast.Attribute) and target.attr == "external_refs":
                    external.append(node.name)
                    break
    return sorted(set(names)), sorted(set(external))


def extract_validation_nodes(
    repo_root: Path,
    code_entities: list[dict[str, Any]],
    junit_runs: list[JunitRun] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], dict[str, str], list[TestResult]]:
    """Extract ``ValidationNode`` records and ``verified_by`` edges from Catch2 and pytest tests.

    Theory:
        Tracks both C++ Catch2 suites (``tests/cpp/``) and Python pytest parity suites
        (``tests/parity/``), strictly separating ``external_refs`` verification from
        ``self_consistent_only`` checks.

    Algorithm:
        Parses pytest ASTs and Catch2 ``TEST_CASE`` declarations, matches JUnit XML results
        by ``(kind, suite)``, and emits ``verified_by`` edges to imported Python modules and
        included C++ headers.

    Parameters:
        repo_root: Workspace root directory.
        code_entities: Extracted code entities for header-to-entity matching.
        junit_runs: Parsed JUnit runs from CTest and pytest.

    Returns:
        Tuple of ``(validation_nodes, edges, file_hashes, test_results)``.

    Invariants:
        - Every test file is hashed with SHA256 for staleness tracking.

    SIESTA/AE Mapping:
        Extends ``jsiesta.kg.build_kg.extract_validation_nodes`` for Catch2 + pytest.
    """
    nodes: list[dict[str, Any]] = []
    edges: list[tuple[str, str, str]] = []
    hashes: dict[str, str] = {}
    all_results = [r for run in (junit_runs or []) for r in run.results]
    summaries = suite_summary(all_results)

    # Map relative header path -> list of C++ entity IDs defined in that header
    cpp_by_file: dict[str, list[str]] = {}
    for ent in code_entities:
        if ent["language"] == "cpp" and ent["kind"] in ("cpp_struct", "cpp_class", "cpp_file"):
            cpp_by_file.setdefault(ent["file"], []).append(ent["id"])

    # 1. Python parity suites
    parity_dir = repo_root / "tests" / "parity"
    if parity_dir.is_dir():
        for test_file in sorted(parity_dir.glob("test_*.py")):
            rel = test_file.relative_to(repo_root).as_posix()
            sha = digest(test_file)
            hashes[rel] = sha
            src = test_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            targets: list[str] = []
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module and (
                    node.module.startswith("siesta_kokkos") or node.module.startswith("kg")
                ):
                    targets.append(f"py:{node.module}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("siesta_kokkos") or alias.name.startswith("kg"):
                            targets.append(f"py:{alias.name}")
            vid = f"val:pytest:{test_file.stem}"
            declared, external = _declared_py_tests(tree)
            suite_results = [r for r in all_results if r.kind == "pytest" and r.suite == test_file.stem]
            summary = summaries.get(("pytest", test_file.stem))
            status = str(summary["status"]) if summary else "never-run"
            ran = {r.name.split("[")[0] for r in suite_results}
            ext_status = (
                aggregate_status([r.status for r in suite_results if r.name.split("[")[0] in external])
                if external
                else "none"
            )
            residuals = {r.name: r.residuals() for r in suite_results if r.residuals()}
            nodes.append(
                {
                    "id": vid,
                    "kind": "pytest_suite",
                    "name": test_file.name,
                    "status": status,
                    "file": rel,
                    "sha256": sha,
                    "summary": (
                        f"{len(declared)} pytest functions; status {status}"
                        + (f"; external reference {ext_status}" if external else "; self-consistency only")
                    ),
                    "details_json": json.dumps(
                        {
                            "n_tests": len(declared),
                            "targets": sorted(set(targets)),
                            "external_reference": bool(external),
                            "external_tests": external,
                            "external_status": ext_status,
                            "counts": summary["counts"] if summary else {},
                            "by_platform": summary["by_platform"] if summary else {},
                            "missing_tests": sorted(set(declared) - ran) if suite_results else declared,
                            "residuals": residuals,
                        },
                        sort_keys=True,
                    ),
                }
            )
            for tgt in sorted(set(targets)):
                edges.append((tgt, vid, "verified_by"))

    # 2. C++ Catch2 suite(s)
    cpp_tests_dir = repo_root / "tests" / "cpp"
    if cpp_tests_dir.is_dir():
        cpp_test_files = sorted(cpp_tests_dir.glob("test_*.cpp"))
        declared_cpp: list[str] = []
        external_cpp: list[str] = []
        cpp_targets: set[str] = set()
        for cf in cpp_test_files:
            rel = cf.relative_to(repo_root).as_posix()
            sha = digest(cf)
            hashes[rel] = sha
            text = cf.read_text(encoding="utf-8")
            for inc in re.findall(r'#include\s+"(siesta_kokkos/[^"]+)"', text):
                hdr_rel = f"include/{inc}"
                for cid in cpp_by_file.get(hdr_rel, []):
                    cpp_targets.add(cid)
            for tname, tags in re.findall(r'TEST_CASE\(\s*"([^"]+)"\s*,\s*"([^"]*)"', text):
                declared_cpp.append(tname)
                if "[external]" in tags:
                    external_cpp.append(tname)

        if cpp_test_files:
            suite_key = ("ctest", "siesta_kokkos_tests")
            vid = "val:ctest:siesta_kokkos_tests"
            suite_results = [r for r in all_results if r.kind == "ctest" and r.suite == "siesta_kokkos_tests"]
            summary = summaries.get(suite_key)
            status = str(summary["status"]) if summary else "never-run"
            ext_status = (
                aggregate_status([r.status for r in suite_results if r.name in external_cpp])
                if external_cpp
                else "none"
            )
            nodes.append(
                {
                    "id": vid,
                    "kind": "ctest_suite",
                    "name": "siesta_kokkos_tests",
                    "status": status,
                    "file": "tests/cpp/",
                    "sha256": hashlib.sha256(
                        "".join(hashes[f.relative_to(repo_root).as_posix()] for f in cpp_test_files).encode()
                    ).hexdigest(),
                    "summary": (
                        f"{len(declared_cpp)} Catch2 test cases; status {status}"
                        + (f"; external reference {ext_status}" if external_cpp else "; self-consistency only")
                    ),
                    "details_json": json.dumps(
                        {
                            "n_tests": len(declared_cpp),
                            "targets": sorted(cpp_targets),
                            "external_reference": bool(external_cpp),
                            "external_tests": sorted(set(external_cpp)),
                            "external_status": ext_status,
                            "counts": summary["counts"] if summary else {},
                            "by_platform": summary["by_platform"] if summary else {},
                        },
                        sort_keys=True,
                    ),
                }
            )
            for tgt in sorted(cpp_targets):
                edges.append((tgt, vid, "verified_by"))

    return nodes, edges, hashes, all_results


LEGACY_INDEX_ENV = "SIESTA_KOKKOS_SIESTA_DOC_INDEX"


def resolve_legacy_siesta_nodes(
    repo_root: Path,
    code_entities: list[dict[str, Any]],
    legacy_db: Path | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
    """Optionally link ``CodeEntity`` nodes to legacy SIESTA entities in ``docs.db``.

    Theory:
        Maintains explicit provenance edges (``implements_equivalent_of`` /
        ``replaces_routine``) to historical SIESTA routines when a documentation index exists.

    Algorithm:
        Reads ``SIESTA/AE Mapping`` sections and queries a read-only ``docs.db`` index if configured.

    Parameters:
        repo_root: Workspace root directory.
        code_entities: Extracted code entities.
        legacy_db: Optional path to a SIESTA ``docs.db``.

    Returns:
        Tuple of ``(legacy_nodes, edges)``.

    Invariants:
        - Returns empty lists when no legacy index is configured.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.build_kg.resolve_legacy_siesta_nodes``.
    """
    env = os.environ.get(LEGACY_INDEX_ENV, "")
    index_db = Path(legacy_db).expanduser() if legacy_db else (Path(env).expanduser() if env else repo_root / "indexes" / "default" / "current" / "docs.db")
    if not index_db.is_file():
        return [], []

    conn = sqlite3.connect(index_db.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    legacy_nodes: dict[str, dict[str, Any]] = {}
    edges: set[tuple[str, str, str]] = set()
    try:
        for ent in code_entities:
            sec = json.loads(str(ent["sections_json"]))
            mapping_text = str(sec.get("SIESTA/AE Mapping", "") or sec.get("detail", ""))
            if not mapping_text:
                continue
            for tok in _extract_siesta_tokens(mapping_text):
                rows = conn.execute(
                    "SELECT id, kind, name, qualname, file FROM entities "
                    "WHERE lower(name)=lower(?) OR lower(qualname)=lower(?) LIMIT 3",
                    (tok, tok),
                ).fetchall()
                for r in rows:
                    lid = f"siesta:{r['id']}"
                    legacy_nodes[lid] = {
                        "id": lid,
                        "legacy_id": r["id"],
                        "kind": r["kind"],
                        "name": r["name"],
                        "qualname": r["qualname"],
                        "file": r["file"],
                    }
                    rel_kind = "replaces_routine" if r["kind"] == "function" else "implements_equivalent_of"
                    edges.add((str(ent["id"]), lid, rel_kind))
    finally:
        conn.close()
    return sorted(legacy_nodes.values(), key=lambda x: str(x["id"])), sorted(edges)


def emit_mermaid_diagrams(
    arch_dir: Path,
    code_entities: list[dict[str, Any]],
    theory_nodes: list[dict[str, Any]],
    validation_nodes: list[dict[str, Any]],
    legacy_nodes: list[dict[str, Any]],
    edges: list[tuple[str, str, str]],
) -> None:
    """Emit Mermaid architecture, validation-coverage, and lineage diagrams.

    Theory:
        Provides human-readable visual summaries of module dependencies, verification
        coverage, and theory-to-code lineage.

    Algorithm:
        Writes deterministic Mermaid ``flowchart LR`` diagrams into ``arch_dir``.

    Parameters:
        arch_dir: Target output directory.
        code_entities: Extracted code entities.
        theory_nodes: Extracted theory nodes.
        validation_nodes: Extracted validation nodes.
        legacy_nodes: Resolved legacy SIESTA nodes.
        edges: Directed graph edges.

    Invariants:
        - Node labels containing parentheses or punctuation are quoted.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.build_kg.emit_mermaid_diagrams``.
    """
    arch_dir.mkdir(parents=True, exist_ok=True)
    dep_lines = [
        "flowchart LR",
        '    core["siesta_kokkos::core"]',
        '    io["siesta_kokkos::io"]',
        '    tools["siesta_kokkos_tools"]',
        "    core --> io",
        "    core --> tools",
    ]
    (arch_dir / "dependency_graph.mmd").write_text("\n".join(dep_lines) + "\n", encoding="utf-8")

    val_lines = ["flowchart LR"]
    val_map = {v["id"]: v for v in validation_nodes}
    for src, dst, kind in edges:
        if kind == "verified_by" and dst in val_map:
            s_id = re.sub(r"[^A-Za-z0-9_]", "_", src)
            d_id = re.sub(r"[^A-Za-z0-9_]", "_", dst)
            v = val_map[dst]
            val_lines.append(f'    {s_id}["{src}"] --> {d_id}["{v["name"]} ({v["status"]})"]')
    if len(val_lines) == 1:
        val_lines.append('    placeholder["No validation edges yet"]')
    (arch_dir / "validation_coverage.mmd").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    lin_lines = ["flowchart LR"]
    t_map = {t["id"]: t for t in theory_nodes}
    l_map = {leg["id"]: leg for leg in legacy_nodes}
    shown = 0
    for src, dst, kind in edges:
        if kind == "implements_theory" and dst in t_map and shown < 40:
            s_id = re.sub(r"[^A-Za-z0-9_]", "_", src)
            d_id = re.sub(r"[^A-Za-z0-9_]", "_", dst)
            lin_lines.append(f'    {d_id}["{dst}"] --> {s_id}["{src}"]')
            shown += 1
        elif kind in ("replaces_routine", "implements_equivalent_of") and dst in l_map and shown < 40:
            s_id = re.sub(r"[^A-Za-z0-9_]", "_", src)
            d_id = re.sub(r"[^A-Za-z0-9_]", "_", dst)
            lin_lines.append(f'    {s_id}["{src}"] -. "{kind}" .-> {d_id}["SIESTA:{l_map[dst]["name"]}"]')
            shown += 1
    if len(lin_lines) == 1:
        lin_lines.append('    placeholder["No lineage edges yet"]')
    (arch_dir / "lineage_graph.mmd").write_text("\n".join(lin_lines) + "\n", encoding="utf-8")


def _default_junit_inputs(repo_root: Path) -> list[tuple[str, Path]]:
    candidates = [
        ("cpu-serial", repo_root / "reports" / "ctest_serial.junit.xml"),
        ("cpu-openmp", repo_root / "reports" / "ctest_openmp.junit.xml"),
        ("local", repo_root / "reports" / "pytest.junit.xml"),
    ]
    return [(plat, p) for plat, p in candidates if p.is_file()]


def build_kg(
    repo_root: Path,
    out_dir: Path | None = None,
    junit: list[tuple[str, Path]] | None = None,
    legacy_db: Path | None = None,
) -> Path:
    """Build and atomically publish the schema-v2 progressive Knowledge Graph snapshot.

    Theory:
        Consolidates C++20/Kokkos Doxygen XML, Python AST, mathematical theory, validation
        reports, legacy SIESTA provenance, and session logs into SQLite/FTS5 + JSON.

    Algorithm:
        Stages into a temporary directory under ``kg/generations/``, validates SQLite
        integrity, and atomically swaps ``kg/current``.

    Parameters:
        repo_root: Root directory of ``siesta_kokkos``.
        out_dir: Optional output directory (defaults to ``repo_root / "kg"``).
        junit: Optional list of ``(platform, path)`` JUnit XML files to ingest.
        legacy_db: Optional path to a legacy SIESTA ``docs.db``.

    Returns:
        Path to the newly published ``docs_kg.db``.

    Invariants:
        - Preserves the prior ``kg/current`` symlink if any failure occurs.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.build_kg.build_kg``.
    """
    root = Path(repo_root).resolve()
    out = (out_dir or (root / "kg")).resolve()
    generations = out / "generations"
    generations.mkdir(parents=True, exist_ok=True)

    py_entities, py_hashes = extract_python_entities(root)
    cpp_entities, cpp_hashes = extract_cpp_entities(root)
    code_entities = py_entities + cpp_entities
    theory_nodes, theory_hashes = extract_theory_nodes(root)
    decision_nodes, dec_hashes = extract_decisions_and_tasks(root)

    if junit is None:
        junit = _default_junit_inputs(root)
    junit_runs = [parse_junit(Path(path), platform) for platform, path in junit]
    val_nodes, val_edges, val_hashes, test_results = extract_validation_nodes(
        root, code_entities, junit_runs
    )
    legacy_nodes, legacy_edges = resolve_legacy_siesta_nodes(root, code_entities, legacy_db)

    all_hashes = {**py_hashes, **cpp_hashes, **theory_hashes, **dec_hashes, **val_hashes}

    edges: set[tuple[str, str, str]] = set()
    code_ids = {str(e["id"]) for e in code_entities}
    theory_ids = {str(t["id"]) for t in theory_nodes}
    val_ids = {str(v["id"]) for v in val_nodes}
    ent_file = {str(e["id"]): str(e["file"]) for e in code_entities}

    for ent in code_entities:
        eid = str(ent["id"])
        pid = str(ent["parent_id"])
        qname = str(ent["qualname"])
        if pid and pid in code_ids:
            edges.add((pid, eid, "contains"))
        for prefix, tids in THEORY_MAP.items():
            if qname == prefix or qname.startswith(prefix + ".") or qname.startswith(prefix + "::"):
                for tid in tids:
                    if tid in theory_ids:
                        edges.add((eid, tid, "implements_theory"))

    for src, dst, kind in val_edges:
        if src in code_ids and dst in val_ids:
            edges.add((src, dst, kind))
            if kind == "verified_by":
                for cid in code_ids:
                    if cid.startswith(src + ".") and ent_file.get(cid) == ent_file.get(src):
                        edges.add((cid, dst, kind))
    for src, dst, kind in legacy_edges:
        if src in code_ids:
            edges.add((src, dst, kind))

    sorted_edges = sorted(edges)
    val_by_id = {str(v["id"]): v for v in val_nodes}
    edge_rows: list[tuple[str, str, str, str, str]] = []
    for src, dst, kind in sorted_edges:
        if kind == "verified_by" and dst in val_by_id:
            node = val_by_id[dst]
            external = bool(json.loads(str(node["details_json"])).get("external_reference", False))
            edge_rows.append(
                (src, dst, kind, str(node["status"]), json.dumps({"external_reference": external}))
            )
        else:
            edge_rows.append((src, dst, kind, "", ""))

    arch_dir = root / "docs" / "architecture" if out_dir is None else out / "architecture"
    emit_mermaid_diagrams(arch_dir, code_entities, theory_nodes, val_nodes, legacy_nodes, sorted_edges)

    git_id = git_identity(root)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "repo_root": str(root),
        "builder_sha256": digest(Path(__file__)),
        "git_commit": git_id["commit"] or "not-a-git-repository",
        "git_dirty": git_id["dirty_status"] or "",
        "built_at": datetime.now(UTC).isoformat(),
        "n_code_entities": str(len(code_entities)),
        "n_theory_nodes": str(len(theory_nodes)),
        "n_legacy_nodes": str(len(legacy_nodes)),
        "n_validation_nodes": str(len(val_nodes)),
        "n_decision_nodes": str(len(decision_nodes)),
        "n_edges": str(len(sorted_edges)),
        "junit_files": json.dumps(
            [
                {
                    "path": r.path,
                    "platform": r.platform,
                    "git_commit": r.git_commit,
                    "mtime": r.mtime,
                    "n_results": len(r.results),
                    **r.provenance,
                }
                for r in junit_runs
            ],
            sort_keys=True,
        ),
        "code_fingerprint": code_fingerprint(all_hashes),
        # Same fingerprint as the one kg/provenance.py stamps into the test reports (OPEN_ISSUES S-9).
        "source_fingerprint": source_fingerprint(root),
        "snapshot_sha256": hashlib.sha256(
            "".join(f"{k}:{v}\n" for k, v in sorted(all_hashes.items())).encode()
        ).hexdigest(),
    }

    with tempfile.TemporaryDirectory(prefix=".building-", dir=generations) as temporary:
        tmp_path = Path(temporary)
        db_path = tmp_path / "docs_kg.db"
        conn = sqlite3.connect(db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE code_entities(
                    id TEXT PRIMARY KEY, kind TEXT, name TEXT, qualname TEXT,
                    parent_id TEXT, language TEXT, file TEXT, sha256 TEXT,
                    line_start INTEGER, line_end INTEGER, signature TEXT,
                    docstring TEXT, sections_json TEXT, is_public INTEGER,
                    has_required_docs INTEGER
                );
                CREATE TABLE theory_nodes(
                    id TEXT PRIMARY KEY, title TEXT, file TEXT, sha256 TEXT,
                    line_start INTEGER, line_end INTEGER, summary TEXT
                );
                CREATE TABLE legacy_siesta_nodes(
                    id TEXT PRIMARY KEY, legacy_id TEXT, kind TEXT, name TEXT,
                    qualname TEXT, file TEXT
                );
                CREATE TABLE validation_nodes(
                    id TEXT PRIMARY KEY, kind TEXT, name TEXT, status TEXT,
                    file TEXT, sha256 TEXT, summary TEXT, details_json TEXT
                );
                CREATE TABLE decision_task_nodes(
                    id TEXT PRIMARY KEY, kind TEXT, title TEXT, status TEXT,
                    file TEXT, sha256 TEXT, content TEXT
                );
                CREATE TABLE edges(
                    src TEXT, dst TEXT, kind TEXT,
                    status TEXT NOT NULL DEFAULT '', details_json TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY(src, dst, kind)
                );
                CREATE TABLE test_results(
                    validation_id TEXT, test_name TEXT, status TEXT, time_s REAL, message TEXT,
                    platform TEXT, properties_json TEXT
                );
                CREATE TABLE tracked_files(path TEXT PRIMARY KEY, sha256 TEXT NOT NULL);
                CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
                CREATE VIRTUAL TABLE fts USING fts5(
                    node_id UNINDEXED, node_type UNINDEXED, title, body
                );
                """
            )
            conn.executemany(
                "INSERT INTO code_entities VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        e["id"], e["kind"], e["name"], e["qualname"], e["parent_id"],
                        e["language"], e["file"], e["sha256"], e["line_start"],
                        e["line_end"], e["signature"], e["docstring"], e["sections_json"],
                        int(e["is_public"]), int(e["has_required_docs"]),
                    )
                    for e in code_entities
                ],
            )
            conn.executemany(
                "INSERT INTO theory_nodes VALUES (?,?,?,?,?,?,?)",
                [
                    (t["id"], t["title"], t["file"], t["sha256"], t["line_start"], t["line_end"], t["summary"])
                    for t in theory_nodes
                ],
            )
            conn.executemany(
                "INSERT INTO legacy_siesta_nodes VALUES (?,?,?,?,?,?)",
                [
                    (leg["id"], leg["legacy_id"], leg["kind"], leg["name"], leg["qualname"], leg["file"])
                    for leg in legacy_nodes
                ],
            )
            conn.executemany(
                "INSERT INTO validation_nodes VALUES (?,?,?,?,?,?,?,?)",
                [
                    (v["id"], v["kind"], v["name"], v["status"], v["file"], v["sha256"], v["summary"], v["details_json"])
                    for v in val_nodes
                ],
            )
            conn.executemany(
                "INSERT INTO decision_task_nodes VALUES (?,?,?,?,?,?,?)",
                [
                    (d["id"], d["kind"], d["title"], d["status"], d["file"], d["sha256"], d["content"])
                    for d in decision_nodes
                ],
            )
            conn.executemany("INSERT INTO edges VALUES (?,?,?,?,?)", edge_rows)
            conn.executemany(
                "INSERT INTO test_results VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        f"val:{r.kind}:{r.suite}",
                        r.name,
                        r.status,
                        r.time_s,
                        r.message,
                        r.platform,
                        json.dumps(r.properties, sort_keys=True),
                    )
                    for r in test_results
                ],
            )
            conn.executemany("INSERT INTO tracked_files VALUES (?,?)", sorted(all_hashes.items()))
            conn.executemany("INSERT INTO meta VALUES (?,?)", sorted(metadata.items()))

            fts_rows = (
                [(e["id"], "code", e["qualname"], f"{e['signature']}\n{e['docstring']}") for e in code_entities]
                + [(t["id"], "theory", t["title"], t["summary"]) for t in theory_nodes]
                + [(leg["id"], "legacy_siesta", leg["qualname"], leg["file"]) for leg in legacy_nodes]
                + [(v["id"], "validation", v["name"], v["summary"]) for v in val_nodes]
                + [(d["id"], "decision_task", d["title"], d["content"]) for d in decision_nodes]
            )
            conn.executemany("INSERT INTO fts VALUES (?,?,?,?)", fts_rows)
            conn.commit()
            if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("KG SQLite integrity check failed.")
        finally:
            conn.close()

        graph_export = {
            "metadata": metadata,
            "code_entities": code_entities,
            "theory_nodes": theory_nodes,
            "legacy_siesta_nodes": legacy_nodes,
            "validation_nodes": val_nodes,
            "decision_task_nodes": decision_nodes,
            "edges": [
                {"src": s, "dst": d, "kind": k, "status": st}
                for s, d, k, st, _details in edge_rows
            ],
            "test_results": [
                {
                    "validation_id": f"val:{r.kind}:{r.suite}",
                    "test": r.name,
                    "status": r.status,
                    "platform": r.platform,
                    "message": r.message,
                }
                for r in test_results
            ],
        }
        (tmp_path / "graph.json").write_text(json.dumps(graph_export, indent=2) + "\n", encoding="utf-8")

        gen_name = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + tmp_path.name.removeprefix(".building-")
        generation = generations / gen_name
        os.replace(tmp_path, generation)
        link = out / (".current-" + gen_name)
        try:
            link.symlink_to(Path("generations") / gen_name, target_is_directory=True)
            os.replace(link, out / "current")
        finally:
            link.unlink(missing_ok=True)
    return generation / "docs_kg.db"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--junit",
        action="append",
        default=None,
        metavar="[PLATFORM=]PATH",
        help="Catch2 or pytest JUnit XML to ingest (repeatable)",
    )
    parser.add_argument("--legacy-db", type=Path, default=None)
    args = parser.parse_args()
    junit_arg: list[tuple[str, Path]] | None = None
    if args.junit is not None:
        junit_arg = []
        for item in args.junit:
            platform_name, _, path_text = item.rpartition("=")
            junit_arg.append((platform_name or "local", Path(path_text)))
    print(build_kg(args.repo_root, args.out_dir, junit_arg, args.legacy_db))
