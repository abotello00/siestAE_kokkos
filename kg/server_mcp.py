#!/usr/bin/env python3
"""Read-only MCP server & Python API for the progressive ``siesta_kokkos`` Knowledge Graph.

Theory:
    Provides session resumption, cross-layer physics lineage traversal, and
    SHA256 staleness verification over ``kg/current/docs_kg.db``.

Algorithm:
    Opens ``docs_kg.db`` in read-only SQLite URI mode per request so newly
    published generations under ``kg/current`` become visible immediately.

Invariants:
    - Read-only; never mutates source files or database state.
    - Separates source-hash staleness (``up_to_date``) from test-result staleness (``results_stale``).
    - The ``initialize`` instructions and every session, lineage and search result carry the KG's
      freshness (indexed and current revision, test-result staleness; OPEN_ISSUES S-9).

SIESTA/AE Mapping:
    Adapts ``jsiesta/kg/server_mcp.py`` for C++20/Kokkos entities and multi-backend JUnit XML.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kg import SCHEMA_VERSION
from kg.build_kg import digest
from kg.provenance import git_state, source_fingerprint

BASE = Path(__file__).resolve().parent.parent
KG_DB_PATH = BASE / "kg" / "current" / "docs_kg.db"

mcp = MCPServer("siesta-kokkos-kg")


def _is_handoff_doc(rel_path: str) -> bool:
    return rel_path == "MEMORY.md" or (rel_path.startswith("logs/") and rel_path.endswith(".md"))


def _module_verification(c: sqlite3.Connection, entities: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    suites = {
        r["id"]: {"status": r["status"], "details": json.loads(r["details_json"] or "{}")}
        for r in c.execute("SELECT id, status, details_json FROM validation_nodes")
    }
    by_src: dict[str, list[str]] = {}
    for r in c.execute("SELECT src, dst FROM edges WHERE kind='verified_by'"):
        by_src.setdefault(r["src"], []).append(r["dst"])

    out: dict[str, dict[str, Any]] = {}
    for m in entities:
        dsts = sorted(by_src.get(str(m["id"]), []))
        infos = [suites[d] for d in dsts if d in suites]
        external_pass = [
            d for d in dsts if d in suites and suites[d]["details"].get("external_status") == "pass"
        ]
        if any(i["status"] == "fail" for i in infos):
            state = "failing"
        elif external_pass:
            state = "verified"
        elif any(i["status"] in ("pass", "partial", "passed", "frozen") for i in infos):
            state = "self_consistent_only"
        elif any(i["status"] == "skip" for i in infos):
            state = "skipped"
        else:
            state = "never_run"
        out[str(m["qualname"])] = {
            "state": state,
            "suites": {d: suites[d]["status"] for d in dsts if d in suites},
            "external_reference_suites": external_pass,
        }
    return out


class ProgressiveKG:
    """Read-only interface to ``kg/current/docs_kg.db``.

    Theory:
        Queries the published SQLite/FTS5 knowledge graph without modifying state.

    Algorithm:
        Opens a read-only SQLite URI connection per query block and validates ``schema_version``.

    Invariants:
        - Rejects mismatched schema versions cleanly.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.server_mcp.ProgressiveKG``.
    """

    def __init__(self, db_path: Path | str = KG_DB_PATH) -> None:
        self.db_path = Path(db_path).resolve()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a read-only SQLite connection to ``docs_kg.db``.

        Theory:
            Ensures concurrent MCP reads never lock or corrupt atomic KG generations.

        Algorithm:
            Connects via ``?mode=ro`` URI and validates ``schema_version == '2'``.

        Returns:
            Context-managed ``sqlite3.Connection``.

        Invariants:
            - Connection is always closed on context exit.

        SIESTA/AE Mapping:
            Matches ``jsiesta.kg.server_mcp.ProgressiveKG.connect``.
        """
        conn = sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if not row or row[0] != SCHEMA_VERSION:
            conn.close()
            raise ValueError("Unsupported or missing progressive KG schema_version.")
        try:
            yield conn
        finally:
            conn.close()

    def metadata(self) -> dict[str, str]:
        """Return all key/value metadata rows from the KG.

        Theory:
            Exposes snapshot commit, build timestamp, entity counts, and JUnit provenance.

        Algorithm:
            Selects all rows from ``meta``.

        Returns:
            Dictionary of metadata strings.

        Invariants:
            - Includes ``schema_version`` and ``snapshot_sha256``.

        SIESTA/AE Mapping:
            Matches ``jsiesta.kg.server_mcp.ProgressiveKG.metadata``.
        """
        with self.connect() as c:
            return dict(c.execute("SELECT key, value FROM meta"))

    def resume_session_context(self) -> dict[str, Any]:
        """Return phase status, module verification breakdown, undocumented symbols, and decisions.

        Theory:
            Summarizes what is verified against external references vs. self-consistent only.

        Algorithm:
            Aggregates ``code_entities``, ``validation_nodes``, ``edges``, and ``decision_task_nodes``.

        Returns:
            Structured session resumption dictionary.

        Invariants:
            - Never promotes ``self_consistent_only`` modules into ``verified_modules``.
            - Starts with ``freshness`` (:meth:`freshness`): verification states are only as current as it says.

        SIESTA/AE Mapping:
            Matches ``jsiesta.kg.server_mcp.ProgressiveKG.resume_session_context``.
        """
        with self.connect() as c:
            meta = dict(c.execute("SELECT key, value FROM meta"))
            mem = c.execute("SELECT content FROM decision_task_nodes WHERE id='task:memory_state'").fetchone()
            decisions = [
                {"id": r["id"], "title": r["title"]}
                for r in c.execute("SELECT id, title FROM decision_task_nodes WHERE kind='decision' ORDER BY id")
            ]
            recent_logs = [
                {"id": r["id"], "title": r["title"], "content": r["content"]}
                for r in c.execute(
                    "SELECT id, title, content FROM decision_task_nodes WHERE kind='work_log' ORDER BY id DESC LIMIT 3"
                )
            ]
            modules = [
                dict(r)
                for r in c.execute(
                    "SELECT id, qualname, has_required_docs FROM code_entities "
                    "WHERE kind IN ('module', 'cpp_struct', 'cpp_class') ORDER BY qualname"
                )
            ]
            verification = _module_verification(c, modules)
            verified_mods = [q for q, v in verification.items() if v["state"] == "verified"]
            unverified_mods = [q for q, v in verification.items() if v["state"] != "verified"]
            undocumented = [
                r["qualname"]
                for r in c.execute(
                    "SELECT qualname FROM code_entities WHERE is_public=1 AND has_required_docs=0 ORDER BY qualname"
                )
            ]
        return {
            "freshness": self.freshness(),
            "metadata": meta,
            "memory_summary": mem["content"] if mem else "",
            "verified_modules": verified_mods,
            "unverified_modules": unverified_mods,
            "verification": verification,
            "undocumented_public_entities": undocumented,
            "decisions": decisions,
            "recent_work_logs": recent_logs,
        }

    def trace_physics_lineage(self, term: str) -> dict[str, Any]:
        """Walk ``TheoryNode <-> CodeEntity <-> LegacySIESTANode <-> ValidationNode`` for a term.

        Theory:
            Links physical formulations to C++20/Python implementations and test residuals.

        Algorithm:
            Matches ``term`` case-insensitively across code and theory nodes and collects connected edges.

        Parameters:
            term: Substring to search in entity names, docstrings, or theory summaries.

        Returns:
            Dictionary containing matched code, theory, legacy, validation nodes, and edges.

        Invariants:
            - Read-only traversal bounded to matched IDs and ancestors.
            - Carries ``freshness`` (:meth:`freshness`) next to the validation nodes it reports.

        SIESTA/AE Mapping:
            Matches ``jsiesta.kg.server_mcp.ProgressiveKG.trace_physics_lineage``.
        """
        with self.connect() as c:
            q_like = f"%{term.lower()}%"
            code_rows = [
                dict(r)
                for r in c.execute(
                    "SELECT id, kind, qualname, file, line_start, line_end, signature FROM code_entities "
                    "WHERE lower(id) LIKE ? OR lower(qualname) LIKE ? OR lower(docstring) LIKE ? ORDER BY qualname LIMIT 30",
                    (q_like, q_like, q_like),
                )
            ]
            theory_rows = [
                dict(r)
                for r in c.execute(
                    "SELECT id, title, file, line_start, line_end FROM theory_nodes "
                    "WHERE lower(id) LIKE ? OR lower(title) LIKE ? OR lower(summary) LIKE ? LIMIT 20",
                    (q_like, q_like, q_like),
                )
            ]
            matched_ids = {r["id"] for r in code_rows} | {r["id"] for r in theory_rows}
            parent_map = {r["id"]: r["parent_id"] for r in c.execute("SELECT id, parent_id FROM code_entities")}
            ancestor_ids: set[str] = set()
            for mid in matched_ids:
                cur = parent_map.get(mid, "")
                while cur:
                    ancestor_ids.add(cur)
                    cur = parent_map.get(cur, "")

            all_edges = [dict(r) for r in c.execute("SELECT src, dst, kind, status FROM edges")]
            related_edges = [
                e
                for e in all_edges
                if e["src"] in matched_ids
                or e["dst"] in matched_ids
                or (e["src"] in ancestor_ids and e["kind"] in ("implements_theory", "verified_by"))
            ]
            theory_val_ids = {
                e["dst"] for e in related_edges if e["kind"] in ("implements_theory", "verified_by")
            } | matched_ids
            legacy_ids = {
                e["dst"]
                for e in all_edges
                if e["src"] in matched_ids and e["kind"] in ("replaces_routine", "implements_equivalent_of")
            }
            theory_out = [
                {
                    "id": r["id"],
                    "title": r["title"],
                    "file": r["file"],
                    "line_start": r["line_start"],
                    "line_end": r["line_end"],
                }
                for r in c.execute("SELECT id, title, file, line_start, line_end, summary FROM theory_nodes")
                if r["id"] in theory_val_ids or term.lower() in r["id"].lower() or term.lower() in r["summary"].lower()
            ]
            legacy = [
                dict(r)
                for r in c.execute("SELECT * FROM legacy_siesta_nodes")
                if r["id"] in legacy_ids or term.lower() == r["name"].lower()
            ]
            validations: list[dict[str, Any]] = []
            for r in c.execute("SELECT id, kind, name, status, file, summary, details_json FROM validation_nodes"):
                if r["id"] not in theory_val_ids:
                    continue
                row: dict[str, Any] = {k: r[k] for k in ("id", "kind", "name", "status", "file", "summary")}
                details = json.loads(r["details_json"] or "{}")
                for key in ("external_reference", "external_status", "counts", "by_platform", "residuals", "missing_tests"):
                    if key in details:
                        row[key] = details[key]
                validations.append(row)
        return {
            "freshness": self.freshness(),
            "term": term,
            "code_entities": code_rows,
            "theory_nodes": theory_out,
            "legacy_siesta_nodes": legacy,
            "validation_nodes": validations,
            "edges": related_edges,
        }

    def check_staleness(self) -> dict[str, Any]:
        """Compare the live workspace with the KG snapshot and the test reports it ingested.

        Theory:
            Three separate questions (OPEN_ISSUES S-9): do the indexed sources still match the files
            (``up_to_date``), do the ingested test results still describe these sources
            (``results_stale``), and did the hand-off documents change (``stale_handoff_docs``).

        Algorithm:
            Rehashes tracked files and scans live directories for new ones; compares the source
            fingerprint stamped in each JUnit report (``kg/provenance.py``) with the live fingerprint
            and with the one recorded when the KG was built.

        Returns:
            Dictionary with the per-file detail and a ``freshness`` summary (see :meth:`freshness`).

        Invariants:
            - Editing ``MEMORY.md`` or ``logs/*.md`` does not mark ``up_to_date`` false.
            - A report without a stamped source fingerprint counts as stale: its revision is unknown.

        SIESTA/AE Mapping:
            Matches ``jsiesta.kg.server_mcp.ProgressiveKG.check_staleness`` (D-019).
        """
        meta = self.metadata()
        root = Path(meta["repo_root"])
        stale: list[str] = []
        missing: list[str] = []
        with self.connect() as c:
            tracked = {r["path"]: r["sha256"] for r in c.execute("SELECT path, sha256 FROM tracked_files")}
        for rel, expected in sorted(tracked.items()):
            p = root / rel
            if not p.is_file():
                missing.append(rel)
            elif digest(p) != expected:
                stale.append(rel)

        live_files: set[str] = set()
        for base, exts in [
            (root / "include", (".hpp", ".h")),
            (root / "src", (".hpp", ".h", ".cpp")),
            (root / "apps", (".hpp", ".h", ".cpp")),
            (root / "python" / "siesta_kokkos_tools", (".py",)),
            (root / "python" / "siesta_kokkos", (".py",)),
            (root / "kg", (".py",)),
            (root / "docs" / "theory", (".md",)),
            (root / "tests" / "parity", (".py",)),
            (root / "tests" / "cpp", (".cpp",)),
        ]:
            if not base.is_dir():
                continue
            for p in base.rglob("*"):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                if base.name == "parity" and not p.name.startswith("test_"):
                    continue
                if base.name == "cpp" and not p.name.startswith("test_"):
                    continue
                if p.suffix in exts:
                    live_files.add(p.relative_to(root).as_posix())

        added = sorted(live_files - set(tracked.keys()))
        handoff = [p for p in stale + missing if _is_handoff_doc(p)]
        stale = [p for p in stale if not _is_handoff_doc(p)]
        missing = [p for p in missing if not _is_handoff_doc(p)]
        live_fp = source_fingerprint(root)
        out: dict[str, Any] = {
            "up_to_date": not stale and not missing and not added,
            "results_stale": self._results_staleness(meta, live_fp),
            "stale_handoff_docs": handoff,
            "stale_files": stale,
            "missing_files": missing,
            "untracked_files": added,
            "snapshot_sha256": meta.get("snapshot_sha256"),
        }
        out["freshness"] = self._summarize(meta, root, live_fp, out)
        return out

    def freshness(self) -> dict[str, Any]:
        """Indexed revision, current revision and test-result freshness, in one short block.

        Theory:
            Every answer drawn from the KG is only as current as the snapshot and the test reports
            behind it; this block travels with the session-start and lineage results so that an
            agent sees it before relying on them (OPEN_ISSUES S-9).

        Algorithm:
            Runs :meth:`check_staleness` and returns its ``freshness`` summary.

        Returns:
            ``{"indexed", "current", "sources", "results", "handoff_docs_changed", "summary",
            "refresh"}``.

        Invariants:
            - Read-only; costs one rehash of the tracked and source files.

        SIESTA/AE Mapping:
            Not applicable (project infrastructure).
        """
        return dict(self.check_staleness()["freshness"])

    @staticmethod
    def _summarize(meta: dict[str, str], root: Path, live_fp: str, st: dict[str, Any]) -> dict[str, Any]:
        cur = git_state(root)
        indexed_fp = meta.get("source_fingerprint", "")
        indexed = {
            "commit": meta.get("git_commit", ""),
            "dirty": bool(meta.get("git_dirty")),
            "built_at": meta.get("built_at", ""),
            "source_fingerprint": indexed_fp,
        }
        current = {"commit": cur["commit"], "dirty": cur["dirty"], "source_fingerprint": live_fp}
        res = st["results_stale"]
        n_s, n_a, n_m = len(st["stale_files"]), len(st["untracked_files"]), len(st["missing_files"])

        def label(commit: str, dirty: bool) -> str:
            name = commit[:8] if commit and commit != "not-a-git-repository" else "no commit"
            return name + (" (uncommitted changes)" if dirty else "")

        parts = [
            f"KG indexed {meta.get('built_at', '')[:10] or '?'} at "
            f"{label(meta.get('git_commit', ''), bool(meta.get('git_dirty')))}; "
            f"now {label(cur['commit'], cur['dirty'])}.",
            "Indexed sources current." if st["up_to_date"]
            else f"Indexed sources out of date: {n_s} changed, {n_a} new, {n_m} removed.",
            "Test results current." if not res["stale"]
            else f"Test results stale: {'; '.join(res['reasons'][:3])}" + (" ..." if len(res["reasons"]) > 3 else "."),
        ]
        if st["stale_handoff_docs"]:
            parts.append(f"Hand-off docs changed: {', '.join(st['stale_handoff_docs'][:4])}.")
        refresh = []
        if not st["up_to_date"] or st["stale_handoff_docs"]:
            refresh.append("make kg")
        if res["stale"]:
            refresh.append("make test kg-results")
        return {
            "indexed": indexed,
            "current": current,
            "sources": {"up_to_date": st["up_to_date"], "changed": n_s, "new": n_a, "removed": n_m},
            "results": {"stale": res["stale"], "reasons": res["reasons"]},
            "handoff_docs_changed": st["stale_handoff_docs"],
            "summary": " ".join(parts),
            "refresh": refresh,
        }

    @staticmethod
    def _results_staleness(meta: dict[str, str], live_fp: str) -> dict[str, Any]:
        files = json.loads(meta.get("junit_files", "[]"))
        if not files:
            return {"stale": True, "reasons": ["no JUnit results ingested"], "files": []}
        reasons: list[str] = []
        indexed_fp = meta.get("source_fingerprint", "")
        for f in files:
            plat = f["platform"]
            fp = f.get("source_fingerprint", "")
            if not fp:
                reasons.append(f"{plat}: report has no source fingerprint, revision unknown")
                continue
            at = (f.get("git_commit", "")[:8] or "?") + ("+changes" if f.get("git_dirty") == "true" else "")
            if fp != live_fp:
                reasons.append(f"{plat}: sources changed since the tests ran (at {at})")
            if indexed_fp and fp != indexed_fp:
                reasons.append(f"{plat}: the report (at {at}) and the KG index were made from different sources")
            if f.get("source_changed_during_run") == "true":
                reasons.append(f"{plat}: sources changed while the tests ran")
            if f.get("executable_older_than_sources") == "true":
                reasons.append(f"{plat}: the test executable was older than the C++ sources")
        return {"stale": bool(reasons), "reasons": reasons, "files": files}

    def search(self, query: str, limit: int = 12) -> list[dict[str, Any]]:
        """Execute an FTS5 search across all indexed KG nodes.

        Theory:
            Provides rapid keyword lookup across code, theory, validation, and decisions.

        Algorithm:
            Runs ``SELECT ... FROM fts WHERE fts MATCH ? ORDER BY rank``.

        Parameters:
            query: FTS5 query string.
            limit: Maximum number of matches to return (clamped to ``[1, 50]``).

        Returns:
            List of matched node summary dictionaries.

        Invariants:
            - Read-only query.

        SIESTA/AE Mapping:
            Matches ``jsiesta.kg.server_mcp.ProgressiveKG.search``.
        """
        with self.connect() as c:
            rows = c.execute(
                "SELECT node_id, node_type, title, snippet(fts, 3, '[', ']', '...', 16) AS snippet "
                "FROM fts WHERE fts MATCH ? ORDER BY rank LIMIT ?",
                (query, max(1, min(limit, 50))),
            ).fetchall()
            return [dict(r) for r in rows]


def startup_instructions(db_path: Path | str) -> str:
    """Server instructions sent with the MCP ``initialize`` response, including KG freshness.

    Theory:
        An agent reads the instructions before any tool call, so stale evidence is flagged at entry
        rather than after it has been relied on (OPEN_ISSUES S-9).

    Algorithm:
        Fixed usage text followed by :meth:`ProgressiveKG.freshness` ``summary`` and refresh commands.

    Parameters:
        db_path: The ``docs_kg.db`` the server will serve.

    Returns:
        Instruction text; it names the error instead when the database cannot be opened.

    Invariants:
        - Never raises; the server starts even without a usable database.

    SIESTA/AE Mapping:
        Not applicable (project infrastructure).
    """
    text = ("Read-only knowledge graph of siesta_kokkos. Call resume_session_context first; every lineage "
            "and search result carries a 'freshness' block: check it before relying on verification status.")
    try:
        f = ProgressiveKG(db_path).freshness()
    except (OSError, ValueError, sqlite3.Error, KeyError) as exc:
        return f"{text} Freshness unknown: {exc}."
    refresh = f" Refresh with: {', '.join(f['refresh'])}." if f["refresh"] else ""
    return f"{text} At server start: {f['summary']}{refresh}"


def _kg() -> ProgressiveKG:
    return ProgressiveKG(KG_DB_PATH)


@mcp.tool()
def resume_session_context() -> dict[str, Any]:
    """Return current phase, verified vs unverified modules, blockers, decisions, and next task.

    Theory:
        Provides an authoritative resumable context snapshot at session startup.

    Algorithm:
        Delegates to :meth:`ProgressiveKG.resume_session_context`.

    Returns:
        Structured session context dictionary.

    Invariants:
        - Read-only.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.server_mcp.resume_session_context``.
    """
    return _kg().resume_session_context()


@mcp.tool()
def trace_physics_lineage(term: str) -> dict[str, Any]:
    """Walk TheoryNode <-> CodeEntity <-> LegacySIESTANode <-> ValidationNode for a physics term.

    Theory:
        Connects mathematical theory to implementation and external validation residuals.

    Algorithm:
        Delegates to :meth:`ProgressiveKG.trace_physics_lineage`.

    Parameters:
        term: Physics or symbol search term.

    Returns:
        Lineage subgraph dictionary.

    Invariants:
        - Read-only.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.server_mcp.trace_physics_lineage``.
    """
    return _kg().trace_physics_lineage(term)


@mcp.tool()
def check_staleness() -> dict[str, Any]:
    """Verify live source SHA256 hashes against the published Knowledge Graph snapshot.

    Theory:
        Detects drift between live workspace files and indexed KG snapshots.

    Algorithm:
        Delegates to :meth:`ProgressiveKG.check_staleness`.

    Returns:
        Staleness status dictionary.

    Invariants:
        - Read-only.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.server_mcp.check_staleness``.
    """
    return _kg().check_staleness()


@mcp.tool()
def search_kg(query: str, limit: int = 12) -> dict[str, Any]:
    """FTS5 search across CodeEntity, TheoryNode, LegacySIESTANode, ValidationNode, and Decisions.

    Theory:
        Enables full-text discovery across all knowledge layers.

    Algorithm:
        Delegates to :meth:`ProgressiveKG.search` and attaches KG metadata.

    Parameters:
        query: FTS5 query string.
        limit: Maximum number of results.

    Returns:
        Dictionary with ``results`` and ``metadata``.

    Invariants:
        - Read-only.

    SIESTA/AE Mapping:
        Matches ``jsiesta.kg.server_mcp.search_kg``.
    """
    kg = _kg()
    return {"freshness": kg.freshness(), "results": kg.search(query, limit), "metadata": kg.metadata()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", nargs="?", type=Path, default=KG_DB_PATH)
    args = p.parse_args()
    KG_DB_PATH = args.database
    # The first thing a client sees (initialize response) states how current the KG is (OPEN_ISSUES S-9).
    mcp._lowlevel_server.instructions = startup_instructions(KG_DB_PATH)
    mcp.run()
