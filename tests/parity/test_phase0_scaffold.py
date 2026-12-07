"""Phase 0 verification suite: Kokkos backends, frozen external fixtures, and progressive KG."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dftd3.interface as d3
import numpy as np
import pytest

from kg.build_kg import build_kg, code_fingerprint
from kg.server_mcp import ProgressiveKG
from siesta_kokkos_tools.fixtures import load_external_refs, load_json_fixture, repo_root


def test_cli_backend_info_serial_and_openmp() -> None:
    """Verify both Serial and OpenMP C++20/Kokkos binaries report active backends, spglib, and Libxc."""
    root = repo_root()
    for preset, expected_space in (("cpu-serial", "Serial"), ("cpu-openmp", "OpenMP")):
        exe = root / "build" / preset / "siesta_kokkos_run"
        assert exe.is_file(), f"Missing binary {exe}"
        proc = subprocess.run([str(exe), "--info"], capture_output=True, text=True, check=True)
        info = json.loads(proc.stdout)
        assert info["execution_space"] == expected_space
        assert info["has_spglib"] is True
        assert info["has_libxc"] is True
        assert info["has_blas"] is True


@pytest.mark.external_refs
def test_frozen_dftd3_fixture_matches_live_library(
    record_property: Callable[[str, Any], None],
) -> None:
    """Verify frozen DFT-D3(BJ) fixture against live simple-dftd3 C library."""
    data = load_json_fixture("dftd3_refs.json")
    assert data["provenance"]["source"] == "simple-dftd3"
    param = d3.RationalDampingParam(method="pbe", atm=True)

    h2o = data["cases"]["h2o_molecule"]
    res = d3.DispersionModel(
        np.array(h2o["atomic_numbers"], dtype=np.int32),
        np.array(h2o["positions_bohr"], dtype=np.float64),
    ).get_dispersion(param, grad=True)
    resid = abs(float(res["energy"]) - float(h2o["energy_ha"]))
    tol = 1.0e-13
    record_property("resid:dftd3_h2o_energy_ha", f"{resid:.3e}")
    record_property("tol:dftd3_h2o_energy_ha", f"{tol:.3e}")
    assert resid <= tol


@pytest.mark.external_refs
def test_frozen_pyscf_and_qe_rvv10_fixtures() -> None:
    """Verify frozen PySCF all-electron and QE rVV10 fixtures are valid and physically consistent."""
    pyscf_data = load_json_fixture("pyscf_ae_refs.json")
    assert pyscf_data["provenance"]["source"] == "PySCF"
    h2o_pbe = pyscf_data["molecules"]["h2o"]["def2-tzvp"]["pbe"]
    assert h2o_pbe["converged"] is True
    assert h2o_pbe["e_total_ha"] < -76.0
    forces = np.array(h2o_pbe["forces_ha_per_bohr"], dtype=np.float64)
    assert np.linalg.norm(forces.sum(axis=0)) < 1.0e-5

    si_pbe = pyscf_data["solids"]["si_diamond_2atom"]
    assert si_pbe["converged"] is True
    assert si_pbe["e_total_ha"] < -570.0

    nist_data = load_json_fixture("nist_atoms.json")
    assert nist_data["provenance"]["source"]
    assert "H" in nist_data["atoms"] and "Co" in nist_data["atoms"]

    qe_dir = repo_root() / "tests" / "fixtures" / "qe_rvv10"
    npz = np.load(qe_dir / "c_bilayer_rho.npz")
    assert "rho" in npz
    assert npz["rho"].shape == (18, 18, 100)


def test_external_refs_toml_loads() -> None:
    """Verify tests/external_refs.toml resolves cleanly without error."""
    refs = load_external_refs()
    assert "siesta_bin" in refs
    assert "jsiesta_kg_db" in refs


def test_progressive_kg_build_and_mcp_queries(tmp_path: Path) -> None:
    """Verify schema-v2 KG builds cleanly and MCP queries report zero undocumented public entities."""
    root = repo_root()
    db_path = build_kg(root, out_dir=tmp_path / "kg")
    kg = ProgressiveKG(db_path)

    ctx = kg.resume_session_context()
    assert ctx["metadata"]["schema_version"] == "2"
    assert ctx["undocumented_public_entities"] == [], (
        f"Undocumented entities: {ctx['undocumented_public_entities']}"
    )

    lineage = kg.trace_physics_lineage("Structure")
    assert lineage["code_entities"]
    assert lineage["theory_nodes"]

    staleness = kg.check_staleness()
    assert staleness["up_to_date"] is True


def test_code_fingerprint_ignores_handoff_docs_and_order() -> None:
    """Results go stale only when result-relevant content changes (OPEN_ISSUES E8)."""
    base = {"src/a.cpp": "1", "tests/cpp/test_a.cpp": "2", "MEMORY.md": "3", "logs/WORK_LOG.md": "4"}
    fp = code_fingerprint(base)
    assert code_fingerprint(dict(reversed(list(base.items())))) == fp
    assert code_fingerprint({**base, "MEMORY.md": "x", "logs/WORK_LOG.md": "y", "reports/r.json": "z"}) == fp
    assert code_fingerprint({**base, "src/a.cpp": "changed"}) != fp
