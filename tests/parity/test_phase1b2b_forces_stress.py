"""Phase 1B-2b external-reference parity tests: variational AE forces vs PySCF 2.15.1."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pyscf import gto

from siesta_kokkos.runner import find_engine
from siesta_kokkos_tools.fixtures import load_json_fixture, repo_root


def _exe(preset: str | None = None) -> Path:
    """The engine: a named build directory, else ``find_engine()`` (``$SIESTA_KOKKOS_RUN``, GPU build first)."""
    return repo_root() / "build" / preset / "siesta_kokkos_run" if preset else find_engine()


def _sto3g_species_specs(
    atomic_numbers: list[int],
    species_indices: list[int],
    labels: list[str],
    r_cut: float,
) -> list[dict[str, Any]]:
    """Extract contraction coefficients and exponents from PySCF STO-3G per species."""
    specs: list[dict[str, Any]] = []
    for isp, sym in enumerate(labels):
        atom_idx = species_indices.index(isp)
        z = atomic_numbers[atom_idx]
        mol = gto.M(atom=f"{sym} 0 0 0", basis="sto-3g", spin=z % 2, verbose=0)
        shells = []
        for entry in mol._basis[sym]:
            l_qn = int(entry[0])
            alphas = [float(row[0]) for row in entry[1:]]
            coeffs = [float(row[1]) for row in entry[1:]]
            r_shell = min(r_cut, max(3.5, float(np.sqrt(-np.log(1.0e-10) / min(alphas)))))
            shells.append({"l": l_qn, "r_cut": r_shell, "alphas": alphas, "coeffs": coeffs})
        specs.append({"symbol": sym, "atomic_number": z, "shells": shells})
    return specs


@pytest.mark.external_refs
@pytest.mark.parametrize(
    ("mol_name", "xc_key", "labels", "prop_name"),
    [
        ("h2o", "lda_pw92", ["O", "H", "H"], "pyscf_sto3g_h2o_lda_force_ha_bohr"),
        ("h2o", "pbe", ["O", "H", "H"], "pyscf_sto3g_h2o_pbe_force_ha_bohr"),
        ("co", "pbe", ["C", "O"], "pyscf_sto3g_co_pbe_force_ha_bohr"),
        ("n2", "pbe", ["N", "N"], "pyscf_sto3g_n2_pbe_force_ha_bohr"),
    ],
)
def test_pyscf_sto3g_molecular_force_parity(
    mol_name: str,
    xc_key: str,
    labels: list[str],
    prop_name: str,
    tmp_path: Path,
    record_property: Callable[[str, Any], None],
) -> None:
    """Verify basis-matched STO-3G AE forces against PySCF 2.15.1 reference forces."""
    refs = load_json_fixture("pyscf_ae_refs.json")
    entry = refs["molecules"][mol_name]["sto-3g"][xc_key]
    zs: list[int] = [int(z) for z in entry["atomic_numbers"]]
    pos: list[list[float]] = entry["positions_bohr"]

    unique_labels: list[str] = []
    sp_idx: list[int] = []
    for sym in labels:
        if sym not in unique_labels:
            unique_labels.append(sym)
        sp_idx.append(unique_labels.index(sym))

    payload = {
        "positions_bohr": pos,
        "species_indices": sp_idx,
        "atomic_numbers": zs,
        "species_labels": unique_labels,
        "xc_functional": "lda_pw92" if xc_key == "lda_pw92" else "gga_pbe",
        "grid_tier": "ReallyTight",
        "l_hartree": 10,
        "electronic_temperature_k": 0.0,
        "dm_tol": 1.0e-8,
        "h_tol": 1.0e-8,
        "e_tol_ha": 1.0e-9,
        "compute_forces_stress": True,
        "species": _sto3g_species_specs(zs, sp_idx, unique_labels, r_cut=12.0),
    }
    in_path = tmp_path / f"{mol_name}_{xc_key}_force.json"
    in_path.write_text(json.dumps(payload), encoding="utf-8")

    proc = subprocess.run(
        [str(_exe()), "--run-scf-gaussian", str(in_path)],
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_PROC_BIND": "false"},
        check=True,
    )
    got = json.loads(proc.stdout)
    assert got["converged"] is True
    assert got["dm_out_recomputed"] is True

    f_got = np.asarray(got["forces"], dtype=np.float64)
    f_ref = np.asarray(entry["forces_ha_per_bohr"], dtype=np.float64)
    max_err = float(np.max(np.abs(f_got - f_ref)))
    f_sum = float(np.linalg.norm(np.sum(f_got, axis=0)))

    record_property(f"resid:{prop_name}", f"{max_err:.3e}")
    record_property(f"tol:{prop_name}", "2.000e-04")
    assert f_sum <= 1.0e-10
    assert max_err <= 2.0e-4, f"{mol_name}/{xc_key}: max_err={max_err:.3e}\ngot={f_got}\nref={f_ref}"


def test_confined_nao_run_scf_forces_and_fd(tmp_path: Path) -> None:
    """Verify --run-scf confined NAO analytical forces match central finite differences."""

    def _run(z_o_shift: float) -> tuple[float, np.ndarray]:
        case = {
            "structure": {
                "cell": [30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0],
                "positions": [
                    [0.0, 0.0, 0.25 + z_o_shift],
                    [0.0, 1.45, -0.85],
                    [0.0, -1.45, -0.85],
                ],
                "species_indices": [0, 1, 1],
                "atomic_numbers": [8, 1, 1],
                "species_labels": ["O", "H"],
                "pbc": [False, False, False],
            },
            "config": {
                "nspin": 1,
                "electronic_temperature_k": 0.0,
                "w_base": 0.25,
                "n_hist": 8,
                "max_scf_iter": 60,
                "dm_tol": 1.0e-7,
                "h_tol": 1.0e-7,
                "relativistic_mode": "atomic_zora",
                "grid_tier": "tight",
                "l_hartree": 8,
                "xc_functional": "gga_pbe",
                "basis_tier": "sz",
            },
        }
        cpath = tmp_path / f"h2o_nao_{z_o_shift:+.4f}.json"
        cpath.write_text(json.dumps(case), encoding="utf-8")
        proc = subprocess.run(
            [str(_exe()), "--run-scf", str(cpath)],
            capture_output=True,
            text=True,
            env={**os.environ, "OMP_PROC_BIND": "false"},
            check=True,
        )
        obs = json.loads(proc.stdout)
        assert obs["outcome"] == "converged"
        assert obs["dm_out_recomputed"] is True
        return float(obs["final_post_scf_free_e"]), np.asarray(obs["forces"], dtype=np.float64)

    _, f0 = _run(0.0)
    h = 2.0e-3
    e_p, _ = _run(+h)
    e_m, _ = _run(-h)
    fz_fd = -(e_p - e_m) / (2.0 * h)

    assert np.linalg.norm(np.sum(f0, axis=0)) <= 1.0e-10
    assert abs(float(f0[0, 2]) - fz_fd) <= 2.0e-5
