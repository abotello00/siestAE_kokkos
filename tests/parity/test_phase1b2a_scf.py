"""Phase 1B-2a external-reference parity tests: end-to-end AE SCF vs PySCF 2.15.1."""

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
from pyscf.pbc import gto as pbc_gto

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
        ("h2o", "lda_pw92", ["O", "H", "H"], "pyscf_sto3g_h2o_lda_etot_ha"),
        ("h2o", "pbe", ["O", "H", "H"], "pyscf_sto3g_h2o_pbe_etot_ha"),
        ("co", "pbe", ["C", "O"], "pyscf_sto3g_co_pbe_etot_ha"),
        ("n2", "pbe", ["N", "N"], "pyscf_sto3g_n2_pbe_etot_ha"),
    ],
)
def test_pyscf_sto3g_molecular_scf_parity(
    mol_name: str,
    xc_key: str,
    labels: list[str],
    prop_name: str,
    tmp_path: Path,
    record_property: Callable[[str, Any], None],
) -> None:
    """Verify basis-matched STO-3G molecular AE SCF total energies against PySCF 2.15.1."""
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
        "species": _sto3g_species_specs(zs, sp_idx, unique_labels, r_cut=12.0),
    }
    in_path = tmp_path / f"{mol_name}_{xc_key}.json"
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

    e_ref = float(entry["e_total_ha"])
    e_got = float(got["final_post_scf_free_e"])
    err = abs(e_got - e_ref)

    record_property(f"resid:{prop_name}", f"{err:.3e}")
    record_property(f"tol:{prop_name}", "2.000e-05")
    assert err <= 2.0e-5, f"{mol_name}/{xc_key}: got={e_got:.8f} ref={e_ref:.8f} err={err:.3e}"


@pytest.mark.external_refs
@pytest.mark.parametrize(
    ("solid_key", "sym", "prop_name"),
    [
        ("si_diamond_2atom", ["Si"], "pyscf_sto3g_si_2x2x2_pbe_etot_ha"),
        ("mgo_rocksalt_2atom", ["Mg", "O"], "pyscf_sto3g_mgo_2x2x2_pbe_etot_ha"),
    ],
)
def test_pyscf_sto3g_periodic_scf_parity(
    solid_key: str,
    sym: list[str],
    prop_name: str,
    tmp_path: Path,
    record_property: Callable[[str, Any], None],
) -> None:
    """Verify basis-matched STO-3G 2x2x2 periodic PBE SCF against PySCF 2.15.1 density-fit refs."""
    refs = load_json_fixture("pyscf_ae_refs.json")
    entry = refs["solids"][solid_key]
    rows = np.asarray(entry["lattice_rows_bohr"], dtype=np.float64)
    cell_col_major = rows.reshape(-1).tolist()  # lattice vectors back to back (R-A12)
    pos: list[list[float]] = entry["positions_bohr"]

    _ = pbc_gto
    z_map = {"Si": 14, "Mg": 12, "O": 8}
    if len(sym) == 1:
        unique_labels = [sym[0]]
        sp_idx = [0, 0]
        zs = [z_map[sym[0]], z_map[sym[0]]]
    else:
        unique_labels = sym
        sp_idx = [0, 1]
        zs = [z_map[sym[0]], z_map[sym[1]]]

    payload = {
        "pbc": [True, True, True],
        "cell": cell_col_major,
        "positions_bohr": pos,
        "species_indices": sp_idx,
        "atomic_numbers": zs,
        "species_labels": unique_labels,
        "kmesh": list(entry["kmesh"]),
        "xc_functional": "gga_pbe",
        "grid_tier": "Tight",
        "l_hartree": 8,
        "ewald_lmax": 8,
        "electronic_temperature_k": 0.0,
        "dm_tol": 1.0e-7,
        "h_tol": 1.0e-7,
        "e_tol_ha": 1.0e-8,
        "w_base": 0.15,
        "species": _sto3g_species_specs(zs, sp_idx, unique_labels, r_cut=14.0),
    }
    in_path = tmp_path / f"{solid_key}.json"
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

    e_ref = float(entry["e_total_ha"])
    e_got = float(got["final_post_scf_free_e"])
    err = abs(e_got - e_ref)

    record_property(f"resid:{prop_name}", f"{err:.3e}")
    record_property(f"tol:{prop_name}", "2.000e-03")
    assert err <= 2.0e-3, f"{solid_key}: got={e_got:.8f} ref={e_ref:.8f} err={err:.3e}"


def test_confined_nao_run_scf_mixer_consistency(tmp_path: Path) -> None:
    """Verify --run-scf end-to-end NAO contract across TikhonovPulay, Broyden, and ADIIS."""
    energies: list[float] = []
    for mk in ("tikhonov_pulay", "broyden", "adiis_to_pulay"):
        case = {
            "structure": {
                "cell": [35.0, 0.0, 0.0, 0.0, 35.0, 0.0, 0.0, 0.0, 35.0],
                "positions": [
                    [0.0, 0.0, 0.2216648744],
                    [0.0, 1.4309006215, -0.8866594976],
                    [0.0, -1.4309006215, -0.8866594976],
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
                "dm_tol": 1.0e-6,
                "h_tol": 1.0e-6,
                "relativistic_mode": "non_relativistic",
                "grid_tier": "intermediate",
                "l_hartree": 6,
                "xc_functional": "gga_pbe",
                "mixer_kind": mk,
                "basis_tier": "dzp",
            },
        }
        cpath = tmp_path / f"h2o_{mk}.json"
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
        energies.append(float(obs["final_post_scf_free_e"]))

    spread = max(energies) - min(energies)
    assert spread <= 1.0e-6
