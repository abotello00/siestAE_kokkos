"""Phase 2 native spglib symmetry & IBZ parity verification tests."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import spglib
from pyscf import gto

from siesta_kokkos.runner import find_engine
from siesta_kokkos_tools.fixtures import load_json_fixture, repo_root


def _exe(preset: str | None = None) -> Path:
    """The engine: a named build directory, else ``find_engine()`` (``$SIESTA_KOKKOS_RUN``, GPU build first)."""
    return repo_root() / "build" / preset / "siesta_kokkos_run" if preset else find_engine()


def _run_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("OMP_PROC_BIND", "false")
    return env


def _sto3g_si_spec(r_cut: float = 12.0) -> list[dict[str, Any]]:
    """Build STO-3G radial Gaussian specification for Si matching PySCF."""
    mol = gto.M(atom="Si 0 0 0", basis="sto-3g", spin=0, verbose=0)
    shells = []
    for entry in mol._basis["Si"]:
        l_qn = int(entry[0])
        alphas = [float(row[0]) for row in entry[1:]]
        coeffs = [float(row[1]) for row in entry[1:]]
        r_shell = min(r_cut, max(3.5, float(np.sqrt(-np.log(1.0e-10) / min(alphas)))))
        shells.append({"l": l_qn, "r_cut": r_shell, "alphas": alphas, "coeffs": coeffs})
    return [{"symbol": "Si", "atomic_number": 14, "shells": shells}]


def test_cpp_check_symmetry_matches_spglib_ibz(tmp_path: Path) -> None:
    """Cross-check C++ --check-symmetry against live Python spglib for crystal & magnetic groups."""
    a_si = 5.13126783233774
    cell_si_col = [0.0, a_si, a_si, a_si, 0.0, a_si, a_si, a_si, 0.0]
    pos_si = [[0.0, 0.0, 0.0], [0.5 * a_si, 0.5 * a_si, 0.5 * a_si]]
    si_case = {
        "pbc": [True, True, True],
        "cell": cell_si_col,
        "positions_bohr": pos_si,
        "species_indices": [0, 0],
        "atomic_numbers": [14, 14],
        "species_labels": ["Si"],
        "nspin": 1,
        "kmesh": [4, 4, 4],
    }
    p_si = tmp_path / "si_sym.json"
    p_si.write_text(json.dumps(si_case), encoding="utf-8")
    out_si = json.loads(
        subprocess.run(
            [str(_exe()), "--check-symmetry", str(p_si)],
            check=True,
            capture_output=True,
            text=True,
            env=_run_env(),
        ).stdout
    )
    lat_si_row = np.asarray(cell_si_col, dtype=np.float64).reshape(3, 3).T
    frac_si = np.linalg.solve(lat_si_row.T, np.asarray(pos_si).T).T
    ds_py = spglib.get_symmetry_dataset((lat_si_row, frac_si, [1, 1]), symprec=1.0e-5)
    assert ds_py is not None
    assert out_si["spacegroup_number"] == int(ds_py.number) == 227
    assert out_si["n_ops"] == len(ds_py.rotations) == 48
    assert out_si["n_irred_atoms"] == 1
    ir_map, _ = spglib.get_stabilized_reciprocal_mesh(
        [4, 4, 4], ds_py.rotations, is_shift=[0, 0, 0], is_time_reversal=True
    )
    assert out_si["n_ibz_kpoints"] == len(np.unique(ir_map)) == 8
    assert math.isclose(sum(out_si["ibz_weights"]), 1.0, abs_tol=1.0e-12)

    # Co hcp nonsymmorphic P6_3/mmc (#194)
    a_co = 4.7377
    c_co = 7.6900
    sq3_2 = 0.5 * math.sqrt(3.0)
    cell_co_col = [a_co, 0.0, 0.0, -0.5 * a_co, sq3_2 * a_co, 0.0, 0.0, 0.0, c_co]
    mat_co = np.asarray(cell_co_col, dtype=np.float64).reshape(3, 3, order="F")
    pos_co = [
        (mat_co @ np.array([1.0 / 3.0, 2.0 / 3.0, 0.25])).tolist(),
        (mat_co @ np.array([2.0 / 3.0, 1.0 / 3.0, 0.75])).tolist(),
    ]
    p_co = tmp_path / "co_sym.json"
    p_co.write_text(
        json.dumps(
            {
                "pbc": [True, True, True],
                "cell": cell_co_col,
                "positions_bohr": pos_co,
                "species_indices": [0, 0],
                "atomic_numbers": [27, 27],
                "species_labels": ["Co"],
                "nspin": 1,
                "kmesh": [4, 4, 2],
            }
        ),
        encoding="utf-8",
    )
    out_co = json.loads(
        subprocess.run(
            [str(_exe()), "--check-symmetry", str(p_co)],
            check=True,
            capture_output=True,
            text=True,
            env=_run_env(),
        ).stdout
    )
    assert out_co["spacegroup_number"] == 194
    assert out_co["n_ops"] == 24
    assert out_co["n_irred_atoms"] == 1
    assert out_co["irred_multiplicity"] == [2]

    # AFM BCC Shubnikov Type-IV magnetic group
    a_fe = 5.42
    p_afm = tmp_path / "afm_sym.json"
    p_afm.write_text(
        json.dumps(
            {
                "pbc": [True, True, True],
                "cell": [a_fe, 0.0, 0.0, 0.0, a_fe, 0.0, 0.0, 0.0, a_fe],
                "positions_bohr": [[0.0, 0.0, 0.0], [0.5 * a_fe, 0.5 * a_fe, 0.5 * a_fe]],
                "species_indices": [0, 0],
                "atomic_numbers": [26, 26],
                "species_labels": ["Fe"],
                "initial_moments": [[0.0, 0.0, 2.2], [0.0, 0.0, -2.2]],
                "nspin": 2,
                "kmesh": [2, 2, 2],
            }
        ),
        encoding="utf-8",
    )
    out_afm = json.loads(
        subprocess.run(
            [str(_exe()), "--check-symmetry", str(p_afm)],
            check=True,
            capture_output=True,
            text=True,
            env=_run_env(),
        ).stdout
    )
    assert out_afm["is_magnetic"] is True
    assert out_afm["msg_type"] == 4
    assert out_afm["n_ops"] == 96
    assert out_afm["n_irred_atoms"] == 1


def test_pyscf_sto3g_si_ibz_vs_full_bz_parity(tmp_path: Path) -> None:
    """Verify full-BZ vs IBZ/irreducible-atom equivalence and PySCF parity on Si diamond 2x2x2."""
    refs = load_json_fixture("pyscf_ae_refs.json")
    entry = refs["solids"]["si_diamond_2atom"]
    rows = np.asarray(entry["lattice_rows_bohr"], dtype=np.float64)
    cell_col_major = rows.reshape(-1).tolist()  # lattice vectors back to back (R-A12)
    base_inp: dict[str, Any] = {
        "pbc": [True, True, True],
        "cell": cell_col_major,
        "positions_bohr": entry["positions_bohr"],
        "species_indices": [0, 0],
        "atomic_numbers": [14, 14],
        "species_labels": ["Si"],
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
        "compute_forces_stress": True,
        "species": _sto3g_si_spec(),
    }

    p_full = tmp_path / "si_full.json"
    p_sym = tmp_path / "si_sym.json"
    p_full.write_text(json.dumps({**base_inp, "enable_symmetry": False}), encoding="utf-8")
    p_sym.write_text(json.dumps({**base_inp, "enable_symmetry": True}), encoding="utf-8")

    res_full = json.loads(
        subprocess.run(
            [str(_exe()), "--run-scf-gaussian", str(p_full)],
            check=True,
            capture_output=True,
            text=True,
            env=_run_env(),
        ).stdout
    )
    res_sym = json.loads(
        subprocess.run(
            [str(_exe()), "--run-scf-gaussian", str(p_sym)],
            check=True,
            capture_output=True,
            text=True,
            env=_run_env(),
        ).stdout
    )
    assert res_full["converged"] and res_sym["converged"]
    assert abs(res_sym["final_post_scf_free_e"] - res_full["final_post_scf_free_e"]) < 1.0e-8
    assert np.max(np.abs(np.array(res_sym["stress"]) - np.array(res_full["stress"]))) < 1.0e-8
    assert abs(res_sym["final_post_scf_free_e"] - float(entry["e_total_ha"])) < 2.0e-3
