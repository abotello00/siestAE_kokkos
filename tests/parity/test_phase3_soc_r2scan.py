"""Phase 3 external-reference parity tests: r2SCAN, ZORA-SOC, NC/SOC Co hcp, & basis optimizer."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from pyscf import dft, gto
from pyscf.data.nist import BOHR as ANGSTROM_PER_BOHR

from siesta_kokkos.runner import find_engine
from siesta_kokkos_tools.fixtures import repo_root

BOHR_PER_ANGSTROM = 1.0 / float(ANGSTROM_PER_BOHR)


def _exe(preset: str | None = None) -> Path:
    """The engine: a named build directory, else ``find_engine()`` (``$SIESTA_KOKKOS_RUN``, GPU build first)."""
    return repo_root() / "build" / preset / "siesta_kokkos_run" if preset else find_engine()


def _run_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("OMP_PROC_BIND", "false")
    return env


def _sto3g_spec_for_mol(mol: gto.Mole, r_cut: float = 12.0) -> list[dict[str, Any]]:
    """Build STO-3G radial Gaussian species definitions matching PySCF."""
    species: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ia in range(mol.natm):
        sym = mol.atom_pure_symbol(ia)
        if sym in seen:
            continue
        seen.add(sym)
        z = int(mol.atom_charge(ia))
        shells = []
        for entry in mol._basis[sym]:
            l_qn = int(entry[0])
            alphas = [float(row[0]) for row in entry[1:]]
            coeffs = [float(row[1]) for row in entry[1:]]
            r_shell = min(r_cut, max(3.5, float(np.sqrt(-np.log(1.0e-10) / min(alphas)))))
            shells.append({"l": l_qn, "r_cut": r_shell, "alphas": alphas, "coeffs": coeffs})
        species.append({"symbol": sym, "atomic_number": z, "shells": shells})
    return species


def test_pyscf_sto3g_h2o_r2scan_parity(tmp_path: Path) -> None:
    """Compare device-native r2SCAN SCF total energy on STO-3G H2O against PySCF r2SCAN."""
    coords_bohr = [
        [0.0, 0.0, 0.2216],
        [0.0, 1.4304, -0.8865],
        [0.0, -1.4304, -0.8865],
    ]
    coords_ang = np.asarray(coords_bohr, dtype=np.float64) / BOHR_PER_ANGSTROM
    atom_str = "; ".join(
        f"{sym} {x:.12f} {y:.12f} {z:.12f}"
        for sym, (x, y, z) in zip(["O", "H", "H"], coords_ang, strict=True)
    )
    mol = gto.M(atom=atom_str, basis="sto-3g", unit="Angstrom", spin=0, verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "r2scan"
    mf.grids.level = 5
    mf.conv_tol = 1.0e-11
    e_pyscf = float(mf.kernel())
    assert mf.converged

    inp = {
        "pbc": [False, False, False],
        "cell": [30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0],
        "positions_bohr": coords_bohr,
        "species_indices": [0, 1, 1],
        "atomic_numbers": [8, 1, 1],
        "species_labels": ["O", "H"],
        "xc_functional": "mgga_r2scan",
        "grid_tier": "Tight",
        "l_hartree": 10,
        "electronic_temperature_k": 0.0,
        "dm_tol": 1.0e-8,
        "h_tol": 1.0e-8,
        "e_tol_ha": 1.0e-9,
        "compute_forces_stress": True,
        "species": _sto3g_spec_for_mol(mol),
    }
    p_inp = tmp_path / "h2o_r2scan.json"
    p_inp.write_text(json.dumps(inp), encoding="utf-8")
    out = json.loads(
        subprocess.run(
            [str(_exe()), "--run-scf-gaussian", str(p_inp)],
            check=True,
            capture_output=True,
            text=True,
            env=_run_env(),
        ).stdout
    )
    assert out["converged"] is True
    assert out["dm_out_recomputed"] is True
    assert abs(float(out["final_post_scf_free_e"]) - e_pyscf) < 5.0e-4


def test_co_hcp_collinear_nc_soc_cli_parity(tmp_path: Path) -> None:
    """Verify Co hcp CLI collinear/NC/ZORA-SOC execution and symmetry-on vs symmetry-off spread."""
    a_co = 4.7377
    c_co = 7.6900
    sq3_2 = 0.5 * math.sqrt(3.0)
    cell_co = [a_co, 0.0, 0.0, -0.5 * a_co, sq3_2 * a_co, 0.0, 0.0, 0.0, c_co]
    mat_co = np.asarray(cell_co, dtype=np.float64).reshape(3, 3, order="F")
    pos_co = [
        (mat_co @ np.array([1.0 / 3.0, 2.0 / 3.0, 0.25])).tolist(),
        (mat_co @ np.array([2.0 / 3.0, 1.0 / 3.0, 0.75])).tolist(),
    ]

    for nspin_mode, rel_mode in [(4, "atomic_zora"), (8, "zora_soc")]:
        outputs: dict[bool, dict[str, Any]] = {}
        for use_sym in (False, True):
            case = {
                "structure": {
                    "cell": cell_co,
                    "positions": pos_co,
                    "species_indices": [0, 0],
                    "atomic_numbers": [27, 27],
                    "species_labels": ["Co"],
                    "initial_moments": [[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]],
                    "pbc": [True, True, True],
                },
                "config": {
                    "nspin": nspin_mode,
                    "xc_functional": "gga_pbe",
                    "relativistic_mode": rel_mode,
                    "grid_tier": "intermediate",
                    "l_hartree": 6,
                    "ewald_lmax": 6,
                    "electronic_temperature_k": 300.0,
                    "w_base": 0.10,
                    "max_scf_iter": 100,
                    "dm_tol": 1.0e-6,
                    "h_tol": 1.0e-6,
                    "enable_symmetry": use_sym,
                    "basis_tier": "SZ",
                    "kmesh": [2, 2, 2],
                },
            }
            if nspin_mode == 8:
                # Symmetry parity only, as in the C++ test: with the j-resolved core this SZ,
                # intermediate-grid, 300 K metal stalls at dm ~1e-5 (OPEN_ISSUES A16).
                case["config"]["soc_core_j_half"] = False
            p_case = tmp_path / f"co_{nspin_mode}_{use_sym}.json"
            p_case.write_text(json.dumps(case), encoding="utf-8")
            outputs[use_sym] = json.loads(
                subprocess.run(
                    [str(_exe()), "--run-scf", str(p_case)],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=_run_env(),
                ).stdout
            )
            assert outputs[use_sym]["outcome"] == "converged"
            assert outputs[use_sym]["dm_out_recomputed"] is True

        e_full = float(outputs[False]["final_post_scf_free_e"])
        e_sym = float(outputs[True]["final_post_scf_free_e"])
        assert abs(e_sym - e_full) * 27.211386245988 <= 2.0e-4


def test_cli_optimize_basis_enthalpy(tmp_path: Path) -> None:
    """Verify CLI --optimize-basis strictly reduces Junquera enthalpy on H2O."""
    case = {
        "structure": {
            "cell": [25.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0],
            "positions": [[0.0, 0.0, 0.22], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]],
            "species_indices": [0, 1, 1],
            "atomic_numbers": [8, 1, 1],
            "species_labels": ["O", "H"],
            "pbc": [False, False, False],
        },
        "config": {
            "nspin": 1,
            "xc_functional": "gga_pbe",
            "relativistic_mode": "atomic_zora",
            "grid_tier": "intermediate",
            "l_hartree": 6,
            "electronic_temperature_k": 0.0,
            "dm_tol": 1.0e-6,
            "h_tol": 1.0e-6,
            "basis_tier": "SZ",
            "pressure_ha_per_bohr3": 0.002,
            "max_opt_evals": 18,
        },
    }
    p_case = tmp_path / "opt_h2o.json"
    p_case.write_text(json.dumps(case), encoding="utf-8")
    out = json.loads(
        subprocess.run(
            [str(_exe()), "--optimize-basis", str(p_case)],
            check=True,
            capture_output=True,
            text=True,
            env=_run_env(),
        ).stdout
    )
    assert out["n_evals"] >= 4
    assert float(out["optimal_enthalpy_ha"]) < float(out["initial_enthalpy_ha"])
    assert len(out["optimal_rcuts"]) == 3
