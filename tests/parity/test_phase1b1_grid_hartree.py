"""Phase 1B-1 external-reference parity tests: Becke/SSF grid XC and multipole Hartree vs PySCF."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pyscf import dft, gto

from siesta_kokkos.runner import find_engine
from siesta_kokkos_tools.fixtures import repo_root


def _exe(preset: str | None = None) -> Path:
    """The engine: a named build directory, else ``find_engine()`` (``$SIESTA_KOKKOS_RUN``, GPU build first)."""
    return repo_root() / "build" / preset / "siesta_kokkos_run" if preset else find_engine()


@pytest.mark.external_refs
def test_pyscf_sto3g_h2o_grid_xc_and_multipole_electrostatics(
    tmp_path: Path, record_property: Callable[[str, Any], None]
) -> None:
    """Verify Becke PBE Exc/Vxc and multipole electrostatics against PySCF STO-3G H2O."""
    mol = gto.M(
        atom="O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692",
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )
    mf = dft.RKS(mol)
    mf.xc = "PBE,PBE"
    mf.grids.level = 5
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged

    dm_pyscf = np.asarray(mf.make_rdm1(), dtype=np.float64)
    ni = dft.numint.NumInt()
    n_elec_ref, exc_ref, vxc_ref = ni.nr_rks(mol, mf.grids, "PBE,PBE", dm_pyscf)
    t_mat = np.asarray(mol.intor("int1e_kin"), dtype=np.float64)
    v_nuc_mat = np.asarray(mol.intor("int1e_nuc"), dtype=np.float64)
    j_mat = np.asarray(mf.get_j(mol, dm_pyscf), dtype=np.float64)
    e_es_ref = (
        float(mol.energy_nuc())
        + float(np.sum(dm_pyscf * v_nuc_mat))
        + 0.5 * float(np.sum(dm_pyscf * j_mat))
    )
    _ = t_mat  # retained for energy-balance clarity

    # Map PySCF [O: 1s, 2s, px, py, pz, H1, H2] <-> siesta_kokkos [O: 1s, 2s, py, pz, px, H1, H2]
    perm = [0, 1, 4, 2, 3, 5, 6]
    inv_perm = [0, 1, 3, 4, 2, 5, 6]
    dm_sk = dm_pyscf[np.ix_(inv_perm, inv_perm)]

    def _species_shells(sym: str, r_cut: float) -> list[dict[str, Any]]:
        shells = []
        for entry in mol._basis[sym]:
            l_qn = int(entry[0])
            exps = [float(row[0]) for row in entry[1:]]
            coeffs = [float(row[1]) for row in entry[1:]]
            shells.append({"l": l_qn, "r_cut": r_cut, "alphas": exps, "coeffs": coeffs})
        return shells

    payload = {
        "positions_bohr": mol.atom_coords(unit="Bohr").tolist(),
        "species_indices": [0, 1, 1],
        "atomic_numbers": [8, 1, 1],
        "species_labels": ["O", "H"],
        "l_hartree": 10,
        "grid_tier": "ReallyTight",
        "dm": dm_sk.tolist(),
        "species": [
            {"symbol": "O", "atomic_number": 8, "shells": _species_shells("O", 12.0)},
            {"symbol": "H", "atomic_number": 1, "shells": _species_shells("H", 12.0)},
        ],
    }
    in_path = tmp_path / "h2o_grid_hartree.json"
    in_path.write_text(json.dumps(payload), encoding="utf-8")

    proc = subprocess.run(
        [str(_exe()), "--eval-grid-hartree", str(in_path)],
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_PROC_BIND": "false"},
        check=True,
    )
    got = json.loads(proc.stdout)

    err_ne = abs(float(got["total_electrons"]) - float(n_elec_ref))
    err_exc = abs(float(got["e_xc_ha"]) - float(exc_ref))
    vxc_perm = np.asarray(got["v_xc"], dtype=np.float64)[np.ix_(perm, perm)]
    err_vxc = float(np.max(np.abs(vxc_perm - vxc_ref)))
    err_es = abs(float(got["e_electrostatic_total_ha"]) - e_es_ref)

    record_property("resid:pyscf_sto3g_h2o_nelec", f"{err_ne:.3e}")
    record_property("tol:pyscf_sto3g_h2o_nelec", "1.000e-06")
    record_property("resid:pyscf_sto3g_h2o_pbe_exc_ha", f"{err_exc:.3e}")
    record_property("tol:pyscf_sto3g_h2o_pbe_exc_ha", "1.000e-06")
    record_property("resid:pyscf_sto3g_h2o_pbe_vxc_max_ha", f"{err_vxc:.3e}")
    record_property("tol:pyscf_sto3g_h2o_pbe_vxc_max_ha", "1.000e-06")
    record_property("resid:pyscf_sto3g_h2o_electrostatic_ha", f"{err_es:.3e}")
    record_property("tol:pyscf_sto3g_h2o_electrostatic_ha", "1.000e-05")

    assert err_ne <= 1.0e-6
    assert err_exc <= 1.0e-6
    assert err_vxc <= 1.0e-6
    assert err_es <= 1.0e-5
