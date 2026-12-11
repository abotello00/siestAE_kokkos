"""Phase 1A external-reference parity tests: NIST SRD 141, QE rVV10, and PySCF STO-3G S/T."""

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


@pytest.mark.external_refs
def test_nist_srd141_atomic_lda_parity(record_property: Callable[[str, Any], None]) -> None:
    """Verify 1D radial AE solver against NIST SRD 141 LDA (VWN5) total energies."""
    nist = load_json_fixture("nist_atoms.json")
    max_err_light = 0.0
    max_err_heavy = 0.0
    for sym, item in nist["atoms"].items():
        z = int(item["atomic_number"])
        ref_etot = float(item["energies_ha"]["LDA"]["Etot"])
        proc = subprocess.run(
            [str(_exe("cpu-serial")), "--eval-atom", str(z)],
            capture_output=True,
            text=True,
            check=True,
        )
        got = json.loads(proc.stdout)
        assert got["converged"] is True, f"{sym} failed to converge"
        err = abs(float(got["e_total_ha"]) - ref_etot)
        if z <= 18:
            max_err_light = max(max_err_light, err)
            assert err <= 1.0e-6, f"{sym} Etot err={err}"
        else:
            max_err_heavy = max(max_err_heavy, err)
            assert err <= 1.0e-5, f"{sym} Etot err={err}"
    record_property("resid:nist_lda_light_max_ha", f"{max_err_light:.3e}")
    record_property("tol:nist_lda_light_max_ha", "1.000e-06")
    record_property("resid:nist_lda_heavy_max_ha", f"{max_err_heavy:.3e}")
    record_property("tol:nist_lda_heavy_max_ha", "1.000e-05")


@pytest.mark.external_refs
def test_qe_rvv10_c_bilayer_parity(
    tmp_path: Path, record_property: Callable[[str, Any], None]
) -> None:
    """Verify FFTW3 rVV10 non-local correlation energy against Quantum ESPRESSO 7.5 fixture."""
    qe_dir = repo_root() / "tests" / "fixtures" / "qe_rvv10"
    npz = np.load(qe_dir / "c_bilayer_rho.npz")
    rho = np.asarray(npz["rho"], dtype=np.float64)
    cell = np.asarray(npz["cell"], dtype=np.float64)  # columns are lattice vectors in Bohr
    n1, n2, n3 = rho.shape
    payload = {
        "n1": int(n1),
        "n2": int(n2),
        "n3": int(n3),
        "cell": cell.T.reshape(-1).tolist(),  # column-major array[i + 3*j] == cell.T flattened
        "rho": rho.reshape(-1).tolist(),
    }
    in_path = tmp_path / "rvv10_in.json"
    in_path.write_text(json.dumps(payload), encoding="utf-8")

    proc = subprocess.run(
        [str(_exe("cpu-serial")), "--eval-rvv10", str(in_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    got = json.loads(proc.stdout)
    qe_ref_ry = 0.070718182102919
    err_ry = abs(float(got["energy_ry"]) - qe_ref_ry)
    tol_ry = 1.0e-10
    record_property("resid:qe_rvv10_c_bilayer_ry", f"{err_ry:.3e}")
    record_property("tol:qe_rvv10_c_bilayer_ry", f"{tol_ry:.3e}")
    assert err_ry <= tol_ry


@pytest.mark.external_refs
def test_pyscf_sto3g_h2o_two_center_overlap_and_kinetic(
    tmp_path: Path, record_property: Callable[[str, Any], None]
) -> None:
    """Verify all-electron Fourier-Bessel S and T matrices match PySCF STO-3G H2O."""
    mol = gto.M(
        atom="O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692",
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )
    s_ref = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
    t_ref = np.asarray(mol.intor("int1e_kin"), dtype=np.float64)

    # PySCF real spherical/Cartesian ordering for STO-3G O (1s, 2s, 2p[x,y,z]) and H (1s):
    # Our real solid harmonics for l=1 follow m = -1 (y), 0 (z), +1 (x), so permute O 2p [4,5,6] -> [5,6,4].
    # Build exact STO-3G contraction tables from PySCF's internal _basis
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
        "species": [
            {"symbol": "O", "atomic_number": 8, "shells": _species_shells("O", 12.0)},
            {"symbol": "H", "atomic_number": 1, "shells": _species_shells("H", 12.0)},
        ],
    }
    in_path = tmp_path / "h2o_sto3g.json"
    in_path.write_text(json.dumps(payload), encoding="utf-8")

    proc = subprocess.run(
        [str(_exe()), "--eval-gaussian-two-center", str(in_path)],
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_PROC_BIND": "false"},
        check=True,
    )
    got = json.loads(proc.stdout)
    s_got = np.asarray(got["S"], dtype=np.float64)
    t_got = np.asarray(got["T"], dtype=np.float64)

    # Map siesta_kokkos order [O: 1s, 2s, py(-1), pz(0), px(+1), H1: 1s, H2: 1s] -> PySCF [O: 1s, 2s, px, py, pz, H1, H2]
    perm = [0, 1, 4, 2, 3, 5, 6]
    s_perm = s_got[np.ix_(perm, perm)]
    t_perm = t_got[np.ix_(perm, perm)]

    err_s = float(np.max(np.abs(s_perm - s_ref)))
    err_t = float(np.max(np.abs(t_perm - t_ref)))
    record_property("resid:pyscf_sto3g_h2o_S_max", f"{err_s:.3e}")
    record_property("tol:pyscf_sto3g_h2o_S_max", "1.000e-07")
    record_property("resid:pyscf_sto3g_h2o_T_max", f"{err_t:.3e}")
    record_property("tol:pyscf_sto3g_h2o_T_max", "1.000e-07")
    assert err_s <= 1.0e-7
    assert err_t <= 1.0e-7
