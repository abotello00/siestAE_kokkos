"""SIESTA ``.ion.nc`` export (OPEN_ISSUES F4, D-027) against a file written by SIESTA itself.

Theory:
    ``make_ion_nc`` keeps the pseudopotential tables of a SIESTA species file and rebuilds the basis from the
    pseudo-atom with the file's own KB projectors. With SIESTA's conventions (hard wall at SIESTA's radii, its
    split-norm criterion and its perturbative polarisation) the first-zeta orbitals and V_na must agree with
    SIESTA's, which builds them from the semilocal potentials: the differences measure KB versus semilocal.
    ``ion_from_psml`` builds the pseudopotential tables from the PSML file itself, on Siesta's grid with its
    cutoff rules and Siesta's own construction of the local charge.

Algorithm:
    ``tests/fixtures/siesta_Si_dzp.ion.nc`` (SIESTA 5.4.2, PseudoDojo Si, DZP; provenance and the SIESTA energies
    with both bases in ``siesta_refs.json``) is read, regenerated and compared table by table, and rebuilt from
    ``tests/fixtures/pseudodojo_Si.psml``, the PSML file SIESTA read.

Invariants:
    - Round trip of the NetCDF file is exact.
    - Free Si 3s/3p: -0.39735 / -0.14996 Ha (PBE all-electron 3s/3p of the reference configuration).
    - First zetas within 3 % (L2) of SIESTA's, the SIESTA-style polarisation within 6 %, V_na within 0.03 Ry.
    - From PSML: SIESTA's cutoffs exactly; reduced_vlocal to 1e-12, chlocal 1e-7, projectors 1e-4, Self_energy
      1e-6 (relative).

SIESTA/AE Mapping:
    SIESTA ``user-basis-netcdf true`` reads the files written here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from siesta_kokkos.ion import (
    ae_valence_shells,
    default_shells,
    ion_from_psml,
    make_ion_nc,
    read_ion_nc,
    siesta_valence_n,
    write_ion_nc,
)
from siesta_kokkos.psml import read_psml
from siesta_kokkos.runner import find_engine

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TEMPLATE = FIXTURES / "siesta_Si_dzp.ion.nc"
PSML = FIXTURES / "pseudodojo_Si.psml"


def _engine_available() -> bool:
    try:
        find_engine()
    except FileNotFoundError:
        return False
    return True


def _orbital(ion_vars: dict[str, np.ndarray], i: int, r: np.ndarray) -> np.ndarray:
    rc, f, ll = ion_vars["cutoff"][i], ion_vars["orb"][i], int(ion_vars["orbnl_l"][i])
    return np.interp(r, np.linspace(0.0, rc, len(f)), f, right=0.0) * r**ll


def test_fixture_provenance_and_round_trip(tmp_path: Path) -> None:
    """The fixture is the file recorded in siesta_refs.json, and read/write is exact."""
    import hashlib

    ref = json.loads((FIXTURES / "siesta_refs.json").read_text())["si_ion_nc"]
    assert hashlib.sha256(TEMPLATE.read_bytes()).hexdigest() == ref["sha256"]
    ion = read_ion_nc(TEMPLATE)
    out = tmp_path / "copy.ion.nc"
    write_ion_nc(out, ion)
    again = read_ion_nc(out)
    assert again.attributes.keys() == ion.attributes.keys()
    for k, v in ion.variables.items():
        assert np.array_equal(again.variables[k], v), k
    assert again.var_attributes["vna"] == ion.var_attributes["vna"]


def test_shell_layout_and_ae_valence_mapping() -> None:
    """SIESTA's DZP layout of Si: 3s DZ, 3p DZ + polarisation; all-electron valence shells by aufbau order."""
    shells = read_ion_nc(TEMPLATE).orbital_shells()
    assert [(s["n"], s["l"], s["nzeta"], s.get("polarize", False)) for s in shells] == [(3, 0, 2, False),
                                                                                         (3, 1, 2, True)]
    assert ae_valence_shells(shells) == [(3, 0), (3, 1)]
    fe = [{"n": 3, "l": 0}, {"n": 4, "l": 0}, {"n": 3, "l": 1}, {"n": 3, "l": 2}]
    assert ae_valence_shells(fe) == [(4, 0), (3, 2)]
    w = [{"n": 5, "l": 0}, {"n": 6, "l": 0}, {"n": 5, "l": 1}, {"n": 5, "l": 2}]
    assert ae_valence_shells(w) == [(6, 0), (5, 2)]


@pytest.mark.skipif(not _engine_available(), reason="siesta_kokkos_run not built")
def test_siesta_conventions_reproduce_siesta_basis(tmp_path: Path) -> None:
    """Regenerated with SIESTA's conventions, the basis and V_na match SIESTA's own to the KB-vs-semilocal level."""
    out = tmp_path / "Si.ion.nc"
    rep = make_ion_nc(TEMPLATE, out, hard_confinement=True, split_convention="siesta", polarization="siesta")
    assert rep["free_eigenvalues_ha"] == pytest.approx([-0.39735, -0.14996], abs=2e-4)
    assert rep["basis_charge"] == pytest.approx(4.0, abs=1e-3)
    a, b = read_ion_nc(TEMPLATE), read_ion_nc(out)
    for k in ("proj", "pjnl_ekb", "chlocal", "reduced_vlocal", "core"):
        assert np.array_equal(a.variables[k], b.variables[k]), k
    assert b.attributes["Self_energy"] == a.attributes["Self_energy"]
    assert int(b.attributes["Number_of_orbitals"]) == 13
    va, vb = a.variables, b.variables
    key = {(int(va["orbnl_n"][i]), int(va["orbnl_l"][i]), int(va["orbnl_z"][i])): i for i in range(len(va["orb"]))}
    r = np.linspace(0.0, 8.0, 4000)
    for j in range(len(vb["orb"])):
        i = key[(int(vb["orbnl_n"][j]), int(vb["orbnl_l"][j]), int(vb["orbnl_z"][j]))]
        diff = np.sqrt(np.trapezoid((_orbital(va, i, r) - _orbital(vb, j, r)) ** 2 * r**2, r))
        tol = 0.03 if int(vb["orbnl_z"][j]) == 1 and not vb["orbnl_ispol"][j] else 0.15
        if vb["orbnl_ispol"][j]:
            tol = 0.06
        assert diff < tol, (j, diff)
    ca, cb = a.var_attributes["vna"]["Vna_cutoff"], b.var_attributes["vna"]["Vna_cutoff"]
    assert cb == pytest.approx(ca, rel=1e-6)
    vna_a = np.interp(r, np.linspace(0, ca, 500), va["vna"], right=0.0)
    vna_b = np.interp(r, np.linspace(0, cb, 500), vb["vna"], right=0.0)
    assert np.max(np.abs(vna_a - vna_b)) < 0.03


@pytest.mark.skipif(not _engine_available(), reason="siesta_kokkos_run not built")
def test_radii_and_conventions_of_the_all_electron_basis(tmp_path: Path) -> None:
    """Explicit radii are used as given; the all-electron conventions give soft, tapered, normalised orbitals."""
    out = tmp_path / "Si.ion.nc"
    rep = make_ion_nc(TEMPLATE, out, {(3, 0): 6.19, (3, 1): 7.55})
    assert rep["rc_bohr"] == pytest.approx([6.19, 7.55])
    v = read_ion_nc(out).variables
    r = np.linspace(0.0, 8.0, 8000)
    for i in range(len(v["orb"])):
        phi = _orbital(v, i, r)
        assert np.trapezoid(phi**2 * r**2, r) == pytest.approx(1.0, abs=2e-3)
        rc = v["cutoff"][i]
        assert abs(v["orb"][i][-2]) < 1e-3 * np.max(np.abs(v["orb"][i]))  # tapered to zero at rc
        assert rc <= 7.55 + 1e-9
    with pytest.raises(ValueError):
        make_ion_nc(TEMPLATE, out, {(4, 0): 6.0})


@pytest.mark.skipif(not _engine_available(), reason="siesta_kokkos_run not built")
def test_tier_export_layout(tmp_path: Path) -> None:
    """Confined-spectrum export: Si tier2 is s3p3d2f1 (29 orbitals), one sphere, populations on 3s and 3p; lmax caps l."""
    out = tmp_path / "Si.ion.nc"
    rep = make_ion_nc(TEMPLATE, out, tier=2)
    assert len(rep["rc_bohr"]) == 1 and 6.0 < rep["rc_bohr"][0] < 7.5
    v = read_ion_nc(out).variables
    counts = np.bincount(v["orbnl_l"], minlength=4)
    assert counts.tolist() == [3, 3, 2, 1]
    assert int(read_ion_nc(out).attributes["Number_of_orbitals"]) == 29
    assert np.allclose(v["cutoff"], rep["rc_bohr"][0])
    assert sorted(v["orbnl_pop"][v["orbnl_pop"] > 0].tolist()) == [2.0, 2.0]
    make_ion_nc(TEMPLATE, out, tier=2, lmax=2)  # for SIESTA builds whose DM symmetrisation stops at f
    assert np.bincount(read_ion_nc(out).variables["orbnl_l"]).tolist() == [3, 3, 2]
    with pytest.raises(ValueError):
        make_ion_nc(TEMPLATE, out, tier=5)


def test_psml_tables_reproduce_siesta() -> None:
    """From the PSML file alone: Siesta's cutoffs and local tables exactly, projectors to 1e-4."""
    import hashlib

    ref = json.loads((FIXTURES / "siesta_refs.json").read_text())["si_psml"]
    assert hashlib.sha256(PSML.read_bytes()).hexdigest() == ref["sha256"]
    a, b = read_ion_nc(TEMPLATE), ion_from_psml(PSML)
    va, vb = a.variables, b.variables
    for k in ("Element", "Atomic_number", "Valence_charge", "Number_of_projectors", "L_max_projs", "Core_flag"):
        assert b.attributes[k] == a.attributes[k], k
    assert b.attributes["Self_energy"] == pytest.approx(a.attributes["Self_energy"], rel=1e-6)
    for var, cut in (("reduced_vlocal", "Reduced_vlocal_cutoff"), ("chlocal", "Chlocal_cutoff"),
                     ("core", "Core_cutoff")):
        assert b.var_attributes[var][cut] == pytest.approx(a.var_attributes[var][cut], rel=1e-12), var
    assert np.allclose(vb["kbcutoff"], va["kbcutoff"], rtol=1e-12)
    assert np.array_equal(vb["pjnl_l"], va["pjnl_l"]) and np.array_equal(vb["pjnl_n"], va["pjnl_n"])
    assert np.allclose(vb["pjnl_ekb"], va["pjnl_ekb"], rtol=1e-12)
    assert np.max(np.abs(vb["reduced_vlocal"] - va["reduced_vlocal"])) < 1e-12
    # Siesta's own construction of the local charge (its equations of state depend on it, D-027)
    assert np.max(np.abs(vb["chlocal"] - va["chlocal"])) < 1e-7 * np.max(np.abs(va["chlocal"]))
    assert np.max(np.abs(vb["core"] - va["core"])) < 1e-5 * np.max(va["core"])
    for i in range(len(va["proj"])):
        assert np.max(np.abs(vb["proj"][i] - va["proj"][i])) < 1e-4 * np.max(np.abs(va["proj"][i])), i


def test_psml_default_layout_matches_siesta() -> None:
    """Siesta's semicore rule (CNFIG) and DZP layout: the shells of Siesta's own file, populations from PSML."""
    assert siesta_valence_n(26)[:3] == [4, 4, 3]
    assert siesta_valence_n(74)[:3] == [6, 6, 5]
    assert siesta_valence_n(82)[:3] == [6, 6, 6]
    shells = default_shells(read_psml(PSML), "DZP")
    ref = read_ion_nc(TEMPLATE).orbital_shells()
    key = [(s["n"], s["l"], s["nzeta"], s["population"], s.get("polarize", False)) for s in shells]
    assert key == [(s["n"], s["l"], s["nzeta"], s["population"], s.get("polarize", False)) for s in ref]
    assert [s["nzeta"] for s in default_shells(read_psml(PSML), "SZ")] == [1, 1]


@pytest.mark.skipif(not _engine_available(), reason="siesta_kokkos_run not built")
def test_make_ion_nc_from_psml(tmp_path: Path) -> None:
    """A PSML template gives the same basis as Siesta's file at the same radii (tables agree to 1e-4)."""
    radii = {(s["n"], s["l"]): s["rc_bohr"] for s in read_ion_nc(TEMPLATE).orbital_shells()}
    kw = {"hard_confinement": True, "split_convention": "siesta", "polarization": "siesta"}
    a, b = tmp_path / "tmpl.ion.nc", tmp_path / "psml.ion.nc"
    make_ion_nc(TEMPLATE, a, radii, **kw)
    rep = make_ion_nc(PSML, b, radii, **kw)
    assert rep["basis_charge"] == pytest.approx(4.0, abs=1e-3)
    va, vb = read_ion_nc(a).variables, read_ion_nc(b).variables
    assert np.array_equal(va["orbnl_l"], vb["orbnl_l"]) and np.allclose(va["cutoff"], vb["cutoff"])
    assert np.max(np.abs(va["orb"] - vb["orb"])) < 1e-4
    assert np.max(np.abs(va["vna"] - vb["vna"])) < 1e-4
