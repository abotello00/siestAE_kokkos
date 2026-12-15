"""User interface: ``.fdf`` reader, ``Calculation``/``Results`` units, the ``siesta-kokkos`` command.

Theory:
    The Python layer only translates; it must reproduce the engine's numbers exactly in converted units and read
    SIESTA-style inputs the way SIESTA does (unit handling, label normalisation, fractional coordinates,
    ``BandLines`` scales).

Algorithm:
    Parser tests run without the engine; run tests compare ``Calculation.run`` with a direct engine run on the
    same ``case.json`` and check unit conversions, file writers and exit codes on a small Si cell.

Invariants:
    - All tests are ``self_consistent_only`` (no external reference): they test translation, not physics.

SIESTA/AE Mapping:
    SIESTA fdf conventions (manual, "The flexible data format").
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import siesta_kokkos as sk
from siesta_kokkos.runner import find_engine, run_case
from siesta_kokkos.units import BOHR_ANG, HA_PER_BOHR3_GPA, HA_PER_BOHR_EV_PER_ANG, HARTREE_EV

pytestmark = pytest.mark.self_consistent_only

SI_FDF = """\
SystemName  Silicon
System-Label  si          # label normalisation: '-' ignored
%block Chemical_Species_Label
  1 14 Si
%endblock Chemical_Species_Label
LatticeConstant 5.43 Ang
%block LatticeVectors
 0.0 0.5 0.5
 0.5 0.0 0.5
 0.5 0.5 0.0
%endblock LatticeVectors
AtomicCoordinatesFormat ScaledByLatticeVectors
%block AtomicCoordinatesAndAtomicSpecies
 0.00 0.00 0.00 1
 0.25 0.25 0.25 1
%endblock AtomicCoordinatesAndAtomicSpecies
PAO.BasisSize SZ
SK.Grid light
%block kgrid.MonkhorstPack
 2 0 0 0.0
 0 2 0 0.0
 0 0 2 0.0
%endblock kgrid.MonkhorstPack
MeshCutof 300 Ry
"""


def _engine_available() -> bool:
    try:
        find_engine()
    except FileNotFoundError:
        return False
    return True


needs_engine = pytest.mark.skipif(not _engine_available(), reason="siesta_kokkos_run not built")


def test_fdf_geometry_units_and_unused_keywords() -> None:
    """Fractional coordinates, Angstrom lattice constant, normalised labels, unused-keyword report."""
    inp = sk.read_fdf_text(SI_FDF)
    st = inp.calculation.structure
    assert inp.calculation.label == "si"
    assert st.is_periodic and st.symbols == ("Si", "Si")
    assert np.allclose(st.cell[0], [0.0, 2.715, 2.715])
    assert np.allclose(st.positions[1], [1.3575, 1.3575, 1.3575])
    assert inp.calculation.settings.kmesh == (2, 2, 2)
    assert inp.calculation.settings.basis == "SZ" and inp.calculation.settings.grid == "light"
    assert inp.unused == ["MeshCutof"]


def test_fdf_molecule_spin_and_bandlines() -> None:
    """No lattice -> molecule; Spin, DM.InitSpin, temperature in eV; BandLines in pi/a and reciprocal units."""
    mol = sk.read_fdf_text(
        "%block ChemicalSpeciesLabel\n 1 8 O\n%endblock ChemicalSpeciesLabel\n"
        "AtomicCoordinatesFormat Ang\n%block AtomicCoordinatesAndAtomicSpecies\n"
        " 0 0 0 1\n 0 0 1.21 1\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
        "Spin polarized\n%block DM.InitSpin\n 1 +\n 2 1.0\n%endblock DM.InitSpin\n"
        "ElectronicTemperature 0.025852 eV\n"
    )
    c = mol.calculation
    assert not c.structure.is_periodic
    assert c.settings.nspin == 2 and c.structure.magnetic_moments == (2.0, 1.0)  # "+": Hund's rule, O 2p4
    assert abs(c.settings.temperature_k - 300.0) < 0.1
    base = SI_FDF.replace("MeshCutof 300 Ry\n", "")
    pi_a = sk.read_fdf_text(base + "%block BandLines\n 1 0 0 0 G\n 10 0 2 0 X\n%endblock BandLines\n")
    rec = sk.read_fdf_text(base + "BandLinesScale ReciprocalLatticeVectors\n"
                           "%block BandLines\n 1 0 0 0 G\n 10 0.5 0 0.5 X\n%endblock BandLines\n")
    assert pi_a.band_path is not None and rec.band_path is not None
    assert np.allclose(pi_a.band_path.corners[1], [0.5, 0.0, 0.5])  # X = (2 pi/a)(0,1,0)
    assert np.allclose(pi_a.band_path.corners, rec.band_path.corners)


def test_settings_validation() -> None:
    """Invalid names and inconsistent spin-orbit settings are rejected."""
    with pytest.raises(ValueError):
        sk.Settings(xc="B3LYP")
    with pytest.raises(ValueError):
        sk.Settings(spin="spin-orbit", relativity="zora")
    assert sk.Settings(spin="spin-orbit").relativistic_mode == "zora_soc"
    assert sk.Settings(relativity="none").relativistic_mode == "non_relativistic"
    with pytest.raises(ValueError):  # case-insensitive (R-U5)
        sk.Settings(relativity="ZORA-SOC")
    assert sk.Settings(spin="spin-orbit", relativity="ZORA-SOC").relativistic_mode == "zora_soc"


def test_mixed_periodicity_rejected() -> None:
    """Slabs and wires (mixed pbc) are rejected: the Ewald sum is three-dimensional (R-P4)."""
    with pytest.raises(ValueError):
        sk.Structure(["Si"], [[0.0, 0.0, 0.0]], np.eye(3) * 5.0, (True, True, False))
    assert sk.Structure(["Si"], [[0.0, 0.0, 0.0]], np.eye(3) * 5.0, (True, True, True)).is_periodic


def test_confined_spectrum_basis_settings() -> None:
    """``tier1``..``tier4`` and ``s3p3d2f1`` map to the engine's confined-spectrum keys (A8)."""
    cfg = sk.Settings(basis="tier2", basis_radius_ang=3.7).to_config(periodic=True)
    assert cfg["spectrum_tier"] == 2
    assert cfg["spectrum_rc_bohr"] == pytest.approx(3.7 / BOHR_ANG)
    assert cfg["basis_tier"] == "DZP"
    cfg = sk.Settings(basis="s3p3d2f1").to_config(periodic=True)
    assert cfg["spectrum_per_l"] == [3, 3, 2, 1]
    assert "spectrum_rc_bohr" not in cfg
    assert sk.Settings(basis="p2s1").to_config(periodic=True)["spectrum_per_l"] == [1, 2]
    assert "spectrum_tier" not in sk.Settings(basis="TZP").to_config(periodic=True)
    with pytest.raises(ValueError):
        sk.Settings(basis="tier9")
    with pytest.raises(ValueError):
        sk.Settings(basis="DZP", basis_radius_ang=3.7)


@needs_engine
def test_calculation_matches_direct_engine_run_and_units() -> None:
    """``Calculation.run`` equals a direct engine run of ``to_case()``, converted to eV/Ang/GPa."""
    calc = sk.read_fdf_text(SI_FDF).calculation
    res = calc.run()
    raw = run_case(calc.to_case())
    assert res.converged
    assert res.energy_ev == pytest.approx(raw["energy_components"]["e_total"] * HARTREE_EV, abs=1e-9)
    assert res.free_energy_ev == pytest.approx(raw["final_post_scf_free_e"] * HARTREE_EV, abs=1e-9)
    f = np.asarray(raw["forces"]) * HA_PER_BOHR_EV_PER_ANG
    assert np.allclose(res.forces_ev_ang, f, atol=1e-12)
    s = np.asarray(raw["stress"]).reshape(3, 3) * HA_PER_BOHR3_GPA
    assert res.pressure_gpa == pytest.approx(-np.trace(s) / 3.0, abs=1e-12)
    assert res.eigenvalues_ev.shape == (1, len(res.kpoints), res.n_orbitals)
    assert res.n_electrons == pytest.approx(28.0)
    assert len(res.scf_history) == res.n_iterations
    assert BOHR_ANG * 1.8897261245650618 == pytest.approx(1.0)


@needs_engine
def test_band_path_gamma_equals_scf_gamma() -> None:
    """Non-SCF band energies at Gamma equal the SCF eigenvalues at Gamma (first k of a Gamma-centred mesh)."""
    calc = sk.read_fdf_text(SI_FDF).calculation
    res = calc.run(bands=sk.BandPath.from_labels("fcc", "G-X", n_points=4))
    assert res.bands is not None
    assert np.allclose(res.kpoints[0], 0.0)
    assert np.allclose(res.bands.energies_ev[0, 0], res.eigenvalues_ev[0, 0], atol=1e-6)


@needs_engine
def test_cli_check_run_and_files(tmp_path: Path) -> None:
    """``--check`` exit 3 with the typo reported; a run exits 0 and writes the SIESTA-format files."""
    fdf = tmp_path / "si.fdf"
    fdf.write_text(SI_FDF, encoding="utf-8")
    cmd = [sys.executable, "-m", "siesta_kokkos", str(fdf)]
    pkg = str(Path(sk.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (pkg, os.environ.get("PYTHONPATH")) if p)}
    chk = subprocess.run([*cmd, "--check"], capture_output=True, text=True, cwd=tmp_path, env=env, check=False)
    assert chk.returncode == 3 and "MeshCutof" in chk.stdout
    run = subprocess.run([*cmd, "--threads", "2"], capture_output=True, text=True, cwd=tmp_path, env=env,
                         check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "SCF converged" in run.stdout
    for ext in ("json", "FA", "EIG", "XV"):
        assert (tmp_path / f"si.{ext}").is_file()
    summary = json.loads((tmp_path / "si.json").read_text(encoding="utf-8"))
    assert summary["units"]["energy"] == "eV" and summary["outcome"] == "converged"


def test_default_kshift_and_fdf_shift_column() -> None:
    """Even meshes are shifted by default, odd ones Gamma-centred; an explicit fdf shift column is kept."""
    assert sk.Settings(kmesh=(4, 4, 4)).effective_kshift() == [0.5, 0.5, 0.5]
    assert sk.Settings(kmesh=(3, 4, 1)).effective_kshift() == [0.0, 0.5, 0.0]
    assert sk.Settings(kmesh=(4, 4, 4), kshift=(0.0, 0.0, 0.0)).effective_kshift() == [0.0, 0.0, 0.0]
    explicit = sk.read_fdf_text(SI_FDF).calculation.settings
    assert explicit.effective_kshift() == [0.0, 0.0, 0.0]
    implicit = sk.read_fdf_text(SI_FDF.replace(" 2 0 0 0.0\n 0 2 0 0.0\n 0 0 2 0.0", " 2 0 0\n 0 2 0\n 0 0 2"))
    assert implicit.calculation.settings.effective_kshift() == [0.5, 0.5, 0.5]


def test_valence_radii_settings_and_fdf_block() -> None:
    """Explicit first-zeta radii (OPEN_ISSUES E4): validation, case.json in Bohr, FDF block units."""
    s = sk.Settings(basis="DZP", valence_radii_ang={"Si": [3.5, 4.2]})
    case = sk.Calculation(sk.read_fdf_text(SI_FDF).calculation.structure, s).to_case()
    assert case["config"]["valence_rcuts_bohr"]["Si"] == pytest.approx([3.5 / BOHR_ANG, 4.2 / BOHR_ANG])
    with pytest.raises(ValueError):
        sk.Settings(basis="tier2", valence_radii_ang={"Si": [3.5, 4.2]})
    with pytest.raises(ValueError):
        sk.Settings(valence_radii_ang={"Si": [-1.0, 4.2]})
    ang = sk.read_fdf_text(SI_FDF + "%block SK.ValenceRadii\n Si 3.5 4.2\n%endblock SK.ValenceRadii\n")
    bohr = sk.read_fdf_text(SI_FDF + "%block SK.ValenceRadii\n Si 6.6 7.9 Bohr\n%endblock SK.ValenceRadii\n")
    assert ang.calculation.settings.valence_radii_ang == {"Si": (3.5, 4.2)}
    assert bohr.calculation.settings.valence_radii_ang["Si"] == pytest.approx((6.6 * BOHR_ANG, 7.9 * BOHR_ANG))
    assert "SK.ValenceRadii" not in ang.unused


@needs_engine
def test_valence_radii_reach_the_engine() -> None:
    """The engine builds the first-zeta functions at the given radii (reported as rcut_bohr)."""
    calc = sk.read_fdf_text(SI_FDF).calculation
    base = calc.settings
    from dataclasses import replace
    radii = (3.3, 4.0)
    res = sk.Calculation(calc.structure, replace(base, basis="SZ", forces=False,
                                                  valence_radii_ang={"Si": radii})).run()
    rc = sorted({round(f["rcut_bohr"], 3) for f in res.raw["basis"][0]["radial_functions"] if not f["core"]})
    # r_cut is snapped to the next point of the logarithmic radial grid (< 0.5 %).
    assert rc == pytest.approx([r / BOHR_ANG for r in radii], rel=5e-3)
    assert res.raw["overlap_lowdin_kpoints"] == 0
    assert 0.0 < res.raw["overlap_rcond_min"] <= 1.0


@needs_engine
def test_tight_binding_export_reproduces_engine_bands(tmp_path: Path) -> None:
    """The exported H(T), S(T) give the engine's band energies at arbitrary k (OPEN_ISSUES F3)."""
    calc = sk.read_fdf_text(SI_FDF).calculation
    path = sk.BandPath.from_labels("fcc", "G-X-W-L", n_points=8)
    tb_file = tmp_path / "si_tb.json"
    res = calc.run(bands=path, tight_binding=tb_file)
    tb = sk.load_tight_binding(tb_file)
    assert tb.n_orb == res.raw["n_orb"] and tb.nspin == 1
    assert tb.fermi_energy_ha == pytest.approx(res.raw["fermi_energy_ha"])
    assert res.bands is not None
    for ik in (0, 3, len(res.bands.kpoints) - 1):
        e_tb = tb.eigenvalues(res.bands.kpoints[ik]) * HARTREE_EV
        assert e_tb == pytest.approx(res.bands.energies_ev[0][ik], abs=1e-7)


def test_frozen_core_electrons_settings_and_fdf() -> None:
    """Per-species frozen core (OPEN_ISSUES A7): validation, case.json and the FDF block."""
    s = sk.Settings(frozen_core_electrons={"Si": 10})
    case = sk.Calculation(sk.read_fdf_text(SI_FDF).calculation.structure, s).to_case()
    assert case["config"]["frozen_core_electrons"] == {"Si": 10}
    with pytest.raises(ValueError):
        sk.Settings(frozen_core_electrons={"Si": -2})
    fdf = sk.read_fdf_text(SI_FDF + "%block SK.FrozenCoreElectrons\n Si 10\n%endblock SK.FrozenCoreElectrons\n")
    assert fdf.calculation.settings.frozen_core_electrons == {"Si": 10}
    assert "SK.FrozenCoreElectrons" not in fdf.unused


@needs_engine
def test_frozen_core_tight_binding_reproduces_engine_bands(tmp_path: Path) -> None:
    """Frozen core: the engine's valence bands are those of the core-projected problem, also from H(T), S(T)."""
    calc = sk.read_fdf_text(SI_FDF).calculation
    from dataclasses import replace
    s = replace(calc.settings, frozen_core_electrons={"Si": 10}, forces=False)
    path = sk.BandPath.from_labels("fcc", "G-X", n_points=4)
    tb_file = tmp_path / "si_fc_tb.json"
    res = sk.Calculation(calc.structure, s).run(bands=path, tight_binding=tb_file)
    assert res.raw["n_frozen_core_orbitals"] == 10
    tb = sk.load_tight_binding(tb_file)
    assert sum(o["frozen"] for o in tb.orbitals) == 10
    assert res.bands is not None
    for ik in range(len(res.bands.kpoints)):
        e_tb = tb.eigenvalues(res.bands.kpoints[ik]) * HARTREE_EV
        assert len(e_tb) == tb.n_orb - 10
        assert e_tb == pytest.approx(res.bands.energies_ev[0][ik], abs=1e-7)


def test_dispersion_settings_and_fdf() -> None:
    """DFT-D3 is requested with ``dispersion='d3'`` or SIESTA's ``DFTD3 true`` (OPEN_ISSUES B4)."""
    calc = sk.read_fdf_text(SI_FDF).calculation
    assert calc.to_case()["config"]["dispersion"] == "none"
    d3 = sk.Calculation(calc.structure, sk.Settings(dispersion="d3")).to_case()
    assert d3["config"]["dispersion"] == "dft_d3_bj"
    assert sk.read_fdf_text(SI_FDF + "DFTD3 true\n").calculation.settings.dispersion == "d3"
    with pytest.raises(ValueError):
        sk.Settings(dispersion="d4")


def _synthetic_results(eig_ha: list[list[list[float]]], ef_ha: float, n_el: float, frozen: int = 0) -> sk.Results:
    raw = {
        "energy_components": {"e_total": -1.0}, "outcome": "converged", "final_post_scf_free_e": -1.0,
        "harris_energy": -1.0, "forces": [[0.0, 0.0, 0.0]], "stress": [0.0] * 9, "mulliken_charges": [0.0],
        "magnetic_moments": [[0.0, 0.0, 0.0]], "fermi_energy_ha": ef_ha, "eigenvalues_ha": eig_ha,
        "kweights": [1.0 / len(eig_ha[0])] * len(eig_ha[0]), "n_electrons": n_el, "nspin": 1,
        "n_frozen_core_orbitals": frozen,
    }
    return sk.Results(raw, sk.Structure(["Al"], [[0.0, 0.0, 0.0]], np.eye(3) * 3.0, (True, True, True)))


def test_band_edges_and_gamma_only_metal() -> None:
    """Gamma-only metals are not insulators; a missing band edge is nan (R-U2)."""
    # Three-fold level at E_F holding 1 of 6 electrons: same count at the only k-point, wrong electron count.
    metal = _synthetic_results([[[-0.5, 0.1, 0.1, 0.1, 0.4]]], 0.1, 3.0)
    assert not metal.is_insulator()
    assert metal.band_gap() == 0.0
    ins = _synthetic_results([[[-0.5, 0.2, 0.4], [-0.4, 0.25, 0.5]]], 0.0, 2.0)
    assert ins.is_insulator()
    assert ins.band_gap() == pytest.approx((0.2 + 0.4) * HARTREE_EV)
    # Frozen core orbitals are not in the eigenvalues but hold electrons.
    assert _synthetic_results([[[-0.5, 0.2]]], 0.0, 4.0, frozen=1).is_insulator()
    # Minimal basis with every band occupied: no LUMO.
    full = _synthetic_results([[[-0.5, -0.3]]], 0.0, 4.0)
    vbm, cbm = full.band_edges()
    assert vbm == pytest.approx(-0.3 * HARTREE_EV)
    assert np.isnan(cbm)
    assert np.isnan(full.band_gap())


def test_hexagonal_default_kshift() -> None:
    """Even meshes on a hexagonal lattice stay Gamma-centred in the plane (R-U6)."""
    a, c = 3.2, 5.2
    hexc = [[a, 0.0, 0.0], [-a / 2, a * 3**0.5 / 2, 0.0], [0.0, 0.0, c]]
    assert sk.Settings(kmesh=(4, 4, 2)).effective_kshift(hexc) == [0.0, 0.0, 0.5]
    assert sk.Settings(kmesh=(4, 4, 2)).effective_kshift([[0, 2.7, 2.7], [2.7, 0, 2.7], [2.7, 2.7, 0]]) == [0.5] * 3
    hcp = sk.Structure(("Mg", "Mg"), [[0, 0, 0], [0, a / 3**0.5, c / 2]], hexc, (True, True, True))
    case = sk.Calculation(hcp, sk.Settings(kmesh=(6, 6, 4))).to_case()
    assert case["config"]["kshift"] == [0.0, 0.0, 0.5]


def test_fdf_reader_pitfalls() -> None:
    """Species labels stay distinct, first value wins, Angstrom, %include, BandLines counts, checks (R-U6)."""
    inp = sk.read_fdf_text("PAO.BasisSize DZP\n" + SI_FDF)
    assert inp.calculation.settings.basis == "DZP" and inp.duplicates == ["PAO.BasisSize"]
    fe = """%block ChemicalSpeciesLabel
1 26 Fe-up
2 26 Fe.dn
%endblock ChemicalSpeciesLabel
AtomicCoordinatesFormat Angstrom
%block AtomicCoordinatesAndAtomicSpecies
0 0 0 1
1.4 1.4 1.4 2
%endblock AtomicCoordinatesAndAtomicSpecies
Spin polarized
%block DM.InitSpin
1 +
2 -
%endblock DM.InitSpin
"""
    st = sk.read_fdf_text(fe).calculation.structure
    assert st.symbols == ("Fe_up", "Fe_dn") and st.magnetic_moments == (4.0, -4.0)
    assert st.positions[1] == pytest.approx([1.4, 1.4, 1.4])
    for bad in (fe.replace("1 +", "0 +"), fe.replace("1.4 1.4 1.4 2", "1.4 1.4 1.4")):
        with pytest.raises(ValueError):
            sk.read_fdf_text(bad)
    with pytest.raises(ValueError, match="diagonal"):
        sk.read_fdf_text(SI_FDF.replace(" 2 0 0 0.0", " 2 1 0 0.0"))
    bands = sk.read_fdf_text(SI_FDF + "%block BandLines\n1 0 0 0 G\n20 1 0 0 X\n10 1 1 0 W\n%endblock BandLines\n")
    assert bands.band_path is not None and bands.band_path.segment_points == (20, 10)
    assert len(bands.band_path.kpoints(bands.calculation.structure)[0]) == 31


def test_fdf_include(tmp_path: Path) -> None:
    """``%include`` is read relative to the including file; its keywords come first."""
    (tmp_path / "common.fdf").write_text("PAO.BasisSize SZ\n", encoding="utf-8")
    (tmp_path / "main.fdf").write_text("%include common.fdf\n" + SI_FDF, encoding="utf-8")
    assert sk.read_fdf(tmp_path / "main.fdf").calculation.settings.basis == "SZ"



def test_band_input_validation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Unknown ``BandLinesScale`` and nonpositive counts are errors; ``--check`` rejects what a run rejects (S-1)."""
    from siesta_kokkos.cli import main

    base = SI_FDF.replace("MeshCutof 300 Ry\n", "")
    lines = "%block BandLines\n 1 0.5 0.5 0.5 L\n 10 0 0 0 G\n 12 0.5 0 0.5 X\n%endblock BandLines\n"
    rec = sk.read_fdf_text(base + "BandLinesScale ReciprocalLatticeVectors\n" + lines)
    pi_a = sk.read_fdf_text(base + lines.replace("0.5 0.5 0.5 L", "1 1 1 L").replace("0.5 0 0.5 X", "0 2 0 X"))
    st = rec.calculation.structure
    for inp in (rec, pi_a):
        assert inp.band_path is not None
        k, x, ticks = inp.band_path.kpoints(st)
        assert len(k) == 23 and len(ticks) == 3
        assert np.allclose(k[0], [0.5, 0.5, 0.5], rtol=0, atol=1e-14)
        assert np.allclose(k[10], [0.0, 0.0, 0.0], rtol=0, atol=1e-14)
        assert np.allclose(k[-1], [0.5, 0.0, 0.5], rtol=0, atol=1e-14)
        assert x[-1] == pytest.approx(ticks[-1])
    with pytest.raises(ValueError, match="BandLinesScale"):
        sk.read_fdf_text(base + "BandLinesScale ReciprocalLatticeVector\n" + lines)
    for bad in ("0", "-3"):
        with pytest.raises(ValueError, match=">= 1"):
            sk.read_fdf_text(base + lines.replace(" 10 0 0 0 G", f" {bad} 0 0 0 G"))
    with pytest.raises(ValueError, match=">= 1"):
        sk.BandPath(("G", "X"), ((0.0, 0.0, 0.0), (0.5, 0.0, 0.5)), 10, (0,))

    # The misspelled scale and a molecule with BandLines both fail --check, with the run's message.
    typo = tmp_path / "typo.fdf"
    typo.write_text(base + "BandLinesScale ReciprocalLatticeVector\n" + lines, encoding="utf-8")
    assert main([str(typo), "--check"]) == 1
    assert "BandLinesScale" in capsys.readouterr().out
    mol = tmp_path / "mol.fdf"
    mol.write_text("%block ChemicalSpeciesLabel\n 1 8 O\n%endblock ChemicalSpeciesLabel\n"
                   "AtomicCoordinatesFormat Ang\n%block AtomicCoordinatesAndAtomicSpecies\n"
                   " 0 0 0 1\n 0 0 1.21 1\n%endblock AtomicCoordinatesAndAtomicSpecies\n"
                   "BandLinesScale ReciprocalLatticeVectors\n"
                   "%block BandLines\n 1 0 0 0 G\n 5 0.5 0 0 X\n%endblock BandLines\n", encoding="utf-8")
    assert main([str(mol), "--check"]) == 1
    assert "periodic" in capsys.readouterr().out
    calc = sk.read_fdf(mol)
    with pytest.raises(ValueError, match="periodic"):
        calc.calculation.run(bands=calc.band_path)


@needs_engine
def test_skipped_forces_are_not_zero_forces(tmp_path: Path) -> None:
    """Forces off: ``None``/``null``, no ``.FA``, a warning for an old one; zeros by symmetry stay results (S-2)."""
    from siesta_kokkos.report import format_report, write_files

    calc = sk.read_fdf_text(SI_FDF).calculation  # Si diamond: forces vanish by symmetry
    on = calc.run(threads=2)
    assert on.forces_computed and on.forces_ev_ang is not None and on.pressure_gpa is not None
    assert np.abs(on.forces_ev_ang).max() < 1e-6
    assert (tmp_path / "si.FA") in write_files(calc, on, tmp_path)

    off_calc = calc.with_settings(forces=False)
    off = off_calc.run(threads=2)
    assert off.raw["forces_stress_computed"] is False and not off.forces_computed
    assert off.forces_ev_ang is None and off.stress_gpa is None and off.pressure_gpa is None
    assert off.energy_ev == pytest.approx(on.energy_ev, abs=1e-9)
    assert "Forces" not in format_report(off_calc, off) and "no forces" in repr(off)
    skipped = sk.Results({**on.raw, "forces_stress_computed": False}, calc.structure)  # requested, then skipped
    assert "Forces and stress: not computed" in format_report(calc, skipped)
    before = (tmp_path / "si.FA").read_text(encoding="utf-8")
    with pytest.warns(UserWarning, match="earlier run"):
        files = write_files(off_calc, off, tmp_path)
    assert tmp_path / "si.FA" not in files
    assert (tmp_path / "si.FA").read_text(encoding="utf-8") == before
    summary = json.loads((tmp_path / "si.json").read_text(encoding="utf-8"))
    assert summary["forces_computed"] is False and summary["forces"] is None and summary["pressure"] is None

    # Engine output from before the flag reads as computed (the previous behaviour).
    legacy = {k: v for k, v in on.raw.items() if k != "forces_stress_computed"}
    old = sk.Results(legacy, calc.structure)
    assert old.forces_computed and old.forces_ev_ang is not None
    assert np.allclose(old.forces_ev_ang, on.forces_ev_ang)


@needs_engine
@pytest.mark.filterwarnings("ignore:SCF of:RuntimeWarning")
def test_unconverged_run_does_not_replace_exports(tmp_path: Path) -> None:
    """Bands and tight binding only from a converged run unless provisional; never over a converged .bands (S-3)."""
    from siesta_kokkos.cli import main

    lines = "%block BandLines\n 1 0.5 0.5 0.5 L\n 4 0 0 0 G\n 4 0.5 0 0.5 X\n%endblock BandLines\n"
    fdf = tmp_path / "si.fdf"
    fdf.write_text(SI_FDF.replace("MeshCutof 300 Ry\n", "") + lines, encoding="utf-8")
    assert main([str(fdf), "--threads", "2", "--out-dir", str(tmp_path)]) == 0
    converged = (tmp_path / "si.bands").read_bytes()

    fdf.write_text(fdf.read_text(encoding="utf-8") + "MaxSCFIterations 1\n", encoding="utf-8")
    assert main([str(fdf), "--threads", "2", "--out-dir", str(tmp_path)]) == 2
    assert (tmp_path / "si.bands").read_bytes() == converged
    assert not (tmp_path / "si.bands.provisional").exists()
    assert main([str(fdf), "--threads", "2", "--out-dir", str(tmp_path), "--provisional-exports"]) == 2
    assert (tmp_path / "si.bands").read_bytes() == converged
    assert (tmp_path / "si.bands.provisional").is_file()

    inp = sk.read_fdf(fdf)
    tb = tmp_path / "si_tb.json"
    with pytest.warns(RuntimeWarning, match="not computed: tight_binding, bands"):
        res = inp.calculation.run(bands=inp.band_path, tight_binding=tb, threads=2)
    assert res.bands is None and res.exports_skipped == ["tight_binding", "bands"]
    assert "iteration_cap_exhausted" in res.exports_skipped_reason and not tb.exists()
    with pytest.warns(RuntimeWarning, match="did not converge"):
        res = inp.calculation.run(bands=inp.band_path, tight_binding=tb, threads=2, provisional_exports=True)
    assert res.bands is not None and res.exports_provisional and not res.exports_skipped
    assert not tb.exists() and Path(res.raw["tight_binding_output"]) == tb.with_name("si_tb.json.provisional")


def test_engine_warnings_forwarded_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful engine run that prints a warning raises an ``EngineWarning`` and keeps the text (S-4)."""
    from siesta_kokkos import runner

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[], returncode=0, stdout='{"outcome": "converged"}\n',
            stderr='siesta_kokkos: warning: eigen_backend "device" requested, but this build has no device '
                   'eigensolver (CUDA with cuSOLVER); using LAPACK\nWarning: unknown case.json config key(s) '
                   'ignored: foo\nsome progress line\n')

    monkeypatch.setattr(runner, "find_engine", lambda: Path("/bin/true"))
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    with pytest.warns(sk.EngineWarning) as rec:
        out = runner.run_engine(["--run-scf", "case.json"])
    assert len(rec) == 2 and "using LAPACK" in str(rec[0].message)
    assert out["engine_warnings"] == [
        'eigen_backend "device" requested, but this build has no device eigensolver (CUDA with cuSOLVER); '
        "using LAPACK", "unknown case.json config key(s) ignored: foo"]


@needs_engine
def test_backends_reported_and_device_fallback_visible(tmp_path: Path) -> None:
    """Every run reports requested and actual backends; a CPU build's device fallback reaches the CLI (S-4)."""
    import contextlib
    import io

    from siesta_kokkos.cli import main

    calc = sk.read_fdf_text(SI_FDF).calculation
    res = calc.run(threads=2, bands=sk.BandPath.from_labels("fcc", "G-X", n_points=4))
    b = res.backends
    assert {"hartree", "grid", "eigen", "bands_eigen", "concurrency", "host_concurrency", "execution_space"} <= set(b)
    assert b["eigen"]["requested"] == "auto" and b["bands_eigen"]["requested"] == "auto"
    if res.raw["backends"]["device_memory_space"] not in ("Host", "HostSpace"):
        pytest.skip("device build: the fallback warning is checked on CPU builds")
    assert not any(b[k]["on_device"] for k in ("hartree", "grid", "eigen", "bands_eigen"))
    fdf = tmp_path / "si.fdf"
    fdf.write_text(SI_FDF.replace("MeshCutof 300 Ry\n", "") + "SK.EigenBackend device\n", encoding="utf-8")
    err = io.StringIO()
    out = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
        assert main([str(fdf), "--threads", "2", "--out-dir", str(tmp_path)]) == 0
    assert "WARNING: engine: eigen_backend" in err.getvalue()
    assert "WARNING: engine: eigen_backend" in out.getvalue() and "Backends: hartree host" in out.getvalue()
    with pytest.warns(sk.EngineWarning, match="using LAPACK"):
        dev = calc.with_settings(eigen_backend="device").run(threads=2)
    assert dev.backends["eigen"] == {
        "requested": "device",
        "on_device": False,
        "solver": "LAPACK",
        "route": "both",
        "device_factor": False,
        "parallel_k": True,
    }


@needs_engine
def test_forced_device_grid_on_cpu_reported_as_host(tmp_path: Path) -> None:
    """A forced device grid on a CPU build runs the device kernels on host threads: on_device false,
    device_kernels true, a warning; auto uses the host kernels (T-1)."""
    calc = sk.read_fdf_text(SI_FDF).calculation
    auto = calc.run(threads=2)
    if auto.raw["backends"]["device_memory_space"] not in ("Host", "HostSpace"):
        pytest.skip("device build: CPU reporting is checked on CPU builds")
    g = auto.backends["grid"]
    assert g["requested"] == "auto" and not g["on_device"] and not g["device_kernels"]
    assert g["execution_space"] == auto.backends["execution_space"]
    with pytest.warns(sk.EngineWarning, match="device kernels run on host threads") as rec:
        forced = calc.with_settings(grid_backend="device", hartree_backend="device").run(threads=2)
    assert any("hartree_backend" in str(w.message) for w in rec)
    for k in ("grid", "hartree"):
        b = forced.backends[k]
        assert b["requested"] == "device" and not b["on_device"] and b["device_kernels"], (k, b)
    assert forced.backends["grid"]["orbitals_cached"]
    assert forced.free_energy_ev == pytest.approx(auto.free_energy_ev, abs=1e-6)
    from siesta_kokkos.report import format_report
    assert "grid host (device kernels)" in format_report(calc, forced)


@needs_engine
def test_time_split_driver_bands_engine_elapsed() -> None:
    """The driver time leaves out bands; engine and elapsed times contain the parts (S-8)."""
    from siesta_kokkos.report import format_report

    calc = sk.read_fdf_text(SI_FDF).calculation
    res = calc.run(threads=2, bands=sk.BandPath.from_labels("fcc", "G-X-W", n_points=40))
    t = res.timings
    assert {"total", "species", "bands", "engine", "elapsed"} <= set(t) and "tight_binding" in t
    assert 0.0 < t["species"] and t["species"] + t["total"] + t["bands"] <= t["engine"]  # T-2
    assert t["bands"] > 0.0 and t["tight_binding"] == 0.0
    assert t["engine"] >= t["total"] + t["bands"]
    assert t["elapsed"] >= t["engine"]
    assert res.raw["timing"]["threads"] == res.backends["host_concurrency"]  # host threads, also on GPU builds
    text = format_report(calc, res)
    assert "Time (s): species " in text and ", SCF driver " in text and ", bands " in text and "elapsed" in text
    assert "Wall time" not in text


@needs_engine
@pytest.mark.parametrize("spin", ["none", "collinear"])
def test_band_chunks_do_not_change_bands(spin: str) -> None:
    """Band eigenvalues are the same for every k-point chunk size, in path order (S-5)."""
    calc = sk.read_fdf_text(SI_FDF).calculation.with_settings(spin=spin)
    path = sk.BandPath.from_labels("fcc", "L-G-X-W-K-G", n_points=23)
    k, _, _ = path.kpoints(calc.structure)
    case = calc.to_case(k)
    out = {}
    for chunk in (0, 1, 7):
        case["config"]["band_chunk_kpoints"] = chunk
        raw = run_case(case, threads=2)
        assert raw["outcome"] == "converged"
        out[chunk] = np.asarray(raw["bands"]["eigenvalues_ha"])
        assert raw["bands"]["chunk_kpoints"] == (chunk or len(k))
    assert out[0].shape[:2] == ((2 if spin == "collinear" else 1), len(k))
    assert np.array_equal(out[1], out[0]) and np.array_equal(out[7], out[0])
    assert np.all(np.diff(out[0], axis=-1) >= 0.0)  # ascending within each k-point
