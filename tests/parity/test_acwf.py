"""ACWF all-electron equation-of-state verification (OPEN_ISSUES B1).

Theory:
    Bosoni et al., Nat. Rev. Phys. 6, 45 (2024) compare PBE equations of state of elemental crystals with the
    WIEN2k/FLEUR all-electron average through the metrics epsilon, nu and Delta. The tools must read the frozen
    reference, refit Birch-Murnaghan curves without bias and reproduce the ACWF metric conventions.

Algorithm:
    Fixture and metric tests run without the engine: round-trip fits of reference curves, metrics against an
    exact polynomial integration, known values for a 1 % volume shift. The engine test computes the Si diamond
    EOS (DZP) and compares it with the reference.

Invariants:
    - Metric and fixture tests are exact to 1e-6 relative; the engine test bounds epsilon and nu.
    - Stored frozen-core results (D-026) never lie below the all-electron energy at any volume, and with the
      pseudopotential cores their EOS differs from the all-electron one by epsilon < 0.1 (largest: W 0.074, frozen
      4f; Si 0.045; the others <= 0.005).

SIESTA/AE Mapping:
    External all-electron reference (WIEN2k, FLEUR) via ``tests/fixtures/acwf_ae_average_unaries.json``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from siesta_kokkos_tools.acwf import (
    ACWF_VOLUME_FACTORS,
    EV_ANG3_GPA,
    REFERENCE_FILE,
    EosFit,
    birch_murnaghan,
    delta,
    epsilon,
    fit_birch_murnaghan,
    load_reference,
    nu,
    primitive_cell,
)
from siesta_kokkos_tools.fixtures import repo_root


def _exact_metrics(a: EosFit, b: EosFit) -> tuple[float, float]:
    """Epsilon and Delta by exact integration of the Birch-Murnaghan polynomials in V^(-2/3)."""
    v_mid = 0.5 * (a.v0 + b.v0)
    v1, v2 = 0.94 * v_mid, 1.06 * v_mid

    def coeffs(f: EosFit) -> np.ndarray:
        e = np.poly1d([1.0, -1.0])
        poly = 9.0 * f.v0 * f.b0 / 16.0 * (e**3 * f.b1 + e**2 * np.poly1d([-4.0, 6.0]))
        c = poly.coeffs[::-1]
        return np.array([c[j] * f.v0 ** (2.0 * j / 3.0) for j in range(len(c))])

    def integ(c: np.ndarray) -> float:
        return float(sum(cj * (v2 ** (1 - 2 * j / 3) - v1 ** (1 - 2 * j / 3)) / (1 - 2 * j / 3)
                         for j, cj in enumerate(c)))

    ca, cb = coeffs(a), coeffs(b)
    dv = v2 - v1
    num = integ(np.convolve(ca - cb, ca - cb))
    ma = integ(ca) / dv
    va = integ(np.convolve(ca, ca)) - 2 * ma * integ(ca) + dv * ma**2
    vb = integ(np.convolve(cb, cb)) - 2 * ma * integ(cb) + dv * ma**2
    return float(np.sqrt(num / np.sqrt(va * vb))), float(1000.0 * np.sqrt(num / dv))


@pytest.mark.external_refs
def test_reference_fixture_provenance_and_values() -> None:
    raw = json.loads((repo_root() / REFERENCE_FILE).read_text(encoding="utf-8"))
    assert raw["provenance"]["commit"] == "fdb6adf581b6393e749a8cf3d6379dc3d74984c3"
    ref = load_reference()
    assert len(ref) == 384
    si = ref["Si-X/Diamond"]  # two atoms per cell in the fixture
    assert si.v0 == pytest.approx(40.915 / 2.0, rel=1e-4)
    assert si.b0 * EV_ANG3_GPA == pytest.approx(88.51, abs=0.01)
    au = ref["Au-X/FCC"]
    assert au.v0 == pytest.approx(17.979, rel=1e-4)
    st = primitive_cell("Si", "Diamond", si.v0)
    assert st.volume_ang3 / st.n_atoms == pytest.approx(si.v0, rel=1e-12)


@pytest.mark.self_consistent_only
@pytest.mark.parametrize("key", ["Si-X/Diamond", "Au-X/FCC", "Na-X/BCC", "W-X/BCC"])
def test_fit_round_trip(key: str) -> None:
    r = load_reference()[key]
    v = np.asarray(ACWF_VOLUME_FACTORS) * r.v0
    f = fit_birch_murnaghan(v, birch_murnaghan(v, r) - 2.5)
    assert f.v0 == pytest.approx(r.v0, rel=1e-9)
    assert f.b0 == pytest.approx(r.b0, rel=1e-8)
    assert f.b1 == pytest.approx(r.b1, rel=1e-7)
    assert f.e0 == pytest.approx(-2.5, abs=1e-10)
    assert epsilon(f, r) < 1e-6 and nu(f, r) < 1e-6 and delta(f, r) < 1e-6


@pytest.mark.self_consistent_only
def test_metrics_follow_acwf_conventions() -> None:
    ref = load_reference()
    for key, (dv, db, d1) in {"Si-X/Diamond": (1.01, 0.95, 1.1), "Au-X/FCC": (0.98, 1.08, 0.9),
                              "Al-X/FCC": (1.03, 0.7, 0.5)}.items():
        r = ref[key]
        f = EosFit(r.v0 * dv, r.b0 * db, r.b1 * d1)
        eps_exact, delta_exact = _exact_metrics(f, r)
        assert epsilon(f, r) == pytest.approx(eps_exact, rel=1e-6)
        assert delta(f, r) == pytest.approx(delta_exact, rel=1e-6)
    r = ref["Cu-X/FCC"]
    # nu: 100 x relative V0 difference 2(a-b)/(a+b) for a pure 1 % volume shift
    assert nu(EosFit(1.01 * r.v0, r.b0, r.b1), r) == pytest.approx(100 * 2 * 0.01 / 2.01, rel=1e-12)
    assert nu(EosFit(r.v0, 1.1 * r.b0, r.b1), r) == pytest.approx(100 * 2 * 0.1 / 2.1 / 20, rel=1e-12)


@pytest.mark.external_refs
def test_silicon_diamond_eos_against_all_electron_reference() -> None:
    from siesta_kokkos_tools.acwf import run_eos

    r = load_reference()["Si-X/Diamond"]
    vols, ens = run_eos("Si", "Diamond", r, basis="DZP", kspacing=0.15)
    f = fit_birch_murnaghan(vols, ens)
    assert abs(f.v0 / r.v0 - 1.0) < 0.02
    assert abs(f.b0 / r.b0 - 1.0) < 0.15
    assert epsilon(f, r) < 1.0 and nu(f, r) < 2.0


FROZEN_CORE_RESULTS = "docs/design/acwf_results_tier3_frozen_core.json"
TIER3_RESULTS = "docs/design/acwf_results_tier3_tight.json"


@pytest.mark.external_refs
def test_frozen_core_tier3_equations_of_state() -> None:
    """Frozen core (D-026), tier3 on the tight grid: variational bound per volume, frozen-core error, reference.

    The frozen core is a constrained minimum of the all-electron functional in the same basis, so its energy is
    never lower at any of the seven ACWF volumes. With the PseudoDojo cores (``frozen_core_electrons``) the
    frozen-core error of the EOS stays below epsilon 0.1 (W 0.074 with 4f frozen, Si 0.045, the others <= 0.005),
    and the stored epsilon against WIEN2k/FLEUR is reproduced from the stored energies.
    """
    root = repo_root()
    fc = json.loads((root / FROZEN_CORE_RESULTS).read_text(encoding="utf-8"))
    ae = json.loads((root / TIER3_RESULTS).read_text(encoding="utf-8"))
    ref = load_reference()
    assert len(fc) >= 9
    for key, r in fc.items():
        cfg = r["config"]
        v, e = np.array(r["volumes"]), np.array(r["energies"])
        v_ae, e_ae = np.array(ae[cfg]["volumes"]), np.array(ae[cfg]["energies"])
        assert np.allclose(v, v_ae), key
        assert (e - e_ae).min() >= -1e-6, key
        f_fc, f_ae = fit_birch_murnaghan(v, e), fit_birch_murnaghan(v_ae, e_ae)
        # abs 1e-7: np.polyfit of all-electron energies (~1e5 eV per atom) moves a small epsilon by ~1e-9 between
        # BLAS/LAPACK builds (Ag frozen core vs all-electron, 1.03e-4: 1.3e-9 on Snellius numpy 2.3.1/OpenBLAS).
        assert epsilon(f_fc, ref[cfg]) == pytest.approx(r["epsilon"], rel=1e-6, abs=1e-7), key
        assert epsilon(f_fc, f_ae) == pytest.approx(r["epsilon_vs_all_electron"], rel=1e-6, abs=1e-7), key
        if "frozen_core_electrons" in r["settings"]:
            assert r["epsilon_vs_all_electron"] < 0.1, key
