"""Cross-code check against SIESTA 5.4.2 with PseudoDojo pseudopotentials (OPEN_ISSUES B3).

Theory:
    Absolute energies of an all-electron and a pseudopotential code are not comparable, but relative
    quantities are: band-energy differences of Si and the magnetic moment of bcc Fe agree between converged
    all-electron and good pseudopotential calculations to a few hundredths of an eV / of a Bohr magneton. The
    remaining difference is the pseudopotential (and SIESTA's DZP basis) error, the quantity siesta_kokkos is
    built to measure.

Algorithm:
    ``tests/fixtures/siesta_refs.json`` freezes SIESTA's values (version, pseudopotential hashes and the full
    inputs are stored with them). siesta_kokkos runs the same structure, functional and k-mesh with the
    converged ``tier3`` basis on the ``tight`` grid and compares.

Invariants:
    - Si (tier3 vs SIESTA DZP): direct gap at Gamma, Gamma25' -> X1c and Gamma valence width within 0.1 eV
      (measured 2026-12-02: 0.040, 0.032, 0.049 eV).
    - bcc Fe moment (DZP vs SIESTA DZP) within 0.15 muB (measured 0.094; tier3 2.155 vs 2.213).
    - hcp Co moment per atom (DZP vs SIESTA DZP) within 0.1 muB (measured 1.650 vs 1.662; tier2 1.644).

SIESTA/AE Mapping:
    SIESTA ``BandLines`` eigenvalues and ``spin moment`` vs siesta_kokkos ``run(bands=...)``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import siesta_kokkos as sk
from siesta_kokkos.runner import find_engine

pytestmark = pytest.mark.external_refs

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "siesta_refs.json"


def _engine_available() -> bool:
    try:
        find_engine()
    except FileNotFoundError:
        return False
    return True


@pytest.mark.skipif(not _engine_available(), reason="siesta_kokkos_run not built")
def test_si_band_energy_differences_match_siesta() -> None:
    ref = json.loads(FIXTURE.read_text())
    assert ref["provenance"]["version"].startswith("5.4.2")
    si_ref = ref["si_diamond"]["values"]
    si = sk.bulk("diamond", ref["si_diamond"]["lattice_constant_ang"], symbols=["Si"])
    s = sk.Settings(basis="tier3", grid="tight", kmesh=(8, 8, 8), kshift=(0.5, 0.5, 0.5), forces=False)
    res = sk.Calculation(si, s).run(bands=sk.BandPath.from_labels("fcc", "G-X", n_points=2))
    assert res.bands is not None
    gam, x = res.bands.energies_ev[0][0], res.bands.energies_ev[0][-1]
    n_occ = 14  # 28 electrons: 1s, 2s, 2p cores and 3s3p valence of two atoms
    vbm = gam[n_occ - 1]
    ours = {
        "direct_gap_gamma_ev": gam[n_occ] - vbm,
        "gap_gamma25_to_x1c_ev": x[n_occ] - vbm,
        "valence_width_gamma_ev": vbm - gam[n_occ - 4],
    }
    for key, value in si_ref.items():
        assert ours[key] == pytest.approx(value, abs=0.1), key


@pytest.mark.skipif(not _engine_available(), reason="siesta_kokkos_run not built")
def test_fe_bcc_moment_matches_siesta() -> None:
    """bcc Fe moment, DZP both codes: 2.119 vs 2.213 muB (tier3, converged: 2.155; not run here, too slow)."""
    ref = json.loads(FIXTURE.read_text())["fe_bcc"]
    fe = sk.bulk("bcc", ref["lattice_constant_ang"], symbols=["Fe"]).with_moments([2.5])
    s = sk.Settings(basis="DZP", kmesh=(12, 12, 12), kshift=(0.5, 0.5, 0.5), spin="collinear",
                    temperature_k=ref["electronic_temperature_k"], forces=False)
    res = sk.Calculation(fe, s).run()
    total = float(np.linalg.norm(np.atleast_1d(res.raw["total_magnetic_moment"])))
    assert total == pytest.approx(ref["values"]["magnetic_moment_mub"], abs=0.15)


@pytest.mark.skipif(not _engine_available(), reason="siesta_kokkos_run not built")
def test_co_hcp_moment_matches_siesta() -> None:
    """hcp Co moment per atom from SIESTA's own input, DZP both codes: 1.650 vs 1.662 muB (tier2 1.644)."""
    ref = json.loads(FIXTURE.read_text())["co_hcp"]
    calc = sk.read_fdf_text(ref["fdf"]).calculation
    assert calc.settings.spin == "collinear" and calc.settings.kmesh == (12, 12, 8)
    from dataclasses import replace
    res = sk.Calculation(calc.structure, replace(calc.settings, forces=False)).run()
    per_atom = float(np.linalg.norm(np.atleast_1d(res.raw["total_magnetic_moment"]))) / 2
    assert per_atom == pytest.approx(ref["values"]["magnetic_moment_mub_per_atom"], abs=0.1)
