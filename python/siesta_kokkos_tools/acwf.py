"""ACWF all-electron equation-of-state verification (Bosoni et al., Nat. Rev. Phys. 6, 45 (2024)).

Theory:
    The AiiDA common-workflows (ACWF) verification compares equations of state E(V) of elemental crystals
    (SC, BCC, FCC, diamond) computed with PBE against the average of two all-electron codes (WIEN2k, FLEUR).
    Each EOS is a Birch-Murnaghan fit (V0, B0, B1) to seven energies at 0.94-1.06 V0. Agreement is measured
    by the dimensionless metrics epsilon (normalised RMS difference of the two E(V) curves over the volume
    range) and nu (weighted relative differences of V0, B0, B1, x100), and by Delta (RMS energy difference,
    meV/atom). The paper calls epsilon <= 0.06 / nu <= 0.1 excellent agreement and epsilon <= 0.2 /
    nu <= 0.33 good agreement.

Algorithm:
    :func:`load_reference` reads the frozen AE-average reference (``tests/fixtures``); :func:`primitive_cell`
    builds the primitive cell of a configuration at a given volume; :func:`run_eos` computes the seven
    energies with the ACWF ``verification-PBE-v1`` protocol settings (PBE, no spin, Fermi-Dirac 0.0045 Ry,
    Gamma-centred k-mesh from a k-point spacing); :func:`fit_birch_murnaghan` reproduces the ACWF fit (cubic
    polynomial in V^(-2/3)); :func:`epsilon`, :func:`nu`, :func:`delta` compare two fits.

Invariants:
    - Volumes and energies are per atom (Angstrom^3, eV); bulk moduli in eV/Angstrom^3.
    - The metrics are symmetric in the two fits and vanish for identical fits.

SIESTA/AE Mapping:
    External-reference verification of the whole all-electron engine (IMPLEMENTATION_PLAN 6.2,
    OPEN_ISSUES B1); metric definitions follow ``acwf_paper_plots/quantities_for_comparison.py`` of
    https://github.com/aiidateam/acwf-verification-scripts (MIT licence).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from siesta_kokkos_tools.fixtures import repo_root

# np.trapezoid is numpy >= 2.0; numpy 1.x has the same rule as np.trapz.
_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # type: ignore[attr-defined,unused-ignore]

EV_ANG3_GPA = 160.21766208
"""One eV/Angstrom^3 in GPa."""
RY_KELVIN = 157887.51240
"""One Rydberg in Kelvin (k_B T = 1 Ry)."""
ACWF_SMEARING_RY = 0.0045
"""Fermi-Dirac smearing of the ACWF ``verification-PBE-v1`` protocol, in Ry."""
ACWF_VOLUME_FACTORS = (0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06)
"""Volumes of the seven EOS points relative to the reference V0."""
NU_WEIGHTS = (1.0, 1.0 / 20.0, 1.0 / 400.0)
"""Weights of the relative V0, B0, B1 differences inside nu (Bosoni et al. 2024)."""
REFERENCE_FILE = "tests/fixtures/acwf_ae_average_unaries.json"


@dataclass(frozen=True)
class EosFit:
    """Birch-Murnaghan parameters of one equation of state, per atom.

    Theory:
        :math:`E(V) = E_0 + \\frac{9 V_0 B_0}{16}\\{[\\eta^2-1]^3 B_1 + [\\eta^2-1]^2[6-4\\eta^2]\\}`,
        :math:`\\eta = (V_0/V)^{1/3}`.

    Algorithm:
        Produced by :func:`fit_birch_murnaghan` or read from the reference.

    Attributes:
        v0: Equilibrium volume per atom (Angstrom^3).
        b0: Bulk modulus (eV/Angstrom^3).
        b1: Pressure derivative of the bulk modulus.
        e0: Minimum energy per atom (eV), 0 for references.

    Invariants:
        - ``v0 > 0`` and ``b0 > 0`` for a bound solid.

    SIESTA/AE Mapping:
        Equation-of-state parameters of the Delta/ACWF tests.
    """

    v0: float
    b0: float
    b1: float
    e0: float = 0.0


def load_reference(path: str | Path | None = None) -> dict[str, EosFit]:
    """Load the frozen ACWF all-electron average reference.

    Theory:
        The reference is the average of WIEN2k and FLEUR fits for every element and unary configuration.

    Algorithm:
        Reads ``BM_fit_data`` and converts volumes per simulation cell to per atom.

    Parameters:
        path: Fixture path (default: ``tests/fixtures/acwf_ae_average_unaries.json``).

    Returns:
        Mapping ``"Si-X/Diamond" -> EosFit`` (per atom).

    Invariants:
        - Keys follow the ACWF naming ``<Element>-X/<SC|BCC|FCC|Diamond>``.

    SIESTA/AE Mapping:
        External all-electron reference data.
    """
    p = Path(path) if path is not None else repo_root() / REFERENCE_FILE
    raw = json.loads(p.read_text(encoding="utf-8"))
    data = raw["data"] if "data" in raw else raw
    out: dict[str, EosFit] = {}
    for key, fit in data["BM_fit_data"].items():
        n = int(data["num_atoms_in_sim_cell"][key])
        out[key] = EosFit(v0=float(fit["min_volume"]) / n, b0=float(fit["bulk_modulus_ev_ang3"]),
                          b1=float(fit["bulk_deriv"]))
    return out


def primitive_cell(element: str, configuration: str, volume_per_atom: float) -> Any:
    """Primitive cell of an ACWF unary configuration at a given volume per atom.

    Theory:
        SC, BCC, FCC have one atom per primitive cell, diamond two; the conventional cubic edge follows from
        the volume per atom.

    Algorithm:
        Converts the volume to the cubic lattice constant and calls :func:`siesta_kokkos.bulk`.

    Parameters:
        element: Element symbol.
        configuration: ``SC``, ``BCC``, ``FCC`` or ``Diamond``.
        volume_per_atom: Volume per atom (Angstrom^3).

    Returns:
        A periodic :class:`siesta_kokkos.Structure`.

    Invariants:
        - The returned cell has exactly ``volume_per_atom`` per atom.

    SIESTA/AE Mapping:
        The ACWF unary structure set.
    """
    import siesta_kokkos as sk

    atoms_per_cube = {"SC": 1, "BCC": 2, "FCC": 4, "Diamond": 8}[configuration]
    a = (volume_per_atom * atoms_per_cube) ** (1.0 / 3.0)
    kind = {"SC": "sc", "BCC": "bcc", "FCC": "fcc", "Diamond": "diamond"}[configuration]
    return sk.bulk(kind, a, symbols=[element])


def kmesh_for_spacing(structure: Any, spacing: float) -> tuple[int, int, int]:
    """Gamma-centred mesh with at most ``spacing`` (1/Angstrom, 2 pi included) between k-points.

    Theory:
        Same convention as AiiDA's ``kpoints_distance`` used by the ACWF protocols.

    Algorithm:
        ``n_i = ceil(|b_i| / spacing)`` with reciprocal vectors ``b_i = 2 pi (A^-1)^T``.

    Parameters:
        structure: A periodic structure.
        spacing: k-point spacing in 1/Angstrom (ACWF: 0.06).

    Returns:
        Mesh divisions.

    Invariants:
        - Every division is >= 1.

    SIESTA/AE Mapping:
        SIESTA ``kgrid.Cutoff`` (inverse relation).
    """
    recip = 2.0 * np.pi * np.linalg.inv(structure.cell).T
    n = [max(1, int(np.ceil(np.linalg.norm(b) / spacing))) for b in recip]
    return (n[0], n[1], n[2])


def run_eos(element: str, configuration: str, reference: EosFit, *, basis: str = "DZP",
            grid: str = "intermediate", kspacing: float = 0.10, threads: int | None = None,
            **settings: Any) -> tuple[np.ndarray, np.ndarray]:
    """Compute the seven ACWF EOS points with siesta_kokkos.

    Theory:
        ACWF ``verification-PBE-v1`` settings: PBE, non-spin-polarised, Fermi-Dirac 0.0045 Ry, Gamma-centred
        mesh. The default spacing 0.10 1/Angstrom is converged to < 0.1 meV against the protocol's 0.06 for
        Si and Au (measured).

    Algorithm:
        One single point per volume ``f * V0_ref``, ``f`` in :data:`ACWF_VOLUME_FACTORS`; free energies per
        atom.

    Parameters:
        element: Element symbol.
        configuration: Unary configuration.
        reference: Reference fit (its ``v0`` sets the volumes).
        basis: Basis size.
        grid: Integration grid tier.
        kspacing: k-point spacing (1/Angstrom).
        threads: Host threads.
        settings: Further :class:`siesta_kokkos.Settings` fields.

    Returns:
        Volumes and free energies per atom (Angstrom^3, eV).

    Invariants:
        - Raises ``RuntimeError`` if any point does not converge.

    SIESTA/AE Mapping:
        The ACWF EOS workflow for one code.
    """
    import siesta_kokkos as sk

    # One k-mesh for all seven volumes (from the reference volume): a mesh that changes with the volume
    # makes E(V) of metals discontinuous at the 0.1-meV level.
    kmesh = kmesh_for_spacing(primitive_cell(element, configuration, reference.v0), kspacing)
    vols, energies = [], []
    for f in ACWF_VOLUME_FACTORS:
        st = primitive_cell(element, configuration, f * reference.v0)
        s = sk.Settings(xc="PBE", basis=basis, grid=grid, kmesh=kmesh,
                        kshift=(0.0, 0.0, 0.0), temperature_k=ACWF_SMEARING_RY * RY_KELVIN, forces=False,
                        **settings)
        res = sk.Calculation(st, s).run(threads=threads)
        if not res.converged:
            raise RuntimeError(f"{element}-{configuration} at V/V0 = {f}: SCF did not converge")
        vols.append(st.volume_ang3 / st.n_atoms)
        energies.append(res.free_energy_ev / st.n_atoms)
    return np.asarray(vols), np.asarray(energies)


def fit_birch_murnaghan(volumes: np.ndarray, energies: np.ndarray) -> EosFit:
    """Birch-Murnaghan fit as in the ACWF scripts (cubic polynomial in V^(-2/3)).

    Theory:
        The third-order Birch-Murnaghan E(V) is a cubic polynomial in :math:`x = V^{-2/3}`; V0 is its
        minimum, :math:`B_0 = V_0 E''(V_0)` and :math:`B_1 = -1 - V_0 E'''(V_0)/E''(V_0)`.

    Algorithm:
        Least-squares cubic in x, minimum by the root of the derivative closest to the data, derivatives with
        respect to V analytically by the chain rule.

    Parameters:
        volumes: Volumes per atom (Angstrom^3).
        energies: Energies per atom (eV).

    Returns:
        The fitted :class:`EosFit`.

    Invariants:
        - Raises ``ValueError`` if the fit has no minimum inside the sampled range (+/- 10 %).

    SIESTA/AE Mapping:
        ``eosfit_31_adapted.py`` of the ACWF scripts.
    """
    x = volumes ** (-2.0 / 3.0)
    c = np.polyfit(x, energies, 3)
    roots = np.roots(np.polyder(c))
    roots = roots[np.isreal(roots)].real
    x_mid = float(np.mean(x))
    roots = roots[(roots > 0.9 * x.min()) & (roots < 1.1 * x.max())]
    if roots.size == 0:
        raise ValueError("no minimum of the EOS fit in the sampled range")
    x0 = float(roots[np.argmin(np.abs(roots - x_mid))])
    v0 = x0 ** (-1.5)
    d1, d2, d3 = np.polyder(c, 1), np.polyder(c, 2), np.polyder(c, 3)
    ex1, ex2, ex3 = (float(np.polyval(d, x0)) for d in (d1, d2, d3))
    # x = V^(-2/3): dx/dV = -2/3 V^(-5/3), d2x/dV2 = 10/9 V^(-8/3), d3x/dV3 = -80/27 V^(-11/3)
    x1 = -2.0 / 3.0 * v0 ** (-5.0 / 3.0)
    x2 = 10.0 / 9.0 * v0 ** (-8.0 / 3.0)
    x3 = -80.0 / 27.0 * v0 ** (-11.0 / 3.0)
    e_vv = ex2 * x1**2 + ex1 * x2
    e_vvv = ex3 * x1**3 + 3.0 * ex2 * x1 * x2 + ex1 * x3
    b0 = v0 * e_vv
    b1 = -1.0 - v0 * e_vvv / e_vv
    return EosFit(v0=v0, b0=b0, b1=b1, e0=float(np.polyval(c, x0)))


def birch_murnaghan(v: np.ndarray, fit: EosFit) -> np.ndarray:
    """Birch-Murnaghan energy per atom relative to ``fit.e0`` (eV).

    Theory:
        See :class:`EosFit`.

    Algorithm:
        Closed form.

    Parameters:
        v: Volumes per atom (Angstrom^3).
        fit: EOS parameters.

    Returns:
        Energies relative to the minimum.

    Invariants:
        - Vanishes at ``v = fit.v0``.

    SIESTA/AE Mapping:
        ``birch_murnaghan`` of the ACWF scripts.
    """
    eta2 = (fit.v0 / v) ** (2.0 / 3.0)
    return 9.0 * fit.v0 * fit.b0 / 16.0 * ((eta2 - 1.0) ** 3 * fit.b1 + (eta2 - 1.0) ** 2 * (6.0 - 4.0 * eta2))


def _range(a: EosFit, b: EosFit) -> np.ndarray:
    v_mid = 0.5 * (a.v0 + b.v0)
    return np.linspace(0.94 * v_mid, 1.06 * v_mid, 4001)


def epsilon(a: EosFit, b: EosFit) -> float:
    """ACWF epsilon metric between two EOS fits (dimensionless).

    Theory:
        :math:`\\epsilon^2 = \\int (E_a - E_b)^2 dV / \\sqrt{\\int (E_a-\\bar E_a)^2 dV \\int (E_b-\\bar E_a)^2 dV}`
        over :math:`[0.94, 1.06]` times the mean V0, both curves with :math:`E_0 = 0`. Both variances use the
        mean :math:`\\bar E_a` of the first curve, as the ACWF reference code does (``Eavg2`` is computed from
        the first fit there), so values are directly comparable with the published ones.

    Algorithm:
        Trapezoidal quadrature on 4001 points (the ACWF scripts integrate analytically; agreement ~1e-7).

    Parameters:
        a: First fit.
        b: Second fit.

    Returns:
        epsilon.

    Invariants:
        - ``epsilon(a, a) == 0``; symmetric in a and b only to second order (first argument: the tested code).

    SIESTA/AE Mapping:
        ``epsilon`` of ``quantities_for_comparison.py``.
    """
    v = _range(a, b)
    ea, eb = birch_murnaghan(v, a), birch_murnaghan(v, b)
    span = v[-1] - v[0]
    mean_a = _trapezoid(ea, v) / span
    num = _trapezoid((ea - eb) ** 2, v)
    den = np.sqrt(_trapezoid((ea - mean_a) ** 2, v) * _trapezoid((eb - mean_a) ** 2, v))
    return float(np.sqrt(num / den))


def nu(a: EosFit, b: EosFit) -> float:
    """ACWF nu metric: 100 x weighted relative differences of V0, B0, B1.

    Theory:
        :math:`\\nu = 100\\sqrt{\\delta V_0^2 + (\\delta B_0/20)^2 + (\\delta B_1/400)^2}` with relative
        differences :math:`\\delta X = 2(X_a - X_b)/(X_a + X_b)`.

    Algorithm:
        Closed form.

    Parameters:
        a: First fit.
        b: Second fit.

    Returns:
        nu.

    Invariants:
        - ``nu(a, a) == 0``; symmetric in a and b.

    SIESTA/AE Mapping:
        ``nu`` of ``quantities_for_comparison.py`` (weights 1, 1/20, 1/400).
    """
    def rel(x: float, y: float) -> float:
        return 2.0 * (x - y) / (x + y)

    w0, w1, w2 = NU_WEIGHTS
    return float(100.0 * np.sqrt((w0 * rel(a.v0, b.v0)) ** 2 + (w1 * rel(a.b0, b.b0)) ** 2
                                 + (w2 * rel(a.b1, b.b1)) ** 2))


def delta(a: EosFit, b: EosFit) -> float:
    """Delta: RMS difference of the two E(V) curves over the ACWF volume range, meV/atom.

    Theory:
        :math:`\\Delta = \\sqrt{\\int (E_a - E_b)^2 dV / \\Delta V}` with :math:`E_0 = 0` for both.

    Algorithm:
        Trapezoidal quadrature on 4001 points.

    Parameters:
        a: First fit.
        b: Second fit.

    Returns:
        Delta in meV/atom.

    Invariants:
        - ``delta(a, a) == 0``.

    SIESTA/AE Mapping:
        The Delta gauge of Lejaeghere et al., Science 351, aad3000 (2016).
    """
    v = _range(a, b)
    d = birch_murnaghan(v, a) - birch_murnaghan(v, b)
    return float(1000.0 * np.sqrt(_trapezoid(d**2, v) / (v[-1] - v[0])))
