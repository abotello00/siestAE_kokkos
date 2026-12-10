"""SIESTA ``.ion.nc`` species files with a basis made by siesta_kokkos (OPEN_ISSUES F4, D-027).

Theory:
    A SIESTA species file holds the pseudopotential in SIESTA's tabulated form (KB projectors, local charge,
    partial core) and the basis: PAO tables and the neutral-atom potential :math:`V_{na}` that depends on them.
    siesta_kokkos rebuilds the basis part by solving the pseudo-atom with the file's own KB projectors and local
    potential (the Hamiltonian SIESTA uses in the solid) and confining each shell at a given radius with the
    all-electron basis recipe (soft confinement, taper, split norm, perturbative polarisation). Radii optimised
    against the all-electron frozen-core reference (``Calculation.optimize_basis`` with ``frozen_core_electrons``)
    therefore carry over to SIESTA.

Algorithm:
    :func:`read_ion_nc` / :func:`write_ion_nc` read and write the classic-NetCDF file (``scipy.io.netcdf_file``).
    :func:`make_ion_nc` takes a template file written by SIESTA for the same pseudopotential (any basis), keeps
    its pseudopotential tables, ``Self_energy`` and shell layout (zetas, polarisation), replaces the radii
    and calls ``siesta_kokkos_run --pseudo-atom`` for the new PAO tables and :math:`V_{na}`.

Invariants:
    - Units are SIESTA's: Bohr, Rydberg (``pjnl_ekb``, ``vna``, ``reduced_vlocal``).
    - Tables hold :math:`f(r)` with :math:`\\phi = f(r)\\,r^l Y_{lm}` on :math:`r_i = i\\,\\delta`, last point 0.

SIESTA/AE Mapping:
    Read by SIESTA with ``user-basis-netcdf true`` (``basis_io.F``, ``read_basis_netcdf``).
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import netcdf_file

from siesta_kokkos.calculation import XC_NAMES
from siesta_kokkos.psml import PsmlPseudo, lagrange_local, read_psml
from siesta_kokkos.runner import run_engine
from siesta_kokkos.units import BOHR_ANG, EV_HARTREE

# np.trapezoid is numpy >= 2.0; numpy 1.x has the same rule as np.trapz.
_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # type: ignore[attr-defined,unused-ignore]

ORBITAL_VARIABLES = ("orbnl_l", "orbnl_n", "orbnl_z", "orbnl_ispol", "orbnl_pop", "cutoff", "delta", "orb")


@dataclass
class IonFile:
    """Contents of a SIESTA ``.ion.nc`` file.

    Theory:
        See the module docstring.

    Algorithm:
        Plain container; ``variables`` maps names to arrays, ``var_attributes`` keeps per-variable attributes.

    Attributes:
        attributes: Global attributes (``Element``, ``Valence_charge``, ``Self_energy``, ...).
        dimensions: ``norbs``, ``nkbs``, ``ntb``.
        variables: Arrays by name.
        var_attributes: Attributes by variable name (``Vna_cutoff``, ...).

    Invariants:
        - ``variables["orb"].shape == (norbs, ntb)``.

    SIESTA/AE Mapping:
        ``dump_basis_netcdf`` in SIESTA ``basis_io.F``.
    """

    attributes: dict[str, Any]
    dimensions: dict[str, int]
    variables: dict[str, np.ndarray]
    var_attributes: dict[str, dict[str, Any]]

    @property
    def valence_charge(self) -> float:
        """Pseudopotential valence charge ``Z_val``."""
        return float(self.attributes["Valence_charge"])

    def orbital_shells(self) -> list[dict[str, Any]]:
        """Basis layout: per (n, l) shell the zeta count, population and radius, plus polarisation flags.

        A zeta-1 function without population whose shell (n, l - 1) is occupied is that shell's polarisation
        (SIESTA 5 stores ``orbnl_ispol = 0`` for perturbative polarisation).
        """
        v = self.variables
        rows = list(zip(v["orbnl_n"], v["orbnl_l"], v["orbnl_z"], v["orbnl_ispol"], v["orbnl_pop"], v["cutoff"],
                        strict=True))
        occupied = {(int(n), int(ll)) for n, ll, z, _, pop, _ in rows if int(z) == 1 and pop > 0}
        shells: dict[tuple[int, int], dict[str, Any]] = {}
        pol: set[tuple[int, int]] = set()
        for n, ll, z, ispol, pop, rc in rows:
            key = (int(n), int(ll))
            if int(ispol) == 1 or (int(z) == 1 and pop == 0 and (key[0], key[1] - 1) in occupied
                                   and key not in occupied):
                pol.add((key[0], key[1] - 1))
                continue
            sh = shells.setdefault(key, {"n": key[0], "l": key[1], "nzeta": 0, "population": 0.0, "rc_bohr": 0.0})
            sh["nzeta"] = max(sh["nzeta"], int(z))
            if int(z) == 1:
                sh["population"] = float(pop)
                sh["rc_bohr"] = float(rc)
        for key in pol:
            shells[key]["polarize"] = True
        return [shells[k] for k in sorted(shells, key=lambda k: (k[1], k[0]))]


def read_ion_nc(path: str | Path) -> IonFile:
    """Read a SIESTA ``.ion.nc`` file.

    Theory:
        See :class:`IonFile`.

    Algorithm:
        ``scipy.io.netcdf_file`` (classic format, as SIESTA writes it); arrays are copied out of the file.

    Invariants:
        - The file is opened read-only and closed.

    SIESTA/AE Mapping:
        SIESTA ``read_basis_netcdf``.

    Parameters:
        path: The file.

    Returns:
        The :class:`IonFile`.
    """
    with netcdf_file(str(path), "r", mmap=False) as f:
        return IonFile(
            attributes=dict(f._attributes),
            dimensions={k: int(v) for k, v in f.dimensions.items()},
            variables={k: np.array(var[:]) for k, var in f.variables.items()},
            var_attributes={k: dict(var._attributes) for k, var in f.variables.items()},
        )


def write_ion_nc(path: str | Path, ion: IonFile) -> None:
    """Write a SIESTA ``.ion.nc`` file (classic NetCDF, SIESTA's types and names).

    Theory:
        See :class:`IonFile`.

    Algorithm:
        Dimensions from the arrays (``norbs``, ``nkbs``, ``ntb``); integer variables as int32, the rest as
        float64; global and per-variable attributes copied.

    Invariants:
        - Round trip with :func:`read_ion_nc` is exact.

    SIESTA/AE Mapping:
        SIESTA ``dump_basis_netcdf``.

    Parameters:
        path: Output file.
        ion: Contents.
    """
    with netcdf_file(str(path), "w", version=1) as f:
        for k, v in ion.attributes.items():
            setattr(f, k, v)
        f.createDimension("norbs", ion.variables["orb"].shape[0])
        if "proj" in ion.variables:
            f.createDimension("nkbs", ion.variables["proj"].shape[0])
        f.createDimension("ntb", ion.variables["orb"].shape[1])
        dims_of: dict[str, tuple[str, ...]] = {"orb": ("norbs", "ntb"), "proj": ("nkbs", "ntb")}
        for name, arr in ion.variables.items():
            dims: tuple[str, ...]
            if name in dims_of:
                dims = dims_of[name]
            elif name.startswith(("orbnl_", "cutoff", "delta")):
                dims = ("norbs",)
            elif name.startswith(("pjnl_", "kb")):
                dims = ("nkbs",)
            else:
                dims = ("ntb",)
            code = "i" if np.issubdtype(arr.dtype, np.integer) else "d"
            var = f.createVariable(name, code, dims)
            var[:] = arr.astype(np.int32 if code == "i" else np.float64)
            for ak, av in ion.var_attributes.get(name, {}).items():
                setattr(var, ak, av)


# Standard atomic weights (IUPAC, abridged; mass numbers of the longest-lived isotope where none), Z = 1..94.
ATOMIC_WEIGHTS = (
    1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180, 22.990, 24.305, 26.982, 28.085,
    30.974, 32.06, 35.45, 39.95, 39.098, 40.078, 44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693,
    63.546, 65.38, 69.723, 72.630, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224, 92.906, 95.95,
    98.0, 101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29, 132.91,
    137.33, 138.91, 140.12, 140.91, 144.24, 145.0, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26,
    168.93, 173.05, 174.97, 178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59, 204.38,
    207.2, 208.98, 209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.04, 231.04, 238.03, 237.0, 244.0,
)
N_TABLE = 500  # Siesta's ntbmax


def siesta_log_grid(rmax: float = 50.0, a: float = 0.001, b: float = 0.01) -> np.ndarray:
    """Siesta's radial grid for PSML pseudopotentials: :math:`r_i = b(e^{a(i-1)} - 1)`, an odd number of points.

    Theory:
        ``ReparametrizePseudos`` (default true) puts PSML data on this grid (``NewAParameter`` 0.001,
        ``NewBParameter`` 0.01, ``Rmax.Radial.Grid`` 50 Bohr, ``Restricted.Radial.Grid``); the table cutoffs are
        points of it.

    Algorithm:
        As ``basis_specs.f`` / ``read_vps``.

    Invariants:
        - 8517 points for the defaults.

    SIESTA/AE Mapping:
        ``rofi`` of ``atom.F``.

    Parameters:
        rmax: Last radius (Bohr).
        a: Logarithmic step.
        b: Scale (Bohr).

    Returns:
        The grid.
    """
    n = int(round(np.log(rmax / b + 1.0) / a)) + 1
    n = n - 1 + n % 2
    grid: np.ndarray = b * (np.exp(a * np.arange(n)) - 1.0)
    return grid


def siesta_valence_n(z: int) -> list[int]:
    """Principal quantum number of the valence shell per l (0..4), Siesta's ``CNFIG`` table.

    Theory:
        A pseudopotential shell with smaller n than this is semicore for Siesta (one zeta by default).

    Algorithm:
        Start from n = l + 1 and increment at the switching atomic numbers of ``periodic_table.f``.

    Invariants:
        - Fe: s4 p4 d3; W: s6 p6 d5; Pb: s6 p6 d6.

    SIESTA/AE Mapping:
        ``CNFIG`` in ``periodic_table.f``.

    Parameters:
        z: Atomic number.

    Returns:
        n for l = 0..4.
    """
    zchng = (3, 11, 11, 19, 19, 31, 37, 37, 49, 55, 55, 72, 81, 87, 87, 104, 113)
    lchng = (0, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 3, 2, 0, 1, 3, 2)
    nval = [ll + 1 for ll in range(5)]
    for zc, lc in zip(zchng, lchng, strict=True):
        if zc > z:
            break
        nval[lc] += 1
    return nval


def default_shells(psml: PsmlPseudo, basis: str = "DZP") -> list[dict[str, Any]]:
    """Siesta's default basis layout for a PSML pseudopotential.

    Theory:
        Valence-configuration shells below Siesta's valence n (:func:`siesta_valence_n`) are semicore and get one
        zeta; the others get ``SZ``/``DZ``/``TZ`` zetas; the ``P`` variants polarise the outermost shell (largest
        n, then largest l), as Siesta does for Si (3p), Fe (4s), W (6s) and Pb (6p). Radii 0: set by the energy
        shift in the pseudo-atom.

    Algorithm:
        From ``psml.valence_shells``.

    Invariants:
        - Same layout as Siesta's own ``.ion.nc`` for Si, Fe, W and Pb (PseudoDojo).

    SIESTA/AE Mapping:
        ``PAO.BasisSize`` with Siesta's semicore detection.

    Parameters:
        psml: The pseudopotential.
        basis: ``SZ``, ``SZP``, ``DZ``, ``DZP``, ``TZ``, ``TZP``.

    Returns:
        Shell dictionaries as :meth:`IonFile.orbital_shells`.
    """
    sizes = {"SZ": 1, "DZ": 2, "TZ": 3}
    if basis.upper().rstrip("P") not in sizes:
        raise ValueError(f"basis must be SZ, SZP, DZ, DZP, TZ or TZP, not {basis}")
    nz = sizes[basis.upper().rstrip("P")]
    polarize = basis.upper().endswith("P")
    nval = siesta_valence_n(psml.z)
    shells: list[dict[str, Any]] = [
        {"n": n, "l": ll, "nzeta": 1 if n < nval[ll] else nz, "population": occ, "rc_bohr": 0.0}
        for n, ll, occ in psml.valence_shells]
    if polarize:
        valence = [sh for sh in shells if int(sh["n"]) >= nval[int(sh["l"])]] or shells
        max(valence, key=lambda sh: (sh["n"], sh["l"]))["polarize"] = True
    return sorted(shells, key=lambda sh: (sh["l"], sh["n"]))


def _uniform_table(f: Any, cutoff: float) -> tuple[float, np.ndarray]:
    delta = cutoff / (N_TABLE - 1 + 1e-20)
    return delta, f(delta * np.arange(N_TABLE))


def _siesta_table(rofi: np.ndarray, f: np.ndarray, n_cut: int, cutoff: float) -> tuple[float, np.ndarray]:
    """Siesta's ``com_vlocal``/``comlocal`` tabulation: 9-point Lagrange interpolation on its log grid."""
    a, b = 0.001, 0.01
    delta = cutoff / (N_TABLE - 1 + 1e-20)
    out = np.zeros(N_TABLE)
    for itb in range(N_TABLE):
        r = delta * itb
        nr = int(np.rint(np.log(r / b + 1.0) / a))  # 0-based nint(...)+1 - 1
        lo, hi = max(0, nr - 4), min(n_cut, nr + 4)
        out[itb] = lagrange_local(rofi[lo:hi + 1], f[lo:hi + 1], np.array([r]), hi - lo)[0]
    return delta, out


def siesta_chlocal(ps: PsmlPseudo, rofi: np.ndarray, n_loc: int, *, truncate: bool = True) -> np.ndarray:
    """Siesta's local charge from a PSML local potential, on its grid (``chlocal_from_vlocal``).

    Theory:
        :math:`\\rho_{loc} = -\\nabla^2 V_{loc}/8\\pi` (Ry) by Hamann's five-point differences on a log grid
        (:math:`r_i = 0.001\\,e^{(i-1)\\ln 1.012}`), degree-4 interpolation to a 0.005-Bohr linear grid (from
        0.004 Bohr), degree-7 interpolation to Siesta's grid, normalised to :math:`-Z_{val}` inside the cutoff and
        zero beyond. The linear grid is filled only for as many points as the log grid has (``nrange``), i.e.
        to about 4.52 Bohr: Siesta's charge is cut there for every element (``truncate=False`` lifts that).

    Algorithm:
        As ``atom.F``, with libpsml's degree-7 evaluation of :math:`V_{loc}`.

    Invariants:
        - Reproduces Siesta 5.4's ``chlocal`` tables of PseudoDojo Si, Fe, W, Pb.

    SIESTA/AE Mapping:
        ``chlocal_from_vlocal`` (``psml.chlocal.build.*`` defaults, vlocal cutoff criterion).

    Parameters:
        ps: The pseudopotential.
        rofi: Siesta's grid (:func:`siesta_log_grid`).
        n_loc: 0-based index of the local-potential cutoff on ``rofi``.
        truncate: Reproduce Siesta's truncation of the linear grid.

    Returns:
        :math:`\\rho_{loc}` on ``rofi`` (zero from ``n_loc`` on).
    """
    rr1, al = 0.001, np.log(1.012)
    mmax = int(np.log(rofi[-1] / rr1) / al)
    rr = rr1 * np.exp(al * np.arange(mmax))
    vl = 2.0 * ps.local_potential.libpsml(rr)
    # Hamann's derivs: five-point differences in the grid index, Laplacian (f'' + a f') / (dr/di)^2.
    dpn, dppn = np.zeros(mmax), np.zeros(mmax)
    c1 = np.array([2.0, -16.0, 0.0, 16.0, -2.0]) / 24.0
    c2 = np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / 12.0
    for i in range(2, mmax - 2):
        dpn[i] = c1 @ vl[i - 2:i + 3]
        dppn[i] = c2 @ vl[i - 2:i + 3]
    for i in (0, 1):
        f = vl[i:i + 6]
        dpn[i] = -25 / 12 * f[0] + 4 * f[1] - 3 * f[2] + 4 / 3 * f[3] - f[4] / 4
        dppn[i] = 15 / 4 * f[0] - 77 / 6 * f[1] + 107 / 6 * f[2] - 13 * f[3] + 61 / 12 * f[4] - 5 / 6 * f[5]
    for i in (mmax - 2, mmax - 1):
        f = vl[i - 5:i + 1][::-1]
        dpn[i] = 25 / 12 * f[0] - 4 * f[1] + 3 * f[2] - 4 / 3 * f[3] + f[4] / 4
        dppn[i] = -15 / 4 * f[0] + 77 / 6 * f[1] - 107 / 6 * f[2] + 13 * f[3] - 61 / 12 * f[4] + 5 / 6 * f[5]
    drdi = al * rr
    ch = -((dppn + al * dpn) / drdi**2) / (8.0 * np.pi)
    # Linear grid (r0 = 0.004, delta = 0.005, degree 4), filled for nrange points only.
    n0 = int(np.log(0.004 / rr1) / al) - 1  # 0-based start of the log-grid data used
    delta = 0.005
    npts = int(2 + rofi[-1] / delta)
    rlin = delta * np.arange(npts)
    nrange = int(np.log(rr[-1] / rr1) / al - 2) if truncate else npts
    ch_lin = np.zeros(npts)
    fill = min(nrange, npts)
    tt = rlin[1:fill]
    tt = tt[tt <= rr[-1]]
    ch_lin[1:1 + len(tt)] = lagrange_local(rr[n0:], ch[n0:], tt, 4)
    ch_lin[0] = lagrange_local(rlin[1:6], ch_lin[1:6], np.array([0.0]), 4)[0]
    # Siesta's grid (degree 7, up to nrval - 20), origin by extrapolation.
    out = np.zeros(len(rofi))
    m = len(rofi) - 20
    out[1:m] = lagrange_local(rlin, ch_lin, rofi[1:m], 7)
    out[0] = lagrange_local(rofi[1:9], out[1:9], np.array([0.0]), 7)[0]
    # Normalise inside the cutoff (vlocal criterion), Siesta's quadrature with dr/di = a (r + b).
    drdi_s = 0.001 * (rofi + 0.01)
    qtot = -np.sum(4.0 * np.pi * rofi[:n_loc] ** 2 * out[:n_loc] * drdi_s[:n_loc])
    out[:n_loc] *= ps.z_valence / qtot
    out[n_loc:] = 0.0
    return out


def ion_from_psml(path: str | Path, *, label: str | None = None, mass: float | None = None) -> IonFile:
    """Pseudopotential part of a Siesta ``.ion.nc`` built directly from a PSML file (no basis yet).

    Theory:
        Siesta's tables (``atom.F``) on its PSML grid (:func:`siesta_log_grid`): ``reduced_vlocal``
        :math:`= r V_{loc} + 2 Z_{val}` (Ry) up to the last point where it exceeds :math:`10^{-5}`; KB projectors
        :math:`\\beta/r^l` up to the last point where :math:`|\\beta| > 10^{-6}`, energies in Ry; the partial core
        :math:`\\rho_c` (the PSML value over :math:`4\\pi`) up to where it falls below :math:`10^{-6}`;
        ``chlocal`` exactly as Siesta builds it (:func:`siesta_chlocal`): Siesta's short-range ion-ion correction
        (``electrostatic.f``) overlaps these charges on a coarse radial grid, and the equilibrium volume is
        sensitive to their construction (a Poisson-exact charge on an extended table moved Fe's V0 by +0.6 %
        in Siesta, D-027); ``Self_energy``
        :math:`= \\frac14 \\int (d(rV_{loc})/dr)^2 dr` (Ry), the electrostatic self-energy of the local charge.

    Algorithm:
        :func:`siesta_kokkos.psml.read_psml`, cutoffs on Siesta's grid, 500-point uniform tables (last
        projector point 0).

    Invariants:
        - Matches Siesta 5.4's own files for PseudoDojo Si, Fe, W, Pb: same cutoffs; ``reduced_vlocal`` to
          :math:`10^{-15}`, ``chlocal`` to :math:`10^{-7}`, projectors to :math:`10^{-4}` relative (the f
          projectors' r = 0 point aside), ``Self_energy`` to :math:`10^{-6}` (``tests/parity/test_ion_export.py``).

    SIESTA/AE Mapping:
        ``get_psml_vlocal_chlocal``, ``chlocal_from_vlocal``, ``get_psml_kbprojs``, ``com_vlocal``,
        ``comlocal``, ``comKB``, ``comcore``, ``slfe_local``.

    Parameters:
        path: The PSML file.
        label: Species label (default: the element symbol).
        mass: Atomic mass (default: the standard atomic weight).

    Returns:
        An :class:`IonFile` without orbital variables and ``vna`` (:func:`make_ion_nc` adds them).
    """
    ps = read_psml(path)
    rofi = siesta_log_grid()
    rpos = np.maximum(rofi, 1e-300)
    zv = ps.z_valence
    attributes: dict[str, Any] = {
        "Element": ps.symbol.encode(), "Label": (label or ps.symbol).encode(), "Atomic_number": np.int32(ps.z),
        "Valence_charge": np.float64(zv),
        "Mass": np.float64(mass if mass is not None else ATOMIC_WEIGHTS[ps.z - 1]),
    }
    variables: dict[str, np.ndarray] = {}
    var_attributes: dict[str, dict[str, Any]] = {}
    # Local potential (Ry): r V + 2 Z_val, evaluated as libpsml does, and Siesta's cutoff (last point of its
    # grid where |r V + 2 Z_val| >= 1e-5).
    u = 2.0 * rofi * ps.local_potential.libpsml(rpos)
    u[0] = 0.0
    n_loc = int(np.nonzero(np.abs(u + 2.0 * zv) >= 1e-5)[0][-1]) + 1  # 0-based index of the cutoff point
    r_siesta = rofi[n_loc]
    du = np.gradient(u, rofi)
    attributes["Self_energy"] = np.float64(0.25 * _trapezoid(du**2, rofi))
    delta, red = _siesta_table(rofi, u + 2.0 * zv, n_loc, r_siesta)
    red[0] = 2.0 * zv
    r_loc = r_siesta
    _, chl = _siesta_table(rofi, siesta_chlocal(ps, rofi, n_loc), n_loc, r_siesta)
    chl[0] = (chl[1] * rofi[2] ** 2 - chl[2] * rofi[1] ** 2) / (rofi[2] ** 2 - rofi[1] ** 2)
    variables["reduced_vlocal"] = red
    var_attributes["reduced_vlocal"] = {"Reduced_vlocal_cutoff": np.float64(r_loc),
                                        "Reduced_vlocal_delta": np.float64(delta)}
    variables["chlocal"] = chl
    var_attributes["chlocal"] = {"Chlocal_cutoff": np.float64(r_loc), "Chlocal_delta": np.float64(delta)}
    # Partial core.
    if ps.core_charge is not None:
        cc = ps.core_charge(rofi) / (4.0 * np.pi)
        r_core = rofi[np.nonzero(cc > 1e-6)[0][-1] + 1]
        delta, core = _uniform_table(lambda r: ps.core_charge(r) / (4.0 * np.pi), r_core)
        variables["core"] = core
        var_attributes["core"] = {"Core_cutoff": np.float64(r_core), "Core_delta": np.float64(delta)}
    attributes["Core_flag"] = np.int32(1 if ps.core_charge is not None else 0)
    # KB projectors, ordered by (l, seq) as Siesta.
    rows = []
    for p in ps.projectors:
        beta = p.beta(rofi)
        rc = rofi[np.nonzero(np.abs(beta) > 1e-6)[0][-1] + 1]
        delta, tab = _uniform_table(p.beta.over_r_power(p.ell), rc)
        tab[-1] = 0.0
        rows.append((p.ell, p.seq, 2.0 * p.ekb_ha, rc, delta, tab))
    variables["pjnl_l"] = np.array([r[0] for r in rows], dtype=np.int32)
    variables["pjnl_n"] = np.array([r[1] for r in rows], dtype=np.int32)
    variables["pjnl_ekb"] = np.array([r[2] for r in rows])
    variables["kbcutoff"] = np.array([r[3] for r in rows])
    variables["kbdelta"] = np.array([r[4] for r in rows])
    variables["proj"] = np.array([r[5] for r in rows])
    attributes["Number_of_projectors"] = np.int32(sum(2 * r[0] + 1 for r in rows))
    attributes["L_max_projs"] = np.int32(max(r[0] for r in rows))
    return IonFile(attributes=attributes, dimensions={"nkbs": len(rows), "ntb": N_TABLE}, variables=variables,
                   var_attributes=var_attributes)


def _template(template: str | Path, basis: str) -> tuple[IonFile, list[dict[str, Any]]]:
    """The pseudopotential tables and shell layout of a ``.ion.nc`` or PSML template."""
    if Path(template).suffix.lower() == ".psml":
        return ion_from_psml(template), default_shells(read_psml(template), basis)
    ion = read_ion_nc(template)
    return ion, ion.orbital_shells()


def _table(ion: IonFile, name: str, delta_attr: str) -> dict[str, Any] | None:
    if name not in ion.variables:
        return None
    return {"delta": float(ion.var_attributes[name][delta_attr]), "f": ion.variables[name].tolist()}


def make_ion_nc(
    template: str | Path,
    output: str | Path,
    radii_bohr: dict[tuple[int, int], float] | None = None,
    *,
    xc: str = "PBE",
    hard_confinement: bool = False,
    energy_shift_ev: float | None = None,
    nzeta: dict[tuple[int, int], int] | None = None,
    split_norm: float = 0.15,
    split_convention: str = "all-electron",
    polarization: str = "first-order",
    tier: int | None = None,
    spectrum_rc_bohr: float | None = None,
    lmax: int = 4,
    basis: str = "DZP",
) -> dict[str, Any]:
    """Write a SIESTA ``.ion.nc`` whose basis is generated by siesta_kokkos.

    Theory:
        See the module docstring. The pseudopotential part of ``template`` is kept unchanged; the PAO tables
        and :math:`V_{na}` are recomputed from the pseudo-atom with the template's KB projectors.

    Algorithm:
        1. Read the template, take its shells (zetas, populations, polarisation) from :meth:`IonFile.orbital_shells`;
           a PSML template is converted by :func:`ion_from_psml`, with Siesta's default layout for ``basis``
           (:func:`default_shells`, radii from the energy shift).
        2. Replace first-zeta radii by ``radii_bohr`` (shells not listed keep the template radius unless
           ``energy_shift_ev`` is given, which then sets them).
        3. Run ``siesta_kokkos_run --pseudo-atom`` and write the new orbital variables and ``vna``.

    Invariants:
        - The output has the template's projectors, ``chlocal``, ``reduced_vlocal``, ``core``, ``Self_energy``.

    SIESTA/AE Mapping:
        Replaces SIESTA's own PAO generation (``PAO.Basis``) for this species.

    Parameters:
        template: ``.ion.nc`` written by SIESTA for the same pseudopotential, or the PSML file itself.
        output: The new file.
        radii_bohr: First-zeta radius per ``(n, l)`` shell in Bohr, e.g. from
            :func:`radii_from_optimize_basis`.
        xc: Functional of the pseudopotential (``PBE``, ``PBEsol``, ``LDA``).
        hard_confinement: SIESTA's default hard wall instead of the all-electron soft confinement (validation).
        energy_shift_ev: Energy shift for shells without an explicit radius (otherwise the template radius).
        nzeta: Override of the zeta count per ``(n, l)``.
        split_norm: Split norm of the second zeta.
        split_convention: ``"all-electron"`` (the tail norm :math:`\\int_{r_m}^\\infty R^2 r^2 dr` equals the split
            norm, as in the all-electron basis whose radii are optimised) or ``"siesta"`` (its square root does,
            SIESTA's ``PAO.SplitTailNorm`` criterion).
        polarization: ``"first-order"`` (:math:`(H_{l+1} - \\varepsilon)u_p = -r u_l`, as the all-electron basis) or
            ``"siesta"`` (SIESTA's perturbative orbital: the source weighted by :math:`(r + b)^{-3/2}`, a quirk of
            its Numerov form; more compact, D-027).
        tier: Confined-spectrum tier (1-4) instead of the template's zetas: per l the lowest :math:`N_l`
            eigenstates of the pseudo-atom in one sphere, counted as the all-electron tiers (semicore shells of the
            pseudopotential count as valence, matching the all-electron core function). ``radii_bohr`` and
            ``nzeta`` are then ignored.
        spectrum_rc_bohr: Radius of that sphere (default: where the outermost shell rises by 0.2 eV, as the
            all-electron tiers).
        basis: Layout for a PSML template (``SZ`` ... ``TZP``); ignored for an ``.ion.nc`` template.
        lmax: Highest l of a tier basis (default 4, g; 3 drops the g functions, for SIESTA builds whose
            density-matrix symmetrisation stops at f).

    Returns:
        The engine's report (eigenvalues, radii, basis charge) plus ``output``.
    """
    ion, shells = _template(template, basis)
    radii = dict(radii_bohr or {})
    for sh in shells:
        key = (sh["n"], sh["l"])
        if key in radii:
            sh["rc_bohr"] = float(radii[key])
        elif energy_shift_ev is not None:
            sh["rc_bohr"] = 0.0
        if nzeta and key in nzeta:
            sh["nzeta"] = int(nzeta[key])
    unknown = set(radii) - {(sh["n"], sh["l"]) for sh in shells}
    if unknown:
        raise ValueError(f"radii for shells not in the template: {sorted(unknown)}")
    v = ion.variables
    projectors = [{"l": int(v["pjnl_l"][i]), "ekb_ry": float(v["pjnl_ekb"][i]), "delta": float(v["kbdelta"][i]),
                   "f": v["proj"][i].tolist()} for i in range(len(v["pjnl_l"]))]
    if split_convention not in ("all-electron", "siesta"):
        raise ValueError("split_convention must be 'all-electron' or 'siesta'")
    tail = split_norm**2 if split_convention == "siesta" else split_norm
    if polarization not in ("first-order", "siesta"):
        raise ValueError("polarization must be 'first-order' or 'siesta'")
    options: dict[str, Any] = {"xc": XC_NAMES[xc.lower()], "hard_confinement": hard_confinement,
                               "split_norm_2z": tail, "siesta_pol_b": 0.01 if polarization == "siesta" else 0.0}
    if energy_shift_ev is not None:
        options["energy_shift_ha"] = energy_shift_ev * EV_HARTREE
    options["n_table"] = int(ion.dimensions["ntb"])
    if tier is not None:
        if not 1 <= tier <= 4:
            raise ValueError("tier must be 1-4")
        options["spectrum_tier"] = int(tier)
        options["spectrum_lmax"] = int(lmax)
        if spectrum_rc_bohr is not None:
            options["spectrum_rc_bohr"] = float(spectrum_rc_bohr)
    request = {
        "z_valence": ion.valence_charge,
        "reduced_vlocal": _table(ion, "reduced_vlocal", "Reduced_vlocal_delta"),
        "core_density": _table(ion, "core", "Core_delta") if int(ion.attributes.get("Core_flag", 0)) else None,
        "projectors": projectors,
        "shells": shells,
        "options": options,
    }
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp) / "pseudo_atom.json"
        req.write_text(json.dumps(request))
        out = run_engine(["--pseudo-atom", str(req)])

    orbs = out["orbitals"]
    new_vars = {
        "orbnl_l": np.array([o["l"] for o in orbs], dtype=np.int32),
        "orbnl_n": np.array([o["n"] for o in orbs], dtype=np.int32),
        "orbnl_z": np.array([o["zeta"] for o in orbs], dtype=np.int32),
        "orbnl_ispol": np.array([1 if o["polarization"] else 0 for o in orbs], dtype=np.int32),
        "orbnl_pop": np.array([o["population"] for o in orbs]),
        "cutoff": np.array([o["cutoff"] for o in orbs]),
        "delta": np.array([o["delta"] for o in orbs]),
        "orb": np.array([o["f"] for o in orbs]),
    }
    variables = {k: arr for k, arr in ion.variables.items() if k not in ORBITAL_VARIABLES}
    variables = {**new_vars, **variables}
    variables["vna"] = np.array(out["vna"]["f"])
    var_attributes = dict(ion.var_attributes)
    var_attributes["vna"] = {"Vna_cutoff": np.float64(out["vna"]["cutoff"]),
                             "Vna_delta": np.float64(out["vna"]["delta"])}
    attributes = dict(ion.attributes)
    attributes["Number_of_orbitals"] = np.int32(sum(2 * o["l"] + 1 for o in orbs))
    attributes["L_max_basis"] = np.int32(max(o["l"] for o in orbs))
    write_ion_nc(output, IonFile(attributes, {**ion.dimensions, "norbs": len(orbs)}, variables, var_attributes))
    out["output"] = str(output)
    out["shells"] = shells
    return out


def ae_valence_shells(shells: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """The pseudopotential shells that are valence in the all-electron basis, in the engine's order.

    Theory:
        The all-electron basis treats as core every shell with :math:`n < n_{max} - 1` and the s and p shells of
        :math:`n_{max} - 1` (semicore); the pseudopotential may keep some of those in its valence (Fe 3s3p,
        W 5s5p). The engine lists valence shells in aufbau order (:math:`n + l`, then :math:`n`).

    Algorithm:
        Keep shells with :math:`n = n_{max}` or :math:`n = n_{max} - 1, l \\ge 2`; sort by :math:`(n + l, n)`.

    Invariants:
        - Si: 3s, 3p; Fe: 4s, 3d; W: 6s, 5d.

    SIESTA/AE Mapping:
        Matches ``AllElectronSpeciesGenerator::default_valence_rcuts``.

    Parameters:
        shells: :meth:`IonFile.orbital_shells`.

    Returns:
        ``(n, l)`` of the all-electron valence shells.
    """
    n_max = max(int(sh["n"]) for sh in shells)
    keep = [(int(sh["n"]), int(sh["l"])) for sh in shells
            if int(sh["n"]) == n_max or (int(sh["n"]) == n_max - 1 and int(sh["l"]) >= 2)]
    return sorted(keep, key=lambda nl: (nl[0] + nl[1], nl[0]))


def radii_from_optimize_basis(optimal_radii_ang: dict[str, Any], species: str,
                              template: str | Path) -> dict[tuple[int, int], float]:
    """Map ``Calculation.optimize_basis`` radii (Angstrom, one per all-electron valence shell) to ``(n, l)``.

    Theory:
        The optimiser returns one first-zeta radius per all-electron valence shell (:func:`ae_valence_shells`);
        semicore shells of the pseudopotential keep their template radius.

    Algorithm:
        Zip the radii with :func:`ae_valence_shells` of the template and convert to Bohr.

    Invariants:
        - Raises ``ValueError`` when the counts differ.

    SIESTA/AE Mapping:
        Turns the optimiser output into ``make_ion_nc(radii_bohr=...)``.

    Parameters:
        optimal_radii_ang: ``res["optimal_radii_ang"]`` of ``optimize_basis``.
        species: Species label.
        template: The template ``.ion.nc`` or PSML file (its shells).

    Returns:
        Radius in Bohr per ``(n, l)``.
    """
    shells = ae_valence_shells(_template(template, "DZP")[1])
    radii = list(optimal_radii_ang[species])
    if len(radii) != len(shells):
        raise ValueError(f"{species}: {len(radii)} radii for all-electron valence shells {shells}")
    return {shell: float(r) / BOHR_ANG for shell, r in zip(shells, radii, strict=True)}
