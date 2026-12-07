"""Read PSML norm-conserving pseudopotentials (OPEN_ISSUES F4, D-027).

Theory:
    A PSML file (García et al., Comput. Phys. Commun. 227, 51 (2018)) holds a pseudopotential on a radial grid:
    the local potential :math:`V_{loc}(r)` (Hartree, tending to :math:`-Z_{val}/r`), Kleinman-Bylander projectors
    :math:`\\beta_{li}(r)` with energies :math:`E_{li}` (Hartree) in one or more sets (scalar-relativistic,
    non-relativistic, lj), the model core charge for non-linear core corrections and the valence configuration.
    Siesta's ``ncps``/``libpsml`` reading conventions are followed: projector values are :math:`\\beta(r)` (not
    :math:`r\\beta`), the core and valence charges are :math:`4\\pi\\rho(r)` functions of r (``m_ncps_translators``
    multiplies by :math:`r^2` and ``comcore`` divides by :math:`4\\pi r^2`), and a function given on fewer points
    than the grid is zero beyond them, except :math:`V_{loc}`, which continues as :math:`-Z_{val}/r`.

Algorithm:
    ``xml.etree`` parse (namespace-agnostic), cubic-spline evaluation of the tabulated functions.

Invariants:
    - Hartree atomic units, as in the file.
    - Only the projector set Siesta would use for a non-spin-orbit calculation is exposed: scalar-relativistic
      for ``relativity="scalar"`` or ``"dirac"`` (its ``scalar_relativistic`` set), non-relativistic otherwise.

SIESTA/AE Mapping:
    Siesta ``atom.F`` (``get_psml_vlocal_chlocal``, ``get_psml_kbprojs``) and ``ncps/src/m_ncps_translators.f90``.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

L_LETTERS = "spdfg"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(el: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in el if _local(c.tag) == name]


def _child(el: ET.Element, name: str) -> ET.Element | None:
    found = _children(el, name)
    return found[0] if found else None


def _floats(text: str | None) -> np.ndarray:
    return np.array([float(x.replace("D", "E").replace("d", "e")) for x in (text or "").split()])


@dataclass
class RadialFunction:
    """A PSML radial function on its grid.

    Theory:
        Values on the first ``len(f)`` points of the grid; zero beyond, or :math:`-Z_{val}/r` for the local
        potential.

    Algorithm:
        Natural cubic spline of :math:`f` on the tabulated points, of :math:`r f` for ``power = 1`` (the local
        potential, whose :math:`r V` tends to a constant), or of :math:`f / r^l` (:meth:`over_r_power`, the
        projector as Siesta tabulates it, extrapolated as :math:`a + b r^2` to the origin).

    Attributes:
        r: Grid points (Bohr), as many as values.
        f: Values.
        tail_zval: If set, the value beyond the table is :math:`-Z_{val}/r` (local potential).
        power: 1 to spline :math:`r f` instead of :math:`f`.

    Invariants:
        - ``len(r) == len(f)``.

    SIESTA/AE Mapping:
        ``ps_radfunc_t`` of libpsml.
    """

    r: np.ndarray
    f: np.ndarray
    tail_zval: float | None = None
    power: int = 0
    _spline: CubicSpline | None = field(default=None, init=False, repr=False)

    def _setup(self) -> CubicSpline:
        if self._spline is None:
            g = self.f * self.r if self.power == 1 else self.f
            self._spline = CubicSpline(self.r, g, bc_type="natural")
        return self._spline

    def over_r_power(self, ell: int) -> RadialFunction:
        """The function :math:`f(r) / r^l` (l = ``ell``), splined as such (value at 0 from :math:`a + b r^2`)."""
        q = self.f / np.where(self.r > 0, self.r, 1.0) ** ell
        if ell > 0 and self.r[0] == 0.0:
            r1, r2, g1, g2 = self.r[1], self.r[2], q[1], q[2]
            q[0] = (g1 * r2**2 - g2 * r1**2) / (r2**2 - r1**2)
        return RadialFunction(r=self.r, f=q)

    def libpsml(self, r: np.ndarray | float) -> np.ndarray:
        """Evaluate as libpsml does: local Lagrange polynomial of degree 7 on the raw data (``dpnint1``)."""
        x = np.atleast_1d(np.asarray(r, dtype=float))
        out = lagrange_local(self.r, self.f, x, 7)
        beyond = x > self.r[-1]
        out[beyond] = -self.tail_zval / x[beyond] if self.tail_zval is not None else 0.0
        return out

    def __call__(self, r: np.ndarray | float) -> np.ndarray:
        """Evaluate at ``r`` (Bohr)."""
        sp = self._setup()
        x = np.atleast_1d(np.asarray(r, dtype=float))
        out = np.zeros_like(x)
        inside = x <= self.r[-1]
        xi = np.maximum(x[inside], self.r[0])
        g = sp(xi)
        if self.power == 1:  # r f splined; f(0) = (r f)'(0)
            g = np.where(xi > 0, g / np.where(xi > 0, xi, 1.0), sp(xi, 1))
        out[inside] = g
        if self.tail_zval is not None:
            out[~inside] = -self.tail_zval / x[~inside]
        return out


def lagrange_local(xx: np.ndarray, yy: np.ndarray, t: np.ndarray, npoly: int) -> np.ndarray:
    """Local Lagrange interpolation of degree ``npoly``, as Hamann's ``dpnint`` / libpsml's ``dpnint1``.

    Theory:
        The polynomial through the ``npoly + 1`` data points around each target: for odd ``npoly`` starting
        ``npoly // 2`` points below the bracketing interval, for even ``npoly`` centred on the nearer end of it.

    Algorithm:
        Bracket by binary search (``x[i] < t <= x[i + 1]``), clamp the stencil to the data, Lagrange formula.

    Invariants:
        - Exact for polynomials of degree ``npoly``; reproduces the Fortran routines to rounding.

    SIESTA/AE Mapping:
        ``m_hamann::dpnint`` (Siesta) and ``m_psml_interp::dpnint1`` (libpsml).

    Parameters:
        xx: Ascending abscissae.
        yy: Values.
        t: Targets.
        npoly: Degree.

    Returns:
        Interpolated values.
    """
    nn = len(xx)
    imin = np.clip(np.searchsorted(xx, t, side="left") - 1, 0, nn - 2)
    imax = imin + 1
    if npoly % 2 == 1:
        start = imin - npoly // 2
    else:
        start = np.where(t - xx[imin] < xx[imax] - t, imin, imax) - npoly // 2
    start = np.clip(start, 0, nn - 1 - npoly)
    out = np.zeros(len(t))
    for k in range(npoly + 1):
        term = yy[start + k].copy()
        for m in range(npoly + 1):
            if m != k:
                term *= (t - xx[start + m]) / (xx[start + k] - xx[start + m])
        out += term
    return out


@dataclass
class PsmlProjector:
    """One KB projector :math:`E\\,|\\beta\\rangle\\langle\\beta|` of a PSML file.

    Theory:
        :math:`V_{NL} = \\sum E_{li} |\\beta_{li} Y_{lm}\\rangle\\langle\\beta_{li} Y_{lm}|`.

    Algorithm:
        Plain container.

    Attributes:
        ell: Angular momentum l.
        seq: Sequence number within l (1, 2, ...).
        ekb_ha: Energy (Hartree).
        beta: :math:`\\beta(r)`.

    Invariants:
        - ``seq >= 1``.

    SIESTA/AE Mapping:
        ``<proj l= seq= ekb=>``.
    """

    ell: int
    seq: int
    ekb_ha: float
    beta: RadialFunction


@dataclass
class PsmlPseudo:
    """Contents of a PSML file needed for a Siesta species file.

    Theory:
        See the module docstring.

    Algorithm:
        Filled by :func:`read_psml`.

    Attributes:
        symbol: Element label.
        z: Atomic number.
        z_valence: Pseudo-ion charge.
        relativity: ``"scalar"``, ``"dirac"`` or ``"no"``.
        valence_shells: ``(n, l, occupation)`` of the valence configuration.
        local_potential: :math:`V_{loc}(r)` (Hartree).
        projectors: The KB projectors of the used set, ordered by (l, seq).
        core_charge: :math:`4\\pi\\rho_{core}(r)` or ``None`` without core corrections.
        valence_charge: :math:`4\\pi\\rho_{val}(r)`.
        projector_set: Name of the set used.

    Invariants:
        - ``sum(occ) == z_valence`` for a neutral generation configuration.

    SIESTA/AE Mapping:
        Siesta's ``pseudopotential_t`` filled from PSML.
    """

    symbol: str
    z: int
    z_valence: float
    relativity: str
    valence_shells: list[tuple[int, int, float]]
    local_potential: RadialFunction
    projectors: list[PsmlProjector]
    core_charge: RadialFunction | None
    valence_charge: RadialFunction | None
    projector_set: str


def _grid(el: ET.Element) -> np.ndarray | None:
    g = _child(el, "grid")
    if g is None:
        return None
    data = _child(g, "grid-data")
    return _floats(data.text if data is not None else None)


def _radfunc(holder: ET.Element, grid: np.ndarray, tail_zval: float | None = None) -> RadialFunction:
    rf = _child(holder, "radfunc")
    if rf is None:
        raise ValueError(f"PSML: <{_local(holder.tag)}> has no <radfunc>")
    own = _grid(rf)
    g = own if own is not None else grid
    data = _child(rf, "data")
    f = _floats(data.text if data is not None else None)
    if len(f) > len(g):
        raise ValueError("PSML: more data points than grid points")
    if tail_zval is None:
        # Zero beyond the first zero after the last non-zero value: no spline ringing past a projector's
        # radius (Siesta's cutoffs then fall where libpsml's do).
        nz = np.nonzero(f)[0]
        if len(nz) and nz[-1] + 2 < len(f):
            f = f[: nz[-1] + 2]
    return RadialFunction(r=g[: len(f)], f=f, tail_zval=tail_zval)


def read_psml(path: str | Path) -> PsmlPseudo:
    """Read a PSML file.

    Theory:
        See the module docstring.

    Algorithm:
        Parse ``pseudo-atom-spec``, the global ``grid``, ``local-potential``, the projector set Siesta uses for
        a calculation without spin-orbit coupling, ``pseudocore-charge`` and ``valence-charge``.

    Invariants:
        - Raises ``ValueError`` when the file has no local potential or no usable projector set (semilocal-only
          files need Siesta's own KB construction).

    SIESTA/AE Mapping:
        ``pseudo_read`` + ``get_psml_vlocal_chlocal`` + ``get_psml_kbprojs``.

    Parameters:
        path: The PSML file.

    Returns:
        The :class:`PsmlPseudo`.
    """
    root = ET.parse(str(path)).getroot()
    spec = _child(root, "pseudo-atom-spec")
    if spec is None:
        raise ValueError("PSML: no <pseudo-atom-spec>")
    z = int(float(spec.attrib["atomic-number"]))
    zval = float(spec.attrib["z-pseudo"])
    relativity = spec.attrib.get("relativity", "no")
    shells = []
    vc = _child(spec, "valence-configuration")
    for sh in _children(vc, "shell") if vc is not None else []:
        shells.append((int(sh.attrib["n"]), L_LETTERS.index(sh.attrib["l"]), float(sh.attrib["occupation"])))
    grid = _grid(root)
    if grid is None:
        raise ValueError("PSML: no global <grid>")
    lp = _child(root, "local-potential")
    if lp is None:
        raise ValueError("PSML: no <local-potential> (semilocal-only files are not supported)")
    vloc = _radfunc(lp, grid, tail_zval=zval)
    vloc.power = 1  # spline r V, which tends to -Z_val
    wanted = ["scalar_relativistic"] if relativity in ("scalar", "dirac") else ["non_relativistic", "spin_average"]
    projectors: list[PsmlProjector] = []
    used = ""
    for block in _children(root, "nonlocal-projectors"):
        name = block.attrib.get("set", "")
        if name not in wanted or projectors:
            continue
        used = name
        for p in _children(block, "proj"):
            projectors.append(PsmlProjector(ell=L_LETTERS.index(p.attrib["l"]), seq=int(p.attrib.get("seq", "1")),
                                            ekb_ha=float(p.attrib["ekb"]), beta=_radfunc(p, grid)))
    if not projectors:
        raise ValueError(f"PSML: no projector set among {wanted}")
    projectors.sort(key=lambda p: (p.ell, p.seq))
    core_el = _child(root, "pseudocore-charge")
    core = _radfunc(core_el, grid) if core_el is not None and spec.attrib.get("core-corrections") == "yes" else None
    val_el = _child(root, "valence-charge")
    val = _radfunc(val_el, grid) if val_el is not None else None
    return PsmlPseudo(symbol=spec.attrib.get("atomic-label", ""), z=z, z_valence=zval, relativity=relativity,
                      valence_shells=shells, local_potential=vloc, projectors=projectors, core_charge=core,
                      valence_charge=val, projector_set=used)
