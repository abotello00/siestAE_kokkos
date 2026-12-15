"""Results of a calculation in eV / Angstrom / GPa, band structures and densities of states.

Theory:
    The engine reports Hartree atomic units. :class:`Results` converts once, so users see eV, Angstrom,
    eV/Angstrom and GPa, with the pressure :math:`P = -\\tfrac13 \\mathrm{tr}\\,\\sigma`. All-electron
    eigenvalues include the core levels (e.g. Si 1s near -1800 eV).

Algorithm:
    :class:`Results` wraps the engine's JSON output (kept in ``raw``). :class:`BandPath` builds k-point paths
    through high-symmetry points; :class:`BandStructure` holds non-self-consistent band energies along a path.

Invariants:
    - ``Results.raw`` is the unmodified engine output; every derived array is a pure unit conversion of it.
    - ``eigenvalues_ev`` has shape ``(n_spin_blocks, n_k, n_bands)``.

SIESTA/AE Mapping:
    SIESTA's output summary, ``.EIG``, ``.FA``, ``.bands`` and the ``siesta_results`` module.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from siesta_kokkos.structure import Structure
from siesta_kokkos.units import HA_PER_BOHR3_GPA, HA_PER_BOHR_EV_PER_ANG, HARTREE_EV

FloatArray = NDArray[np.float64]

# High-symmetry points in fractional coordinates of the primitive cells built by ``structure.bulk``
# (Setyawan & Curtarolo, Comput. Mater. Sci. 49, 299 (2010), same lattice-vector conventions).
SPECIAL_POINTS: dict[str, dict[str, tuple[float, float, float]]] = {
    "fcc": {
        "G": (0.0, 0.0, 0.0), "X": (0.5, 0.0, 0.5), "L": (0.5, 0.5, 0.5), "W": (0.5, 0.25, 0.75),
        "K": (0.375, 0.375, 0.75), "U": (0.625, 0.25, 0.625),
    },
    "bcc": {"G": (0.0, 0.0, 0.0), "H": (0.5, -0.5, 0.5), "P": (0.25, 0.25, 0.25), "N": (0.0, 0.0, 0.5)},
    "sc": {"G": (0.0, 0.0, 0.0), "X": (0.0, 0.5, 0.0), "M": (0.5, 0.5, 0.0), "R": (0.5, 0.5, 0.5)},
    "hcp": {
        "G": (0.0, 0.0, 0.0), "M": (0.5, 0.0, 0.0), "K": (1.0 / 3.0, 1.0 / 3.0, 0.0), "A": (0.0, 0.0, 0.5),
        "L": (0.5, 0.0, 0.5), "H": (1.0 / 3.0, 1.0 / 3.0, 0.5),
    },
}
"""High-symmetry k-points per lattice type; ``G`` is Gamma."""


@dataclass(frozen=True)
class BandPath:
    """A piecewise-linear path through the Brillouin zone.

    Theory:
        Band energies are plotted against the length of the path in reciprocal space, so that distances
        between high-symmetry points are drawn to scale.

    Algorithm:
        Each segment between consecutive labelled points is sampled with a number of points proportional to
        its length in :math:`\\text{\\AA}^{-1}`; the end point of a segment is not repeated.

    Attributes:
        labels: Name of each corner (``"G"`` is printed as Gamma).
        corners: Fractional coordinates of each corner.
        n_points: Approximate total number of k-points.
        segment_points: Points per segment (``len(corners) - 1`` values, from SIESTA ``BandLines``); when empty,
            ``n_points`` is shared out in proportion to the segment lengths.

    Invariants:
        - ``len(labels) == len(corners) >= 2``.

    SIESTA/AE Mapping:
        SIESTA ``%block BandLines``.
    """

    labels: tuple[str, ...]
    corners: tuple[tuple[float, float, float], ...]
    n_points: int = 60
    segment_points: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if len(self.corners) < 2 or len(self.labels) != len(self.corners):
            raise ValueError("a band path needs at least two corners, one label per corner")
        if self.n_points < 2:
            raise ValueError("a band path needs n_points >= 2")
        if self.segment_points:
            if len(self.segment_points) != len(self.corners) - 1:
                raise ValueError("segment_points needs one value per segment (len(corners) - 1)")
            # S-1: a nonpositive count is an input error, not one point.
            if any(int(n) < 1 for n in self.segment_points):
                raise ValueError(f"segment_points must all be >= 1, got {list(self.segment_points)}")

    @classmethod
    def from_labels(cls, lattice: str, path: str, n_points: int = 60) -> BandPath:
        """Path from point names, e.g. ``BandPath.from_labels("fcc", "L-G-X-W-K-G")``."""
        pts = SPECIAL_POINTS[lattice.lower()]
        names = [p.strip() for p in path.replace(",", "-").split("-") if p.strip()]
        names = ["G" if n.lower() in ("g", "gamma", "Γ".lower()) else n.upper() for n in names]
        return cls(tuple(names), tuple(pts[n] for n in names), n_points)

    def kpoints(self, structure: Structure) -> tuple[FloatArray, FloatArray, list[float]]:
        """Sample the path.

        Returns:
            Fractional k-points ``(n, 3)``, cumulative path length ``(n,)`` in 1/Angstrom, and the path length
            at each corner.
        """
        recip = 2.0 * np.pi * np.linalg.inv(structure.cell).T
        corners = np.asarray(self.corners, dtype=np.float64)
        seg_len = [float(np.linalg.norm((corners[i + 1] - corners[i]) @ recip)) for i in range(len(corners) - 1)]
        total = sum(seg_len) or 1.0
        ks: list[FloatArray] = []
        xs: list[float] = []
        ticks = [0.0]
        x0 = 0.0
        for i, length in enumerate(seg_len):
            if self.segment_points:
                n = int(self.segment_points[i])
            else:
                n = max(2, int(round(self.n_points * length / total)))
            last = i == len(seg_len) - 1
            for j in range(n + (1 if last else 0)):
                t = j / n
                ks.append(corners[i] + t * (corners[i + 1] - corners[i]))
                xs.append(x0 + t * length)
            x0 += length
            ticks.append(x0)
        return np.asarray(ks), np.asarray(xs), ticks


@dataclass(frozen=True)
class BandStructure:
    """Band energies along a :class:`BandPath`.

    Theory:
        Non-self-consistent eigenvalues of the converged Hamiltonian :math:`H[D_{\\text{out}}](\\mathbf k)` at
        each path point.

    Algorithm:
        Filled by :meth:`siesta_kokkos.Calculation.run` when a ``bands=`` path is given.

    Attributes:
        kpoints: Fractional k-points ``(n, 3)``.
        x: Path coordinate ``(n,)`` in 1/Angstrom.
        energies_ev: Band energies ``(n_spin_blocks, n, n_bands)`` in eV.
        fermi_level_ev: Fermi level of the self-consistent calculation in eV.
        ticks: Path coordinate of each corner.
        labels: Corner labels.

    Invariants:
        - ``energies_ev.shape[1] == len(x)``.

    SIESTA/AE Mapping:
        SIESTA ``<label>.bands`` file.
    """

    kpoints: FloatArray
    x: FloatArray
    energies_ev: FloatArray
    fermi_level_ev: float
    ticks: tuple[float, ...] = ()
    labels: tuple[str, ...] = ()

    def plot(self, ax: Any = None, *, window_ev: tuple[float, float] = (-13.0, 6.0), color: str = "C0") -> Any:
        """Plot bands relative to the Fermi level with matplotlib; returns the axes."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(5, 4))
        for blk in range(self.energies_ev.shape[0]):
            style = "-" if blk == 0 else "--"
            ax.plot(self.x, self.energies_ev[blk] - self.fermi_level_ev, style, color=color if blk == 0 else "C3",
                    lw=1.0)
        for t in self.ticks:
            ax.axvline(t, color="0.7", lw=0.6)
        ax.axhline(0.0, color="0.4", lw=0.6, ls=":")
        ax.set_xticks(self.ticks, ["Γ" if lab == "G" else lab for lab in self.labels])
        ax.set_xlim(self.x[0], self.x[-1])
        ax.set_ylim(*window_ev)
        ax.set_ylabel("E - E$_F$ (eV)")
        return ax


def _nested(a: Any) -> FloatArray:
    return np.asarray(a, dtype=np.float64)


class Results:
    """Outcome of a calculation, in eV, Angstrom, eV/Angstrom and GPa.

    Theory:
        Energies are the post-SCF values recomputed from the converged density matrix. ``energy_ev`` is the
        Kohn-Sham total energy and ``free_energy_ev`` adds the electronic entropy term :math:`-TS`; forces and
        stress are derivatives of the free energy.

    Algorithm:
        Converts the engine's JSON output (kept unchanged in :attr:`raw`).

    Parameters:
        raw: Engine output of ``siesta_kokkos_run --run-scf``.
        structure: The structure that was calculated.
        bands: Optional band structure.

    Invariants:
        - ``pressure_gpa == -trace(stress_gpa) / 3``.
        - ``forces_ev_ang``, ``stress_gpa`` and ``pressure_gpa`` are ``None`` when the engine did not evaluate
          them (``Settings(forces=False)``, or skipped after a numerical breakdown); ``forces_computed`` says
          which.
        - ``bands`` is ``None`` and ``exports_skipped`` names it when the SCF did not converge and provisional
          exports were not requested; ``exports_provisional`` marks exports from an unconverged run.
        - ``timings["total"]`` is the SCF driver alone; ``timings["species"]`` (basis generation) comes
          before it, ``timings["bands"]``, ``["tight_binding"]`` and
          ``["engine"]`` (the engine process up to its output) come after it, and
          :meth:`~siesta_kokkos.Calculation.run` adds ``["elapsed"]`` (the whole call, seen from Python).

    SIESTA/AE Mapping:
        Final block of SIESTA's standard output (``siesta: Final energy``, forces, stress, Mulliken).
    """

    def __init__(self, raw: dict[str, Any], structure: Structure, bands: BandStructure | None = None) -> None:
        self.raw = raw
        self.structure = structure
        self.bands = bands
        ec = raw["energy_components"]
        names = {
            "kinetic": "e_kin", "neutral_atom": "e_na", "hartree": "e_hartree", "ewald": "e_ewald",
            "one_centre": "e_one_centre_self", "xc": "e_xc", "dispersion": "e_disp", "entropy": "e_entropy",
            "total": "e_total", "free": "e_free",
        }
        self.energies_ev: dict[str, float] = {k: float(ec[v]) * HARTREE_EV for k, v in names.items() if v in ec}
        self.outcome: str = str(raw["outcome"])
        self.converged: bool = self.outcome == "converged"
        self.energy_ev: float = float(ec["e_total"]) * HARTREE_EV
        self.free_energy_ev: float = float(raw["final_post_scf_free_e"]) * HARTREE_EV
        self.harris_energy_ev: float = float(raw["harris_energy"]) * HARTREE_EV
        # S-2: engine output without the flag (older JSON) predates it and is taken as computed.
        self.forces_computed: bool = bool(raw.get("forces_stress_computed", True))
        self.forces_ev_ang: FloatArray | None = None
        self.stress_gpa: FloatArray | None = None
        self.pressure_gpa: float | None = None
        if self.forces_computed:
            self.forces_ev_ang = _nested(raw["forces"]).reshape(-1, 3) * HA_PER_BOHR_EV_PER_ANG
            self.stress_gpa = _nested(raw["stress"]).reshape(3, 3).T * HA_PER_BOHR3_GPA
            self.pressure_gpa = -float(np.trace(self.stress_gpa)) / 3.0
        self.mulliken_charges: FloatArray = _nested(raw["mulliken_charges"])
        self.magnetic_moments: FloatArray = _nested(raw["magnetic_moments"]).reshape(-1, 3)
        self.total_magnetic_moment: FloatArray = _nested(raw.get("total_magnetic_moment", [0.0, 0.0, 0.0]))
        self.fermi_level_ev: float = float(raw.get("fermi_energy_ha", 0.0)) * HARTREE_EV
        self.eigenvalues_ev: FloatArray = _nested(raw.get("eigenvalues_ha", [])) * HARTREE_EV
        self.kpoints: FloatArray = _nested(raw.get("kpoints", [])).reshape(-1, 3)
        self.kweights: FloatArray = _nested(raw.get("kweights", []))
        self.n_iterations: int = int(raw.get("iterations", 0))
        self.n_orbitals: int = int(raw.get("n_orb", 0))
        self.n_electrons: float = float(raw.get("n_electrons", 0.0))
        self.nspin: int = int(raw.get("nspin", 1))
        self.n_grid_points: int = int(raw.get("n_grid_points", 0))
        self.basis: list[dict[str, Any]] = list(raw.get("basis", []))
        self.scf_history: list[dict[str, float]] = [
            {
                "iteration": h["iteration"],
                "free_energy_ev": h["free_energy_ha"] * HARTREE_EV,
                "harris_energy_ev": h["harris_energy_ha"] * HARTREE_EV,
                "dm_max": h["dm_max"],
                "h_max_ev": h["h_max"] * HARTREE_EV,
                "mixing_weight": h["mixing_weight"],
            }
            for h in raw.get("scf_history", [])
        ]
        skipped = raw.get("exports_skipped") or {}
        self.exports_skipped: list[str] = list(skipped.get("items", []))
        self.exports_skipped_reason: str = str(skipped.get("reason", ""))
        self.exports_provisional: bool = bool(raw.get("exports_provisional", False))
        # S-4: requested and actual backend per stage ({} for engine output from before it was reported).
        self.backends: dict[str, Any] = dict(raw.get("backends", {}))
        self.engine_warnings: list[str] = list(raw.get("engine_warnings", []))
        # "total" is the SCF driver (setup, SCF, forces); S-8 adds the stages after it and the whole engine run.
        self.timings: dict[str, float] = {"total": float(raw.get("total_time_s", 0.0))}
        for k, v in raw.get("timing", {}).items():
            if k in ("species_s", "bands_s", "tight_binding_s", "engine_s"):
                self.timings[k[:-2]] = float(v)
        for k, v in raw.get("profile", {}).items():
            if isinstance(v, float) and k.endswith("_s"):
                self.timings[k[:-2]] = v

    def __repr__(self) -> str:
        return (f"Results({self.outcome}, E={self.energy_ev:.6f} eV, n_iter={self.n_iterations}, "
                + (f"P={self.pressure_gpa:.3f} GPa)" if self.pressure_gpa is not None else "no forces/stress)"))

    def band_edges(self) -> tuple[float, float]:
        """Highest occupied and lowest unoccupied eigenvalue over all k-points (eV), from the Fermi level.

        An edge with no eigenvalue on its side of the Fermi level (all bands occupied, as in a minimal basis, or
        none) is ``nan``.
        """
        e = self.eigenvalues_ev
        if e.size == 0:
            raise ValueError("no eigenvalues in these results")
        occ = e[e <= self.fermi_level_ev]
        emp = e[e > self.fermi_level_ev]
        return (float(occ.max()) if occ.size else float("nan"),
                float(emp.min()) if emp.size else float("nan"))

    def is_insulator(self) -> bool:
        """True if the bands below the Fermi level hold all the electrons, with the same count at every k-point.

        A partially filled (for example degenerate) level at the Fermi energy makes the count differ from the
        electron number, so a metal sampled at Gamma only is not taken for an insulator. Frozen-core orbitals,
        absent from the eigenvalues, are added back.
        """
        e = self.eigenvalues_ev
        if e.size == 0:
            raise ValueError("no eigenvalues in these results")
        counts = (e <= self.fermi_level_ev).sum(axis=2)
        if not np.all(counts == counts[:, :1]):
            return False
        if self.n_electrons <= 0.0:  # older results without the electron count
            return True
        g = 2.0 if self.nspin == 1 else 1.0
        per_block_frozen = int(self.raw.get("n_frozen_core_orbitals", 0)) * (2 if self.nspin in (4, 8) else 1)
        n_occ = g * float((counts[:, 0] + per_block_frozen).sum())
        return abs(n_occ - self.n_electrons) < 1.0e-6

    def band_gap(self) -> float:
        """Band gap in eV on the SCF k-mesh; 0 for a metal, ``nan`` if no unoccupied band was computed."""
        if not self.is_insulator():
            return 0.0
        vbm, cbm = self.band_edges()
        return max(0.0, cbm - vbm) if np.isfinite(cbm - vbm) else float("nan")

    def dos(self, energies_ev: Sequence[float] | FloatArray, sigma_ev: float = 0.1) -> FloatArray:
        """Gaussian-broadened density of states per cell and eV, summed over spin, on ``energies_ev``.

        Returns:
            Array of shape ``(n_spin_blocks, len(energies_ev))``; for ``nspin = 1`` it includes the factor 2.
        """
        grid = np.asarray(energies_ev, dtype=np.float64)
        e = self.eigenvalues_ev
        w = self.kweights / self.kweights.sum()
        g = 2.0 if self.nspin == 1 else 1.0
        out = np.zeros((e.shape[0], grid.size))
        norm = 1.0 / (np.sqrt(2.0 * np.pi) * sigma_ev)
        for blk in range(e.shape[0]):
            for k in range(e.shape[1]):
                diff = grid[:, None] - e[blk, k][None, :]
                out[blk] += g * w[k] * norm * np.exp(-0.5 * (diff / sigma_ev) ** 2).sum(axis=1)
        return out

    def summary(self) -> dict[str, Any]:
        """Machine-readable summary in user units (what ``<label>.json`` contains besides ``raw``)."""
        return {
            "outcome": self.outcome,
            "n_iterations": self.n_iterations,
            "units": {"energy": "eV", "length": "Ang", "force": "eV/Ang", "stress": "GPa", "pressure": "GPa"},
            "energies": self.energies_ev,
            "energy": self.energy_ev,
            "free_energy": self.free_energy_ev,
            "fermi_level": self.fermi_level_ev,
            "forces_computed": self.forces_computed,
            "forces": None if self.forces_ev_ang is None else self.forces_ev_ang.tolist(),
            "stress": None if self.stress_gpa is None else self.stress_gpa.tolist(),
            "pressure": self.pressure_gpa,
            "mulliken_charges": self.mulliken_charges.tolist(),
            "magnetic_moments": self.magnetic_moments.tolist(),
            "total_magnetic_moment": self.total_magnetic_moment.tolist(),
            "n_orbitals": self.n_orbitals,
            "n_electrons": self.n_electrons,
            "timings": self.timings,
        }

    def save_json(self, path: str | Path) -> None:
        """Write :meth:`summary` plus the raw engine output to ``path``."""
        Path(path).write_text(json.dumps({**self.summary(), "raw": self.raw}, indent=1), encoding="utf-8")
