"""``Settings`` and ``Calculation``: define a calculation in user terms and run it.

Theory:
    A calculation is a structure plus settings: functional, spin treatment, relativity, basis, integration grid,
    k-points, electronic temperature and SCF controls. Being all-electron, it needs no pseudopotential files:
    each species is defined by its nuclear charge alone and its basis (core and valence orbitals) is generated
    from a confined free-atom calculation.

Algorithm:
    :class:`Calculation` is immutable; :meth:`Calculation.with_settings` / :meth:`Calculation.with_structure`
    return modified copies. :meth:`Calculation.run` writes the engine's ``case.json``, runs
    ``siesta_kokkos_run --run-scf`` and returns :class:`~siesta_kokkos.results.Results`.

Invariants:
    - ``Calculation.to_case()`` is the complete engine input; running it directly with
      ``siesta_kokkos_run --run-scf case.json`` gives the same numbers.
    - ``spin="spin-orbit"`` implies ``relativity="zora-soc"`` and vice versa.

SIESTA/AE Mapping:
    SIESTA's fdf keywords ``XC.Functional``/``XC.Authors``, ``Spin``, ``PAO.BasisSize``, ``PAO.EnergyShift``,
    ``PAO.SplitNorm``, ``kgrid.MonkhorstPack``, ``ElectronicTemperature``, ``MaxSCFIterations``,
    ``SCF.Mixer.*``, ``NetCharge``; ``relativity`` and ``grid`` replace pseudopotentials and ``MeshCutoff``.
"""

from __future__ import annotations

import re
import time
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from siesta_kokkos.results import BandPath, BandStructure, Results
from siesta_kokkos.runner import run_case, run_engine
from siesta_kokkos.structure import Structure
from siesta_kokkos.units import BOHR_ANG, EV_HARTREE, HA_PER_BOHR3_GPA, HARTREE_EV

XC_NAMES = {
    "lda": "lda_pw92", "pw92": "lda_pw92", "lda_pw92": "lda_pw92", "pz": "lda_pz81", "ca": "lda_pz81",
    "pz81": "lda_pz81", "vwn": "lda_vwn5", "vwn5": "lda_vwn5", "pbe": "gga_pbe", "gga": "gga_pbe",
    "pbesol": "gga_pbesol", "r2scan": "mgga_r2scan",
}
"""Accepted functional names (case-insensitive) and their engine names."""

SPIN_NSPIN = {
    "none": 1, "non-polarized": 1, "unpolarized": 1, "collinear": 2, "polarized": 2, "non-collinear": 4,
    "noncollinear": 4, "spin-orbit": 8, "so": 8,
}
"""Accepted spin treatments and the engine's ``nspin``."""

RELATIVITY = {"none": "non_relativistic", "zora": "atomic_zora", "zora-soc": "zora_soc"}
"""Accepted relativistic treatments and their engine names."""

GRIDS = ("light", "intermediate", "tight", "really_tight")
BASES = ("SZ", "DZ", "DZP", "TZP")
SPECTRUM_TIERS = ("tier1", "tier2", "tier3", "tier4")
_SPECTRUM_SPEC = re.compile(r"^(?:[spdfg]\d+)+$")


def hexagonal_plane(cell: Any, tol: float = 1.0e-3) -> tuple[int, ...]:
    """Indices of the two lattice vectors spanning a hexagonal plane, or ``()``.

    Theory:
        A hexagonal (or hcp, or rhombohedral in hexagonal axes) lattice has two vectors of equal length at
        60 or 120 degrees, both perpendicular to the third. A Monkhorst-Pack mesh shifted by half a step along
        them is not invariant under the threefold rotation; a Gamma-centred mesh is.

    Algorithm:
        Checks the three pairs of rows of ``cell`` for equal length, a cosine of +-1/2 and orthogonality to the
        remaining row, all to the relative tolerance ``tol``.

    Parameters:
        cell: Lattice vectors as rows (any length unit).
        tol: Relative tolerance.

    Returns:
        ``(i, j)`` with ``i < j``, or ``()``.

    Invariants:
        - Cubic, tetragonal and orthorhombic cells give ``()``.

    SIESTA/AE Mapping:
        SIESTA leaves the shift to the user (``kgrid.MonkhorstPack``); this only sets the automatic default.
    """
    a = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    lengths = np.linalg.norm(a, axis=1)
    if np.any(lengths <= 0.0):
        return ()
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        if abs(lengths[i] - lengths[j]) > tol * lengths[i]:
            continue
        cos_ij = float(a[i] @ a[j]) / (lengths[i] * lengths[j])
        perp = max(abs(float(a[i] @ a[k])), abs(float(a[j] @ a[k]))) / (lengths[i] * lengths[k])
        if abs(abs(cos_ij) - 0.5) <= tol and perp <= tol:
            return (i, j)
    return ()


def spectrum_basis(basis: str) -> tuple[int, list[int]] | None:
    """Confined-spectrum basis of a ``basis`` name: ``(tier, [])``, ``(0, [N_s, N_p, ...])`` or ``None``.

    Theory:
        A confined-spectrum basis uses, per angular momentum l, the lowest N_l eigenstates of the free-atom
        radial Hamiltonian in one soft-confining sphere; it is complete inside the sphere as N_l grows
        (OPEN_ISSUES A8, D-022).

    Algorithm:
        ``tier1``..``tier4`` select the systematic tiers (``spectrum_tier_counts`` in the engine); an explicit
        ``s3p3d2f1`` gives the number of valence radial functions per l (occupied valence shells included),
        parsed letter by letter; any other name returns ``None``.

    Parameters:
        basis: Basis name (case-insensitive).

    Returns:
        ``(tier, [])`` for a tier, ``(0, counts)`` for an explicit specification, ``None`` otherwise.

    Invariants:
        - Exactly one of ``tier`` and ``counts`` is set for a spectrum basis.

    SIESTA/AE Mapping:
        No SIESTA equivalent; replaces ``PAO.BasisSize`` for reference calculations (case.json
        ``spectrum_tier`` / ``spectrum_per_l``).
    """
    b = basis.lower()
    if b in SPECTRUM_TIERS:
        return int(b[4:]), []
    if _SPECTRUM_SPEC.match(b):
        counts = dict.fromkeys("spdfg", 0)
        for ch, num in re.findall(r"([spdfg])(\d+)", b):
            counts[ch] = int(num)
        per_l = [counts[c] for c in "spdfg"]
        while per_l and per_l[-1] == 0:
            per_l.pop()
        return 0, per_l
    return None
MIXERS = {"pulay": "tikhonov_pulay", "broyden": "broyden", "adiis": "adiis_to_pulay"}
MIXING_MODES = {"hamiltonian": "hamiltonian", "h": "hamiltonian", "density": "density_matrix",
                "density_matrix": "density_matrix", "dm": "density_matrix"}


@dataclass(frozen=True)
class Settings:
    """Physical and numerical settings of a calculation (defaults in brackets).

    Theory:
        ``grid`` sets the atom-centred radial x angular integration grid (it replaces SIESTA's ``MeshCutoff``).
        ``basis`` sets the number of radial functions per valence shell; core shells always get one function.
        ``relativity`` is applied through the atomic ZORA kinetic correction (and spin-orbit for
        ``"zora-soc"``).

    Algorithm:
        Plain frozen dataclass, validated on construction and mapped to the engine configuration by
        :meth:`to_config`.

    Attributes:
        xc: Functional: ``LDA`` (PW92), ``PZ``, ``VWN``, ``PBE``, ``PBEsol``, ``r2SCAN`` [``PBE``].
        spin: ``none``, ``collinear``, ``non-collinear``, ``spin-orbit`` [``none``].
        relativity: ``none``, ``zora``, ``zora-soc`` [``zora``; ``zora-soc`` with spin-orbit].
        basis: ``SZ``, ``DZ``, ``DZP``, ``TZP`` (SIESTA split-norm bases) [``DZP``], or a systematically
            convergeable confined-spectrum basis: ``tier1`` (about DZP size) to ``tier4``, or explicitly
            ``s3p3d2f1`` (valence radial functions per l, occupied shells included). See
            :doc:`/user_guide/accuracy`.
        basis_radius_ang: Confinement radius in Angstrom of a confined-spectrum basis [the energy-shift radius
            of the outermost valence shell].
        valence_radii_ang: First-zeta confinement radii in Angstrom per species label, one per valence shell,
            e.g. ``{"Si": (3.6, 4.4)}`` (SZ/DZ/DZP/TZP bases; the radii :meth:`Calculation.optimize_basis` returns
            in ``optimal_radii_ang``). Species not listed use the energy shift [None].
        energy_shift_ev: Confinement energy shift in eV for all species [engine default per element
            class: 0.02 eV for main-group elements, 0.136 eV (5 mHa) for 3d/4d/5d transition metals,
            0.05 eV for lanthanides].
        split_norm: Split-norm of the second zeta [0.15].
        semicore_zeta: Radial functions per semicore shell (s and p of principal number n_max - 1, e.g. Ag 4s4p):
            1 is the core function alone; 2 or 3 add split-norm zetas so the semicore can relax [1].
        grid: ``light``, ``intermediate``, ``tight``, ``really_tight`` [``intermediate``].
        grid_radial_points: Radial shells per atom, overriding the grid tier [tier value: 45, 65, 90, 110].
        kmesh: Monkhorst-Pack mesh [``(1, 1, 1)``]; ignored for molecules.
        kshift: Fractional shift of the mesh [automatic: 0.5 along periodic directions with an even number of
            points, 0 otherwise - the shifted Monkhorst-Pack mesh, which converges much faster for fcc and
            diamond lattices - except in the hexagonal plane (two equal vectors at 60 or 120 degrees), which
            stays Gamma-centred because a shift there breaks the threefold axis; ``(0, 0, 0)`` gives a
            Gamma-centred mesh].
        temperature_k: Fermi-Dirac electronic temperature in K [300].
        symmetry: Use crystal / magnetic symmetry [True].
        forces: Compute forces and stress [True].
        max_scf_iterations: SCF iteration cap [100].
        dm_tolerance: Density-matrix tolerance [1e-5].
        h_tolerance_ev: Hamiltonian tolerance in eV [2.7e-4 eV = 1e-5 Ha].
        mixing_weight: Initial mixing weight [0.15].
        mixing_history: Mixer history length [8].
        mixer: ``pulay``, ``broyden``, ``adiis`` [``pulay``].
        mixing: Mixed quantity, ``hamiltonian`` or ``density`` (density matrix) [``hamiltonian``]. The engine
            switches to ``density`` by itself when a collinear spin channel is empty (e.g. an isolated H
            atom), where Hamiltonian mixing does not converge; ``Results.raw["mixing_mode"]`` reports the
            mode used.
        net_charge: Net charge in electrons (positive removes electrons) [0].
        frozen_core: Freeze the core shells [False]. The core orbitals stay in the basis; their span is kept
            fully occupied and the valence states are solved orthogonal to it, so the energy is the
            all-electron functional at a constrained density (never below the all-electron energy; the
            difference is the core relaxation).
        frozen_core_electrons: Frozen core electrons per species label, e.g. ``{"W": 60}``: freezes the
            deepest core shells holding that many electrons and keeps the rest (semicore) variational. Use
            Z minus the valence charge of the pseudopotential being checked. Species not listed follow
            ``frozen_core`` [None].
        dispersion: ``none`` or ``d3`` (Grimme DFT-D3 with Becke-Johnson damping and the three-body term,
            via simple-dftd3; PBE, PBEsol, r2SCAN; the engine must be built with it) [``none``].
        hartree_lmax: Multipole order of the Hartree solver [6].
        hartree_backend: Where the Hartree point loops run: ``auto`` (the GPU on GPU builds), ``host`` or
            ``device`` [``auto``].
        grid_backend: Where the grid density and potential matrix run (collinear spin, LDA/GGA): ``auto``
            (the GPU on GPU builds when the orbitals fit the grid cache), ``host`` or ``device`` [``auto``].
        eigen_backend: Where the dense eigen-decompositions run: ``auto`` (cuSOLVER on CUDA builds from 1024
            orbitals, LAPACK otherwise), ``host`` (LAPACK) or ``device`` (cuSOLVER at every size) [``auto``].
        ewald_eta: Ewald splitting parameter of periodic cells in 1/Bohr; ``None`` selects it automatically
            [None]. Results do not depend on it; only the cost does.
        grid_cache_mb: Memory for caching the orbital values on the integration grid, in MiB; larger systems
            re-evaluate them in every density and potential-matrix call (streaming), and the GPU grid kernels
            need them cached. ``None`` uses a quarter of the memory the job may use (physical memory or the
            Slurm/cgroup limit) [None].

    Invariants:
        - Values are validated; an invalid name raises ``ValueError``.

    SIESTA/AE Mapping:
        See the module docstring.
    """

    xc: str = "PBE"
    spin: str = "none"
    relativity: str | None = None
    basis: str = "DZP"
    energy_shift_ev: float | None = None
    split_norm: float | None = None
    semicore_zeta: int = 1
    basis_radius_ang: float | None = None
    valence_radii_ang: dict[str, tuple[float, ...]] | None = None
    grid: str = "intermediate"
    grid_radial_points: int | None = None
    kmesh: tuple[int, int, int] = (1, 1, 1)
    kshift: tuple[float, float, float] | None = None
    temperature_k: float = 300.0
    symmetry: bool = True
    forces: bool = True
    max_scf_iterations: int = 100
    dm_tolerance: float = 1.0e-5
    h_tolerance_ev: float = 1.0e-5 * HARTREE_EV
    mixing_weight: float = 0.15
    mixing_history: int = 8
    mixer: str = "pulay"
    mixing: str = "hamiltonian"
    net_charge: float = 0.0
    frozen_core: bool = False
    frozen_core_electrons: dict[str, int] | None = None
    dispersion: str = "none"
    hartree_lmax: int | None = None
    hartree_backend: str = "auto"
    grid_backend: str = "auto"
    eigen_backend: str = "auto"
    ewald_eta: float | None = None
    grid_cache_mb: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kmesh", tuple(int(k) for k in self.kmesh))
        if self.kshift is not None:
            object.__setattr__(self, "kshift", tuple(float(k) for k in self.kshift))
        if self.xc.lower() not in XC_NAMES:
            raise ValueError(f"unknown functional {self.xc!r}; use one of {sorted(set(XC_NAMES))}")
        if self.spin.lower() not in SPIN_NSPIN:
            raise ValueError(f"unknown spin {self.spin!r}; use none, collinear, non-collinear or spin-orbit")
        if self.relativity is not None and self.relativity.lower() not in RELATIVITY:
            raise ValueError(f"unknown relativity {self.relativity!r}; use none, zora or zora-soc")
        if self.grid.lower() not in GRIDS:
            raise ValueError(f"unknown grid {self.grid!r}; use one of {GRIDS}")
        if self.basis.upper() not in BASES and spectrum_basis(self.basis) is None:
            raise ValueError(f"unknown basis {self.basis!r}; use one of {BASES}, {SPECTRUM_TIERS} or e.g. 's3p3d2f1'")
        if self.valence_radii_ang is not None:
            radii = {str(k): tuple(float(r) for r in v) for k, v in dict(self.valence_radii_ang).items()}
            if spectrum_basis(self.basis) is not None:
                raise ValueError("valence_radii_ang applies to SZ/DZ/DZP/TZP bases; use basis_radius_ang for tiers")
            if any(r <= 0.0 for v in radii.values() for r in v):
                raise ValueError("valence_radii_ang must be positive")
            object.__setattr__(self, "valence_radii_ang", radii)
        if self.frozen_core_electrons is not None:
            fce = {str(k): int(v) for k, v in dict(self.frozen_core_electrons).items()}
            if any(v < 0 for v in fce.values()):
                raise ValueError("frozen_core_electrons must be >= 0")
            object.__setattr__(self, "frozen_core_electrons", fce)
        if self.basis_radius_ang is not None and spectrum_basis(self.basis) is None:
            raise ValueError("basis_radius_ang applies to confined-spectrum bases (tier1..tier4, s3p3d2f1) only")
        if self.semicore_zeta not in (1, 2, 3):
            raise ValueError("semicore_zeta must be 1, 2 or 3")
        if self.grid_radial_points is not None and self.grid_radial_points < 10:
            raise ValueError("grid_radial_points must be >= 10")
        if self.mixer.lower() not in MIXERS:
            raise ValueError(f"unknown mixer {self.mixer!r}; use pulay, broyden or adiis")
        if self.dispersion.lower() not in ("none", "d3", "dft-d3", "dftd3"):
            raise ValueError(f"unknown dispersion {self.dispersion!r}; use none or d3")
        if self.hartree_backend.lower() not in ("auto", "host", "device"):
            raise ValueError(f"unknown hartree_backend {self.hartree_backend!r}; use auto, host or device")
        if self.grid_backend.lower() not in ("auto", "host", "device"):
            raise ValueError(f"unknown grid_backend {self.grid_backend!r}; use auto, host or device")
        if self.eigen_backend.lower() not in ("auto", "host", "device"):
            raise ValueError(f"unknown eigen_backend {self.eigen_backend!r}; use auto, host or device")
        if self.ewald_eta is not None and not self.ewald_eta > 0.0:
            raise ValueError("ewald_eta must be positive (or None for the automatic choice)")
        if self.grid_cache_mb is not None and int(self.grid_cache_mb) < 1:
            raise ValueError("grid_cache_mb must be >= 1 (or None for the automatic budget)")
        if self.mixing.lower() not in MIXING_MODES:
            raise ValueError(f"unknown mixing {self.mixing!r}; use hamiltonian or density")
        soc = self.nspin == 8
        rel = None if self.relativity is None else self.relativity.lower()
        if soc and rel not in (None, "zora-soc"):
            raise ValueError("spin='spin-orbit' needs relativity='zora-soc'")
        if rel == "zora-soc" and not soc:
            raise ValueError("relativity='zora-soc' needs spin='spin-orbit'")

    @property
    def nspin(self) -> int:
        """Engine spin mode: 1, 2, 4 or 8."""
        return SPIN_NSPIN[self.spin.lower()]

    @property
    def relativistic_mode(self) -> str:
        """Engine relativistic mode."""
        if self.nspin == 8:
            return "zora_soc"
        return RELATIVITY[(self.relativity or "zora").lower()]

    def effective_kshift(self, cell: Any = None) -> list[float]:
        """The k-mesh shift that is used: ``kshift`` if given, else 0.5 for even meshes and 0 for odd ones.

        With the lattice vectors ``cell`` (rows), the two in-plane directions of a hexagonal lattice are not
        shifted: a half-step shift of an even mesh there breaks the threefold symmetry (R-U6).
        """
        if self.kshift is not None:
            return [float(x) for x in self.kshift]
        shift = [0.5 if (n > 1 and n % 2 == 0) else 0.0 for n in self.kmesh]
        for i in hexagonal_plane(cell) if cell is not None else ():
            shift[i] = 0.0
        return shift

    def to_config(self, periodic: bool, cell: Any = None) -> dict[str, Any]:
        """``config`` block of the engine's ``case.json`` (``cell``: lattice vectors as rows, for the k-shift)."""
        cfg: dict[str, Any] = {
            "nspin": self.nspin,
            "xc_functional": XC_NAMES[self.xc.lower()],
            "relativistic_mode": self.relativistic_mode,
            "grid_tier": self.grid.lower(),
            "basis_tier": self.basis.upper() if self.basis.upper() in BASES else "DZP",
            "kmesh": list(self.kmesh) if periodic else [1, 1, 1],
            "kshift": self.effective_kshift(cell) if periodic else [0.0, 0.0, 0.0],
            "electronic_temperature_k": float(self.temperature_k),
            "enable_symmetry": bool(self.symmetry),
            "compute_forces_stress": bool(self.forces),
            "max_scf_iter": int(self.max_scf_iterations),
            "dm_tol": float(self.dm_tolerance),
            "h_tol": float(self.h_tolerance_ev) * EV_HARTREE,
            "w_base": float(self.mixing_weight),
            "n_hist": int(self.mixing_history),
            "mixer_kind": MIXERS[self.mixer.lower()],
            "mixing_mode": MIXING_MODES[self.mixing.lower()],
            "net_charge": float(self.net_charge),
            "frozen_core": bool(self.frozen_core),
            "dispersion": "none" if self.dispersion.lower() == "none" else "dft_d3_bj",
        }
        if self.energy_shift_ev is not None:
            cfg["energy_shift_ha"] = float(self.energy_shift_ev) * EV_HARTREE
        if self.split_norm is not None:
            cfg["split_norm"] = float(self.split_norm)
        if self.semicore_zeta != 1:
            cfg["semicore_zeta"] = int(self.semicore_zeta)
        if self.frozen_core_electrons:
            cfg["frozen_core_electrons"] = dict(self.frozen_core_electrons)
        if self.valence_radii_ang:
            cfg["valence_rcuts_bohr"] = {k: [r / BOHR_ANG for r in v] for k, v in self.valence_radii_ang.items()}
        spec = spectrum_basis(self.basis)
        if spec is not None:
            tier, per_l = spec
            if tier:
                cfg["spectrum_tier"] = tier
            else:
                cfg["spectrum_per_l"] = per_l
            if self.basis_radius_ang is not None:
                cfg["spectrum_rc_bohr"] = float(self.basis_radius_ang) / BOHR_ANG
        if self.grid_radial_points is not None:
            cfg["grid_n_rad"] = int(self.grid_radial_points)
        if self.hartree_lmax is not None:
            cfg["l_hartree"] = int(self.hartree_lmax)
            cfg["ewald_lmax"] = int(self.hartree_lmax)
        if self.hartree_backend.lower() != "auto":
            cfg["hartree_backend"] = self.hartree_backend.lower()
        if self.grid_backend.lower() != "auto":
            cfg["grid_backend"] = self.grid_backend.lower()
        if self.eigen_backend.lower() != "auto":
            cfg["eigen_backend"] = self.eigen_backend.lower()
        if self.ewald_eta is not None:
            cfg["ewald_eta"] = float(self.ewald_eta)
        return cfg


@dataclass(frozen=True)
class Calculation:
    """A structure with settings, ready to run.

    Theory:
        One self-consistent Kohn-Sham calculation at fixed geometry (a single point): energy, forces, stress,
        eigenvalues, Mulliken populations and moments.

    Algorithm:
        :meth:`run` sends :meth:`to_case` to the engine and wraps the output in
        :class:`~siesta_kokkos.results.Results`.

    Attributes:
        structure: The atoms.
        settings: The settings (defaults if omitted).
        label: Name used for output files [``"siesta_kokkos"``].

    Invariants:
        - Instances are immutable; ``with_*`` methods return copies.

    SIESTA/AE Mapping:
        One SIESTA run with ``MD.TypeOfRun CG`` and ``MD.Steps 0``.
    """

    structure: Structure
    settings: Settings = Settings()
    label: str = "siesta_kokkos"

    @classmethod
    def from_fdf(cls, path: str | Path) -> Calculation:
        """Read a SIESTA-style ``.fdf`` input (see :mod:`siesta_kokkos.fdf`)."""
        from siesta_kokkos.fdf import read_fdf

        return read_fdf(path).calculation

    def with_settings(self, **changes: Any) -> Calculation:
        """Copy with some settings changed, e.g. ``calc.with_settings(basis="SZ", kmesh=(6, 6, 6))``."""
        return replace(self, settings=replace(self.settings, **changes))

    def with_structure(self, structure: Structure) -> Calculation:
        """Copy with another structure and the same settings."""
        return replace(self, structure=structure)

    def to_case(self, band_kpoints: np.ndarray | None = None) -> dict[str, Any]:
        """The engine's complete input (``case.json`` content)."""
        cfg = self.settings.to_config(self.structure.is_periodic, self.structure.cell)
        if band_kpoints is not None:
            cfg["band_kpoints"] = np.asarray(band_kpoints, dtype=np.float64).tolist()
        return {"structure": self.structure.to_case(), "config": cfg}

    def validate(self, *, bands: BandPath | None = None) -> None:
        """Raise ``ValueError`` for inputs that :meth:`run` would reject before starting the engine.

        Used by :meth:`run` and by ``siesta-kokkos --check``, so that a check passes only when a run can start
        (review S-1).

        Parameters:
            bands: Optional band path that :meth:`run` would receive.
        """
        if bands is not None and not self.structure.is_periodic:
            raise ValueError("band structures need a periodic structure")

    def run(self, *, bands: BandPath | None = None, threads: int | None = None, profile: bool = False,
            tight_binding: str | Path | None = None, provisional_exports: bool = False) -> Results:
        """Run the self-consistent calculation.

        Parameters:
            bands: Optional path for a band structure, computed from the converged Hamiltonian.
            threads: Number of host threads (default: all, or ``$OMP_NUM_THREADS``).
            profile: Add a per-phase timing breakdown to ``Results.timings``.
            tight_binding: Optional file for the converged H(T), S(T) (read it with
                :func:`siesta_kokkos.load_tight_binding`).
            provisional_exports: Also compute ``bands`` and ``tight_binding`` when the SCF did not converge
                (never after a numerical breakdown). The tight-binding file then gets the suffix
                ``.provisional``. By default they are skipped, with a warning (review S-3).

        Returns:
            The :class:`~siesta_kokkos.results.Results`.
        """
        k_path = x = None
        ticks: list[float] = []
        self.validate(bands=bands)
        if bands is not None:
            k_path, x, ticks = bands.kpoints(self.structure)
        case = self.to_case(k_path)
        if tight_binding is not None:
            case["config"]["tight_binding_output"] = str(Path(tight_binding).resolve())
        if provisional_exports:
            case["config"]["provisional_exports"] = True
        extra = ["--profile-scf"] if profile else []
        if self.settings.grid_cache_mb is not None:
            extra += ["--grid-cache-mb", str(int(self.settings.grid_cache_mb))]
        t_start = time.perf_counter()
        raw = run_case(case, extra=extra or None, threads=threads)
        elapsed = time.perf_counter() - t_start
        band_obj = None
        if bands is not None and "bands" in raw and x is not None and k_path is not None:
            band_obj = BandStructure(
                kpoints=k_path, x=x,
                energies_ev=np.asarray(raw["bands"]["eigenvalues_ha"], dtype=np.float64) * HARTREE_EV,
                fermi_level_ev=float(raw["fermi_energy_ha"]) * HARTREE_EV, ticks=tuple(ticks), labels=bands.labels,
            )
        res = Results(raw, self.structure, band_obj)
        res.timings["elapsed"] = elapsed  # S-8: engine start-up, input and JSON transfer included
        if not res.converged:
            warnings.warn(
                f"SCF of {self.label!r} did not converge ({res.outcome} after {res.n_iterations} iterations); "
                "see 'Troubleshooting' in the user guide", RuntimeWarning, stacklevel=2,
            )
        if res.exports_skipped:
            warnings.warn(f"not computed: {', '.join(res.exports_skipped)} ({res.exports_skipped_reason}; "
                          "pass provisional_exports=True to compute them anyway)", RuntimeWarning, stacklevel=2)
        return res

    def optimize_basis(self, *, pressure_gpa: float = 0.2, max_evaluations: int = 30,
                       threads: int | None = None) -> dict[str, Any]:
        """Optimise the orbital cut-off radii by minimising the basis enthalpy :math:`E + P V_{\\text{orb}}`.

        Returns:
            Dictionary with initial/optimal energies and enthalpies (eV) and cut-off radii (Bohr), and
            ``optimal_radii_ang`` per species, ready for ``Settings(valence_radii_ang=...)``.
        """
        case = self.to_case()
        case["config"]["pressure_ha_per_bohr3"] = pressure_gpa / HA_PER_BOHR3_GPA
        case["config"]["max_opt_evals"] = int(max_evaluations)
        out = run_case(case, mode="--optimize-basis", threads=threads)
        return {
            "initial_energy_ev": out["initial_energy_ha"] * HARTREE_EV,
            "optimal_energy_ev": out["optimal_energy_ha"] * HARTREE_EV,
            "initial_enthalpy_ev": out["initial_enthalpy_ha"] * HARTREE_EV,
            "optimal_enthalpy_ev": out["optimal_enthalpy_ha"] * HARTREE_EV,
            "initial_rcuts_bohr": out["initial_rcuts"],
            "optimal_rcuts_bohr": out["optimal_rcuts"],
            "optimal_radii_ang": {k: tuple(r * BOHR_ANG for r in v)
                                  for k, v in out.get("optimal_rcuts_by_species", {}).items()},
            "n_evaluations": out["n_evals"],
            "converged": out["converged"],
        }

    def describe(self) -> dict[str, Any]:
        """Settings as a plain dictionary (for logging)."""
        return {"label": self.label, "n_atoms": self.structure.n_atoms, **asdict(self.settings)}


def free_atom(element: str | int, *, relativistic: bool = True) -> dict[str, Any]:
    """Spherical all-electron free atom (LDA, VWN5): total energy and orbital eigenvalues.

    Theory:
        The radial Kohn-Sham equation on a logarithmic grid, non-relativistic or with the scalar-relativistic
        atomic ZORA correction. These are the atoms from which the basis is generated; the non-relativistic
        values are validated against NIST SRD 141.

    Algorithm:
        ``siesta_kokkos_run --eval-atom Z [--zora]``.

    Parameters:
        element: Symbol or atomic number.
        relativistic: Use atomic ZORA (default) or the non-relativistic kinetic energy.

    Returns:
        Dictionary with ``energy_ev``, energy terms in eV and ``shells``: list of ``(n, l, eigenvalue_ev)``.

    Invariants:
        - Shells are ordered as the engine reports them (by ``n`` then ``l``).

    SIESTA/AE Mapping:
        ``atom`` program / SIESTA's free-atom step, all-electron.
    """
    from siesta_kokkos.structure import atomic_number

    z = element if isinstance(element, int) else atomic_number(element)
    out = run_engine(["--eval-atom", str(z), *(["--zora"] if relativistic else [])])
    return {
        "symbol": out["symbol"],
        "atomic_number": out["atomic_number"],
        "converged": out["converged"],
        "energy_ev": out["e_total_ha"] * HARTREE_EV,
        "kinetic_ev": out["e_kin_ha"] * HARTREE_EV,
        "xc_ev": out["e_xc_ha"] * HARTREE_EV,
        "virial_ratio": out["virial_ratio"],
        "shells": [(int(s["n"]), int(s["l"]), s["eigenvalue_ha"] * HARTREE_EV) for s in out["shells"]],
    }


def run_many(calcs: Sequence[Calculation], *, threads: int | None = None) -> list[Results]:
    """Run several calculations one after the other.

    Theory:
        Convenience for convergence studies and equations of state.

    Algorithm:
        Sequential :meth:`Calculation.run`; each run uses all ``threads``.

    Parameters:
        calcs: Calculations to run.
        threads: Host threads per run.

    Returns:
        Results in the same order.

    Invariants:
        - ``len(result) == len(calcs)``.

    SIESTA/AE Mapping:
        A shell loop over SIESTA inputs.
    """
    return [c.run(threads=threads) for c in calcs]
