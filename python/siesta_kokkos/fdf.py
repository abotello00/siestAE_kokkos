"""Reader for SIESTA-style ``.fdf`` input files.

Theory:
    FDF is a list of ``Label value [unit]`` lines and ``%block Name ... %endblock Name`` sections. As in SIESTA,
    labels are case-insensitive and the characters ``.``, ``-`` and ``_`` in labels are ignored, so
    ``PAO.BasisSize``, ``pao-basis-size`` and ``PAOBASISSIZE`` are the same keyword.

Algorithm:
    :func:`read_fdf` tokenises the file, interprets the supported keywords (SIESTA names where they exist, plus
    ``SK.*`` keywords for what is specific to the all-electron engine) and records every label it reads, so that
    unused keywords - typos, or SIESTA features this code does not have - can be reported.

Invariants:
    - A keyword given twice is an error.
    - Without ``LatticeVectors``/``LatticeConstant`` (or with ``SK.Periodic F``) the system is a molecule.

SIESTA/AE Mapping:
    SIESTA's ``fdf`` library and the geometry, XC, spin, basis, k-point, SCF and band-structure keywords of the
    SIESTA manual. ``MeshCutoff`` and pseudopotential keywords have no meaning here and are reported as unused.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from siesta_kokkos.calculation import Calculation, Settings
from siesta_kokkos.results import BandPath
from siesta_kokkos.structure import ELEMENTS, MOLECULE_BOX_BOHR, Structure
from siesta_kokkos.units import ANG_BOHR, BOHR_ANG, KB_EV_PER_K, energy_to_ev, length_to_bohr

_HINTS = {
    "meshcutoff": "the real-space mesh is replaced by atom-centred grids: use SK.Grid light|intermediate|tight",
    "mdtypeofrun": "geometry optimisation is not built in; see the molecular-geometry tutorial",
    "mdsteps": "geometry optimisation is not built in; see the molecular-geometry tutorial",
    "paobasis": "custom PAO.Basis blocks are not supported; use PAO.BasisSize, PAO.EnergyShift, PAO.SplitNorm "
    "and, for explicit first-zeta radii, %block SK.ValenceRadii (label r1 r2 ... [Ang|Bohr])",
    "userpseudos": "all-electron: no pseudopotentials are used",
    "pseudopotentialformat": "all-electron: no pseudopotentials are used",
}


def _norm(label: str) -> str:
    return re.sub(r"[._\-]", "", label).lower()


def _logical(text: str) -> bool:
    t = text.strip().lower().strip(".")
    if t in ("t", "true", "yes", "y", "1"):
        return True
    if t in ("f", "false", "no", "n", "0"):
        return False
    raise ValueError(f"not a logical value: {text!r}")


@dataclass
class FdfInput:
    """A parsed input file.

    Theory:
        The calculation it defines, plus what the reader noticed about the file.

    Algorithm:
        Filled by :func:`read_fdf`.

    Attributes:
        calculation: The :class:`~siesta_kokkos.Calculation` described by the file.
        band_path: Path from ``%block BandLines``, if present.
        system_name: ``SystemName``.
        unused: Labels present in the file but not used, in file order.
        hints: Explanations for unused labels that correspond to SIESTA features.

    Invariants:
        - ``unused`` lists original spellings.

    SIESTA/AE Mapping:
        SIESTA's ``fdf.log`` / ``INPUT_TMP`` record of read labels.
    """

    calculation: Calculation
    band_path: BandPath | None = None
    system_name: str = ""
    unused: list[str] = field(default_factory=list)
    hints: dict[str, str] = field(default_factory=dict)


class _Fdf:
    def __init__(self, text: str) -> None:
        self.values: dict[str, tuple[str, str]] = {}
        self.blocks: dict[str, tuple[str, list[str]]] = {}
        self.order: list[str] = []
        self.used: set[str] = set()
        lines = iter(text.splitlines())
        for raw in lines:
            line = re.split(r"[#!;]", raw, maxsplit=1)[0].strip()
            if not line:
                continue
            if line.lower().startswith("%block"):
                name = line.split(None, 1)[1].strip()
                body: list[str] = []
                for braw in lines:
                    bline = re.split(r"[#!;]", braw, maxsplit=1)[0].strip()
                    if bline.lower().startswith("%endblock"):
                        break
                    if bline:
                        body.append(bline)
                else:
                    raise ValueError(f"%block {name} is not closed")
                self._add(name, ("block", body))
                continue
            if line.startswith("%"):
                raise ValueError(f"unsupported directive: {line}")
            parts = line.split(None, 1)
            self._add(parts[0], ("value", parts[1].strip() if len(parts) > 1 else ""))

    def _add(self, label: str, item: tuple[str, Any]) -> None:
        key = _norm(label)
        if key in self.values or key in self.blocks:
            raise ValueError(f"keyword {label!r} given twice")
        if item[0] == "block":
            self.blocks[key] = (label, item[1])
        else:
            self.values[key] = (label, item[1])
        self.order.append(key)

    def has(self, label: str) -> bool:
        return _norm(label) in self.values or _norm(label) in self.blocks

    def get(self, label: str) -> str | None:
        key = _norm(label)
        if key in self.values:
            self.used.add(key)
            return self.values[key][1]
        return None

    def block(self, label: str) -> list[str] | None:
        key = _norm(label)
        if key in self.blocks:
            self.used.add(key)
            return self.blocks[key][1]
        return None

    def physical(self, label: str, kind: str) -> float | None:
        text = self.get(label)
        if text is None:
            return None
        parts = text.split()
        value = float(parts[0])
        if kind == "length":
            return length_to_bohr(value, parts[1] if len(parts) > 1 else "Bohr")
        return energy_to_ev(value, parts[1] if len(parts) > 1 else "eV")

    def unused(self) -> list[str]:
        out = []
        for k in self.order:
            if k not in self.used:
                out.append(self.values[k][0] if k in self.values else self.blocks[k][0])
        return out


def _xc(fdf: _Fdf) -> str:
    func = (fdf.get("XC.Functional") or "GGA").strip().lower()
    authors = (fdf.get("XC.Authors") or "").strip().lower()
    if func == "lda":
        return {"": "LDA", "ca": "PZ", "pz": "PZ", "pw92": "LDA", "pw": "LDA", "vwn": "VWN"}.get(authors, authors)
    if func == "gga":
        return {"": "PBE", "pbe": "PBE", "pbesol": "PBEsol"}.get(authors, authors)
    if func in ("mgga", "meta-gga", "metagga"):
        return authors or "r2SCAN"
    return func


def _spin(fdf: _Fdf) -> str:
    spin = fdf.get("Spin")
    if spin is not None:
        return {"non-polarized": "none", "unpolarized": "none", "none": "none", "polarized": "collinear",
                "collinear": "collinear", "non-collinear": "non-collinear", "noncollinear": "non-collinear",
                "spin-orbit": "spin-orbit", "so": "spin-orbit"}[spin.strip().lower()]
    if fdf.has("SpinOrbit") and _logical(fdf.get("SpinOrbit") or "F"):
        return "spin-orbit"
    if fdf.has("NonCollinearSpin") and _logical(fdf.get("NonCollinearSpin") or "F"):
        return "non-collinear"
    if fdf.has("SpinPolarized") and _logical(fdf.get("SpinPolarized") or "F"):
        return "collinear"
    return "none"


def read_fdf_text(text: str) -> FdfInput:
    """Parse ``.fdf`` text; see :func:`read_fdf`.

    Theory:
        Same as :func:`read_fdf`, for input held in a string.

    Algorithm:
        Tokenise, interpret supported keywords, collect unused ones.

    Parameters:
        text: Content of an ``.fdf`` file.

    Returns:
        The :class:`FdfInput`.

    Invariants:
        - Raises ``ValueError`` with the offending keyword on malformed input.

    SIESTA/AE Mapping:
        ``fdf_init`` on an input stream.
    """
    fdf = _Fdf(text)
    label = fdf.get("SystemLabel") or "siesta_kokkos"
    name = fdf.get("SystemName") or ""

    # --- species
    species_block = fdf.block("ChemicalSpeciesLabel")
    if species_block is None:
        raise ValueError("%block ChemicalSpeciesLabel is required (index, atomic number, label)")
    species: dict[int, str] = {}
    for line in species_block:
        idx, z, lab = line.split()[:3]
        if int(z) < 1 or int(z) >= len(ELEMENTS):
            raise ValueError(f"ChemicalSpeciesLabel: atomic number {z} out of range (ghost atoms not supported)")
        species[int(idx)] = lab if lab.split("_")[0].rstrip("0123456789").lower() == ELEMENTS[int(z)].lower() \
            else ELEMENTS[int(z)]
    n_species = fdf.get("NumberOfSpecies")
    if n_species is not None and int(n_species) != len(species):
        raise ValueError(f"NumberOfSpecies {n_species} but {len(species)} species listed")

    # --- lattice
    a_bohr = fdf.physical("LatticeConstant", "length")
    vec_block = fdf.block("LatticeVectors")
    par_block = fdf.block("LatticeParameters")
    periodic_flag = fdf.get("SK.Periodic")
    periodic = (vec_block is not None or par_block is not None or a_bohr is not None)
    if periodic_flag is not None:
        periodic = _logical(periodic_flag)
    scale = a_bohr if a_bohr is not None else ANG_BOHR
    if vec_block is not None:
        cell_bohr = np.array([[float(x) for x in ln.split()[:3]] for ln in vec_block]) * scale
    elif par_block is not None:
        a, b, c, al, be, ga = (float(x) for x in par_block[0].split()[:6])
        al, be, ga = np.radians([al, be, ga])
        cx = np.cos(be)
        cy = (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        cell_bohr = np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0],
                              [c * cx, c * cy, c * np.sqrt(1 - cx**2 - cy**2)]]) * scale
    elif a_bohr is not None:
        cell_bohr = np.eye(3) * a_bohr
    else:
        cell_bohr = np.eye(3) * MOLECULE_BOX_BOHR

    # --- atoms
    fmt = _norm(fdf.get("AtomicCoordinatesFormat") or "Bohr")
    coord_block = fdf.block("AtomicCoordinatesAndAtomicSpecies")
    if coord_block is None:
        raise ValueError("%block AtomicCoordinatesAndAtomicSpecies is required")
    xyz = np.array([[float(x) for x in ln.split()[:3]] for ln in coord_block])
    sp_idx = [int(ln.split()[3]) for ln in coord_block]
    if fmt in ("bohr", "notscaledcartesianbohr"):
        pos_bohr = xyz
    elif fmt in ("ang", "notscaledcartesianang"):
        pos_bohr = xyz * ANG_BOHR
    elif fmt in ("scaledcartesian",):
        pos_bohr = xyz * scale
    elif fmt in ("fractional", "scaledbylatticevectors"):
        pos_bohr = xyz @ cell_bohr
    else:
        raise ValueError(f"unknown AtomicCoordinatesFormat {fdf.get('AtomicCoordinatesFormat')!r}")
    n_atoms = fdf.get("NumberOfAtoms")
    if n_atoms is not None and int(n_atoms) != len(sp_idx):
        raise ValueError(f"NumberOfAtoms {n_atoms} but {len(sp_idx)} coordinates")
    symbols = tuple(species[i] for i in sp_idx)

    # --- spin and starting moments
    spin = _spin(fdf)
    moments: list[Any] | None = None
    init_spin = fdf.block("DM.InitSpin")
    if init_spin is not None:
        moments = [0.0] * len(symbols)
        for ln in init_spin:
            parts = ln.split()
            i = int(parts[0]) - 1
            v = {"+": 1.0, "-": -1.0}.get(parts[1], None)
            m = float(parts[1]) if v is None else v
            if len(parts) >= 4:
                th, ph = np.radians(float(parts[2])), np.radians(float(parts[3]))
                moments[i] = [m * np.sin(th) * np.cos(ph), m * np.sin(th) * np.sin(ph), m * np.cos(th)]
            else:
                moments[i] = m

    structure = Structure(symbols, pos_bohr * BOHR_ANG, cell_bohr * BOHR_ANG,
                          (periodic, periodic, periodic), None if moments is None else tuple(moments))

    # --- settings
    kw: dict[str, Any] = {"xc": _xc(fdf), "spin": spin}
    kblock = fdf.block("kgrid.MonkhorstPack")
    if kblock is not None:
        rows = [ln.split() for ln in kblock]
        kw["kmesh"] = tuple(int(rows[i][i]) for i in range(3))
        if any(len(rows[i]) > 3 for i in range(3)):  # explicit shift column; otherwise the automatic shift
            kw["kshift"] = tuple(float(rows[i][3]) if len(rows[i]) > 3 else 0.0 for i in range(3))
    if (t := fdf.get("ElectronicTemperature")) is not None:
        parts = t.split()
        unit = parts[1] if len(parts) > 1 else "Ry"
        kw["temperature_k"] = energy_to_ev(float(parts[0]), unit) / KB_EV_PER_K
    if (bsize := fdf.get("PAO.BasisSize")) is not None:
        kw["basis"] = bsize.upper()
    if (es := fdf.physical("PAO.EnergyShift", "energy")) is not None:
        kw["energy_shift_ev"] = es
    if (sn := fdf.get("PAO.SplitNorm")) is not None:
        kw["split_norm"] = float(sn)
    if (vr := fdf.block("SK.ValenceRadii")) is not None:
        radii: dict[str, tuple[float, ...]] = {}
        for ln in vr:
            parts = ln.split()
            scale = BOHR_ANG if parts[-1].lower() == "bohr" else 1.0
            vals = parts[1:-1] if parts[-1].lower() in ("bohr", "ang") else parts[1:]
            radii[parts[0]] = tuple(float(x) * scale for x in vals)
        kw["valence_radii_ang"] = radii
    if (fc := fdf.block("SK.FrozenCoreElectrons")) is not None:
        kw["frozen_core_electrons"] = {ln.split()[0]: int(ln.split()[1]) for ln in fc if ln.split()}
    for lab, key, conv in (
        ("MaxSCFIterations", "max_scf_iterations", int), ("SCF.DM.Tolerance", "dm_tolerance", float),
        ("DM.Tolerance", "dm_tolerance", float), ("SCF.Mixer.Weight", "mixing_weight", float),
        ("DM.MixingWeight", "mixing_weight", float), ("SCF.Mixer.History", "mixing_history", int),
        ("DM.NumberPulay", "mixing_history", int), ("NetCharge", "net_charge", float),
        ("SK.HartreeLmax", "hartree_lmax", int), ("SK.HartreeBackend", "hartree_backend", str),
        ("SK.GridBackend", "grid_backend", str), ("SK.EwaldEta", "ewald_eta", float),
        ("SK.GridCacheMB", "grid_cache_mb", int),
    ):
        if (sval := fdf.get(lab)) is not None:
            kw[key] = conv(sval.split()[0])
    if (ht := fdf.physical("SCF.H.Tolerance", "energy")) is not None:
        kw["h_tolerance_ev"] = ht
    if (mm := fdf.get("SCF.Mixer.Method")) is not None:
        kw["mixer"] = mm.lower()
    if (mix := fdf.get("SCF.Mix")) is not None:
        kw["mixing"] = mix.lower()
    if (rel := fdf.get("SK.Relativity")) is not None:
        kw["relativity"] = rel.lower()
    if (grid_s := fdf.get("SK.Grid")) is not None:
        kw["grid"] = grid_s.lower()
    if (d3 := fdf.get("DFTD3")) is not None and _logical(d3):
        kw["dispersion"] = "d3"
    for lab, key in (("SK.UseSymmetry", "symmetry"), ("SK.FrozenCore", "frozen_core"), ("SK.Forces", "forces")):
        if (flag := fdf.get(lab)) is not None:
            kw[key] = _logical(flag)
    settings = Settings(**kw)

    # --- band lines
    band_path = None
    bl = fdf.block("BandLines")
    if bl is not None:
        scale_kind = _norm(fdf.get("BandLinesScale") or "pi/a")
        labels: list[str] = []
        corners: list[tuple[float, float, float]] = []
        n_total = 0
        for ln in bl:
            parts = ln.split()
            n_total += int(parts[0])
            k = np.array([float(x) for x in parts[1:4]])
            if scale_kind in ("reciprocallatticevectors",):
                kf = k
            else:
                if a_bohr is None:
                    raise ValueError("BandLinesScale pi/a needs LatticeConstant")
                kf = cell_bohr @ (k * np.pi / a_bohr) / (2.0 * np.pi)
            corners.append((float(kf[0]), float(kf[1]), float(kf[2])))
            labels.append(parts[4] if len(parts) > 4 else "")
        band_path = BandPath(tuple(labels), tuple(corners), max(n_total, 2))

    unused = fdf.unused()
    hints = {u: _HINTS[_norm(u)] for u in unused if _norm(u) in _HINTS}
    calc = Calculation(structure, settings, label)
    return FdfInput(calc, band_path, name, unused, hints)


def read_fdf(path: str | Path) -> FdfInput:
    """Read a SIESTA-style input file.

    Theory:
        Supported keywords: ``SystemName``, ``SystemLabel``, ``NumberOfAtoms``, ``NumberOfSpecies``,
        ``%block ChemicalSpeciesLabel``, ``LatticeConstant``, ``%block LatticeVectors`` /
        ``LatticeParameters``, ``AtomicCoordinatesFormat`` (``Bohr``, ``Ang``, ``ScaledCartesian``,
        ``Fractional``), ``%block AtomicCoordinatesAndAtomicSpecies``, ``%block kgrid.MonkhorstPack``,
        ``XC.Functional``/``XC.Authors``, ``Spin`` (or ``SpinPolarized``/``NonCollinearSpin``/``SpinOrbit``),
        ``%block DM.InitSpin``, ``ElectronicTemperature``, ``PAO.BasisSize``, ``PAO.EnergyShift``,
        ``PAO.SplitNorm``, ``MaxSCFIterations``, ``SCF.DM.Tolerance``, ``SCF.H.Tolerance``,
        ``SCF.Mixer.Weight/History/Method``, ``SCF.Mix`` (``Hamiltonian`` or ``density``), ``NetCharge``, ``BandLinesScale``, ``%block BandLines``, and
        ``SK.Relativity`` (none, zora, zora-soc), ``SK.Grid``, ``SK.UseSymmetry``, ``SK.FrozenCore``,
        ``DFTD3`` (D3 with Becke-Johnson damping), ``SK.Forces``, ``SK.HartreeLmax``, ``SK.Periodic``, ``%block SK.ValenceRadii`` (one line per species:
        label and first-zeta radii, one per valence shell, in Angstrom or with a trailing ``Bohr``),
        ``%block SK.FrozenCoreElectrons`` (one line per species: label and number of frozen core electrons).

    Algorithm:
        Reads the file and calls :func:`read_fdf_text`.

    Parameters:
        path: Path of the ``.fdf`` file.

    Returns:
        The :class:`FdfInput`.

    Invariants:
        - Unknown keywords never raise; they are listed in ``FdfInput.unused``.

    SIESTA/AE Mapping:
        ``fdf_init(input.fdf)``.
    """
    return read_fdf_text(Path(path).read_text(encoding="utf-8"))
