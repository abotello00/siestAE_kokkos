"""Atomic structures: lattice, atoms, periodicity and starting magnetic moments.

Theory:
    A calculation needs the lattice vectors (rows of a 3x3 matrix), the Cartesian positions of the atoms, their
    chemical elements and the periodic directions. Molecules are non-periodic: the all-electron Becke grid and
    the multipole Hartree solver need no simulation box, so no vacuum convergence is required.

Algorithm:
    An immutable :class:`Structure` stores everything in Angstrom; :meth:`Structure.to_case` converts to the
    Bohr-based ``structure`` block of the engine's ``case.json``. Builders create common crystals and molecules.

Invariants:
    - ``positions`` has shape ``(n_atoms, 3)``; ``cell`` has shape ``(3, 3)`` with lattice vectors as rows.
    - Species are numbered in order of first appearance of each element (or label).

SIESTA/AE Mapping:
    SIESTA ``LatticeVectors``, ``AtomicCoordinatesAndAtomicSpecies``, ``ChemicalSpeciesLabel`` and
    ``DM.InitSpin``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from siesta_kokkos.units import ANG_BOHR

ELEMENTS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
    "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn"
).split()
"""Element symbols indexed by atomic number (``ELEMENTS[14] == "Si"``)."""

MOLECULE_BOX_BOHR = 50.0
"""Edge of the nominal cubic cell passed to the engine for non-periodic systems (not a physical box)."""

FloatArray = NDArray[np.float64]


def atomic_number(symbol: str) -> int:
    """Return the atomic number of an element symbol.

    Theory:
        All-electron calculations need only the nuclear charge of each species; no pseudopotential files.

    Algorithm:
        Case-insensitive lookup in :data:`ELEMENTS`; a trailing label such as ``Fe1`` or ``Fe_up`` is ignored.

    Parameters:
        symbol: Element symbol, optionally followed by digits or ``_suffix``.

    Returns:
        The atomic number ``Z``.

    Invariants:
        - ``ELEMENTS[atomic_number(s)].lower() == element part of s``.

    SIESTA/AE Mapping:
        Second column of ``ChemicalSpeciesLabel``.
    """
    base = symbol.split("_")[0].rstrip("0123456789").strip()
    for z, sym in enumerate(ELEMENTS):
        if z > 0 and sym.lower() == base.lower():
            return z
    raise ValueError(f"unknown element symbol {symbol!r}")


@dataclass(frozen=True)
class Structure:
    """Atoms, lattice and periodicity of a system, in Angstrom.

    Theory:
        Lattice vectors are the rows of ``cell``. ``pbc`` marks periodic directions; with all three false the
        system is a molecule or cluster and ``cell`` is ignored by the physics. Mixed periodicity (slabs,
        wires) is rejected: the electrostatics is three-dimensional Ewald.

    Algorithm:
        Immutable dataclass; helpers return modified copies.

    Attributes:
        symbols: Element symbol (or species label) of each atom.
        positions: Cartesian positions in Angstrom, shape ``(n_atoms, 3)``.
        cell: Lattice vectors in Angstrom as rows, shape ``(3, 3)`` (a nominal box if omitted).
        pbc: Periodic directions, all true or all false.
        magnetic_moments: Optional starting moment of each atom in Bohr magnetons, as a scalar (collinear,
            along z) or a 3-vector (non-collinear).

    Invariants:
        - ``len(symbols) == len(positions)``.

    SIESTA/AE Mapping:
        SIESTA's geometry blocks; species labels play the role of ``ChemicalSpeciesLabel`` labels.
    """

    symbols: tuple[str, ...]
    positions: FloatArray
    cell: FloatArray = None  # type: ignore[assignment]  # None -> nominal box, set in __post_init__
    pbc: tuple[bool, bool, bool] = (False, False, False)
    magnetic_moments: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        pos = np.asarray(self.positions, dtype=np.float64).reshape(-1, 3)
        raw_cell = np.eye(3) * MOLECULE_BOX_BOHR / ANG_BOHR if self.cell is None else self.cell
        cell = np.asarray(raw_cell, dtype=np.float64).reshape(3, 3)
        object.__setattr__(self, "positions", pos)
        object.__setattr__(self, "cell", cell)
        object.__setattr__(self, "symbols", tuple(self.symbols))
        object.__setattr__(self, "pbc", tuple(bool(p) for p in self.pbc))
        if len(set(self.pbc)) != 1:
            raise ValueError(f"pbc={self.pbc}: use all True (crystal) or all False (molecule); slabs and wires "
                             "are not supported")
        if len(self.symbols) != pos.shape[0]:
            raise ValueError(f"{len(self.symbols)} symbols but {pos.shape[0]} positions")
        if self.magnetic_moments is not None and len(self.magnetic_moments) != pos.shape[0]:
            raise ValueError("magnetic_moments must have one entry per atom")
        for s in self.symbols:
            atomic_number(s)

    @property
    def n_atoms(self) -> int:
        """Number of atoms."""
        return int(self.positions.shape[0])

    @property
    def is_periodic(self) -> bool:
        """True if any direction is periodic."""
        return any(self.pbc)

    @property
    def volume_ang3(self) -> float:
        """Cell volume in Angstrom^3 (meaningful for periodic systems)."""
        return float(abs(np.linalg.det(self.cell)))

    @property
    def species_labels(self) -> tuple[str, ...]:
        """Distinct species labels in order of first appearance."""
        return tuple(dict.fromkeys(self.symbols))

    @property
    def atomic_numbers(self) -> tuple[int, ...]:
        """Atomic number of each atom."""
        return tuple(atomic_number(s) for s in self.symbols)

    def scaled_positions(self) -> FloatArray:
        """Fractional coordinates with respect to the lattice vectors."""
        return np.asarray(self.positions @ np.linalg.inv(self.cell), dtype=np.float64)

    def with_positions(self, positions: Sequence[Sequence[float]] | FloatArray) -> Structure:
        """Copy with new Cartesian positions in Angstrom."""
        return replace(self, positions=np.asarray(positions, dtype=np.float64))

    def with_moments(self, moments: Sequence[Any] | None) -> Structure:
        """Copy with new starting magnetic moments (scalars or 3-vectors, Bohr magnetons)."""
        return replace(self, magnetic_moments=None if moments is None else tuple(moments))

    def scaled(self, factor: float) -> Structure:
        """Copy with the cell and all positions scaled by ``factor`` (homogeneous strain)."""
        return replace(self, cell=self.cell * factor, positions=self.positions * factor)

    def displaced(self, atom: int, delta_ang: Sequence[float]) -> Structure:
        """Copy with one atom moved by ``delta_ang`` (Angstrom)."""
        pos = self.positions.copy()
        pos[atom] += np.asarray(delta_ang, dtype=np.float64)
        return replace(self, positions=pos)

    def repeat(self, n: Sequence[int]) -> Structure:
        """Supercell repeated ``n[0] x n[1] x n[2]`` times along the lattice vectors."""
        reps = [(i, j, k) for i in range(n[0]) for j in range(n[1]) for k in range(n[2])]
        pos = np.concatenate([self.positions + np.array(r) @ self.cell for r in reps])
        syms = self.symbols * len(reps)
        moms = None if self.magnetic_moments is None else self.magnetic_moments * len(reps)
        cell = self.cell * np.asarray(n, dtype=np.float64)[:, None]
        return Structure(syms, pos, cell, self.pbc, moms)

    def to_case(self) -> dict[str, Any]:
        """``structure`` block of the engine's ``case.json`` (Bohr units).

        Returns:
            Dictionary with ``cell``, ``positions``, ``species_indices``, ``atomic_numbers``,
            ``species_labels``, ``pbc`` and optional ``initial_moments``.
        """
        labels = list(self.species_labels)
        cell = self.cell if self.is_periodic else np.eye(3) * MOLECULE_BOX_BOHR / ANG_BOHR
        out: dict[str, Any] = {
            "cell": (cell * ANG_BOHR).reshape(-1).tolist(),
            "positions": (self.positions * ANG_BOHR).tolist(),
            "species_indices": [labels.index(s) for s in self.symbols],
            "atomic_numbers": list(self.atomic_numbers),
            "species_labels": labels,
            "pbc": list(self.pbc),
        }
        if self.magnetic_moments is not None:
            moms = []
            for m in self.magnetic_moments:
                arr = np.atleast_1d(np.asarray(m, dtype=np.float64))
                moms.append([0.0, 0.0, float(arr[0])] if arr.size == 1 else [float(x) for x in arr[:3]])
            out["initial_moments"] = moms
        return out


def bulk(name: str, a: float, *, symbols: Sequence[str] | None = None, c: float | None = None) -> Structure:
    """Primitive cell of a common crystal structure.

    Theory:
        Primitive (smallest) cells keep calculations cheap; the symmetry of the lattice reduces the k-points
        further.

    Algorithm:
        Fixed lattice vectors and fractional positions for ``diamond``, ``zincblende``, ``fcc``, ``bcc``,
        ``sc``, ``rocksalt`` and ``hcp`` (ideal ``c/a`` unless ``c`` is given).

    Parameters:
        name: Structure type.
        a: Conventional lattice constant in Angstrom.
        symbols: Element(s); one for elemental structures, two for ``zincblende``/``rocksalt``.
        c: ``c`` lattice constant for ``hcp`` in Angstrom.

    Returns:
        A periodic :class:`Structure`.

    Invariants:
        - Number of atoms per cell: diamond/zincblende/rocksalt/hcp 2, fcc/bcc/sc 1.

    SIESTA/AE Mapping:
        Equivalent to writing ``LatticeConstant``/``LatticeVectors`` blocks by hand.
    """
    syms = list(symbols) if symbols is not None else []
    key = name.lower()
    fcc = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * a
    if key in ("diamond", "zincblende"):
        if len(syms) == 1:
            syms = syms * 2
        frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
        cell = fcc
    elif key == "rocksalt":
        frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
        cell = fcc
    elif key == "fcc":
        frac = np.zeros((1, 3))
        cell = fcc
    elif key == "bcc":
        cell = np.array([[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]]) * a
        frac = np.zeros((1, 3))
    elif key == "sc":
        cell = np.eye(3) * a
        frac = np.zeros((1, 3))
    elif key == "hcp":
        cc = c if c is not None else a * np.sqrt(8.0 / 3.0)
        cell = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, cc]])
        frac = np.array([[1.0 / 3.0, 2.0 / 3.0, 0.25], [2.0 / 3.0, 1.0 / 3.0, 0.75]])
        if len(syms) == 1:
            syms = syms * 2
    else:
        raise ValueError(f"unknown structure {name!r}")
    if len(syms) != frac.shape[0]:
        raise ValueError(f"{name} needs {frac.shape[0]} symbols, got {len(syms)}")
    return Structure(tuple(syms), frac @ cell, cell, (True, True, True))


def molecule(symbols: Sequence[str], positions_ang: Sequence[Sequence[float]]) -> Structure:
    """A non-periodic molecule or cluster.

    Theory:
        No box is needed: the grid and the electrostatics are atom-centred and free-space.

    Algorithm:
        Wraps the arguments in a :class:`Structure` with ``pbc = (False, False, False)``.

    Parameters:
        symbols: Element symbol of each atom.
        positions_ang: Cartesian positions in Angstrom.

    Returns:
        A non-periodic :class:`Structure`.

    Invariants:
        - ``molecule(...).is_periodic is False``.

    SIESTA/AE Mapping:
        Replaces SIESTA's large-box treatment of molecules.
    """
    return Structure(tuple(symbols), np.asarray(positions_ang, dtype=np.float64))
