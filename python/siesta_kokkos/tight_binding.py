"""Ab initio tight-binding model: the converged H(T), S(T) of a calculation, for post-processing.

Theory:
    With atomic orbitals the Kohn-Sham Hamiltonian and overlap of the converged calculation are already a
    tight-binding model (Lin et al., WIREs Comput. Mol. Sci. 14, e1687 (2024), sec. 3.5): Bloch sums
    :math:`M(\\mathbf{k}) = \\sum_{\\mathbf{T}} e^{2\\pi i \\mathbf{k}\\cdot\\mathbf{T}} M(\\mathbf{T})` and the
    generalized eigenproblem :math:`H(\\mathbf{k}) c = \\varepsilon S(\\mathbf{k}) c` give bands at any k without
    Wannier functions (band unfolding, Berry curvature, optical response).

Algorithm:
    ``Calculation.run(tight_binding="file.json")`` makes the engine write H(T), S(T) on its sparse pattern
    (CSR rows, column orbital and lattice shift T per element) with orbital and geometry metadata;
    :func:`load_tight_binding` reads it, :meth:`TightBinding.bloch` builds dense :math:`H(\\mathbf{k})`,
    :math:`S(\\mathbf{k})` and :meth:`TightBinding.eigenvalues` solves the generalized problem.

Invariants:
    - Energies in Hartree, lengths in Bohr, k in fractional reciprocal coordinates.
    - Collinear spin only (``nspin`` 1 or 2); non-collinear blocks are stored but not assembled here.
    - With a frozen core (orbitals flagged ``frozen``) the eigenvalues are those of the valence problem in the
      orthogonal complement of the core span, as in the engine; the frozen core levels are not returned.

SIESTA/AE Mapping:
    SIESTA writes the same information to ``.HSX`` / ``.TSHS``; here it is one JSON file with the
    all-electron basis (core orbitals included, flagged ``core``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg

FORMAT = "siesta_kokkos_tight_binding_v1"


@dataclass(frozen=True)
class TightBinding:
    """H(T), S(T) of a converged calculation on the engine's sparse pattern.

    Theory:
        See the module docstring.

    Algorithm:
        Dense Bloch sums over the CSR elements; LAPACK generalized Hermitian eigensolver.

    Attributes:
        n_orb: Orbitals in the unit cell.
        nspin: Spin mode of the calculation (1 or 2 supported here).
        row_ptr, col_idx, cell_shifts: CSR pattern; ``cell_shifts[e]`` is T of element e.
        h: Hamiltonian elements, shape ``(n_spin_blocks, nnz)`` (Hartree).
        s: Overlap elements, shape ``(nnz,)``.
        orbitals: Per-orbital metadata (atom, l, m, zeta, core, rcut_bohr).
        meta: Remaining file content (cell, positions, Fermi energy, ...).

    Invariants:
        - ``len(row_ptr) == n_orb + 1``; ``h.shape[1] == s.shape[0] == nnz``.

    SIESTA/AE Mapping:
        SIESTA ``.HSX`` contents.
    """

    n_orb: int
    nspin: int
    row_ptr: np.ndarray
    col_idx: np.ndarray
    cell_shifts: np.ndarray
    h: np.ndarray
    s: np.ndarray
    orbitals: list[dict[str, Any]]
    meta: dict[str, Any]

    @property
    def fermi_energy_ha(self) -> float:
        """Fermi energy of the calculation (Hartree)."""
        return float(self.meta["fermi_energy_ha"])

    def bloch(self, k_frac: tuple[float, float, float] | np.ndarray, spin: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Dense :math:`H(\\mathbf{k})`, :math:`S(\\mathbf{k})` (Hartree) at fractional ``k_frac`` for ``spin``."""
        if self.nspin not in (1, 2):
            raise NotImplementedError("Bloch sums are implemented for nspin 1 and 2")
        phase = np.exp(2j * np.pi * (self.cell_shifts @ np.asarray(k_frac, dtype=np.float64)))
        rows = np.repeat(np.arange(self.n_orb), np.diff(self.row_ptr))
        hk = np.zeros((self.n_orb, self.n_orb), dtype=np.complex128)
        sk = np.zeros_like(hk)
        np.add.at(hk, (rows, self.col_idx), phase * self.h[spin])
        np.add.at(sk, (rows, self.col_idx), phase * self.s)
        hk = 0.5 * (hk + hk.conj().T)
        sk = 0.5 * (sk + sk.conj().T)
        return hk, sk

    def eigenvalues(self, k_frac: tuple[float, float, float] | np.ndarray, spin: int = 0) -> np.ndarray:
        """Band energies (Hartree, ascending) at fractional ``k_frac`` for ``spin``.

        With frozen core orbitals the problem is projected as in the engine:
        :math:`Q^\\dagger H Q x = \\varepsilon Q^\\dagger S Q x`, :math:`Q = (I; -S_{cc}^{-1} S_{cv})`.
        """
        hk, sk = self.bloch(k_frac, spin)
        frozen = np.array([bool(o.get("frozen", False)) for o in self.orbitals])
        if frozen.any():
            c, v = np.flatnonzero(frozen), np.flatnonzero(~frozen)
            z = np.linalg.solve(sk[np.ix_(c, c)], sk[np.ix_(c, v)])
            q = np.zeros((self.n_orb, v.size), dtype=np.complex128)
            q[v, np.arange(v.size)] = 1.0
            q[c, :] = -z
            hk, sk = q.conj().T @ hk @ q, q.conj().T @ sk @ q
        return np.asarray(scipy.linalg.eigh(hk, sk, eigvals_only=True))


def load_tight_binding(path: str | Path) -> TightBinding:
    """Read a tight-binding file written by ``Calculation.run(tight_binding=...)``.

    Theory:
        The file holds the converged real-space H(T) and S(T) of the run, so the model reproduces
        the engine's bands at any k without a new SCF.

    Algorithm:
        Parses the JSON, checks the format tag and reshapes the CSR arrays (one H block per spin).

    Invariants:
        - Raises ``ValueError`` for any other format tag.
        - Everything not consumed into arrays is kept in ``meta``.

    SIESTA/AE Mapping:
        SIESTA's ``.HSX`` file (H and S in its sparse format), here as JSON.

    Parameters:
        path: The JSON file.

    Returns:
        The :class:`TightBinding` model.
    """
    d = json.loads(Path(path).read_text())
    if d.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    n_orb = len(d["orbitals"])
    nnz = len(d["s"])
    h = np.asarray(d.pop("h"), dtype=np.float64)
    return TightBinding(
        n_orb=n_orb,
        nspin=int(d["nspin"]),
        row_ptr=np.asarray(d.pop("row_ptr"), dtype=np.int64),
        col_idx=np.asarray(d.pop("col_idx"), dtype=np.int64),
        cell_shifts=np.asarray(d.pop("cell_shifts"), dtype=np.float64).reshape(nnz, 3),
        h=h.reshape(-1, nnz),
        s=np.asarray(d.pop("s"), dtype=np.float64),
        orbitals=d.pop("orbitals"),
        meta=d,
    )
