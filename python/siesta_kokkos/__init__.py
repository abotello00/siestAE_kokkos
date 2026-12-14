"""``siesta_kokkos``: Python interface to the all-electron SIESTA-type DFT engine.

Theory:
    Kohn-Sham DFT with confined all-electron numerical atomic orbitals (core and valence), atomic ZORA scalar
    relativity and spin-orbit coupling, atom-centred Becke grids and multipole electrostatics. No
    pseudopotentials: a species is defined by its nuclear charge.

Algorithm:
    Build a :class:`Structure` (by hand, with :func:`bulk`/:func:`molecule`, or from an ``.fdf`` file), wrap it
    in a :class:`Calculation` with :class:`Settings`, call :meth:`Calculation.run` and read the
    :class:`Results`. The compiled engine ``siesta_kokkos_run`` does the work.

Invariants:
    - The public interface uses eV, Angstrom, eV/Angstrom and GPa; the engine uses Hartree atomic units.

SIESTA/AE Mapping:
    The SIESTA program and its ``.fdf`` input, extended to all-electron calculations.

Example::

    import siesta_kokkos as sk

    si = sk.bulk("diamond", 5.43, symbols=["Si"])
    res = sk.Calculation(si, sk.Settings(kmesh=(4, 4, 4))).run()
    print(res.energy_ev, res.pressure_gpa, res.band_gap())
"""

from __future__ import annotations

__version__ = "0.1.0"

from siesta_kokkos.calculation import Calculation, Settings, free_atom, run_many
from siesta_kokkos.fdf import FdfInput, read_fdf, read_fdf_text
from siesta_kokkos.results import BandPath, BandStructure, Results
from siesta_kokkos.runner import EngineError, EngineWarning, find_engine
from siesta_kokkos.structure import Structure, atomic_number, bulk, molecule
from siesta_kokkos.tight_binding import TightBinding, load_tight_binding

__all__ = [
    "BandPath",
    "BandStructure",
    "Calculation",
    "EngineError",
    "EngineWarning",
    "FdfInput",
    "Results",
    "Settings",
    "Structure",
    "TightBinding",
    "__version__",
    "atomic_number",
    "bulk",
    "find_engine",
    "free_atom",
    "load_tight_binding",
    "molecule",
    "read_fdf",
    "read_fdf_text",
    "run_many",
]
