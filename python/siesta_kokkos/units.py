"""Physical constants and unit conversions used by the user interface.

Theory:
    The C++ engine works in Hartree atomic units (Bohr, Hartree, Hartree/Bohr, Hartree/Bohr^3). The user
    interface reads SIESTA-style inputs with explicit units and reports eV, Angstrom, eV/Angstrom and GPa.

Algorithm:
    Plain multiplicative factors (CODATA 2018), plus a parser for the unit strings accepted in ``.fdf`` files.

Invariants:
    - ``BOHR_ANG * ANG_BOHR == 1`` and ``HARTREE_EV * EV_HARTREE == 1`` to machine precision.
    - Every conversion is a single multiplication; no offsets.

SIESTA/AE Mapping:
    SIESTA ``fdf_convfac`` unit table (``Ang``, ``Bohr``, ``eV``, ``Ry``, ``Ha``, ``K``, ``GPa``).
"""

from __future__ import annotations

BOHR_ANG = 0.529177210903
"""One Bohr in Angstrom (CODATA 2018)."""
ANG_BOHR = 1.0 / BOHR_ANG
"""One Angstrom in Bohr."""
HARTREE_EV = 27.211386245988
"""One Hartree in eV (CODATA 2018)."""
EV_HARTREE = 1.0 / HARTREE_EV
"""One eV in Hartree."""
RYDBERG_EV = 0.5 * HARTREE_EV
"""One Rydberg in eV."""
KB_EV_PER_K = 8.617333262e-5
"""Boltzmann constant in eV/K."""
HA_PER_BOHR3_GPA = 29421.015697000003
"""One Hartree/Bohr^3 in GPa."""
HA_PER_BOHR_EV_PER_ANG = HARTREE_EV / BOHR_ANG
"""One Hartree/Bohr in eV/Angstrom."""

_LENGTH_TO_BOHR = {"bohr": 1.0, "au": 1.0, "ang": ANG_BOHR, "angstrom": ANG_BOHR, "nm": 10.0 * ANG_BOHR}
_ENERGY_TO_EV = {
    "ev": 1.0,
    "mev": 1.0e-3,
    "ry": RYDBERG_EV,
    "mry": 1.0e-3 * RYDBERG_EV,
    "ha": HARTREE_EV,
    "hartree": HARTREE_EV,
    "mha": 1.0e-3 * HARTREE_EV,
    "k": KB_EV_PER_K,
    "kelvin": KB_EV_PER_K,
}


def length_to_bohr(value: float, unit: str) -> float:
    """Convert a length with a SIESTA unit string to Bohr.

    Theory:
        Lengths in ``.fdf`` files carry their unit (``LatticeConstant 5.43 Ang``).

    Algorithm:
        Case-insensitive lookup in a fixed table; raises ``ValueError`` for an unknown unit.

    Parameters:
        value: Numerical value.
        unit: ``Bohr``, ``Ang``, ``nm`` (any case).

    Returns:
        The length in Bohr.

    Invariants:
        - ``length_to_bohr(x, "Bohr") == x``.

    SIESTA/AE Mapping:
        ``fdf_physical(..., 'Bohr')``.
    """
    key = unit.strip().lower()
    if key not in _LENGTH_TO_BOHR:
        raise ValueError(f"unknown length unit {unit!r} (use Bohr, Ang or nm)")
    return value * _LENGTH_TO_BOHR[key]


def energy_to_ev(value: float, unit: str) -> float:
    """Convert an energy (or a temperature in K) with a SIESTA unit string to eV.

    Theory:
        ``ElectronicTemperature`` may be given in K or as an energy; temperatures are converted with
        :math:`k_B`.

    Algorithm:
        Case-insensitive lookup in a fixed table; raises ``ValueError`` for an unknown unit.

    Parameters:
        value: Numerical value.
        unit: ``eV``, ``meV``, ``Ry``, ``mRy``, ``Ha``, ``mHa`` or ``K`` (any case).

    Returns:
        The energy in eV.

    Invariants:
        - ``energy_to_ev(x, "eV") == x``.

    SIESTA/AE Mapping:
        ``fdf_physical(..., 'eV')``.
    """
    key = unit.strip().lower()
    if key not in _ENERGY_TO_EV:
        raise ValueError(f"unknown energy unit {unit!r} (use eV, meV, Ry, mRy, Ha, mHa or K)")
    return value * _ENERGY_TO_EV[key]
