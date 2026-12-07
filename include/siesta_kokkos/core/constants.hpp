/**
 * @file constants.hpp
 * @brief Exact atomic-unit physical and conversion constants for \c siesta_kokkos.
 *
 * @par Theory
 * All internal calculations use Hartree atomic units: length in Bohr (\f$a_0\f$),
 * energy in Hartree (\f$E_h\f$), electron charge \f$|e| = 1\f$, electron mass \f$m_e = 1\f$,
 * and reduced Planck constant \f$\hbar = 1\f$. In these units the fine-structure constant
 * is \f$\alpha = 1/c\f$ with \f$c \approx 137.035999084\f$.
 *
 * @par Algorithm
 * Compile-time \c inline constexpr constants shared across host and device Kokkos code.
 *
 * @par Invariants
 * - All unit conversions are CODATA-2018 consistent and match \c jsiesta (\c D-040).
 * - Basis-enthalpy pressure conversion uses \f$1\text{ GPa} = 9.2489 \times 10^{-4}\text{
 * eV/Bohr}^3\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces unit constants in SIESTA \c units.f90 and \c jax_siesta/core/types.py.
 */

#pragma once

#include <numbers>

namespace siesta_kokkos::core {

/// Mathematical constant \f$\pi\f$.
inline constexpr double kPi = std::numbers::pi;

/// Bohr radius in Angstrom (\f$1\,a_0 = 0.529177210903\,\text{\AA}\f$).
inline constexpr double kBohrToAngstrom = 0.529177210903;

/// Angstrom to Bohr conversion factor (\f$1 / kBohrToAngstrom\f$).
inline constexpr double kAngstromToBohr = 1.0 / kBohrToAngstrom;

/// Hartree to electron-volt conversion (\f$1\,E_h = 27.211386245988\,\text{eV}\f$).
inline constexpr double kHartreeToEv = 27.211386245988;

/// Electron-volt to Hartree conversion factor (\f$1 / kHartreeToEv\f$).
inline constexpr double kEvToHartree = 1.0 / kHartreeToEv;

/// Hartree to Rydberg conversion factor (\f$1\,E_h = 2\,\text{Ry}\f$).
inline constexpr double kHartreeToRy = 2.0;

/// Rydberg to Hartree conversion factor (\f$1\,\text{Ry} = 0.5\,E_h\f$).
inline constexpr double kRyToHartree = 0.5;

/// Pressure conversion for Junquera basis enthalpy (\f$1\text{ GPa} = 9.2489\times 10^{-4}\text{
/// eV/Bohr}^3\f$).
inline constexpr double kGpaToEvPerBohr3 = 9.2489e-4;

/// Boltzmann constant in Hartree per Kelvin (\f$k_B\f$).
inline constexpr double kKbHartreePerKelvin = 3.1668115634556e-6;

/// Speed of light in atomic units (\f$c = 1/\alpha \approx 137.035999084\f$) for ZORA/ZORA-SOC.
inline constexpr double kSpeedOfLightAu = 137.035999084;

} // namespace siesta_kokkos::core
