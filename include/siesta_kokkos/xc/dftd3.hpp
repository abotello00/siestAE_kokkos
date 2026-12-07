/**
 * @file dftd3.hpp
 * @brief DFT-D3(BJ) dispersion through the simple-dftd3 C API (OPEN_ISSUES B4).
 *
 * @par Theory
 * Pairwise \f$C_6/C_8\f$ dispersion with Becke-Johnson damping and the three-body ATM term,
 * a function of the nuclear positions only (see \c Dftd3BjModel).
 *
 * @par Algorithm
 * Thin adapter from \c core::Structure to the simple-dftd3 C API: energy, gradient and virial
 * in one call.
 *
 * @par Invariants
 * - Without the library (\c SIESTA_KOKKOS_HAS_DFTD3 == 0) the model throws when evaluated.
 *
 * @par SIESTA/AE Mapping
 * SIESTA \c DFTD3 (D-025).
 */

#pragma once

#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <string>

namespace siesta_kokkos::xc {

/**
 * @brief Grimme DFT-D3 with Becke-Johnson (rational) damping and the ATM three-body term.
 *
 * @par Theory
 * \f$E_{\text{disp}} = -\sum_{A<B} \sum_{n=6,8} s_n C_n^{AB} / (R_{AB}^n + f(R^0_{AB})^n)\f$ plus
 * the Axilrod-Teller-Muto three-body term (\c s9 = 1), with coordination-number dependent \f$C_6\f$
 * (Grimme et al., J. Chem. Phys. 132, 154104 (2010); J. Comput. Chem. 32, 1456 (2011)). The energy
 * depends on the nuclear positions only, so it adds to the Kohn-Sham energy, forces and stress
 * without changing the self-consistent density.
 *
 * @par Algorithm
 * Builds a \c dftd3_structure (Bohr), loads the rational-damping parameters of the functional from
 * the library's table, and calls \c dftd3_get_dispersion for the energy, gradient and virial.
 * Forces are \f$-\nabla E\f$; the stress is virial / cell volume (Ha/Bohr^3, the convention of
 * \c observables::ForceStressResult).
 *
 * @par Invariants
 * - Throws \c std::runtime_error when the library is not linked (\c SIESTA_KOKKOS_HAS_DFTD3 == 0)
 *   or reports an error (e.g. no parameters for the functional).
 * - Forces sum to zero to rounding.
 *
 * @par SIESTA/AE Mapping
 * SIESTA \c DFTD3 true (its own D3 implementation); here the reference library itself.
 */
class Dftd3BjModel : public core::IDispersionModel {
public:
    /// Evaluate the D3(BJ)-ATM energy, forces and stress of \p structure for \p config's
    /// functional.
    [[nodiscard]] core::DispersionResult evaluate(const core::Structure& structure,
                                                  const core::SCFConfig& config) const override;

    /// Library parameter name of a functional (\c "pbe", \c "pbesol", \c "r2scan"); throws for LDA.
    [[nodiscard]] static std::string method_name(core::XCFunctional functional);

    /// Whether the engine was built with simple-dftd3.
    [[nodiscard]] static bool available() noexcept;
};

} // namespace siesta_kokkos::xc
