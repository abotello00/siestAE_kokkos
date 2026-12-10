/**
 * @file libxc_bridge.hpp
 * @brief Linked \c Libxc evaluator and unified \c IExchangeCorrelation dispatcher (D-004).
 *
 * @par Theory
 * Wraps \c Libxc (\c xc_lda_exc_vxc, \c xc_gga_exc_vxc, \c xc_mgga_exc_vxc) for arbitrary
 * exchange/correlation functional IDs and provides pointwise reference verification for
 * device-native Kokkos XC kernels.
 *
 * @par Algorithm
 * \c LibxcEvaluator translates \c siesta_kokkos spin layout \c (2, n_pts) / \c (3, n_pts) into
 * interleaved \c Libxc arrays and invokes the linked \c Libxc C API. \c XCFunctionalDispatcher
 * implements \c core::IExchangeCorrelation, routing supported LDA/GGA functionals to device-native
 * Kokkos kernels and \c LibxcCustom / meta-GGA functionals to \c LibxcEvaluator.
 *
 * @par Invariants
 * - Points with total density \f$n \le 10^{-14}\f$ yield identically zero energy density and
 * potentials.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jsiesta \c cpp/src/xc_ffi.cpp Libxc wrapper and \c jax_siesta.xc.functional.
 */

#pragma once

#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <vector>

namespace siesta_kokkos::xc {

/**
 * @brief Direct C-API evaluator against linked \c Libxc.
 *
 * @par Theory
 * Calls \c Libxc for arbitrary LDA, GGA, and meta-GGA functionals in atomic units.
 *
 * @par Algorithm
 * Interleaves spin-channel vectors into \c Libxc buffers, invokes \c xc_*_exc_vxc, and unpacks
 * \f$(e_{\text{xc}}, v_\rho, v_\sigma, v_\tau)\f$ in \c siesta_kokkos layout.
 *
 * @par Invariants
 * - Throws \c std::runtime_error if \c SIESTA_KOKKOS_HAS_LIBXC == 0 or unknown Libxc IDs are
 * passed.
 *
 * @par SIESTA/AE Mapping
 * Reference XC oracle matching \c jsiesta \c evaluate_xc_libxc_impl.
 */
class LibxcEvaluator {
public:
    /**
     * @brief Evaluate pointwise XC via linked \c Libxc for a given \c core::SCFConfig.
     *
     * @par Theory
     * Maps \c config.xc_functional (or \c libxc_x_id, \c libxc_c_id) to \c Libxc functional IDs.
     *
     * @par Algorithm
     * Dispatches unpolarized (\c nspin == 1) or polarized (\c nspin > 1) evaluation.
     *
     * @param rho Spin-resolved densities of length \c 2 * n_pts (row-major: up then down).
     * @param sigma Gradient invariants of length \c 3 * n_pts (\c uu, \c ud, \c dd).
     * @param tau Kinetic energy densities of length \c 2 * n_pts (optional for LDA/GGA).
     * @param config Active \c SCFConfig specifying functional and spin polarization.
     * @return \c core::XCPointwiseResult containing \c exc_density, \c v_rho, \c v_sigma, \c v_tau.
     *
     * @par Invariants
     * - Output lengths match \c n_pts, \c 2 * n_pts, \c 3 * n_pts, \c 2 * n_pts.
     *
     * @par SIESTA/AE Mapping
     * Replaces \c evaluate_xc_libxc_impl in \c jsiesta \c xc_ffi.cpp.
     */
    [[nodiscard]] core::XCPointwiseResult evaluate_pointwise(const std::vector<double>& rho,
                                                             const std::vector<double>& sigma,
                                                             const std::vector<double>& tau,
                                                             const core::SCFConfig& config) const;
};

/**
 * @brief Unified \c IExchangeCorrelation implementation routing to Kokkos device XC or \c Libxc.
 *
 * @par Theory
 * Provides the production \c ExchangeCorrelation concept / \c IExchangeCorrelation seam:
 * device-native Kokkos kernels for VWN5/PZ81/PW92/PBE/PBEsol and \c Libxc for custom/meta-GGA.
 *
 * @par Algorithm
 * Uploads input arrays to Kokkos device views once, runs \c eval_xc_kokkos(), and returns
 * \c core::XCPointwiseResult (or delegates to \c LibxcEvaluator when requested).
 *
 * @par Invariants
 * - Satisfies \c core::ExchangeCorrelation concept at compile time.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jax_siesta.xc.functional.XCFunctional.
 */
class XCFunctionalDispatcher final : public core::IExchangeCorrelation {
public:
    /**
     * @brief Evaluate pointwise exchange-correlation energy density and derivatives.
     *
     * @par Theory
     * Evaluates \f$e_{\text{xc}}, v_\rho, v_\sigma, v_\tau\f$ in Hartree atomic units.
     *
     * @par Algorithm
     * Uses device-native \c eval_xc_kokkos for LDA/GGA, \c eval_mgga_xc_kokkos for \c MggaR2Scan,
     * and \c LibxcEvaluator for \c LibxcCustom.
     *
     * @param rho Spin densities of length \c 2 * n_pts.
     * @param sigma Gradient invariants of length \c 3 * n_pts.
     * @param tau Kinetic energy densities of length \c 2 * n_pts (may be empty for LDA/GGA).
     * @param config Active \c SCFConfig.
     * @return Populated \c core::XCPointwiseResult.
     *
     * @par Invariants
     * - Output matches \c LibxcEvaluator to \f$\le 10^{-14}\f$ for all built-in functionals.
     *
     * @par SIESTA/AE Mapping
     * Unified XC protocol entry point.
     */
    [[nodiscard]] core::XCPointwiseResult
    evaluate_pointwise(const std::vector<double>& rho, const std::vector<double>& sigma,
                       const std::vector<double>& tau,
                       const core::SCFConfig& config) const override;
};

/**
 * @brief Return true if \p config selects a meta-GGA exchange-correlation functional.
 *
 * @par Theory
 * Identifies whether kinetic energy density \f$\tau_s(\mathbf{r})\f$ and orbital-weighted
 * \f$v_{\tau,s}(\mathbf{r})\f$ potential terms are required for XC evaluation.
 *
 * @par Algorithm
 * Checks \c MggaR2Scan directly and queries linked \c Libxc functional family when \c
 * LibxcCustom is selected.
 *
 * @param config Active \c core::SCFConfig.
 * @return True if functional is meta-GGA (or hybrid meta-GGA), false otherwise.
 *
 * @par Invariants
 * - Throws \c std::runtime_error if \c LibxcCustom is selected without Libxc support.
 * - Throws \c std::invalid_argument for Libxc hybrids, Laplacian meta-GGAs and VV10 functionals,
 *   which this engine would evaluate incompletely (OPEN_ISSUES R-P11).
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jsiesta \c resolve_xc_spec().is_mgga.
 */
[[nodiscard]] bool is_mgga_functional(const core::SCFConfig& config);

} // namespace siesta_kokkos::xc
