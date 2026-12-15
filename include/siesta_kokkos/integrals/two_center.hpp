/**
 * @file two_center.hpp
 * @brief All-electron Fourier-Bessel two-center overlap (\f$S\f$), kinetic (\f$T\f$), and
 * derivatives.
 *
 * @par Theory
 * Evaluates exact two-center overlap and non-relativistic kinetic integrals between localized
 * radial orbitals \f$\phi_1(\mathbf{r}) = R_1(r)Y_{l_1 m_1}(\hat{\mathbf{r}})\f$ and
 * \f$\phi_2(\mathbf{r}-\mathbf{R}) = R_2(|\mathbf{r}-\mathbf{R}|)Y_{l_2
 * m_2}(\widehat{\mathbf{r}-\mathbf{R}})\f$ via spherical Bessel convolution:
 * \f[
 * M_{12}(\mathbf{R}) = \sum_{L=|l_1-l_2|}^{l_1+l_2} (-1)^{(l_1 - l_2 - L)/2}
 * \sum_{M=-L}^L G^{LM}_{l_1 m_1, l_2 m_2}\, C_{LM}(\mathbf{R}) \left[\frac{F_L(R)}{R^L}\right],
 * \f]
 * where \f$F_L^S(R) = \frac{2}{\pi}\int_0^\infty k^2 \tilde{R}_1(k)\tilde{R}_2(k) j_L(kR)\,dk\f$
 * and \f$F_L^T(R) = \frac{1}{\pi}\int_0^\infty k^4 \tilde{R}_1(k)\tilde{R}_2(k) j_L(kR)\,dk\f$.
 *
 * @par Algorithm
 * Computes Hankel transforms \f$\tilde{R}(k)\f$ directly on each orbital's logarithmic radial mesh
 * over a stretched logarithmic \f$k\f$-grid up to \f$k_{\max} = \max(200, 25 Z_{\max})\f$ so steep
 * all-electron \f$1s\f$ core orbitals retain full kinetic accuracy. Precomputes \f$F_L(R)/R^L\f$
 * natural cubic splines on \f$[0, r_{c1} + r_{c2}]\f$ and evaluates all sparse CSR matrix elements
 * and Cartesian derivatives \f$\partial S/\partial\mathbf{R}\f$, \f$\partial
 * T/\partial\mathbf{R}\f$ in parallel using Kokkos.
 *
 * @par Invariants
 * - Hermiticity: \f$S_{\mu\nu}(\mathbf{T}) = S_{\nu\mu}(-\mathbf{T})\f$ and
 *   \f$T_{\mu\nu}(\mathbf{T}) = T_{\nu\mu}(-\mathbf{T})\f$.
 * - Exact basis-matched parity against PySCF (\c int1e_ovlp / \c int1e_kin) to \f$\le 10^{-8}\f$.
 * - Analytical pair derivatives match 4th-order finite differences to \f$\le 10^{-9}\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c matel.F90, \c kinefsm.F, and \c jsiesta \c cpp/src/two_center.cpp with
 * all-electron logarithmic-\f$k\f$ Hankel quadrature.
 */

#pragma once

#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <array>
#include <vector>

namespace siesta_kokkos::integrals {

/**
 * @brief Extended two-center integral result including analytical Cartesian pair derivatives.
 *
 * @par Theory
 * Holds sparse overlap \f$S\f$, kinetic \f$T_{\text{nonrel}}\f$, and derivatives
 * \f$\partial S / \partial \mathbf{R}\f$, \f$\partial T / \partial \mathbf{R}\f$ where
 * \f$\mathbf{R} = \mathbf{r}_\nu + \mathbf{T} - \mathbf{r}_\mu\f$.
 *
 * @par Algorithm
 * Returned by \c TwoCenterEngine::evaluate_with_derivatives().
 *
 * @par Invariants
 * - \c d_overlap and \c d_kinetic have length \c pattern.nnz, or are empty when derivatives were
 *   not requested (\c TwoCenterEngine::evaluate_matrices).
 *
 * @par SIESTA/AE Mapping
 * Provides Pulay derivative inputs for \c observables/forces_stress.
 */
struct TwoCenterDerivativeResult {
    /// Sparse overlap values (length \c nnz).
    std::vector<double> overlap;
    /// Sparse non-relativistic kinetic values (length \c nnz).
    std::vector<double> kinetic;
    /// Cartesian overlap derivatives \f$\partial S_{\mu\nu} / \partial \mathbf{R}\f$ (length \c
    /// nnz).
    std::vector<std::array<double, 3>> d_overlap;
    /// Cartesian kinetic derivatives \f$\partial T_{\mu\nu} / \partial \mathbf{R}\f$ (length \c
    /// nnz).
    std::vector<std::array<double, 3>> d_kinetic;
};

/**
 * @brief All-electron Fourier-Bessel two-center integral engine implementing \c
 * ITwoCenterIntegrals.
 *
 * @par Theory
 * Combines real Gaunt tensors with logarithmic-\f$k\f$ Hankel transforms and reduced radial
 * splines \f$F_L(R)/R^L\f$ to evaluate \f$S\f$, \f$T_{\text{nonrel}}\f$, and Cartesian gradients
 * without radial singularities at \f$R = 0\f$.
 *
 * @par Algorithm
 * Precomputes unique shell-pair radial tables once per species/basis configuration and evaluates
 * sparse CSR edges via \c Kokkos::parallel_for.
 *
 * @par Invariants
 * - Satisfies \c core::TwoCenterIntegrals concept at compile time.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jax_siesta.integrals.two_center and \c matel.F90.
 */
class TwoCenterEngine final : public core::ITwoCenterIntegrals {
public:
    /**
     * @brief Construct two-center engine from species radial tables and optional \f$k\f$-grid
     * override.
     *
     * @par Theory
     * Initializes the real Gaunt tensor and precomputes Hankel transforms for all unique radial
     * shells in \p species.
     *
     * @par Algorithm
     * Integrates \f$\tilde{R}(k) = \int_0^{r_c} r^2 R(r) j_l(kr)\,dr\f$ on each shell's logarithmic
     * mesh over a stretched logarithmic \f$k\f$-grid up to \p k_max.
     *
     * @param species List of species radial definitions.
     * @param k_max Maximum Fourier momentum in Bohr^-1 (0 selects automatic \f$\max(200, 25
     * Z_{\max})\f$).
     * @param n_k Number of quadrature points in \f$k\f$ (default 1024).
     *
     * @par Invariants
     * - All species must pass \c SpeciesData::validate().
     *
     * @par SIESTA/AE Mapping
     * Analogous to SIESTA \c matel_registry initialization.
     */
    explicit TwoCenterEngine(std::vector<core::SpeciesData> species, double k_max = 0.0,
                             int n_k = 1024);

    /// Evaluate sparse \f$S\f$ and \f$T_{\text{nonrel}}\f$ over \p pattern.
    [[nodiscard]] core::TwoCenterResult evaluate(const core::Structure& structure,
                                                 const core::BasisData& basis,
                                                 const core::SparsePattern& pattern,
                                                 const core::SCFConfig& config) const override;

    /**
     * @brief Evaluate sparse \f$S\f$, \f$T_{\text{nonrel}}\f$, and analytical derivatives
     * \f$\partial/\partial\mathbf{R}\f$.
     *
     * @par Theory
     * Applies product rule to \f$C_{LM}(\mathbf{R}) \cdot [F_L(R)/R^L]\f$:
     * \f$\nabla [C_{LM} g(R)] = g(R)\nabla C_{LM}(\mathbf{R}) + C_{LM}(\mathbf{R})
     * g'(R)\hat{\mathbf{R}}\f$.
     *
     * @par Algorithm
     * Evaluates all \c pattern.nnz sparse edges in parallel using \c Kokkos::parallel_for.
     *
     * @param structure Validated unit-cell \c Structure.
     * @param basis Validated \c BasisData.
     * @param pattern Validated \c SparsePattern.
     * @return \c TwoCenterDerivativeResult containing \f$S, T, \nabla S, \nabla T\f$.
     *
     * @par Invariants
     * - Derivatives match 4th-order central finite differences to \f$\le 10^{-9}\f$.
     *
     * @par SIESTA/AE Mapping
     * Replaces \c matel.F90 derivative mode and \c jsiesta \c jsiesta_eval_two_center_st.
     */
    [[nodiscard]] TwoCenterDerivativeResult
    evaluate_with_derivatives(const core::Structure& structure, const core::BasisData& basis,
                              const core::SparsePattern& pattern) const;

    /// \c evaluate_with_derivatives(), or with \p with_derivatives false the values alone: no
    /// solid-harmonic gradients or spline slopes, and \c d_overlap / \c d_kinetic left empty
    /// (energy-only runs; review S-6).
    [[nodiscard]] TwoCenterDerivativeResult evaluate_matrices(const core::Structure& structure,
                                                              const core::BasisData& basis,
                                                              const core::SparsePattern& pattern,
                                                              bool with_derivatives) const;

    /// Seconds spent in the geometry-independent setup (Hankel transforms of the shells, pair
    /// splines, one-centre integrals) by the last \c evaluate_matrices() call (review T-2).
    [[nodiscard]] double last_setup_seconds() const noexcept { return last_setup_s_; }

private:
    struct Impl;
    std::vector<core::SpeciesData> species_;
    double k_max_;
    int n_k_;
    mutable double last_setup_s_ = 0.0;
};

} // namespace siesta_kokkos::integrals
