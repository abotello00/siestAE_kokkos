/**
 * @file descriptors.hpp
 * @brief Physics-informed SCF conditioning descriptors and cold-start hyperparameter recommender
 * (D-007).
 *
 * @par Theory
 * Estimates the physical conditioning of the Kohn-Sham fixed-point problem prior to SCF:
 * - Long-wavelength Coulomb condition number \f$\kappa_\varepsilon \sim 1 + (k_{\text{TF}}
 *   L_{\text{eff}} / 2\pi)^2\f$ driving \f$1/q^2\f$ charge sloshing in extended cells and metals,
 * - Open \f$d/f\f$-shell stiffness (\f$f_d + 1.5 f_f\f$) driving multipole/spin coupling,
 * - Periodic largest-gap vacuum fraction capturing surface dipole sloshing,
 * - Pauling electronegativity spread across species.
 *
 * @par Algorithm
 * Inspects geometry, basis angular momentum distribution, and valence electron count once before
 * SCF initialization to emit bounded mixing parameters (\f$w_{\text{base}} \in [0.020, 0.250]\f$,
 * \f$N_{\text{hist}} \in [4, 12]\f$).
 *
 * @par Invariants
 * - \c kappa_eps >= 1.0, \c 0.0 <= vacuum_fraction <= 0.95, \c 0.0 <= df_stiffness <= 1.5.
 * - \c 0.020 <= w_base <= 0.250 and \c 4 <= n_hist <= 12.
 *
 * @par SIESTA/AE Mapping
 * Native C++20 implementation of \c scf_params (\c jax_siesta.scf.descriptors).
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"

namespace siesta_kokkos::scf {

/**
 * @brief Physical conditioning descriptors for the Kohn-Sham SCF operator.
 *
 * @par Theory
 * Summarizes Coulomb sloshing scale, localized \f$d/f\f$ stiffness, vacuum share, electronegativity
 * variance, and spin multiplicity.
 *
 * @par Algorithm
 * Computed once per calculation by \c estimate_conditioning_descriptors().
 *
 * @par Invariants
 * - All numeric descriptors are finite and non-negative.
 *
 * @par SIESTA/AE Mapping
 * Mirrors \c jax_siesta.scf.descriptors.ConditioningDescriptors.
 */
struct ConditioningDescriptors {
    /// Estimated dielectric/Coulomb condition number \f$\kappa_\varepsilon \ge 1\f$.
    double kappa_eps = 1.0;
    /// Maximum lattice vector length \f$L_{\text{eff}}\f$ in Bohr.
    double l_eff_bohr = 10.0;
    /// Open-shell angular stiffness \f$f_d + 1.5 f_f\f$.
    double df_stiffness = 0.0;
    /// Estimated empty-space cell fraction in \f$[0, 0.95]\f$.
    double vacuum_fraction = 0.0;
    /// Variance of Pauling electronegativities across atoms.
    double en_variance = 0.0;
    /// True for non-3D-periodic molecules/slabs or cells with \c vacuum_fraction > 0.35.
    bool is_slab_or_molecule = false;
    /// Active spin multiplicity (`1`, `2`, `4`, `8`).
    int nspin = 1;
};

/**
 * @brief Cold-start SCF mixing hyperparameter recommendations.
 *
 * @par Theory
 * Selects stationary damping \f$w_{\text{base}}\f$, Krylov history \f$N_{\text{hist}}\f$,
 * scale-invariant Tikhonov regularization \f$\lambda\f$, Hamiltonian mixing, and decoupled spin
 * preconditioning.
 *
 * @par Algorithm
 * Mapped deterministically from \c ConditioningDescriptors by \c recommend_scf_defaults().
 *
 * @par Invariants
 * - \c w_base in `[0.020, 0.250]` and \c n_hist in `[4, 12]`.
 *
 * @par SIESTA/AE Mapping
 * Mirrors \c scf_params/recommender.py and \c jax_siesta.scf.descriptors.RecommendedSCFParams.
 */
struct RecommendedSCFParams {
    /// Recommended base linear mixing weight \f$w_{\text{base}} \in [0.020, 0.250]\f$.
    double w_base = 0.15;
    /// Recommended Krylov history depth \f$N_{\text{hist}} \in [4, 12]\f$.
    int n_hist = 6;
    /// Scale-invariant Tikhonov diagonal regularization \f$\lambda\f$.
    double tikhonov_reg = 1.0e-3;
    /// Recommended SCF mixing target (`Hamiltonian` default).
    core::MixingMode mixing_mode = core::MixingMode::Hamiltonian;
    /// Recommended spin channel preconditioning (`Decoupled` when `nspin > 1`).
    core::SpinMixingMode spin_mixing_mode = core::SpinMixingMode::Decoupled;
    /// Conditioning descriptors from which recommendations were derived.
    ConditioningDescriptors descriptors;
};

/**
 * @brief Estimate empty-space vacuum fraction along lattice directions from sorted fractional
 * gaps.
 *
 * @par Theory
 * Measures the largest empty fractional wrap-around gap per lattice axis minus two atomic
 * valence radii (\f$2 r_{\text{at}}\f$, \f$r_{\text{at}} = 3.0\f$ Bohr), giving `0.0` for
 * close-packed bulk crystals like diamond Si and high values for molecules/slabs.
 *
 * @par Algorithm
 * Transforms positions into fractional coordinates via \f$\mathbf{B}^T\mathbf{r}/(2\pi)\f$, wraps
 * into \f$[0, 1)\f$, and multiplies occupied axis fractions.
 *
 * @param structure Validated geometry.
 * @return Vacuum fraction in `[0.0, 0.95]`.
 *
 * @par Invariants
 * - Translation and atom-permutation invariant.
 *
 * @par SIESTA/AE Mapping
 * Direct C++20 port of \c estimate_vacuum_fraction in \c jsiesta (\c D-018 M2).
 */
[[nodiscard]] double estimate_vacuum_fraction(const core::Structure& structure);

/**
 * @brief Compute SCF conditioning descriptors from geometry, orbital basis, and spin config.
 *
 * @par Theory
 * Uses Thomas-Fermi wavevector \f$k_{\text{TF}} = (4 k_F/\pi)^{1/2}\f$ from active-volume density
 * and orbital angular momentum fractions.
 *
 * @par Algorithm
 * Computes cell norms, vacuum fraction, valence density estimate, and Pauling EN variance.
 *
 * @param structure Validated geometry.
 * @param basis Validated orbital basis metadata.
 * @param config Validated SCF configuration.
 * @param net_charge Optional net system charge (electrons added remove neutral valence count).
 * @return Populated \c ConditioningDescriptors.
 *
 * @par Invariants
 * - \c kappa_eps >= 1.0 and \c df_stiffness >= 0.0.
 *
 * @par SIESTA/AE Mapping
 * Implements \c scf_params/features.py.
 */
[[nodiscard]] ConditioningDescriptors
estimate_conditioning_descriptors(const core::Structure& structure, const core::BasisData& basis,
                                  const core::SCFConfig& config, double net_charge = 0.0);

/**
 * @brief Recommend safe cold-start SCF mixing parameters for \p structure, \p basis, \p config.
 *
 * @par Theory
 * Scales \f$w_{\text{base}}\f$ inversely with \f$\ln \kappa_\varepsilon\f$, \f$d/f\f$ stiffness,
 * electronegativity variance, and spin/SOC complexity.
 *
 * @par Algorithm
 * Calls \c estimate_conditioning_descriptors() and maps to clamped parameters.
 *
 * @param structure Validated geometry.
 * @param basis Validated orbital basis metadata.
 * @param config Validated SCF configuration.
 * @param net_charge Optional net charge in electrons.
 * @return Populated \c RecommendedSCFParams.
 *
 * @par Invariants
 * - \c 0.020 <= w_base <= 0.250 and \c 4 <= n_hist <= 12.
 *
 * @par SIESTA/AE Mapping
 * Implements \c scf_params/recommender.py policy.
 */
[[nodiscard]] RecommendedSCFParams recommend_scf_defaults(const core::Structure& structure,
                                                          const core::BasisData& basis,
                                                          const core::SCFConfig& config,
                                                          double net_charge = 0.0);

} // namespace siesta_kokkos::scf
