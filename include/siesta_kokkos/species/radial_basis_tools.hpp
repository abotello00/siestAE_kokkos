/**
 * @file radial_basis_tools.hpp
 * @brief Radial-function operations shared by the all-electron basis and the pseudo-atom basis
 *        export (D-027): inner products, the cut-off taper and the split-norm zeta.
 *
 * @par Theory
 * Radial functions \f$R(r)\f$ on logarithmic grids \f$r_i = r_0 e^{ih}\f$ with the
 * \f$r^2 dr\f$ measure.
 *
 * @par Algorithm
 * Trapezoid quadrature in \f$x = \ln r\f$, smooth taper to the cut-off, SIESTA's split-norm
 * parabola for higher zetas.
 *
 * @par Invariants
 * - Every function takes and returns arrays of the length of \p r.
 *
 * @par SIESTA/AE Mapping
 * The normalisation, cut-off and \c PAO.SplitNorm steps of SIESTA's \c atom.F.
 */

#pragma once

#include <vector>

namespace siesta_kokkos::species {

/**
 * @brief Radial inner product \f$\int_0^\infty a(r)\, b(r)\, r^2\, dr\f$ on a logarithmic grid.
 *
 * @par Theory
 * With \f$r_i = r_0 e^{i h}\f$, \f$dr = r\, dx\f$, so the integrand in \f$x\f$ is \f$r^3 a b\f$.
 *
 * @par Algorithm
 * Trapezoid rule in \f$x\f$ (functions vanish at both ends).
 *
 * @par Invariants
 * - \p a and \p b have the length of \p r.
 *
 * @par SIESTA/AE Mapping
 * The \f$\int r^2 R_a R_b\f$ of SIESTA's \c atom.F normalisations.
 */
[[nodiscard]] double radial_inner_product(const std::vector<double>& r, double h,
                                          const std::vector<double>& a,
                                          const std::vector<double>& b);

/**
 * @brief \f$L^2\f$ norm \f$\sqrt{\int R^2 r^2 dr}\f$ of a radial function on a logarithmic grid.
 *
 * @par Theory
 * See \c radial_inner_product.
 *
 * @par Algorithm
 * \f$\sqrt{\max(0, \langle R, R\rangle)}\f$.
 *
 * @par Invariants
 * - Never negative.
 *
 * @par SIESTA/AE Mapping
 * PAO normalisation in SIESTA \c atom.F.
 */
[[nodiscard]] double radial_l2_norm(const std::vector<double>& r, double h,
                                    const std::vector<double>& rad);

/**
 * @brief Multiply \f$R(r)\f$ by a smooth taper that reaches zero at \p r_cut, then renormalise.
 *
 * @par Theory
 * A \f$C^3\f$ polynomial switch \f$s(t)^2\f$ between \p onset_ratio \f$r_c\f$ and \f$r_c\f$ removes
 * the kink of a confined orbital at \f$r_c\f$, so splines and Fourier tables stay smooth.
 *
 * @par Algorithm
 * \f$r_c\f$ snaps to the first grid node \f$\ge\f$ \p r_cut; values beyond are zeroed; the function
 * is renormalised to 1.
 *
 * @par Invariants
 * - \p rad has the length of \p r; it vanishes from the snapped \f$r_c\f$ on.
 *
 * @par SIESTA/AE Mapping
 * Replaces the hard \f$r_c\f$ of SIESTA PAOs (used by both the AE basis and its pseudo export).
 */
void apply_smooth_cutoff_taper(const std::vector<double>& r, double h, double r_cut,
                               double onset_ratio, std::vector<double>& rad);

/**
 * @brief SIESTA split-norm higher zeta: \f$R_{1\zeta}\f$ minus a parabola inside the split radius.
 *
 * @par Theory
 * The split radius \f$r_m\f$ is where the tail norm \f$\int_{r_m}^{\infty} R_{1\zeta}^2 r^2 dr\f$
 * falls to \p target_split_norm; inside it \f$r^l (a - b r^2)\f$ matches \f$R_{1\zeta}\f$ and its
 * slope at \f$r_m\f$, and the difference is the new zeta (zero beyond \f$r_m\f$).
 *
 * @par Algorithm
 * Backward tail-norm scan, parabola from value and centred difference at \f$r_m\f$, renormalised.
 *
 * @param r, h Logarithmic grid.
 * @param rad_1z First-zeta radial function \f$R_{1\zeta}(r)\f$.
 * @param l Angular momentum.
 * @param target_split_norm Tail norm at the split radius (0.15 for 2zeta).
 * @param out_rc_z Split radius \f$r_m\f$ (the new function's cut-off).
 * @return Normalised \f$R_{n\zeta}(r)\f$.
 *
 * @par Invariants
 * - The result vanishes for \f$r \ge r_m\f$.
 *
 * @par SIESTA/AE Mapping
 * SIESTA \c PAO.SplitNorm, but SIESTA's tail-norm criterion compares \f$\sqrt{\text{tail norm}}\f$
 * with the split norm (D-027): pass its square for SIESTA's split radius.
 */
[[nodiscard]] std::vector<double> split_parabola_zeta(const std::vector<double>& r, double h,
                                                      const std::vector<double>& rad_1z, int l,
                                                      double target_split_norm, double& out_rc_z);

} // namespace siesta_kokkos::species
