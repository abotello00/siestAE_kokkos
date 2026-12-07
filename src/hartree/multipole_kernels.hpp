/**
 * @file multipole_kernels.hpp
 * @brief Internal device-callable building blocks of the multipole Hartree point loops (C1/D1).
 *
 * The per-atom spline/multipole accumulation and the Gaussian multipole kernel are written once
 * here and used by both the host point loops (`multipole_hartree.cpp`, plain additions into
 * per-chunk accumulators) and the device point loops (`multipole_device.cpp`, atomic additions),
 * so the two backends evaluate the same arithmetic.
 */

#pragma once

#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/math_utils.hpp"

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace siesta_kokkos::hartree::detail {

/// Per-atom radial multipole splines on the uniform Mura-Knowles coordinate x (host storage).
struct FlatAtomSplines {
    int n_sp = 0;        ///< Spline nodes on x in [0, 1] (radial shells plus both ends).
    int n_lm = 0;        ///< Number of (l, m) channels, (l_hart + 1)^2.
    double dr = 1.0;     ///< Uniform spacing of the spline coordinate x.
    double inv_dr = 1.0; ///< 1 / dr.
    double dr2_6 = 0.0;  ///< dr^2 / 6 (cubic-spline evaluation).
    double r0 =
        0.0; ///< Innermost radial shell (Bohr); inside it the potential is taken from v_at_r0.
    double r_max = 0.0;    ///< Outermost radial shell (Bohr).
    double r_active = 0.0; ///< Radius beyond which the atom density vanishes and the exterior
                           ///< multipole form is exact (Bohr).
    double alpha = 5.0;    ///< Mura-Knowles scale, r = -alpha ln(1 - x^3) (Bohr).
    std::vector<double>
        y_flat; ///< Spline values of the radial potential columns, [i * n_lm + lm]. [i * n_lm + lm]
    std::vector<double> y2_flat; ///< Spline second derivatives, [i * n_lm + lm]. [i * n_lm + lm]
    std::vector<double> v_at_r0; ///< Radial potential at r0 per channel, [n_lm]. [n_lm]
    std::vector<double>
        t_out_0; ///< l = 0 spline value at x = 0, 4 pi int r rho_00 dr, per channel [n_lm]. [n_lm]
};

/// Reverse-mode accumulators of one atom's splines and multipoles (host storage).
struct FlatSplineAdjoint {
    std::vector<double> bar_y_flat;  ///< Adjoint of y_flat, [i * n_lm + lm]. [i * n_lm + lm]
    std::vector<double> bar_y2_flat; ///< Adjoint of y2_flat, [i * n_lm + lm]. [i * n_lm + lm]
    std::vector<double> bar_v_at_r0; ///< Adjoint of v_at_r0, [n_lm]. [n_lm]
    std::vector<double> bar_q_lm;    ///< Adjoint of the exterior multipoles q_lm, [n_lm]. [n_lm]
};

/// Non-owning view of one atom's spline tables, valid on the memory space the pointers live in.
struct SplineRef {
    int n_sp = 0;        ///< Spline nodes on x in [0, 1] (radial shells plus both ends).
    int n_lm = 0;        ///< Number of (l, m) channels, (l_hart + 1)^2.
    double dr = 1.0;     ///< Uniform spacing of the spline coordinate x.
    double inv_dr = 1.0; ///< 1 / dr.
    double dr2_6 = 0.0;  ///< dr^2 / 6 (cubic-spline evaluation).
    double r0 =
        0.0; ///< Innermost radial shell (Bohr); inside it the potential is taken from v_at_r0.
    double r_active = 0.0;      ///< Radius beyond which the atom density vanishes and the exterior
                                ///< multipole form is exact (Bohr).
    double alpha = 5.0;         ///< Mura-Knowles scale, r = -alpha ln(1 - x^3) (Bohr).
    const double* y = nullptr;  ///< Spline values (FlatAtomSplines::y_flat).
    const double* y2 = nullptr; ///< Spline second derivatives (FlatAtomSplines::y2_flat).
    const double* v_at_r0 = nullptr; ///< Radial potential at r0 (FlatAtomSplines::v_at_r0).
};

/// Non-owning view of one atom's adjoint accumulators.
struct AdjRef {
    double* bar_y = nullptr;       ///< Adjoint of the spline values.
    double* bar_y2 = nullptr;      ///< Adjoint of the second derivatives.
    double* bar_v_at_r0 = nullptr; ///< Adjoint of v_at_r0.
    double* bar_q = nullptr;       ///< Adjoint of the exterior multipoles.
};

/// Plain accumulation (host point loops: one accumulator set per chunk).
struct PlainAdd {
    /// *p += v.
    KOKKOS_INLINE_FUNCTION static void add(double* p, double v) { *p += v; }
};

/// Atomic accumulation (device point loops: one accumulator set shared by all points).
struct AtomicAdd {
    /// Kokkos::atomic_add(p, v).
    KOKKOS_INLINE_FUNCTION static void add(double* p, double v) { Kokkos::atomic_add(p, v); }
};

/// View of an atom's host spline tables.
inline SplineRef make_spline_ref(const FlatAtomSplines& asp) {
    return SplineRef{asp.n_sp,           asp.n_lm,          asp.dr,
                     asp.inv_dr,         asp.dr2_6,         asp.r0,
                     asp.r_active,       asp.alpha,         asp.y_flat.data(),
                     asp.y2_flat.data(), asp.v_at_r0.data()};
}

/// View of an atom's host adjoint accumulators.
inline AdjRef make_adj_ref(FlatSplineAdjoint& adj) {
    return AdjRef{adj.bar_y_flat.data(), adj.bar_y2_flat.data(), adj.bar_v_at_r0.data(),
                  adj.bar_q_lm.data()};
}

/**
 * Regularised lower incomplete gamma ratio gamma_reg(l + 1/2, eta^2 r^2) / r^{l+1} for
 * l = 0..l_max (Taylor series for eta r < 0.8, erf plus upward recurrence beyond).
 */
KOKKOS_INLINE_FUNCTION void gaussian_multipole_gamma(int l_max, double eta, double r, double* out) {
    const double y = eta * r;
    if (y < 0.8) {
        const double y2 = y * y;
        double gamma_l32 = 0.5 * Kokkos::sqrt(core::kPi); // Gamma(3/2)
        double eta_pow = eta;
        double r_pow = 1.0;
        for (int l = 0; l <= l_max; ++l) {
            const double s = static_cast<double>(l) + 0.5;
            double coeff = 1.0;
            double sum = 1.0 / s;
            for (int k = 1; k <= 14; ++k) {
                coeff *= (-y2) / static_cast<double>(k);
                sum += coeff / (s + static_cast<double>(k));
            }
            const double exp_pref = s / gamma_l32; // 1 / Gamma(l + 1/2)
            out[l] = eta_pow * r_pow * exp_pref * sum;
            gamma_l32 *= (static_cast<double>(l) + 1.5);
            eta_pow *= (eta * eta);
            r_pow *= r;
        }
        return;
    }

    const double y2 = y * y;
    const double exp_y2 = Kokkos::exp(-y2);
    double g_reg = Kokkos::erf(y); // gamma_reg(1/2, y^2)
    double gamma_s = Kokkos::sqrt(core::kPi);
    double x_s = y; // x^(1/2) = y
    double inv_r_lp1 = 1.0 / r;

    out[0] = g_reg * inv_r_lp1;
    for (int l = 0; l < l_max; ++l) {
        const double s = static_cast<double>(l) + 0.5;
        gamma_s *= s; // Gamma(l + 3/2)
        g_reg = g_reg - (x_s * exp_y2) / gamma_s;
        x_s *= y2;
        inv_r_lp1 /= r;
        out[l + 1] = g_reg * inv_r_lp1;
    }
}

/**
 * Potential of one atom's residual multipole density at a point (relative position dx, dy, dz,
 * distance r), with optional Gaussian Ewald screening, gradient and reverse-mode accumulation.
 *
 * Three regions: outside r_active the exterior multipoles q_lm; inside r0 the l = 0 spline value
 * and the r^l continuation of v_at_r0; in between the cubic spline in x = (1 - e^{-r/alpha})^{1/3}.
 * `Add` decides how adjoint contributions reach the accumulators (plain or atomic).
 */
template <bool HasGauss, bool NeedDeriv, bool HasAdj, class Add>
KOKKOS_INLINE_FUNCTION double
accum_atom_dv(const SplineRef& asp, const double* q_atom, int l_hart, double r, double dx,
              double dy, double dz, double a_p, const double* c_buf, const double* dc_buf,
              const double* gam_buf, const double* dhl_over_r, const AdjRef& acc, double& grad_dx,
              double& grad_dy, double& grad_dz) {
    const int n_lm = asp.n_lm;
    double vh_sum = 0.0;
    constexpr double kY00 = 2.82094791773878140e-01; // 1 / sqrt(4 * pi)

    if (r >= asp.r_active && r > 1.0e-12) {
        const double inv_r = 1.0 / r;
        const double inv_r2 = inv_r * inv_r;
        double r_pow_inv = 1.0;
        for (int l = 0; l <= l_hart; ++l) {
            const double pref = (4.0 * core::kPi) / static_cast<double>(2 * l + 1);
            const double inv_r_lp1 = r_pow_inv * inv_r;
            const double gam_l = HasGauss ? gam_buf[l] : 0.0;
            const double g_pref = pref * gam_l;
            const double h_g = HasGauss ? (gam_l * r_pow_inv) : 0.0;
            const double dh_g = (NeedDeriv && HasGauss) ? dhl_over_r[l] : 0.0;
            const double num_fac = pref * inv_r_lp1;
            const double diff_fac = num_fac - g_pref;
            const double h_fac = num_fac * r_pow_inv;
            const double dh_fac = -static_cast<double>(2 * l + 1) * h_fac * inv_r2;

            for (int m = -l; m <= l; ++m) {
                const auto idx = static_cast<std::size_t>(l * l + (m + l));
                const double clm = c_buf[idx];
                const double ylm = clm * r_pow_inv;
                const double qv = q_atom[idx];
                const double dv = diff_fac * qv;
                vh_sum += dv * ylm;
                if constexpr (HasAdj) {
                    Add::add(&acc.bar_q[idx], (a_p * ylm) * diff_fac);
                }
                if constexpr (NeedDeriv) {
                    const double h_eff = (h_fac - pref * h_g) * qv;
                    const double dh_eff = (dh_fac - pref * dh_g) * qv;
                    const double dh_c = dh_eff * clm;
                    grad_dx += h_eff * dc_buf[3 * idx + 0] + dh_c * dx;
                    grad_dy += h_eff * dc_buf[3 * idx + 1] + dh_c * dy;
                    grad_dz += h_eff * dc_buf[3 * idx + 2] + dh_c * dz;
                }
            }
            r_pow_inv *= inv_r;
        }
        return vh_sum;
    }

    const double exp_ra = Kokkos::exp(-r / asp.alpha);
    const double one_m = 1.0 - exp_ra;
    const double x = Kokkos::cbrt((0.0 < one_m) ? one_m : 0.0);
    const double pos = ((0.0 < x) ? x : 0.0) * asp.inv_dr;
    const int klo = static_cast<int>(pos);
    const bool in_sp = (x < 1.0) && (klo < asp.n_sp - 1);
    const std::size_t i0 = in_sp ? static_cast<std::size_t>(klo) : 0;
    const std::size_t i1 = i0 + 1;
    const double b = pos - static_cast<double>(klo);
    const double a = 1.0 - b;
    const double ca = (a * a * a - a) * asp.dr2_6;
    const double cb = (b * b * b - b) * asp.dr2_6;
    const double da_c = -(3.0 * a * a - 1.0) * (asp.dr / 6.0);
    const double db_c = (3.0 * b * b - 1.0) * (asp.dr / 6.0);
    const double dx_dr =
        (NeedDeriv && r > 1.0e-12 && x > 1.0e-12) ? (exp_ra / (3.0 * asp.alpha * x * x)) : 0.0;

    const auto n_lm_u = static_cast<std::size_t>(n_lm);
    const double* y0 = asp.y + i0 * n_lm_u;
    const double* y1 = asp.y + i1 * n_lm_u;
    const double* y20 = asp.y2 + i0 * n_lm_u;
    const double* y21 = asp.y2 + i1 * n_lm_u;
    double* by0 = nullptr;
    double* by1 = nullptr;
    double* by20 = nullptr;
    double* by21 = nullptr;
    if constexpr (HasAdj) {
        if (in_sp) {
            by0 = acc.bar_y + i0 * n_lm_u;
            by1 = acc.bar_y + i1 * n_lm_u;
            by20 = acc.bar_y2 + i0 * n_lm_u;
            by21 = acc.bar_y2 + i1 * n_lm_u;
        }
    }

    if (r <= asp.r0) {
        const double inv_r = (r > 1.0e-12) ? (1.0 / r) : 0.0;
        const double r_ratio = r / asp.r0;
        const double inv_r0 = 1.0 / asp.r0;
        double r_pow_inv = 1.0;
        double ratio_l = 1.0;
        double r0_inv_l = 1.0;

        for (int l = 0; l <= l_hart; ++l) {
            const double pref = (4.0 * core::kPi) / static_cast<double>(2 * l + 1);
            const double gam_l = HasGauss ? gam_buf[l] : 0.0;
            const double g_pref = pref * gam_l;
            const double h_g = HasGauss ? (gam_l * r_pow_inv) : 0.0;
            const double dh_g = (NeedDeriv && HasGauss) ? dhl_over_r[l] : 0.0;

            for (int m = -l; m <= l; ++m) {
                const auto idx = static_cast<std::size_t>(l * l + (m + l));
                const double clm = c_buf[idx];
                const double ylm = (r > 1.0e-12) ? (clm * r_pow_inv) : ((l == 0) ? kY00 : 0.0);
                double dv_num = 0.0;
                double h_num = 0.0;
                double dh_num = 0.0;
                if (l == 0) {
                    dv_num = in_sp ? (a * y0[0] + b * y1[0] + ca * y20[0] + cb * y21[0]) : 0.0;
                    if constexpr (HasAdj) {
                        const double w_lm = a_p * ylm;
                        if (in_sp) {
                            Add::add(&by0[0], w_lm * a);
                            Add::add(&by1[0], w_lm * b);
                            Add::add(&by20[0], w_lm * ca);
                            Add::add(&by21[0], w_lm * cb);
                        }
                        if constexpr (HasGauss) {
                            Add::add(&acc.bar_q[0], -(w_lm * g_pref));
                        }
                    }
                    if constexpr (NeedDeriv) {
                        h_num = dv_num;
                        const double dv_dx =
                            in_sp ? ((y1[0] - y0[0]) * asp.inv_dr + da_c * y20[0] + db_c * y21[0])
                                  : 0.0;
                        dh_num = dv_dx * dx_dr * inv_r;
                    }
                } else {
                    dv_num = asp.v_at_r0[idx] * ratio_l;
                    if constexpr (HasAdj) {
                        const double w_lm = a_p * ylm;
                        Add::add(&acc.bar_v_at_r0[idx], w_lm * ratio_l);
                        if constexpr (HasGauss) {
                            Add::add(&acc.bar_q[idx], -(w_lm * g_pref));
                        }
                    }
                    if constexpr (NeedDeriv) {
                        h_num = asp.v_at_r0[idx] * r0_inv_l;
                        dh_num = 0.0;
                    }
                }
                const double dv = dv_num - (HasGauss ? (g_pref * q_atom[idx]) : 0.0);
                vh_sum += dv * ylm;
                if constexpr (NeedDeriv) {
                    const double h_eff = HasGauss ? (h_num - pref * q_atom[idx] * h_g) : h_num;
                    const double dh_eff = HasGauss ? (dh_num - pref * q_atom[idx] * dh_g) : dh_num;
                    const double dh_c = dh_eff * clm;
                    grad_dx += h_eff * dc_buf[3 * idx + 0] + dh_c * dx;
                    grad_dy += h_eff * dc_buf[3 * idx + 1] + dh_c * dy;
                    grad_dz += h_eff * dc_buf[3 * idx + 2] + dh_c * dz;
                }
            }
            if (r > 1.0e-12) {
                r_pow_inv *= inv_r;
            }
            ratio_l *= r_ratio;
            r0_inv_l *= inv_r0;
        }
        return vh_sum;
    }

    const double inv_r = 1.0 / r;
    double r_pow_inv = 1.0;
    for (int l = 0; l <= l_hart; ++l) {
        const double pref = (4.0 * core::kPi) / static_cast<double>(2 * l + 1);
        const double gam_l = HasGauss ? gam_buf[l] : 0.0;
        const double g_pref = pref * gam_l;
        const double h_g = HasGauss ? (gam_l * r_pow_inv) : 0.0;
        const double dh_g = (NeedDeriv && HasGauss) ? dhl_over_r[l] : 0.0;

        for (int m = -l; m <= l; ++m) {
            const auto idx = static_cast<std::size_t>(l * l + (m + l));
            const double clm = c_buf[idx];
            const double ylm = clm * r_pow_inv;
            const double dv_num =
                in_sp ? (a * y0[idx] + b * y1[idx] + ca * y20[idx] + cb * y21[idx]) : 0.0;
            if constexpr (HasAdj) {
                const double w_lm = a_p * ylm;
                if (in_sp) {
                    Add::add(&by0[idx], w_lm * a);
                    Add::add(&by1[idx], w_lm * b);
                    Add::add(&by20[idx], w_lm * ca);
                    Add::add(&by21[idx], w_lm * cb);
                }
                if constexpr (HasGauss) {
                    Add::add(&acc.bar_q[idx], -(w_lm * g_pref));
                }
            }
            const double dv = dv_num - (HasGauss ? (g_pref * q_atom[idx]) : 0.0);
            vh_sum += dv * ylm;
            if constexpr (NeedDeriv) {
                const double dv_dx =
                    in_sp ? ((y1[idx] - y0[idx]) * asp.inv_dr + da_c * y20[idx] + db_c * y21[idx])
                          : 0.0;
                const double ddv_dr = dv_dx * dx_dr;
                const double dh_num =
                    (ddv_dr - static_cast<double>(l) * dv_num * inv_r) * r_pow_inv * inv_r;
                const double h_num = dv_num * r_pow_inv;
                const double h_eff = HasGauss ? (h_num - pref * q_atom[idx] * h_g) : h_num;
                const double dh_eff = HasGauss ? (dh_num - pref * q_atom[idx] * dh_g) : dh_num;
                const double dh_c = dh_eff * clm;
                grad_dx += h_eff * dc_buf[3 * idx + 0] + dh_c * dx;
                grad_dy += h_eff * dc_buf[3 * idx + 1] + dh_c * dy;
                grad_dz += h_eff * dc_buf[3 * idx + 2] + dh_c * dz;
            }
        }
        r_pow_inv *= inv_r;
    }
    return vh_sum;
}

/**
 * gaussian_multipole_gamma plus d(h_l)/dr / r with h_l = gamma_l / r^l, l = 0..l_max (Taylor
 * series for eta r < 0.8, erf and upward recurrence beyond); transcription of the host routine.
 */
KOKKOS_INLINE_FUNCTION void gaussian_multipole_gamma_and_deriv(int l_max, double eta, double r,
                                                               double* gam_out,
                                                               double* d_hl_dr_over_r_out) {
    const double y = eta * r;
    if (y < 0.8) {
        const double y2 = y * y;
        const double eta2 = eta * eta;
        double gamma_l32 = 0.5 * Kokkos::sqrt(core::kPi); // Gamma(3/2)
        double eta_pow = eta;
        double r_pow = 1.0;
        for (int l = 0; l <= l_max; ++l) {
            const double s = static_cast<double>(l) + 0.5;
            double coeff = 1.0;
            double sum_h = 1.0 / s;
            for (int k = 1; k <= 14; ++k) {
                coeff *= (-y2) / static_cast<double>(k);
                sum_h += coeff / (s + static_cast<double>(k));
            }
            double coeff_d = -2.0;
            double sum_dh = coeff_d / (s + 1.0);
            for (int m = 1; m <= 13; ++m) {
                coeff_d *= (-y2) / static_cast<double>(m);
                sum_dh += coeff_d / (s + 1.0 + static_cast<double>(m));
            }
            const double exp_pref = s / gamma_l32; // 1 / Gamma(l + 1/2)
            gam_out[l] = eta_pow * r_pow * exp_pref * sum_h;
            d_hl_dr_over_r_out[l] = eta_pow * eta2 * exp_pref * sum_dh;
            gamma_l32 *= (static_cast<double>(l) + 1.5);
            eta_pow *= eta2;
            r_pow *= r;
        }
        return;
    }

    const double y2 = y * y;
    const double eta2 = eta * eta;
    const double exp_y2 = Kokkos::exp(-y2);
    double g_reg = Kokkos::erf(y);
    double gamma_s = Kokkos::sqrt(core::kPi); // Gamma(l + 1/2)
    double x_s = y;
    double inv_r_lp1 = 1.0 / r;
    double inv_r_l = 1.0;
    const double inv_r2 = 1.0 / (r * r);
    double eta_pow = eta;

    for (int l = 0; l <= l_max; ++l) {
        const double gl = g_reg * inv_r_lp1;
        const double hl = gl * inv_r_l;
        gam_out[l] = gl;
        d_hl_dr_over_r_out[l] = -static_cast<double>(2 * l + 1) * hl * inv_r2 +
                                (2.0 * eta_pow * exp_y2 / gamma_s) * inv_r2;
        if (l < l_max) {
            const double s = static_cast<double>(l) + 0.5;
            gamma_s *= s;
            g_reg -= (x_s * exp_y2) / gamma_s;
            x_s *= y2;
            inv_r_lp1 /= r;
            inv_r_l /= r;
            eta_pow *= eta2;
        }
    }
}

/**
 * Streams the orthonormal real solid harmonics C_lm(x, y, z) for l <= L to `visit(l, idx, c)`,
 * idx = l^2 + (m + l), without storing them: m outer (sectoral recurrence), l inner (three-term
 * recurrence), keeping only the current and previous values. The recurrences and their operation
 * order are those of core::real_solid_harmonics_and_grad, so every C_lm is bit-identical to it;
 * only the visiting order differs. With a compile-time `LC` >= 0 the loops unroll and the
 * normalisation constants fold (no local-memory tables on GPUs); `LC` = -1 uses the runtime `l_rt`.
 */
template <int LC, class Visit>
KOKKOS_FORCEINLINE_FUNCTION void stream_solid_harmonics(int l_rt, double x, double y, double z,
                                                        Visit&& visit) {
    const int L = (LC >= 0) ? LC : l_rt;
    const double r2 = x * x + y * y + z * z;
    double a_mm = 1.0;
    double b_mm = 0.0;
    for (int m = 0; m <= L; ++m) {
        if (m > 0) {
            const double f = static_cast<double>(2 * (m - 1) + 1);
            const double an = f * (x * a_mm - y * b_mm);
            const double bn = f * (x * b_mm + y * a_mm);
            a_mm = an;
            b_mm = bn;
        }
        double a_prev = 0.0;
        double b_prev = 0.0;
        double a_cur = a_mm;
        double b_cur = b_mm;
        for (int l = m; l <= L; ++l) {
            if (l == m + 1) {
                const double f = static_cast<double>(2 * m + 1);
                a_prev = a_cur;
                b_prev = b_cur;
                a_cur = f * z * a_prev;
                b_cur = f * z * b_prev;
            } else if (l > m + 1) {
                const int lp = l - 1;
                const double inv_denom = 1.0 / static_cast<double>(lp + 1 - m);
                const double c1 = static_cast<double>(2 * lp + 1) * inv_denom;
                const double c2 = static_cast<double>(lp + m) * inv_denom;
                const double an = c1 * z * a_cur - c2 * r2 * a_prev;
                const double bn = c1 * z * b_cur - c2 * r2 * b_prev;
                a_prev = a_cur;
                b_prev = b_cur;
                a_cur = an;
                b_cur = bn;
            }
            const double norm = core::detail::solid_harmonic_norm(l, m);
            visit(l, l * l + l + m, norm * a_cur);
            if (m > 0) {
                visit(l, l * l + l - m, norm * b_cur);
            }
        }
    }
}

/**
 * Streamed form of accum_atom_dv (no gradient) for the device point loop: the same three regions
 * and the same per-(l, m) arithmetic, with the harmonics from stream_solid_harmonics and the
 * per-l radial factors in registers (compile-time `LC`), so nothing goes through local memory.
 * Results equal accum_atom_dv up to the summation order of the returned potential.
 */
template <int LC, bool HasGauss, bool HasAdj, class Add>
KOKKOS_INLINE_FUNCTION double
accum_atom_stream(const SplineRef& asp, const double* q_atom, int l_rt, double eta, double r,
                  double dx, double dy, double dz, double a_p, const AdjRef& acc) {
    constexpr int kL = core::kMaxHarmonicL + 1;
    constexpr double kY00 = 2.82094791773878140e-01; // 1 / sqrt(4 * pi)
    const int L = (LC >= 0) ? LC : l_rt;
    const int n_lm = asp.n_lm;
    double gam[kL];
    if constexpr (HasGauss) {
        gaussian_multipole_gamma(L, eta, r, gam);
    }
    double vh_sum = 0.0;

    if (r >= asp.r_active && r > 1.0e-12) {
        const double inv_r = 1.0 / r;
        double rp[kL];
        double diff[kL];
        double r_pow_inv = 1.0;
        for (int l = 0; l <= L; ++l) {
            const double pref = (4.0 * core::kPi) / static_cast<double>(2 * l + 1);
            const double inv_r_lp1 = r_pow_inv * inv_r;
            const double g_pref = pref * (HasGauss ? gam[l] : 0.0);
            rp[l] = r_pow_inv;
            diff[l] = pref * inv_r_lp1 - g_pref;
            r_pow_inv *= inv_r;
        }
        stream_solid_harmonics<LC>(L, dx, dy, dz, [&](int l, int idx, double clm) {
            const double ylm = clm * rp[l];
            vh_sum += (diff[l] * q_atom[idx]) * ylm;
            if constexpr (HasAdj) {
                Add::add(&acc.bar_q[idx], (a_p * ylm) * diff[l]);
            }
        });
        return vh_sum;
    }

    const double exp_ra = Kokkos::exp(-r / asp.alpha);
    const double one_m = 1.0 - exp_ra;
    const double x = Kokkos::cbrt((0.0 < one_m) ? one_m : 0.0);
    const double pos = ((0.0 < x) ? x : 0.0) * asp.inv_dr;
    const int klo = static_cast<int>(pos);
    const bool in_sp = (x < 1.0) && (klo < asp.n_sp - 1);
    const std::size_t i0 = in_sp ? static_cast<std::size_t>(klo) : 0;
    const std::size_t i1 = i0 + 1;
    const double b = pos - static_cast<double>(klo);
    const double a = 1.0 - b;
    const double ca = (a * a * a - a) * asp.dr2_6;
    const double cb = (b * b * b - b) * asp.dr2_6;
    const auto n_lm_u = static_cast<std::size_t>(n_lm);
    const double* y0 = asp.y + i0 * n_lm_u;
    const double* y1 = asp.y + i1 * n_lm_u;
    const double* y20 = asp.y2 + i0 * n_lm_u;
    const double* y21 = asp.y2 + i1 * n_lm_u;
    double* by0 = nullptr;
    double* by1 = nullptr;
    double* by20 = nullptr;
    double* by21 = nullptr;
    if constexpr (HasAdj) {
        if (in_sp) {
            by0 = acc.bar_y + i0 * n_lm_u;
            by1 = acc.bar_y + i1 * n_lm_u;
            by20 = acc.bar_y2 + i0 * n_lm_u;
            by21 = acc.bar_y2 + i1 * n_lm_u;
        }
    }
    double gp[kL];
    for (int l = 0; l <= L; ++l) {
        const double pref = (4.0 * core::kPi) / static_cast<double>(2 * l + 1);
        gp[l] = pref * (HasGauss ? gam[l] : 0.0);
    }

    if (r <= asp.r0) {
        const bool r_pos = r > 1.0e-12;
        const double inv_r = r_pos ? (1.0 / r) : 0.0;
        const double r_ratio = r / asp.r0;
        double rp[kL];
        double ratio[kL];
        double r_pow_inv = 1.0;
        double ratio_l = 1.0;
        for (int l = 0; l <= L; ++l) {
            rp[l] = r_pow_inv;
            ratio[l] = ratio_l;
            if (r_pos) {
                r_pow_inv *= inv_r;
            }
            ratio_l *= r_ratio;
        }
        stream_solid_harmonics<LC>(L, dx, dy, dz, [&](int l, int idx, double clm) {
            const double ylm = r_pos ? (clm * rp[l]) : ((l == 0) ? kY00 : 0.0);
            double dv_num = 0.0;
            if (l == 0) {
                dv_num = in_sp ? (a * y0[0] + b * y1[0] + ca * y20[0] + cb * y21[0]) : 0.0;
                if constexpr (HasAdj) {
                    const double w_lm = a_p * ylm;
                    if (in_sp) {
                        Add::add(&by0[0], w_lm * a);
                        Add::add(&by1[0], w_lm * b);
                        Add::add(&by20[0], w_lm * ca);
                        Add::add(&by21[0], w_lm * cb);
                    }
                    if constexpr (HasGauss) {
                        Add::add(&acc.bar_q[0], -(w_lm * gp[0]));
                    }
                }
            } else {
                dv_num = asp.v_at_r0[idx] * ratio[l];
                if constexpr (HasAdj) {
                    const double w_lm = a_p * ylm;
                    Add::add(&acc.bar_v_at_r0[idx], w_lm * ratio[l]);
                    if constexpr (HasGauss) {
                        Add::add(&acc.bar_q[idx], -(w_lm * gp[l]));
                    }
                }
            }
            const double dv = dv_num - (HasGauss ? (gp[l] * q_atom[idx]) : 0.0);
            vh_sum += dv * ylm;
        });
        return vh_sum;
    }

    const double inv_r = 1.0 / r;
    double rp[kL];
    double r_pow_inv = 1.0;
    for (int l = 0; l <= L; ++l) {
        rp[l] = r_pow_inv;
        r_pow_inv *= inv_r;
    }
    stream_solid_harmonics<LC>(L, dx, dy, dz, [&](int l, int idx, double clm) {
        const double ylm = clm * rp[l];
        const double dv_num =
            in_sp ? (a * y0[idx] + b * y1[idx] + ca * y20[idx] + cb * y21[idx]) : 0.0;
        if constexpr (HasAdj) {
            const double w_lm = a_p * ylm;
            if (in_sp) {
                Add::add(&by0[idx], w_lm * a);
                Add::add(&by1[idx], w_lm * b);
                Add::add(&by20[idx], w_lm * ca);
                Add::add(&by21[idx], w_lm * cb);
            }
            if constexpr (HasGauss) {
                Add::add(&acc.bar_q[idx], -(w_lm * gp[l]));
            }
        }
        const double dv = dv_num - (HasGauss ? (gp[l] * q_atom[idx]) : 0.0);
        vh_sum += dv * ylm;
    });
    return vh_sum;
}

/**
 * stream_solid_harmonics with Cartesian gradients: `visit(l, idx, c, dcx, dcy, dcz)`. Same
 * recurrences and operation order as core::real_solid_harmonics_and_grad with a gradient buffer,
 * so C_lm and its gradient are bit-identical to it.
 */
template <int LC, class Visit>
KOKKOS_FORCEINLINE_FUNCTION void stream_solid_harmonics_grad(int l_rt, double x, double y, double z,
                                                             Visit&& visit) {
    const int L = (LC >= 0) ? LC : l_rt;
    const double r2 = x * x + y * y + z * z;
    // Sectoral (m, m) values and gradients.
    double a_mm = 1.0, b_mm = 0.0;
    double dax_mm = 0.0, day_mm = 0.0, daz_mm = 0.0;
    double dbx_mm = 0.0, dby_mm = 0.0, dbz_mm = 0.0;
    for (int m = 0; m <= L; ++m) {
        if (m > 0) {
            const double f = static_cast<double>(2 * (m - 1) + 1);
            const double an = f * (x * a_mm - y * b_mm);
            const double bn = f * (x * b_mm + y * a_mm);
            const double daxn = f * (a_mm + x * dax_mm - y * dbx_mm);
            const double dayn = f * (x * day_mm - b_mm - y * dby_mm);
            const double dazn = f * (x * daz_mm - y * dbz_mm);
            const double dbxn = f * (b_mm + x * dbx_mm + y * dax_mm);
            const double dbyn = f * (x * dby_mm + a_mm + y * day_mm);
            const double dbzn = f * (x * dbz_mm + y * daz_mm);
            a_mm = an;
            b_mm = bn;
            dax_mm = daxn;
            day_mm = dayn;
            daz_mm = dazn;
            dbx_mm = dbxn;
            dby_mm = dbyn;
            dbz_mm = dbzn;
        }
        double ap = 0.0, bp = 0.0, daxp = 0.0, dayp = 0.0, dazp = 0.0, dbxp = 0.0, dbyp = 0.0,
               dbzp = 0.0;
        double ac = a_mm, bc = b_mm, daxc = dax_mm, dayc = day_mm, dazc = daz_mm, dbxc = dbx_mm,
               dbyc = dby_mm, dbzc = dbz_mm;
        for (int l = m; l <= L; ++l) {
            if (l == m + 1) {
                const double f = static_cast<double>(2 * m + 1);
                const double an = f * z * ac;
                const double bn = f * z * bc;
                const double daxn = f * z * daxc;
                const double dayn = f * z * dayc;
                const double dazn = f * (ac + z * dazc);
                const double dbxn = f * z * dbxc;
                const double dbyn = f * z * dbyc;
                const double dbzn = f * (bc + z * dbzc);
                ap = ac, bp = bc, daxp = daxc, dayp = dayc, dazp = dazc, dbxp = dbxc, dbyp = dbyc,
                dbzp = dbzc;
                ac = an, bc = bn, daxc = daxn, dayc = dayn, dazc = dazn, dbxc = dbxn, dbyc = dbyn,
                dbzc = dbzn;
            } else if (l > m + 1) {
                const int lp = l - 1;
                const double inv_denom = 1.0 / static_cast<double>(lp + 1 - m);
                const double c1 = static_cast<double>(2 * lp + 1) * inv_denom;
                const double c2 = static_cast<double>(lp + m) * inv_denom;
                const double an = c1 * z * ac - c2 * r2 * ap;
                const double bn = c1 * z * bc - c2 * r2 * bp;
                const double daxn = c1 * z * daxc - c2 * (2.0 * x * ap + r2 * daxp);
                const double dayn = c1 * z * dayc - c2 * (2.0 * y * ap + r2 * dayp);
                const double dazn = c1 * (ac + z * dazc) - c2 * (2.0 * z * ap + r2 * dazp);
                const double dbxn = c1 * z * dbxc - c2 * (2.0 * x * bp + r2 * dbxp);
                const double dbyn = c1 * z * dbyc - c2 * (2.0 * y * bp + r2 * dbyp);
                const double dbzn = c1 * (bc + z * dbzc) - c2 * (2.0 * z * bp + r2 * dbzp);
                ap = ac, bp = bc, daxp = daxc, dayp = dayc, dazp = dazc, dbxp = dbxc, dbyp = dbyc,
                dbzp = dbzc;
                ac = an, bc = bn, daxc = daxn, dayc = dayn, dazc = dazn, dbxc = dbxn, dbyc = dbyn,
                dbzc = dbzn;
            }
            const double norm = core::detail::solid_harmonic_norm(l, m);
            visit(l, l * l + l + m, norm * ac, norm * daxc, norm * dayc, norm * dazc);
            if (m > 0) {
                visit(l, l * l + l - m, norm * bc, norm * dbxc, norm * dbyc, norm * dbzc);
            }
        }
    }
}

/**
 * Streamed accum_atom_dv<HasGauss, NeedDeriv = true, HasAdj = true>: potential, spline/multipole
 * adjoints and the gradient of the pair potential with respect to the point-atom vector
 * (grad_*), for the device force loop. `gam` and `dhl` are gaussian_multipole_gamma_and_deriv
 * outputs (periodic) or unused (molecules).
 */
template <int LC, bool HasGauss, class Add>
KOKKOS_INLINE_FUNCTION double
accum_atom_stream_grad(const SplineRef& asp, const double* q_atom, int l_rt, double r, double dx,
                       double dy, double dz, double a_p, const double* gam, const double* dhl,
                       const AdjRef& acc, double& grad_dx, double& grad_dy, double& grad_dz) {
    constexpr int kL = core::kMaxHarmonicL + 1;
    constexpr double kY00 = 2.82094791773878140e-01; // 1 / sqrt(4 * pi)
    const int L = (LC >= 0) ? LC : l_rt;
    const int n_lm = asp.n_lm;
    double vh_sum = 0.0;

    if (r >= asp.r_active && r > 1.0e-12) {
        const double inv_r = 1.0 / r;
        const double inv_r2 = inv_r * inv_r;
        double rp[kL];
        double diff[kL];
        double hdiff[kL];
        double dhdiff[kL];
        double r_pow_inv = 1.0;
        for (int l = 0; l <= L; ++l) {
            const double pref = (4.0 * core::kPi) / static_cast<double>(2 * l + 1);
            const double inv_r_lp1 = r_pow_inv * inv_r;
            const double gam_l = HasGauss ? gam[l] : 0.0;
            const double g_pref = pref * gam_l;
            const double h_g = HasGauss ? (gam_l * r_pow_inv) : 0.0;
            const double dh_g = HasGauss ? dhl[l] : 0.0;
            const double num_fac = pref * inv_r_lp1;
            const double h_fac = num_fac * r_pow_inv;
            const double dh_fac = -static_cast<double>(2 * l + 1) * h_fac * inv_r2;
            rp[l] = r_pow_inv;
            diff[l] = num_fac - g_pref;
            hdiff[l] = h_fac - pref * h_g;
            dhdiff[l] = dh_fac - pref * dh_g;
            r_pow_inv *= inv_r;
        }
        stream_solid_harmonics_grad<LC>(
            L, dx, dy, dz, [&](int l, int idx, double clm, double dcx, double dcy, double dcz) {
                const double ylm = clm * rp[l];
                const double qv = q_atom[idx];
                vh_sum += (diff[l] * qv) * ylm;
                Add::add(&acc.bar_q[idx], (a_p * ylm) * diff[l]);
                const double h_eff = hdiff[l] * qv;
                const double dh_eff = dhdiff[l] * qv;
                const double dh_c = dh_eff * clm;
                grad_dx += h_eff * dcx + dh_c * dx;
                grad_dy += h_eff * dcy + dh_c * dy;
                grad_dz += h_eff * dcz + dh_c * dz;
            });
        return vh_sum;
    }

    const double exp_ra = Kokkos::exp(-r / asp.alpha);
    const double one_m = 1.0 - exp_ra;
    const double x = Kokkos::cbrt((0.0 < one_m) ? one_m : 0.0);
    const double pos = ((0.0 < x) ? x : 0.0) * asp.inv_dr;
    const int klo = static_cast<int>(pos);
    const bool in_sp = (x < 1.0) && (klo < asp.n_sp - 1);
    const std::size_t i0 = in_sp ? static_cast<std::size_t>(klo) : 0;
    const std::size_t i1 = i0 + 1;
    const double b = pos - static_cast<double>(klo);
    const double a = 1.0 - b;
    const double ca = (a * a * a - a) * asp.dr2_6;
    const double cb = (b * b * b - b) * asp.dr2_6;
    const double da_c = -(3.0 * a * a - 1.0) * (asp.dr / 6.0);
    const double db_c = (3.0 * b * b - 1.0) * (asp.dr / 6.0);
    const double dx_dr = (r > 1.0e-12 && x > 1.0e-12) ? (exp_ra / (3.0 * asp.alpha * x * x)) : 0.0;
    const auto n_lm_u = static_cast<std::size_t>(n_lm);
    const double* y0 = asp.y + i0 * n_lm_u;
    const double* y1 = asp.y + i1 * n_lm_u;
    const double* y20 = asp.y2 + i0 * n_lm_u;
    const double* y21 = asp.y2 + i1 * n_lm_u;
    double* by0 = nullptr;
    double* by1 = nullptr;
    double* by20 = nullptr;
    double* by21 = nullptr;
    if (in_sp) {
        by0 = acc.bar_y + i0 * n_lm_u;
        by1 = acc.bar_y + i1 * n_lm_u;
        by20 = acc.bar_y2 + i0 * n_lm_u;
        by21 = acc.bar_y2 + i1 * n_lm_u;
    }
    double gp[kL];
    double pr[kL];
    for (int l = 0; l <= L; ++l) {
        const double pref = (4.0 * core::kPi) / static_cast<double>(2 * l + 1);
        pr[l] = pref;
        gp[l] = pref * (HasGauss ? gam[l] : 0.0);
    }

    if (r <= asp.r0) {
        const bool r_pos = r > 1.0e-12;
        const double inv_r = r_pos ? (1.0 / r) : 0.0;
        const double r_ratio = r / asp.r0;
        const double inv_r0 = 1.0 / asp.r0;
        double rp[kL];
        double ratio[kL];
        double r0il[kL];
        double r_pow_inv = 1.0;
        double ratio_l = 1.0;
        double r0_inv_l = 1.0;
        for (int l = 0; l <= L; ++l) {
            rp[l] = r_pow_inv;
            ratio[l] = ratio_l;
            r0il[l] = r0_inv_l;
            if (r_pos) {
                r_pow_inv *= inv_r;
            }
            ratio_l *= r_ratio;
            r0_inv_l *= inv_r0;
        }
        stream_solid_harmonics_grad<LC>(
            L, dx, dy, dz, [&](int l, int idx, double clm, double dcx, double dcy, double dcz) {
                const double ylm = r_pos ? (clm * rp[l]) : ((l == 0) ? kY00 : 0.0);
                const double h_g = HasGauss ? (gam[l] * rp[l]) : 0.0;
                const double dh_g = HasGauss ? dhl[l] : 0.0;
                double dv_num = 0.0;
                double h_num = 0.0;
                double dh_num = 0.0;
                if (l == 0) {
                    dv_num = in_sp ? (a * y0[0] + b * y1[0] + ca * y20[0] + cb * y21[0]) : 0.0;
                    const double w_lm = a_p * ylm;
                    if (in_sp) {
                        Add::add(&by0[0], w_lm * a);
                        Add::add(&by1[0], w_lm * b);
                        Add::add(&by20[0], w_lm * ca);
                        Add::add(&by21[0], w_lm * cb);
                    }
                    if constexpr (HasGauss) {
                        Add::add(&acc.bar_q[0], -(w_lm * gp[0]));
                    }
                    h_num = dv_num;
                    const double dv_dx =
                        in_sp ? ((y1[0] - y0[0]) * asp.inv_dr + da_c * y20[0] + db_c * y21[0])
                              : 0.0;
                    dh_num = dv_dx * dx_dr * inv_r;
                } else {
                    dv_num = asp.v_at_r0[idx] * ratio[l];
                    const double w_lm = a_p * ylm;
                    Add::add(&acc.bar_v_at_r0[idx], w_lm * ratio[l]);
                    if constexpr (HasGauss) {
                        Add::add(&acc.bar_q[idx], -(w_lm * gp[l]));
                    }
                    h_num = asp.v_at_r0[idx] * r0il[l];
                    dh_num = 0.0;
                }
                const double dv = dv_num - (HasGauss ? (gp[l] * q_atom[idx]) : 0.0);
                vh_sum += dv * ylm;
                const double h_eff = HasGauss ? (h_num - pr[l] * q_atom[idx] * h_g) : h_num;
                const double dh_eff = HasGauss ? (dh_num - pr[l] * q_atom[idx] * dh_g) : dh_num;
                const double dh_c = dh_eff * clm;
                grad_dx += h_eff * dcx + dh_c * dx;
                grad_dy += h_eff * dcy + dh_c * dy;
                grad_dz += h_eff * dcz + dh_c * dz;
            });
        return vh_sum;
    }

    const double inv_r = 1.0 / r;
    double rp[kL];
    double r_pow_inv = 1.0;
    for (int l = 0; l <= L; ++l) {
        rp[l] = r_pow_inv;
        r_pow_inv *= inv_r;
    }
    stream_solid_harmonics_grad<LC>(
        L, dx, dy, dz, [&](int l, int idx, double clm, double dcx, double dcy, double dcz) {
            const double ylm = clm * rp[l];
            const double h_g = HasGauss ? (gam[l] * rp[l]) : 0.0;
            const double dh_g = HasGauss ? dhl[l] : 0.0;
            const double dv_num =
                in_sp ? (a * y0[idx] + b * y1[idx] + ca * y20[idx] + cb * y21[idx]) : 0.0;
            const double w_lm = a_p * ylm;
            if (in_sp) {
                Add::add(&by0[idx], w_lm * a);
                Add::add(&by1[idx], w_lm * b);
                Add::add(&by20[idx], w_lm * ca);
                Add::add(&by21[idx], w_lm * cb);
            }
            if constexpr (HasGauss) {
                Add::add(&acc.bar_q[idx], -(w_lm * gp[l]));
            }
            const double dv = dv_num - (HasGauss ? (gp[l] * q_atom[idx]) : 0.0);
            vh_sum += dv * ylm;
            const double dv_dx =
                in_sp ? ((y1[idx] - y0[idx]) * asp.inv_dr + da_c * y20[idx] + db_c * y21[idx])
                      : 0.0;
            const double ddv_dr = dv_dx * dx_dr;
            const double dh_num =
                (ddv_dr - static_cast<double>(l) * dv_num * inv_r) * rp[l] * inv_r;
            const double h_num = dv_num * rp[l];
            const double h_eff = HasGauss ? (h_num - pr[l] * q_atom[idx] * h_g) : h_num;
            const double dh_eff = HasGauss ? (dh_num - pr[l] * q_atom[idx] * dh_g) : dh_num;
            const double dh_c = dh_eff * clm;
            grad_dx += h_eff * dcx + dh_c * dx;
            grad_dy += h_eff * dcy + dh_c * dy;
            grad_dz += h_eff * dcz + dh_c * dz;
        });
    return vh_sum;
}

/// Inputs of the device point loop of MultipoleHartreeEngine::evaluate (host-side description).
struct DevicePointProblem {
    /// Grid point coordinates (Bohr), integration weights and residual density.
    const std::vector<std::array<double, 3>>* coords = nullptr;
    const std::vector<double>* weights = nullptr;   ///< Integration weights.
    const std::vector<double>* delta_rho = nullptr; ///< Residual density at the points.
    /// Per-atom splines and exterior multipoles.
    const std::vector<FlatAtomSplines>* splines = nullptr;
    const std::vector<std::vector<double>>* q_lm = nullptr; ///< Exterior multipoles per atom.
    int l_hart = 0;                                         ///< Maximum multipole order.
    /// Atom images entering the real-space sum (unit-cell atom index and position).
    std::vector<int> img_atom;
    std::vector<std::array<double, 3>> img_pos; ///< Image positions (Bohr).
    /// Real-space cut-off squared (molecules: no cut-off).
    double r_cut2 = 0.0;
    /// Periodic Ewald data: screening, direct/reciprocal cells (column vectors as in Structure),
    /// index bounds, half-space G terms (m1, m2 + m_max[1], m3 + m_max[2]; generated with m3
    /// innermost, so terms at fixed (m1, m2) are consecutive) and their envelope-weighted
    /// structure factors, and the G = 0 background shift.
    bool periodic = false;
    double eta = 0.0;                  ///< Ewald screening (1/Bohr).
    std::array<double, 9> cell{};      ///< Direct cell (Bohr).
    std::array<double, 9> rec_cell{};  ///< Reciprocal cell (1/Bohr).
    std::array<int, 3> m_max{0, 0, 0}; ///< Reciprocal index bounds.
    std::vector<int> g_m;              ///< G indices [3 * n_g].
    std::vector<double> g_s;           ///< Weighted structure factors [2 * n_g]: s_re, s_im.
    double v_bg = 0.0;                 ///< G = 0 background shift (Ha).
    /// Accumulate the reverse-mode adjoints (delta_vh_sym_grid).
    bool adjoint = false;
    /// Force/stress path only: owning atom of each grid point, unit-cell atom positions and the
    /// cell volume (raw virial is divided by it, as on the host).
    const std::vector<int>* owner = nullptr;
    std::vector<std::array<double, 3>> atom_pos; ///< Unit-cell atom positions (Bohr).
    double omega = 1.0;                          ///< Cell volume (Bohr^3).
};

/// Device outputs of the force/stress point loop (MultipoleHartreeEngine::evaluate_with_forces).
struct DeviceForceOut {
    /// Pair-geometry forces on the unit-cell atoms (owner and image terms).
    std::vector<std::array<double, 3>> f;
    /// Raw column-major virial [al + 3 * be] of the same terms.
    std::array<double, 9> raw_stress{};
    /// Periodic: owner-resolved sum_p a_p e^{iG.r_p}, interleaved re/im [2 * (g * n_atoms + a)].
    std::vector<double> w_atom;
    /// Periodic: sum_p a_p e^{iG.r_p} u_p,beta with u_p = r_p - R_owner, [2 * (g * 3 + beta)].
    std::vector<double> u_beta;
};

/**
 * Device point loop: delta V_H at every grid point; with `prob.adjoint`, also the spline and
 * multipole adjoints (added into `adj`) and, for periodic cells, the reciprocal-space adjoint
 * sums W_G = sum_p a_p e^{iG.r_p} (written to `w_tot`, interleaved re/im).
 * With `forces` (requires the adjoint and `prob.owner`/`atom_pos`), also the pair-geometry forces
 * and virial and, for periodic cells, the owner-resolved reciprocal sums of the force path.
 * Returns wall times in seconds: upload, point kernel, W_G kernels, download and accumulation.
 */
std::array<double, 4> dvh_points_device(const DevicePointProblem& prob,
                                        std::vector<double>& delta_vh,
                                        std::vector<FlatSplineAdjoint>* adj,
                                        std::vector<double>* w_tot,
                                        DeviceForceOut* forces = nullptr);

} // namespace siesta_kokkos::hartree::detail
