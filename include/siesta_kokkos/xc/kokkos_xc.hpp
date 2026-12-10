/**
 * @file kokkos_xc.hpp
 * @brief Device-native Kokkos LDA (PZ81, PW92, VWN5) and GGA (PBE, PBEsol) exchange-correlation
 * kernels.
 *
 * @par Theory
 * Evaluates semilocal exchange-correlation energy density \f$e_{\text{xc}}(n_\uparrow,
 * n_\downarrow,
 * \sigma_{\uparrow\uparrow}, \sigma_{\uparrow\downarrow}, \sigma_{\downarrow\downarrow}) =
 * n\,\varepsilon_{\text{xc}}\f$ and exact partial derivatives \f$v_{\rho,s} = \partial
 * e_{\text{xc}} /
 * \partial n_s\f$, \f$v_{\sigma,ss'} = \partial e_{\text{xc}} / \partial \sigma_{ss'}\f$.
 * Supports Slater exchange + PZ81, PW92, VWN5 (NIST SRD 141), PBE, and PBEsol.
 *
 * @par Algorithm
 * Uses templated forward-mode dual numbers (\c Dual<5>) inside \c KOKKOS_INLINE_FUNCTION
 * device kernels dispatched via \c Kokkos::parallel_for over device-resident \c Kokkos::View
 * buffers with zero host transfers inside the SCF loop (D-004). Density floors match Libxc
 * (\c 1e-15 for exchange/LDA, \c 1e-12 for PBE/PBEsol correlation, dropping points with \f$n \le
 * 10^{-14}\f$).
 *
 * @par Invariants
 * - Matches linked \c Libxc to \f$\le 10^{-14}\f$ relative error across all spin channels.
 * - Zero NaNs as \f$n \to 0\f$ or \f$\nabla n \to 0\f$.
 * - Zero host-device transfers inside \c eval_xc_kokkos().
 *
 * @par SIESTA/AE Mapping
 * Replaces \c libgridxc (\c ldaxc, \c ggaxc) and upgrades \c jsiesta \c xc_semilocal.hpp
 * with Kokkos execution-space portability and VWN5 support.
 */

#pragma once

#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace siesta_kokkos::xc {

/// @cond INTERNAL
namespace detail {

template <int N> struct Dual {
    double v = 0.0;
    double d[N]{};

    KOKKOS_INLINE_FUNCTION Dual() = default;
    KOKKOS_INLINE_FUNCTION explicit Dual(double val) : v(val) {}

    KOKKOS_INLINE_FUNCTION static Dual var(double val, int idx) {
        Dual r(val);
        r.d[idx] = 1.0;
        return r;
    }
};

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator+(const Dual<N>& a, const Dual<N>& b) {
    Dual<N> r(a.v + b.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = a.d[i] + b.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator+(const Dual<N>& a, double b) {
    Dual<N> r = a;
    r.v += b;
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator+(double a, const Dual<N>& b) {
    return b + a;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator-(const Dual<N>& a, const Dual<N>& b) {
    Dual<N> r(a.v - b.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = a.d[i] - b.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator-(const Dual<N>& a, double b) {
    Dual<N> r = a;
    r.v -= b;
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator-(double a, const Dual<N>& b) {
    Dual<N> r(a - b.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = -b.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator-(const Dual<N>& a) {
    Dual<N> r(-a.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = -a.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator*(const Dual<N>& a, const Dual<N>& b) {
    Dual<N> r(a.v * b.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = a.d[i] * b.v + a.v * b.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator*(const Dual<N>& a, double b) {
    Dual<N> r(a.v * b);
    for (int i = 0; i < N; ++i) {
        r.d[i] = a.d[i] * b;
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator*(double a, const Dual<N>& b) {
    return b * a;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator/(const Dual<N>& a, const Dual<N>& b) {
    Dual<N> r(a.v / b.v);
    const double inv_b2 = 1.0 / (b.v * b.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = (a.d[i] * b.v - a.v * b.d[i]) * inv_b2;
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator/(const Dual<N>& a, double b) {
    return a * (1.0 / b);
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> operator/(double a, const Dual<N>& b) {
    Dual<N> r(a / b.v);
    const double coeff = -a / (b.v * b.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = coeff * b.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> d_sqrt(const Dual<N>& a) {
    const double sv = std::sqrt(a.v);
    Dual<N> r(sv);
    const double f = 0.5 / sv;
    for (int i = 0; i < N; ++i) {
        r.d[i] = f * a.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> d_cbrt(const Dual<N>& a) {
    const double cv = std::cbrt(a.v);
    Dual<N> r(cv);
    const double f = 1.0 / (3.0 * cv * cv);
    for (int i = 0; i < N; ++i) {
        r.d[i] = f * a.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> d_pow(const Dual<N>& a, double p) {
    const double pv = std::pow(a.v, p);
    Dual<N> r(pv);
    const double f = (a.v > 0.0) ? (p * std::pow(a.v, p - 1.0)) : 0.0;
    for (int i = 0; i < N; ++i) {
        r.d[i] = f * a.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> d_log(const Dual<N>& a) {
    Dual<N> r(std::log(a.v));
    const double f = 1.0 / a.v;
    for (int i = 0; i < N; ++i) {
        r.d[i] = f * a.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> d_exp(const Dual<N>& a) {
    const double ev = std::exp(a.v);
    Dual<N> r(ev);
    for (int i = 0; i < N; ++i) {
        r.d[i] = ev * a.d[i];
    }
    return r;
}

template <int N> KOKKOS_INLINE_FUNCTION Dual<N> d_atan(const Dual<N>& a) {
    Dual<N> r(std::atan(a.v));
    const double f = 1.0 / (1.0 + a.v * a.v);
    for (int i = 0; i < N; ++i) {
        r.d[i] = f * a.d[i];
    }
    return r;
}

struct Pw92Params {
    double a[3], alpha1[3], beta1[3], beta2[3], beta3[3], beta4[3];
    double fz20;
};

KOKKOS_INLINE_FUNCTION Pw92Params pw92_params(bool modified) {
    Pw92Params p = {{0.031091, 0.015545, 0.016887},
                    {0.21370, 0.20548, 0.11125},
                    {7.5957, 14.1189, 10.357},
                    {3.5876, 6.1977, 3.6231},
                    {1.6382, 3.3662, 0.88026},
                    {0.49294, 0.62517, 0.49671},
                    1.709921};
    if (modified) {
        p.a[0] = 0.0310907;
        p.a[1] = 0.01554535;
        p.a[2] = 0.0168869;
        p.fz20 = 1.709920934161365617563962776245;
    }
    return p;
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> pw92_g(const Dual<N>& rs, const Pw92Params& p, int k,
                                      Dual<N>* dg_drs = nullptr) {
    const Dual<N> sq_rs = d_sqrt(rs);
    const Dual<N> aux =
        p.beta1[k] * sq_rs + p.beta2[k] * rs + p.beta3[k] * (rs * sq_rs) + p.beta4[k] * (rs * rs);
    const Dual<N> u = 1.0 / (2.0 * p.a[k] * aux);
    const Dual<N> lg = d_log(1.0 + u);
    const Dual<N> g = -2.0 * p.a[k] * (1.0 + p.alpha1[k] * rs) * lg;
    if (dg_drs != nullptr) {
        const Dual<N> daux_drs = 0.5 * p.beta1[k] / sq_rs + p.beta2[k] + 1.5 * p.beta3[k] * sq_rs +
                                 2.0 * p.beta4[k] * rs;
        const Dual<N> du_drs = -daux_drs / (2.0 * p.a[k] * aux * aux);
        *dg_drs = -2.0 * p.a[k] * p.alpha1[k] * lg -
                  2.0 * p.a[k] * (1.0 + p.alpha1[k] * rs) * (du_drs / (1.0 + u));
    }
    return g;
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> f_zeta_pm(const Dual<N>& one_p_z, const Dual<N>& one_m_z) {
    const Dual<N> zp = d_pow(one_p_z + 1.0e-30, 4.0 / 3.0);
    const Dual<N> zm = d_pow(one_m_z + 1.0e-30, 4.0 / 3.0);
    return (zp + zm - 2.0) / (std::pow(2.0, 4.0 / 3.0) - 2.0);
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> pw92_ec(const Dual<N>& rs, const Dual<N>& zeta,
                                       const Dual<N>& one_p_z, const Dual<N>& one_m_z,
                                       bool modified, Dual<N>* dec_drs = nullptr) {
    const Pw92Params p = pw92_params(modified);
    Dual<N> dg1_drs(0.0), dg2_drs(0.0), dg3_drs(0.0);
    const Dual<N> g1 = pw92_g(rs, p, 0, (dec_drs != nullptr) ? &dg1_drs : nullptr);
    const Dual<N> g2 = pw92_g(rs, p, 1, (dec_drs != nullptr) ? &dg2_drs : nullptr);
    const Dual<N> g3 = pw92_g(rs, p, 2, (dec_drs != nullptr) ? &dg3_drs : nullptr);
    const Dual<N> fz = f_zeta_pm(one_p_z, one_m_z);
    const Dual<N> z4 = zeta * zeta * zeta * zeta;
    const Dual<N> z4_fz = z4 * fz;
    if (dec_drs != nullptr) {
        *dec_drs = dg1_drs + z4_fz * (dg2_drs - dg1_drs + dg3_drs / p.fz20) - fz * dg3_drs / p.fz20;
    }
    return g1 + z4_fz * (g2 - g1 + g3 / p.fz20) - fz * g3 / p.fz20;
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> pz81_single(const Dual<N>& rs, double gamma, double b1, double b2,
                                           double A, double B, double C, double D) {
    if (rs.v >= 1.0) {
        return gamma / (1.0 + b1 * d_sqrt(rs) + b2 * rs);
    }
    const Dual<N> lrs = d_log(rs);
    return A * lrs + B + C * rs * lrs + D * rs;
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> pz81_ec(const Dual<N>& rs, const Dual<N>& one_p_z,
                                       const Dual<N>& one_m_z) {
    const Dual<N> ec_u = pz81_single(rs, -0.1423, 1.0529, 0.3334, 0.0311, -0.048, 0.0020, -0.0116);
    const Dual<N> ec_p =
        pz81_single(rs, -0.0843, 1.3981, 0.2611, 0.01555, -0.0269, 0.0007, -0.0048);
    return ec_u + (ec_p - ec_u) * f_zeta_pm(one_p_z, one_m_z);
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> vwn5_component(const Dual<N>& x, double A, double x0, double b,
                                              double c) {
    const double X0 = x0 * x0 + b * x0 + c;
    const double Q = std::sqrt(4.0 * c - b * b);
    const Dual<N> X = x * x + b * x + c;
    const Dual<N> atan_term = d_atan(Q / (2.0 * x + b));
    return A * (d_log((x * x) / X) + (2.0 * b / Q) * atan_term -
                (b * x0 / X0) *
                    (d_log(((x - x0) * (x - x0)) / X) + (2.0 * (b + 2.0 * x0) / Q) * atan_term));
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> vwn5_ec(const Dual<N>& rs, const Dual<N>& zeta,
                                       const Dual<N>& one_p_z, const Dual<N>& one_m_z) {
    const Dual<N> x = d_sqrt(rs);
    const double A_para = 0.0310907;
    const double A_ferro = 0.01554535;
    const double A_spin = -1.0 / (6.0 * core::kPi * core::kPi);
    const Dual<N> ec_p = vwn5_component(x, A_para, -0.10498, 3.72744, 12.9352);
    const Dual<N> ec_f = vwn5_component(x, A_ferro, -0.32500, 7.06042, 18.0578);
    const Dual<N> alpha_c = vwn5_component(x, A_spin, -0.0047584, 1.13107, 13.0045);
    const double fpp0 = 4.0 / (9.0 * (std::pow(2.0, 1.0 / 3.0) - 1.0));
    const Dual<N> fz = f_zeta_pm(one_p_z, one_m_z);
    const Dual<N> z4 = zeta * zeta * zeta * zeta;
    return ec_p + alpha_c * (fz / fpp0) * (1.0 - z4) + (ec_f - ec_p) * fz * z4;
}

KOKKOS_INLINE_FUNCTION double x_threshold() {
    return 1.0e-15;
}

KOKKOS_INLINE_FUNCTION double c_threshold(core::XCFunctional xc) {
    return (xc == core::XCFunctional::GgaPbe || xc == core::XCFunctional::GgaPbesol) ? 1.0e-12
                                                                                     : 1.0e-15;
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> exchange(core::XCFunctional xc, const Dual<N>& n_up,
                                        const Dual<N>& n_dn, const Dual<N>& sig_uu,
                                        const Dual<N>& sig_dd) {
    const bool is_gga = (xc == core::XCFunctional::GgaPbe || xc == core::XCFunctional::GgaPbesol);
    const double thr = x_threshold();
    const double cx_unif = -0.75 * std::cbrt(3.0 / core::kPi);
    auto ex_spin = [&](const Dual<N>& n_s, const Dual<N>& sig_s) -> Dual<N> {
        if (n_s.v <= thr) {
            return Dual<N>(0.0);
        }
        const Dual<N> ns = 2.0 * n_s;
        const Dual<N> ex_unif = cx_unif * d_cbrt(ns);
        if (!is_gga) {
            return ns * ex_unif;
        }
        const double kappa = 0.804;
        const double mu =
            (xc == core::XCFunctional::GgaPbesol) ? (10.0 / 81.0) : 0.2195149727645171;
        const Dual<N> kf = d_cbrt((3.0 * core::kPi * core::kPi) * ns);
        const Dual<N> denom = 2.0 * kf * ns;
        const Dual<N> s2 = (4.0 * sig_s) / (denom * denom);
        return ns * ex_unif * (1.0 + kappa - kappa / (1.0 + (mu / kappa) * s2));
    };
    return 0.5 * (ex_spin(n_up, sig_uu) + ex_spin(n_dn, sig_dd));
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N>
correlation(core::XCFunctional xc, const Dual<N>& n_up, const Dual<N>& n_dn, const Dual<N>& sig_uu,
            const Dual<N>& sig_ud, const Dual<N>& sig_dd, const Dual<N>& tau_up = Dual<N>(0.0),
            const Dual<N>& tau_dn = Dual<N>(0.0)) {
    const Dual<N> n_tot = n_up + n_dn;
    const Dual<N> rs = d_cbrt(0.75 / (core::kPi * n_tot));
    const Dual<N> zeta = (n_up - n_dn) / n_tot;
    // Compute 1 +/- zeta without subtracting near 1 when spin polarization approaches 1
    const Dual<N> one_p_z = (2.0 * n_up) / n_tot;
    const Dual<N> one_m_z = (2.0 * n_dn) / n_tot;
    if (xc == core::XCFunctional::LdaPz81) {
        return n_tot * pz81_ec(rs, one_p_z, one_m_z);
    }
    if (xc == core::XCFunctional::LdaPw92) {
        return n_tot * pw92_ec(rs, zeta, one_p_z, one_m_z, false);
    }
    if (xc == core::XCFunctional::LdaVwn5) {
        return n_tot * vwn5_ec(rs, zeta, one_p_z, one_m_z);
    }
    if (xc == core::XCFunctional::MggaR2Scan) {
        return r2scan_correlation(n_up, n_dn, sig_uu, sig_ud, sig_dd, tau_up, tau_dn);
    }

    const Dual<N> ec_u = pw92_ec(rs, zeta, one_p_z, one_m_z, true);
    const double gamma_c = (1.0 - std::log(2.0)) / (core::kPi * core::kPi);
    const double beta_c = (xc == core::XCFunctional::GgaPbesol) ? 0.046 : 0.06672455060314922;
    const Dual<N> phi =
        0.5 * (d_pow(one_p_z + 1.0e-30, 2.0 / 3.0) + d_pow(one_m_z + 1.0e-30, 2.0 / 3.0));
    const Dual<N> phi3 = phi * phi * phi;
    const Dual<N> kf_tot = d_cbrt((3.0 * core::kPi * core::kPi) * n_tot);
    const Dual<N> ks = d_sqrt((4.0 / core::kPi) * kf_tot);
    const Dual<N> sig_tot = sig_uu + 2.0 * sig_ud + sig_dd;
    const Dual<N> denom_t = 2.0 * phi * ks * n_tot;
    const Dual<N> t2 = sig_tot / (denom_t * denom_t);
    const Dual<N> ex_arg = (-ec_u) / (gamma_c * phi3);
    const double ex_m1 = std::expm1(ex_arg.v);
    Dual<N> denom_a(ex_m1 + 1.0e-30);
    const double d_ex = ex_m1 + 1.0;
    for (int i = 0; i < N; ++i) {
        denom_a.d[i] = d_ex * ex_arg.d[i];
    }
    const Dual<N> A = (beta_c / gamma_c) / denom_a;
    const Dual<N> at2 = A * t2;
    // Rewrite t2 * (1 + at2) / (1 + at2 + at2^2) when at2 > 1 to avoid AD derivative cancellation
    const Dual<N> t2_h = (at2.v > 1.0) ? ((1.0 - 1.0 / (1.0 + at2 + at2 * at2)) / A)
                                       : (t2 * (1.0 + at2) / (1.0 + at2 + at2 * at2));
    const Dual<N> H = gamma_c * phi3 * d_log(1.0 + (beta_c / gamma_c) * t2_h);
    return n_tot * (ec_u + H);
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> r2scan_f_interp(const Dual<N>& alpha, double c1, double c2,
                                               double d_asym, const double* poly_c) {
    if (alpha.v < 0.0) {
        return d_exp(-c1 * alpha / (1.0 - alpha));
    }
    if (alpha.v > 2.5) {
        return -d_asym * d_exp(c2 / (1.0 - alpha));
    }
    Dual<N> p_val(poly_c[7]);
    for (int i = 6; i >= 0; --i) {
        p_val = p_val * alpha + poly_c[i];
    }
    return p_val;
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> r2scan_exchange_spin(const Dual<N>& n_s, const Dual<N>& sig_s,
                                                    const Dual<N>& tau_s) {
    constexpr double kEta = 0.001;
    constexpr double kDp2 = 0.361;
    constexpr double kC1x = 0.667;
    constexpr double kC2x = 0.8;
    constexpr double kDx = 1.24;
    constexpr double kK1 = 0.065;
    constexpr double kMuAk = 10.0 / 81.0;
    constexpr double kHx0 = 1.174;
    constexpr double kA1 = 4.9479;
    constexpr double kC2 =
        -(1.0 - kHx0) *
        (1.0 * (-0.667) + 2.0 * (-0.4445555) + 3.0 * (-0.663086601049) + 4.0 * 1.45129704449 +
         5.0 * (-0.887998041597) + 6.0 * 0.234528941479 + 7.0 * (-0.023185843322));
    constexpr double kCEta = 20.0 / 27.0 + kEta * (5.0 / 3.0);
    constexpr double kCx[8] = {
        1.0,           -0.667,          -0.4445555,     -0.663086601049,
        1.45129704449, -0.887998041597, 0.234528941479, -0.023185843322,
    };

    if (n_s.v <= 1.0e-15) {
        return Dual<N>(0.0);
    }

    const double cx_unif = -0.75 * std::cbrt(3.0 / core::kPi);
    const double kf_pref = std::cbrt(3.0 * core::kPi * core::kPi);
    const double tau_unif_pref = 0.3 * kf_pref * kf_pref; // 3/10 * (3 pi^2)^{2/3}

    const Dual<N> n13 = d_cbrt(n_s);
    const Dual<N> n53 = n_s * n13 * n13;
    const Dual<N> n83 = n_s * n53;
    const Dual<N> kf2 = (kf_pref * n13) * (kf_pref * n13);
    const Dual<N> p = sig_s / (4.0 * kf2 * n_s * n_s);

    const Dual<N> tau_unif = tau_unif_pref * n53;
    const Dual<N> tau_w = sig_s / (8.0 * n_s);
    const Dual<N> alpha = (tau_s - tau_w) / (tau_unif + kEta * tau_w);

    const Dual<N> fx = r2scan_f_interp(alpha, kC1x, kC2x, kDx, kCx);
    const Dual<N> dp2_damp = d_exp(-(p * p) / (kDp2 * kDp2 * kDp2 * kDp2));
    const Dual<N> x = (kMuAk + kCEta * kC2 * dp2_damp) * p;
    const Dual<N> hx1 = 1.0 + kK1 - kK1 / (1.0 + x / kK1);

    Dual<N> gx(1.0);
    if (p.v > 1.0e-12) {
        const Dual<N> arg = -kA1 / d_sqrt(d_sqrt(p));
        if (arg.v > -700.0) {
            gx = 1.0 - d_exp(arg);
        }
    }

    (void)n83;
    const Dual<N> fx_enh = (hx1 + fx * (kHx0 - hx1)) * gx;
    return n_s * (cx_unif * n13) * fx_enh;
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> r2scan_exchange(const Dual<N>& n_up, const Dual<N>& n_dn,
                                               const Dual<N>& sig_uu, const Dual<N>& sig_dd,
                                               const Dual<N>& tau_up, const Dual<N>& tau_dn) {
    // An empty channel is floored to exactly 1e-15 (floor_polarized_mgga); test it before the
    // spin-scaling factor 2, or r2scan_exchange_spin's own 1e-15 guard is passed at 2e-15 and the
    // floored sigma/tau give huge spurious potentials (OPEN_ISSUES R-P6).
    constexpr double kEmptyChannel = 1.0e-15;
    Dual<N> ex(0.0);
    if (n_up.v > kEmptyChannel) {
        ex = ex + r2scan_exchange_spin(2.0 * n_up, 4.0 * sig_uu, 2.0 * tau_up);
    }
    if (n_dn.v > kEmptyChannel) {
        ex = ex + r2scan_exchange_spin(2.0 * n_dn, 4.0 * sig_dd, 2.0 * tau_dn);
    }
    return 0.5 * ex;
}

template <int N>
KOKKOS_INLINE_FUNCTION Dual<N> r2scan_correlation(const Dual<N>& n_up, const Dual<N>& n_dn,
                                                  const Dual<N>& sig_uu, const Dual<N>& sig_ud,
                                                  const Dual<N>& sig_dd, const Dual<N>& tau_up,
                                                  const Dual<N>& tau_dn) {
    constexpr double kEta = 0.001;
    constexpr double kDp2 = 0.361;
    constexpr double kC1c = 0.64;
    constexpr double kC2c = 1.5;
    constexpr double kDc = 0.7;
    constexpr double kB1c = 0.0285764;
    constexpr double kB2c = 0.0889;
    constexpr double kB3c = 0.125541;
    constexpr double kChiInf = 0.12802585262625815;
    constexpr double kCc[8] = {
        1.0,
        -0.64,
        -0.4352,
        -1.535685604549,
        3.061560252175,
        -1.915710236206,
        0.516884468372,
        -0.051848879792,
    };

    const Dual<N> n_tot = n_up + n_dn;
    const Dual<N> rs = d_cbrt(0.75 / (core::kPi * n_tot));
    const Dual<N> zeta = (n_up - n_dn) / n_tot;
    const Dual<N> one_p_z = (2.0 * n_up) / n_tot;
    const Dual<N> one_m_z = (2.0 * n_dn) / n_tot;

    const Dual<N> sig_tot = sig_uu + 2.0 * sig_ud + sig_dd;
    const Dual<N> tau_tot = tau_up + tau_dn;

    const double kf_pref = std::cbrt(3.0 * core::kPi * core::kPi);
    const double tau_unif_pref = 0.3 * kf_pref * kf_pref;
    const Dual<N> n13 = d_cbrt(n_tot);
    const Dual<N> n53 = n_tot * n13 * n13;
    const Dual<N> kf_tot = kf_pref * n13;
    const Dual<N> p = sig_tot / (4.0 * kf_tot * kf_tot * n_tot * n_tot);

    const Dual<N> ds =
        0.5 * (d_pow(one_p_z + 1.0e-30, 5.0 / 3.0) + d_pow(one_m_z + 1.0e-30, 5.0 / 3.0));
    const Dual<N> tau_unif = tau_unif_pref * n53 * ds;
    const Dual<N> tau_w = sig_tot / (8.0 * n_tot);
    const Dual<N> alpha = (tau_tot - tau_w) / (tau_unif + kEta * tau_w);

    const Dual<N> phi =
        0.5 * (d_pow(one_p_z + 1.0e-30, 2.0 / 3.0) + d_pow(one_m_z + 1.0e-30, 2.0 / 3.0));
    const Dual<N> phi3 = phi * phi * phi;

    // ec0 branch
    const Dual<N> sq_rs = d_sqrt(rs);
    const Dual<N> ec_lda0 = -kB1c / (1.0 + kB2c * sq_rs + kB3c * rs);
    const Dual<N> g_inf = d_pow(1.0 + 4.0 * kChiInf * p, -0.25);
    const Dual<N> w0 = d_exp(-ec_lda0 / kB1c) - 1.0;
    const Dual<N> H0 = kB1c * d_log(1.0 + w0 * (1.0 - g_inf));
    const Dual<N> dx_z =
        0.5 * (d_pow(one_p_z + 1.0e-30, 4.0 / 3.0) + d_pow(one_m_z + 1.0e-30, 4.0 / 3.0));
    const Dual<N> gc_z = (1.0 - 2.363 * (dx_z - 1.0)) * (1.0 - d_pow(zeta * zeta + 1.0e-60, 6.0));
    const Dual<N> ec0 = (ec_lda0 + H0) * gc_z;

    // ec1 branch (r2SCAN gradient correction in y)
    Dual<N> d_ec1_drs(0.0);
    const Dual<N> ec_lsda1 = pw92_ec(rs, zeta, one_p_z, one_m_z, true, &d_ec1_drs);
    const double gamma_c = (1.0 - std::log(2.0)) / (core::kPi * core::kPi);
    const Dual<N> beta = 0.06672455060314922 * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs);
    const Dual<N> ks = d_sqrt((4.0 / core::kPi) * kf_tot);
    const Dual<N> denom_t = 2.0 * phi * ks * n_tot;
    const Dual<N> t2 = sig_tot / (denom_t * denom_t);
    const Dual<N> ex_arg = (-ec_lsda1) / (gamma_c * phi3);
    const double ex_m1 = std::expm1(ex_arg.v);
    Dual<N> w1(ex_m1 + 1.0e-30);
    const double d_ex = ex_m1 + 1.0;
    for (int i = 0; i < N; ++i) {
        w1.d[i] = d_ex * ex_arg.d[i];
    }

    // Furness et al. 2020 Eq. (14)-(17): exact r2SCAN Dy correlation gradient correction
    constexpr double kDfc2 = 1.0 * (-0.64) + 2.0 * (-0.4352) + 3.0 * (-1.535685604549) +
                             4.0 * 3.061560252175 + 5.0 * (-1.915710236206) + 6.0 * 0.516884468372 +
                             7.0 * (-0.051848879792);
    const Dual<N> ec0_unif = ec_lda0 * gc_z;
    const Dual<N> d_ec0_drs = gc_z * (kB1c * (0.5 * kB2c / sq_rs + kB3c)) /
                              ((1.0 + kB2c * sq_rs + kB3c * rs) * (1.0 + kB2c * sq_rs + kB3c * rs));
    const Dual<N> dp2_damp = d_exp(-(p * p) / (kDp2 * kDp2 * kDp2 * kDp2));
    const Dual<N> dy_num =
        kDfc2 * (20.0 * rs * (d_ec0_drs - d_ec1_drs) - 45.0 * kEta * (ec0_unif - ec_lsda1));
    const Dual<N> dy = dy_num * p * dp2_damp / (27.0 * gamma_c * ds * phi3 * w1);

    const Dual<N> y = (beta / (gamma_c * w1)) * t2;
    const Dual<N> H1 =
        gamma_c * phi3 * d_log(1.0 + w1 * (1.0 - d_pow(1.0 + 4.0 * (y - dy), -0.25)));
    const Dual<N> ec1 = ec_lsda1 + H1;

    const Dual<N> fc = r2scan_f_interp(alpha, kC1c, kC2c, kDc, kCc);
    return n_tot * (ec1 + fc * (ec0 - ec1));
}

struct Floored {
    Dual<5> n_up, n_dn, s_uu, s_ud, s_dd;
};

KOKKOS_INLINE_FUNCTION Floored floor_polarized(double thr, double ru, double rd, double suu,
                                               double sud, double sdd) {
    const double s_thr = std::pow(thr, 8.0 / 3.0);
    const double fuu = (suu > s_thr) ? suu : s_thr;
    const double fdd = (sdd > s_thr) ? sdd : s_thr;
    const double s_ave = 0.5 * (fuu + fdd);
    const double fud_lo = (sud > -s_ave) ? sud : -s_ave;
    const double fud = (fud_lo < s_ave) ? fud_lo : s_ave;
    const double rfu = (ru > thr) ? ru : thr;
    const double rfd = (rd > thr) ? rd : thr;
    return {Dual<5>::var(rfu, 0), Dual<5>::var(rfd, 1), Dual<5>::var(fuu, 2), Dual<5>::var(fud, 3),
            Dual<5>::var(fdd, 4)};
}

KOKKOS_INLINE_FUNCTION Floored floor_unpolarized(double thr, double n, double sig) {
    const double nf = (n > thr) ? n : thr;
    const double s_thr = std::pow(thr, 8.0 / 3.0);
    const double sf = (sig > s_thr) ? sig : s_thr;
    const Dual<5> nt = Dual<5>::var(nf, 0);
    const Dual<5> st = Dual<5>::var(sf, 2);
    const Dual<5> h = 0.5 * nt;
    const Dual<5> q = 0.25 * st;
    return {h, h, q, q, q};
}

struct Floored7 {
    Dual<7> n_up, n_dn, s_uu, s_ud, s_dd, t_up, t_dn;
};

KOKKOS_INLINE_FUNCTION Floored7 floor_polarized_mgga(double thr, double ru, double rd, double suu,
                                                     double sud, double sdd, double tu, double td) {
    const double s_thr = std::pow(thr, 8.0 / 3.0);
    const double t_thr = std::pow(thr, 5.0 / 3.0);
    const double fuu = (suu > s_thr) ? suu : s_thr;
    const double fdd = (sdd > s_thr) ? sdd : s_thr;
    const double s_ave = 0.5 * (fuu + fdd);
    const double fud_lo = (sud > -s_ave) ? sud : -s_ave;
    const double fud = (fud_lo < s_ave) ? fud_lo : s_ave;
    const double rfu = (ru > thr) ? ru : thr;
    const double rfd = (rd > thr) ? rd : thr;
    const double tfu = (tu > t_thr) ? tu : t_thr;
    const double tfd = (td > t_thr) ? td : t_thr;
    return {Dual<7>::var(rfu, 0), Dual<7>::var(rfd, 1), Dual<7>::var(fuu, 2), Dual<7>::var(fud, 3),
            Dual<7>::var(fdd, 4), Dual<7>::var(tfu, 5), Dual<7>::var(tfd, 6)};
}

KOKKOS_INLINE_FUNCTION Floored7 floor_unpolarized_mgga(double thr, double n, double sig,
                                                       double tau_tot) {
    const double nf = (n > thr) ? n : thr;
    const double s_thr = std::pow(thr, 8.0 / 3.0);
    const double t_thr = std::pow(thr, 5.0 / 3.0);
    const double sf = (sig > s_thr) ? sig : s_thr;
    const double tf = (tau_tot > t_thr) ? tau_tot : t_thr;
    const Dual<7> nt = Dual<7>::var(nf, 0);
    const Dual<7> st = Dual<7>::var(sf, 2);
    const Dual<7> tt = Dual<7>::var(tf, 5);
    const Dual<7> h = 0.5 * nt;
    const Dual<7> q = 0.25 * st;
    const Dual<7> ht = 0.5 * tt;
    return {h, h, q, q, q, ht, ht};
}

} // namespace detail
/// @endcond

/**
 * @brief Evaluate one grid point of device-native meta-GGA exchange-correlation (\c r2SCAN).
 *
 * @par Theory
 * Computes \f$e_{\text{xc}} = n\varepsilon_{\text{xc}}\f$, \f$v_{\rho,s}\f$,
 * \f$v_{\sigma,ss'}\f$, and \f$v_{\tau,s}\f$ for \c MggaR2Scan (Furness et al. JPCL 2020)
 * using Libxc's kinetic-energy-density convention \f$\tau_s = \frac{1}{2}\sum_i
 * |\nabla\psi_{is}|^2\f$.
 *
 * @par Algorithm
 * Applies Libxc-matched density, gradient, and kinetic-energy thresholds with forward-mode
 * \c Dual<7> automatic differentiation inside a single Kokkos host/device inline call.
 *
 * @param xc Functional enum (\c MggaR2Scan).
 * @param n_spin_pol Number of spin polarization channels (1 unpolarized, 2 polarized).
 * @param ru Spin-up density \f$n_\uparrow\f$.
 * @param rd Spin-down density \f$n_\downarrow\f$.
 * @param suu Gradient invariant \f$\sigma_{\uparrow\uparrow}\f$.
 * @param sud Gradient invariant \f$\sigma_{\uparrow\downarrow}\f$.
 * @param sdd Gradient invariant \f$\sigma_{\downarrow\downarrow}\f$.
 * @param tu Spin-up kinetic energy density \f$\tau_\uparrow\f$.
 * @param td Spin-down kinetic energy density \f$\tau_\downarrow\f$.
 * @param e Output energy density \f$e_{\text{xc}}\f$ in Hartree/Bohr^3.
 * @param vr Output array of length 2 for \f$(v_{\rho,\uparrow}, v_{\rho,\downarrow})\f$.
 * @param vs Output array of length 3 for \f$(v_{\sigma,\uparrow\uparrow},
 * v_{\sigma,\uparrow\downarrow}, v_{\sigma,\downarrow\downarrow})\f$.
 * @param vt Output array of length 2 for \f$(v_{\tau,\uparrow}, v_{\tau,\downarrow})\f$.
 *
 * @par Invariants
 * - Points with \f$n_\uparrow + n_\downarrow \le 10^{-14}\f$ return identically zero.
 *
 * @par SIESTA/AE Mapping
 * Device-native replacement for \c Libxc \c XC_MGGA_X_R2SCAN (497) + \c XC_MGGA_C_R2SCAN (498).
 */
KOKKOS_INLINE_FUNCTION void eval_mgga_xc_point(core::XCFunctional xc, int n_spin_pol, double ru,
                                               double rd, double suu, double sud, double sdd,
                                               double tu, double td, double* e, double* vr,
                                               double* vs, double* vt) {
    *e = 0.0;
    vr[0] = 0.0;
    vr[1] = 0.0;
    vs[0] = 0.0;
    vs[1] = 0.0;
    vs[2] = 0.0;
    vt[0] = 0.0;
    vt[1] = 0.0;

    const double n_tot = ru + rd;
    if (n_tot <= 1.0e-14 || xc != core::XCFunctional::MggaR2Scan) {
        return;
    }
    const bool unpol = (n_spin_pol != 2);
    const double sig_tot = suu + 2.0 * sud + sdd;
    const double tau_tot = tu + td;
    detail::Dual<7> val(0.0);
    double e_val = 0.0;

    const double thr_xc = 1.0e-15;
    if (n_tot >= thr_xc) {
        const detail::Floored7 f =
            unpol ? detail::floor_unpolarized_mgga(thr_xc, n_tot, sig_tot, tau_tot)
                  : detail::floor_polarized_mgga(thr_xc, ru, rd, suu, sud, sdd, tu, td);
        const detail::Dual<7> ex_part =
            detail::r2scan_exchange(f.n_up, f.n_dn, f.s_uu, f.s_dd, f.t_up, f.t_dn);
        const detail::Dual<7> ec_part =
            detail::r2scan_correlation(f.n_up, f.n_dn, f.s_uu, f.s_ud, f.s_dd, f.t_up, f.t_dn);
        const detail::Dual<7> part = ex_part + ec_part;
        val = val + part;
        e_val += part.v * (n_tot / (f.n_up.v + f.n_dn.v));
    }

    *e = e_val;
    if (unpol) {
        vr[0] = val.d[0];
        vr[1] = val.d[0];
        vs[0] = val.d[2];
        vs[1] = 2.0 * val.d[2];
        vs[2] = val.d[2];
        vt[0] = val.d[5];
        vt[1] = val.d[5];
    } else {
        vr[0] = val.d[0];
        vr[1] = val.d[1];
        vs[0] = val.d[2];
        vs[1] = val.d[3];
        vs[2] = val.d[4];
        vt[0] = val.d[5];
        vt[1] = val.d[6];
    }
}

/**
 * @brief Evaluate meta-GGA \c r2SCAN across a batch of device-resident grid points via \c
 * Kokkos::parallel_for.
 *
 * @par Theory
 * Applies \c eval_mgga_xc_point() pointwise across \p n_pts quadrature points completely on the
 * active Kokkos execution space.
 *
 * @par Algorithm
 * Launches a flat \c Kokkos::RangePolicy<core::ExecSpace> reading \p rho, \p sigma, and \p tau
 * and writing \p exc_density, \p v_rho, \p v_sigma, and \p v_tau directly in device memory.
 *
 * @param xc Meta-GGA functional enum (\c MggaR2Scan).
 * @param n_spin_pol Spin polarization mode (1 or 2).
 * @param rho Device view of shape \c (2, n_pts).
 * @param sigma Device view of shape \c (3, n_pts).
 * @param tau Device view of shape \c (2, n_pts).
 * @param exc_density Output device view of shape \c (n_pts,).
 * @param v_rho Output device view of shape \c (2, n_pts).
 * @param v_sigma Output device view of shape \c (3, n_pts).
 * @param v_tau Output device view of shape \c (2, n_pts).
 *
 * @par Invariants
 * - Zero host-device transfers occur during execution.
 *
 * @par SIESTA/AE Mapping
 * Device-native meta-GGA \c r2SCAN kernel matching \c Libxc 497/498.
 */
template <typename View1D, typename View2D>
inline void eval_mgga_xc_kokkos(core::XCFunctional xc, int n_spin_pol, const View2D& rho,
                                const View2D& sigma, const View2D& tau, const View1D& exc_density,
                                const View2D& v_rho, const View2D& v_sigma, const View2D& v_tau) {
    if (xc != core::XCFunctional::MggaR2Scan) {
        throw std::invalid_argument("eval_mgga_xc_kokkos currently supports MggaR2Scan.");
    }
    const std::int64_t n_pts = static_cast<std::int64_t>(exc_density.extent(0));
    Kokkos::parallel_for(
        "siesta_kokkos_eval_mgga_xc", Kokkos::RangePolicy<core::ExecSpace>(0, n_pts),
        KOKKOS_LAMBDA(const std::int64_t p) {
            double e = 0.0;
            double vr[2]{};
            double vs[3]{};
            double vt[2]{};
            eval_mgga_xc_point(xc, n_spin_pol, rho(0, p), rho(1, p), sigma(0, p), sigma(1, p),
                               sigma(2, p), tau(0, p), tau(1, p), &e, vr, vs, vt);
            exc_density(p) = e;
            v_rho(0, p) = vr[0];
            v_rho(1, p) = vr[1];
            v_sigma(0, p) = vs[0];
            v_sigma(1, p) = vs[1];
            v_sigma(2, p) = vs[2];
            v_tau(0, p) = vt[0];
            v_tau(1, p) = vt[1];
        });
    Kokkos::fence();
}

/**
 * @brief Evaluate one grid point of device-native LDA/GGA exchange-correlation.
 *
 * @par Theory
 * Computes \f$e_{\text{xc}} = n\varepsilon_{\text{xc}}\f$, \f$v_{\rho,s}\f$, and
 * \f$v_{\sigma,ss'}\f$ in spin-resolved representation. Unpolarized calls (\p n_spin_pol = 1)
 * evaluate at total \f$n = n_\uparrow + n_\downarrow\f$ and \f$\sigma = \sigma_{\uparrow\uparrow} +
 * 2\sigma_{\uparrow\downarrow} + \sigma_{\downarrow\downarrow}\f$, returning
 * \f$v_\rho = (v, v)\f$ and \f$v_\sigma = (w, 2w, w)\f$.
 *
 * @par Algorithm
 * Applies Libxc-matched density flooring separately to exchange and correlation terms using
 * forward-mode \c Dual<5> automatic differentiation inside a single Kokkos host/device inline call.
 *
 * @param xc Exchange-correlation functional (\c LdaPz81, \c LdaPw92, \c LdaVwn5, \c GgaPbe, \c
 * GgaPbesol).
 * @param n_spin_pol Number of spin polarization channels (1 unpolarized, 2 polarized).
 * @param ru Spin-up density \f$n_\uparrow\f$ (for unpolarized: \f$n/2\f$).
 * @param rd Spin-down density \f$n_\downarrow\f$ (for unpolarized: \f$n/2\f$).
 * @param suu Gradient invariant \f$\sigma_{\uparrow\uparrow}\f$.
 * @param sud Gradient invariant \f$\sigma_{\uparrow\downarrow}\f$.
 * @param sdd Gradient invariant \f$\sigma_{\downarrow\downarrow}\f$.
 * @param e Output energy density \f$e_{\text{xc}}\f$ in Hartree/Bohr^3.
 * @param vr Output array of length 2 for \f$(v_{\rho,\uparrow}, v_{\rho,\downarrow})\f$.
 * @param vs Output array of length 3 for \f$(v_{\sigma,\uparrow\uparrow},
 * v_{\sigma,\uparrow\downarrow}, v_{\sigma,\downarrow\downarrow})\f$.
 *
 * @par Invariants
 * - Points with \f$n_\uparrow + n_\downarrow \le 10^{-14}\f$ return identically zero.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c libgridxc \c ldaxc and \c ggaxc on Kokkos devices.
 */
KOKKOS_INLINE_FUNCTION void eval_semilocal_xc_point(core::XCFunctional xc, int n_spin_pol,
                                                    double ru, double rd, double suu, double sud,
                                                    double sdd, double* e, double* vr, double* vs) {
    *e = 0.0;
    vr[0] = 0.0;
    vr[1] = 0.0;
    vs[0] = 0.0;
    vs[1] = 0.0;
    vs[2] = 0.0;

    const double n_tot = ru + rd;
    if (n_tot <= 1.0e-14) {
        return;
    }
    const bool unpol = (n_spin_pol != 2);
    const double sig_tot = suu + 2.0 * sud + sdd;
    detail::Dual<5> val(0.0);
    double e_val = 0.0;

    const double thr_x = detail::x_threshold();
    const double thr_c = detail::c_threshold(xc);
    if (n_tot >= thr_x) {
        const detail::Floored f = unpol ? detail::floor_unpolarized(thr_x, n_tot, sig_tot)
                                        : detail::floor_polarized(thr_x, ru, rd, suu, sud, sdd);
        const detail::Dual<5> part = detail::exchange(xc, f.n_up, f.n_dn, f.s_uu, f.s_dd);
        val = val + part;
        e_val += part.v * (n_tot / (f.n_up.v + f.n_dn.v));
    }
    if (n_tot >= thr_c) {
        const detail::Floored f = unpol ? detail::floor_unpolarized(thr_c, n_tot, sig_tot)
                                        : detail::floor_polarized(thr_c, ru, rd, suu, sud, sdd);
        const detail::Dual<5> part =
            detail::correlation(xc, f.n_up, f.n_dn, f.s_uu, f.s_ud, f.s_dd);
        val = val + part;
        e_val += part.v * (n_tot / (f.n_up.v + f.n_dn.v));
    }

    *e = e_val;
    if (unpol) {
        vr[0] = val.d[0];
        vr[1] = val.d[0];
        vs[0] = val.d[2];
        vs[1] = 2.0 * val.d[2];
        vs[2] = val.d[2];
    } else {
        vr[0] = val.d[0];
        vr[1] = val.d[1];
        vs[0] = val.d[2];
        vs[1] = val.d[3];
        vs[2] = val.d[4];
    }
}

/**
 * @brief Evaluate semilocal XC across a batch of device-resident grid points via \c
 * Kokkos::parallel_for.
 *
 * @par Theory
 * Applies \c eval_semilocal_xc_point() pointwise across \p n_pts quadrature points completely on
 * the active Kokkos execution space.
 *
 * @par Algorithm
 * Launches a flat \c Kokkos::RangePolicy<core::ExecSpace> over \f$[0, n_{\text{pts}})\f$ reading
 * \p rho (shape \c (2, n_pts)) and \p sigma (shape \c (3, n_pts)) and writing \p exc_density,
 * \p v_rho, and \p v_sigma directly in device memory.
 *
 * @param xc Semilocal functional enum (\c LdaPz81, \c LdaPw92, \c LdaVwn5, \c GgaPbe, \c
 * GgaPbesol).
 * @param n_spin_pol Spin polarization mode (1 or 2).
 * @param rho Device view of shape \c (2, n_pts) containing \f$(n_\uparrow, n_\downarrow)\f$.
 * @param sigma Device view of shape \c (3, n_pts) containing \f$(\sigma_{\uparrow\uparrow},
 * \sigma_{\uparrow\downarrow}, \sigma_{\downarrow\downarrow})\f$.
 * @param exc_density Output device view of shape \c (n_pts,).
 * @param v_rho Output device view of shape \c (2, n_pts).
 * @param v_sigma Output device view of shape \c (3, n_pts).
 *
 * @par Invariants
 * - Zero host-device transfers occur during execution.
 *
 * @par SIESTA/AE Mapping
 * Eliminates the host-Libxc bottleneck measured in \c jsiesta D-039.
 */
template <typename View1D, typename View2D>
inline void eval_xc_kokkos(core::XCFunctional xc, int n_spin_pol, const View2D& rho,
                           const View2D& sigma, const View1D& exc_density, const View2D& v_rho,
                           const View2D& v_sigma) {
    if (xc == core::XCFunctional::MggaR2Scan || xc == core::XCFunctional::LibxcCustom) {
        throw std::invalid_argument(
            "eval_xc_kokkos supports LDA/GGA functionals; dispatch meta-GGA/custom via Libxc.");
    }
    const std::int64_t n_pts = static_cast<std::int64_t>(exc_density.extent(0));
    Kokkos::parallel_for(
        "siesta_kokkos_eval_xc", Kokkos::RangePolicy<core::ExecSpace>(0, n_pts),
        KOKKOS_LAMBDA(const std::int64_t p) {
            double e = 0.0;
            double vr[2]{};
            double vs[3]{};
            eval_semilocal_xc_point(xc, n_spin_pol, rho(0, p), rho(1, p), sigma(0, p), sigma(1, p),
                                    sigma(2, p), &e, vr, vs);
            exc_density(p) = e;
            v_rho(0, p) = vr[0];
            v_rho(1, p) = vr[1];
            v_sigma(0, p) = vs[0];
            v_sigma(1, p) = vs[1];
            v_sigma(2, p) = vs[2];
        });
    Kokkos::fence();
}

} // namespace siesta_kokkos::xc
