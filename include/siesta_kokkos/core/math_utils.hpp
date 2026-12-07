/**
 * @file math_utils.hpp
 * @brief Real solid harmonics, spherical Bessel functions, and logarithmic/uniform cubic splines.
 *
 * @par Theory
 * Provides canonical orthonormal real spherical harmonics \f$Y_{lm}(\hat{\mathbf{r}})\f$
 * matching SIESTA's \c spher_harm convention (\f$m<0 \propto \sin|m|\phi\f$,
 * \f$m=0\f$, \f$m>0 \propto \cos m\phi\f$), solid harmonics \f$C_{lm}(\mathbf{r}) = r^l Y_{lm}\f$
 * with exact Cartesian gradients, spherical Bessel functions \f$j_l(x)\f$ for \f$0 \le l \le 10\f$,
 * and \f$C^2\f$ cubic splines on logarithmic and uniform radial meshes.
 *
 * @par Algorithm
 * Evaluates solid harmonics via homogeneous Cartesian polynomial recurrences (stack-allocated
 * for Kokkos host/device portability), spherical Bessel functions via Maclaurin series +
 * upward/Miller recurrence, and cubic splines via tridiagonal Thomas factorization.
 *
 * @par Invariants
 * - \f$\int_{S^2} Y_{lm} Y_{l'm'} d\Omega = \delta_{ll'}\delta_{mm'}\f$.
 * - \f$C_{lm}(\mathbf{r})\f$ and \f$\nabla C_{lm}(\mathbf{r})\f$ are singularity-free at \f$r =
 * 0\f$.
 * - Radial splines return identically zero for \f$r \ge r_{\text{cut}}\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c spher_harm.f, \c bessel.f, and \c radial.f utilities across two-center,
 * Becke-grid, and multipole Hartree modules.
 */

#pragma once

#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace siesta_kokkos::core {

/// Maximum supported angular momentum for stack-allocated solid harmonics and Bessel tables.
inline constexpr int kMaxHarmonicL = 10;

namespace detail {

/**
 * @brief Precomputed orthonormal real spherical harmonic normalization
 * \f$\sqrt{\frac{2l+1}{4\pi}\frac{(l-|m|)!}{(l+|m|)!}(2-\delta_{m,0})}\f$
 * for \f$0 \le l \le 10\f$, \f$0 \le |m| \le l\f$.
 *
 * Written as a `switch` rather than a table: a namespace-scope `constexpr` array has host-only
 * storage under CUDA/HIP, and a function-local array is rebuilt in local memory on every call in
 * device code (121 stores per call; it dominated the device Hartree kernel). The `switch` folds to
 * an immediate for constant arguments and is a jump table otherwise.
 *
 * @param l Angular momentum, \f$0 \le l \le\f$ #kMaxHarmonicL.
 * @param am Absolute magnetic quantum number, \f$0 \le |m| \le l\f$.
 * @return Normalization constant \f$N_{l|m|}\f$.
 */
KOKKOS_INLINE_FUNCTION constexpr double solid_harmonic_norm(int l, int am) {
    switch (l * 16 + am) {
    case 0:
        return 2.82094791773878140e-01;
    case 16:
        return 4.88602511902919923e-01;
    case 17:
        return 4.88602511902919923e-01;
    case 32:
        return 6.30783130505040091e-01;
    case 33:
        return 3.64182810197359708e-01;
    case 34:
        return 1.82091405098679854e-01;
    case 48:
        return 7.46352665180230801e-01;
    case 49:
        return 3.04697199642977201e-01;
    case 50:
        return 9.63537147546851408e-02;
    case 51:
        return 3.93362393284428999e-02;
    case 64:
        return 8.46284375321634474e-01;
    case 65:
        return 2.67618617422915650e-01;
    case 66:
        return 6.30783130505040007e-02;
    case 67:
        return 1.68583882836183876e-02;
    case 68:
        return 5.96034033761120175e-03;
    case 80:
        return 9.35602579627388797e-01;
    case 81:
        return 2.41571547304371692e-01;
    case 82:
        return 4.56527312854602269e-02;
    case 83:
        return 9.31882475114762659e-03;
    case 84:
        return 2.19646805807517621e-03;
    case 85:
        return 6.94584187132455191e-04;
    case 96:
        return 1.01710723628205479e+00;
    case 97:
        return 2.21950995245231014e-01;
    case 98:
        return 3.50935336958066099e-02;
    case 99:
        return 5.84892228263443528e-03;
    case 100:
        return 1.06786222376449558e-03;
    case 101:
        return 2.27668991075685620e-04;
    case 102:
        return 6.57223766418388029e-05;
    case 112:
        return 1.09254843059207918e+00;
    case 113:
        return 2.06472245902896728e-01;
    case 114:
        return 2.80973138060306438e-02;
    case 115:
        return 3.97356022507413479e-03;
    case 116:
        return 5.99036743111411654e-04;
    case 117:
        return 9.98394571852352712e-05;
    case 118:
        return 1.95801284774625408e-05;
    case 119:
        return 5.23300945369146604e-06;
    case 128:
        return 1.16310662292031952e+00;
    case 129:
        return 1.93851103820053244e-01;
    case 130:
        return 2.31696385236779406e-02;
    case 131:
        return 2.85198535133170334e-03;
    case 132:
        return 3.68189725644506554e-04;
    case 133:
        return 5.10587282657802663e-05;
    case 134:
        return 7.87853281621404657e-06;
    case 135:
        return 1.43841671449504537e-06;
    case 136:
        return 3.59604178623761341e-07;
    case 144:
        return 1.22962268984148371e+00;
    case 145:
        return 1.83301328077446535e-01;
    case 146:
        return 1.95399872275231826e-02;
    case 147:
        return 2.13198739401417340e-03;
    case 148:
        return 2.41400036332803397e-04;
    case 149:
        return 2.88528229719328710e-05;
    case 150:
        return 3.72488342871222652e-06;
    case 151:
        return 5.37640612566745072e-07;
    case 152:
        return 9.22046043703485235e-08;
    case 153:
        return 2.17328336689654060e-08;
    case 160:
        return 1.29272073645660268e+00;
    case 161:
        return 1.74310428544484503e-01;
    case 162:
        return 1.67730288071195263e-02;
    case 163:
        return 1.64473079210685348e-03;
    case 164:
        return 1.66142899475011085e-04;
    case 165:
        return 1.75129993135142805e-05;
    case 166:
        return 1.95801284774625408e-06;
    case 167:
        return 2.37443934928654012e-07;
    case 168:
        return 3.23120268385452405e-08;
    case 169:
        return 5.24170291336414866e-09;
    case 170:
        return 1.17208040321409286e-09;
    default:
        return 0.0;
    }
}

} // namespace detail

/**
 * @brief Evaluate spherical Bessel functions \f$j_l(x)\f$ for \f$0 \le l \le l_{\max}\f$.
 *
 * @par Theory
 * Computes \f$j_l(x) = \sqrt{\pi/(2x)} J_{l+1/2}(x)\f$ accurately across all \f$x \ge 0\f$.
 *
 * @par Algorithm
 * Uses Maclaurin expansion for \f$x < 10^{-5}\f$, upward recurrence for \f$x \ge l_{\max} + 2\f$,
 * and downward Miller recurrence for \f$10^{-5} \le x < l_{\max} + 2\f$.
 *
 * @param l_max Maximum angular momentum (\f$0 \le l_{\max} \le 10\f$).
 * @param x Non-negative dimensionless argument \f$kr\f$.
 * @param out Output buffer of length at least \c l_max + 1.
 *
 * @par Invariants
 * - \f$j_0(0) = 1\f$ and \f$j_{l>0}(0) = 0\f$ with zero division by zero.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c bessph in SIESTA \c matel.F90.
 */
KOKKOS_INLINE_FUNCTION void spherical_bessel_jl(int l_max, double x, double* out) {
    if (x < 1.0e-5) {
        double x_pow = 1.0;
        double denom = 1.0;
        const double x2 = x * x;
        for (int l = 0; l <= l_max; ++l) {
            if (l > 0) {
                x_pow *= x;
                denom *= static_cast<double>(2 * l + 1);
            }
            out[l] = (x_pow / denom) *
                     (1.0 - x2 / (2.0 * static_cast<double>(2 * l + 3)) +
                      (x2 * x2) / (8.0 * static_cast<double>((2 * l + 3) * (2 * l + 5))));
        }
        return;
    }
    const double j0 = std::sin(x) / x;
    out[0] = j0;
    if (l_max == 0) {
        return;
    }
    const double j1 = (j0 - std::cos(x)) / x;
    if (l_max == 1) {
        out[1] = j1;
        return;
    }
    if (x >= static_cast<double>(l_max) + 2.0) {
        out[1] = j1;
        for (int l = 1; l < l_max; ++l) {
            out[l + 1] = (static_cast<double>(2 * l + 1) / x) * out[l] - out[l - 1];
        }
        return;
    }
    const int l_start = (l_max + 28 < 62) ? (l_max + 28) : 62;
    double jm1 = 0.0;
    double jcurr = 1.0e-30;
    double tmp[64]{};
    tmp[l_start] = jcurr;
    for (int l = l_start; l >= 1; --l) {
        const double jprev = (static_cast<double>(2 * l + 1) / x) * jcurr - jm1;
        tmp[l - 1] = jprev;
        jm1 = jcurr;
        jcurr = jprev;
    }
    const double scale = (std::abs(tmp[0]) > std::abs(tmp[1])) ? (j0 / tmp[0]) : (j1 / tmp[1]);
    for (int l = 1; l <= l_max; ++l) {
        out[l] = tmp[l] * scale;
    }
}

/**
 * @brief Evaluate real solid harmonics \f$C_{lm}(\mathbf{r}) = r^l Y_{lm}(\hat{\mathbf{r}})\f$ and
 * Cartesian gradients.
 *
 * @par Theory
 * Computes orthonormal real solid harmonics indexed sequentially by \f$l^2 + (m + l)\f$ for
 * \f$0 \le l \le l_{\max}\f$ and \f$-l \le m \le l\f$ under SIESTA's real convention.
 *
 * @par Algorithm
 * Stack-allocated homogeneous Cartesian polynomial recurrence requiring zero heap allocations,
 * usable in both Kokkos host and GPU device kernels up to \f$l_{\max} \le 10\f$.
 *
 * @param x Cartesian x coordinate in Bohr.
 * @param y Cartesian y coordinate in Bohr.
 * @param z Cartesian z coordinate in Bohr.
 * @param l_max Maximum angular momentum (\f$0 \le l_{\max} \le 10\f$).
 * @param c_lm Output solid harmonic array of length \f$(l_{\max}+1)^2\f$.
 * @param dc_lm Optional output gradient array \f$(\partial_x, \partial_y, \partial_z) C_{lm}\f$
 *        of length \f$3(l_{\max}+1)^2\f$ (may be \c nullptr).
 *
 * @par Invariants
 * - Polynomial exactness at \f$\mathbf{r} = \mathbf{0}\f$ with no division by \f$r\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c spher_harm.f solid harmonic and gradient evaluation up to \f$l \le 10\f$.
 */
KOKKOS_INLINE_FUNCTION void real_solid_harmonics_and_grad(double x, double y, double z, int l_max,
                                                          double* c_lm, double* dc_lm = nullptr) {
    if (l_max == 0) {
        c_lm[0] = detail::solid_harmonic_norm(0, 0);
        if (dc_lm != nullptr) {
            dc_lm[0] = 0.0;
            dc_lm[1] = 0.0;
            dc_lm[2] = 0.0;
        }
        return;
    }
    if (l_max == 1) {
        constexpr double c0 = detail::solid_harmonic_norm(0, 0);
        constexpr double c1 = detail::solid_harmonic_norm(1, 0);
        c_lm[0] = c0;
        c_lm[1] = c1 * y;
        c_lm[2] = c1 * z;
        c_lm[3] = c1 * x;
        if (dc_lm != nullptr) {
            dc_lm[0] = 0.0;
            dc_lm[1] = 0.0;
            dc_lm[2] = 0.0;
            dc_lm[3] = 0.0;
            dc_lm[4] = c1;
            dc_lm[5] = 0.0;
            dc_lm[6] = 0.0;
            dc_lm[7] = 0.0;
            dc_lm[8] = c1;
            dc_lm[9] = c1;
            dc_lm[10] = 0.0;
            dc_lm[11] = 0.0;
        }
        return;
    }

    constexpr int kS = kMaxHarmonicL + 1;
    constexpr int kN = kS * kS;
    auto idx = [](int l, int m) -> int { return l * kS + m; };
    const double r2 = x * x + y * y + z * z;

    if (dc_lm == nullptr) {
        double A[kN];
        double B[kN];
        A[0] = 1.0;
        B[0] = 0.0;
        for (int l = 0; l < l_max; ++l) {
            const double f = static_cast<double>(2 * l + 1);
            const int cur = idx(l, l);
            const int nxt = idx(l + 1, l + 1);
            A[nxt] = f * (x * A[cur] - y * B[cur]);
            B[nxt] = f * (x * B[cur] + y * A[cur]);
        }
        for (int m = 0; m < l_max; ++m) {
            const double f = static_cast<double>(2 * m + 1);
            const int cur = idx(m, m);
            const int nxt = idx(m + 1, m);
            A[nxt] = f * z * A[cur];
            B[nxt] = f * z * B[cur];
            for (int l = m + 1; l < l_max; ++l) {
                const double inv_denom = 1.0 / static_cast<double>(l + 1 - m);
                const double c1 = static_cast<double>(2 * l + 1) * inv_denom;
                const double c2 = static_cast<double>(l + m) * inv_denom;
                const int i_cur = idx(l, m);
                const int i_prev = idx(l - 1, m);
                const int i_nxt = idx(l + 1, m);
                A[i_nxt] = c1 * z * A[i_cur] - c2 * r2 * A[i_prev];
                B[i_nxt] = c1 * z * B[i_cur] - c2 * r2 * B[i_prev];
            }
        }
        for (int l = 0; l <= l_max; ++l) {
            for (int m = -l; m <= l; ++m) {
                const int am = (m < 0) ? -m : m;
                const double norm = detail::solid_harmonic_norm(l, am);
                const int out_idx = l * l + (m + l);
                const int tbl_idx = idx(l, am);
                c_lm[out_idx] = norm * ((m < 0) ? B[tbl_idx] : A[tbl_idx]);
            }
        }
        return;
    }

    double A[kN];
    double B[kN];
    double dAx[kN];
    double dAy[kN];
    double dAz[kN];
    double dBx[kN];
    double dBy[kN];
    double dBz[kN];

    A[0] = 1.0;
    B[0] = 0.0;
    dAx[0] = 0.0;
    dAy[0] = 0.0;
    dAz[0] = 0.0;
    dBx[0] = 0.0;
    dBy[0] = 0.0;
    dBz[0] = 0.0;

    for (int l = 0; l < l_max; ++l) {
        const double f = static_cast<double>(2 * l + 1);
        const int cur = idx(l, l);
        const int nxt = idx(l + 1, l + 1);
        A[nxt] = f * (x * A[cur] - y * B[cur]);
        B[nxt] = f * (x * B[cur] + y * A[cur]);
        dAx[nxt] = f * (A[cur] + x * dAx[cur] - y * dBx[cur]);
        dAy[nxt] = f * (x * dAy[cur] - B[cur] - y * dBy[cur]);
        dAz[nxt] = f * (x * dAz[cur] - y * dBz[cur]);
        dBx[nxt] = f * (B[cur] + x * dBx[cur] + y * dAx[cur]);
        dBy[nxt] = f * (x * dBy[cur] + A[cur] + y * dAy[cur]);
        dBz[nxt] = f * (x * dBz[cur] + y * dAz[cur]);
    }
    for (int m = 0; m < l_max; ++m) {
        const double f = static_cast<double>(2 * m + 1);
        const int cur = idx(m, m);
        const int nxt = idx(m + 1, m);
        A[nxt] = f * z * A[cur];
        B[nxt] = f * z * B[cur];
        dAx[nxt] = f * z * dAx[cur];
        dAy[nxt] = f * z * dAy[cur];
        dAz[nxt] = f * (A[cur] + z * dAz[cur]);
        dBx[nxt] = f * z * dBx[cur];
        dBy[nxt] = f * z * dBy[cur];
        dBz[nxt] = f * (B[cur] + z * dBz[cur]);
        for (int l = m + 1; l < l_max; ++l) {
            const double inv_denom = 1.0 / static_cast<double>(l + 1 - m);
            const double c1 = static_cast<double>(2 * l + 1) * inv_denom;
            const double c2 = static_cast<double>(l + m) * inv_denom;
            const int i_cur = idx(l, m);
            const int i_prev = idx(l - 1, m);
            const int i_nxt = idx(l + 1, m);
            A[i_nxt] = c1 * z * A[i_cur] - c2 * r2 * A[i_prev];
            B[i_nxt] = c1 * z * B[i_cur] - c2 * r2 * B[i_prev];
            dAx[i_nxt] = c1 * z * dAx[i_cur] - c2 * (2.0 * x * A[i_prev] + r2 * dAx[i_prev]);
            dAy[i_nxt] = c1 * z * dAy[i_cur] - c2 * (2.0 * y * A[i_prev] + r2 * dAy[i_prev]);
            dAz[i_nxt] =
                c1 * (A[i_cur] + z * dAz[i_cur]) - c2 * (2.0 * z * A[i_prev] + r2 * dAz[i_prev]);
            dBx[i_nxt] = c1 * z * dBx[i_cur] - c2 * (2.0 * x * B[i_prev] + r2 * dBx[i_prev]);
            dBy[i_nxt] = c1 * z * dBy[i_cur] - c2 * (2.0 * y * B[i_prev] + r2 * dBy[i_prev]);
            dBz[i_nxt] =
                c1 * (B[i_cur] + z * dBz[i_cur]) - c2 * (2.0 * z * B[i_prev] + r2 * dBz[i_prev]);
        }
    }

    for (int l = 0; l <= l_max; ++l) {
        for (int m = -l; m <= l; ++m) {
            const int am = (m < 0) ? -m : m;
            const double norm = detail::solid_harmonic_norm(l, am);
            const int out_idx = l * l + (m + l);
            const int tbl_idx = idx(l, am);
            const bool neg = (m < 0);
            c_lm[out_idx] = norm * (neg ? B[tbl_idx] : A[tbl_idx]);
            dc_lm[3 * out_idx + 0] = norm * (neg ? dBx[tbl_idx] : dAx[tbl_idx]);
            dc_lm[3 * out_idx + 1] = norm * (neg ? dBy[tbl_idx] : dAy[tbl_idx]);
            dc_lm[3 * out_idx + 2] = norm * (neg ? dBz[tbl_idx] : dAz[tbl_idx]);
        }
    }
}

/**
 * @brief Evaluate real solid harmonics \f$C_{lm}(\mathbf{r}) = r^l Y_{lm}(\hat{\mathbf{r}})\f$,
 * gradients, and Cartesian Hessians.
 *
 * @par Theory
 * Computes orthonormal real solid harmonics \f$C_{lm}\f$, gradients \f$\partial_\alpha C_{lm}\f$,
 * and symmetric second derivatives \f$\partial_\alpha\partial_\beta C_{lm}\f$ indexed sequentially
 * by \f$l^2 + (m + l)\f$ for \f$0 \le l \le l_{\max}\f$ and \f$-l \le m \le l\f$.
 *
 * @par Algorithm
 * Extends the homogeneous Cartesian polynomial recurrence with six symmetric second-derivative
 * channels `(xx, xy, xz, yy, yz, zz)` stored contiguously without heap allocations or division by
 * \f$r\f$.
 *
 * @param x Cartesian x coordinate in Bohr.
 * @param y Cartesian y coordinate in Bohr.
 * @param z Cartesian z coordinate in Bohr.
 * @param l_max Maximum angular momentum (\f$0 \le l_{\max} \le 10\f$).
 * @param c_lm Output solid harmonic array of length \f$(l_{\max}+1)^2\f$.
 * @param dc_lm Optional output gradient array of length \f$3(l_{\max}+1)^2\f$ (may be \c nullptr).
 * @param d2c_lm Optional output symmetric Hessian array `(xx, xy, xz, yy, yz, zz)` of length
 *        \f$6(l_{\max}+1)^2\f$ (may be \c nullptr).
 *
 * @par Invariants
 * - Harmonicity: \f$d2c_{xx} + d2c_{yy} + d2c_{zz} = 0\f$ and exact polynomial values at \f$r=0\f$.
 *
 * @par SIESTA/AE Mapping
 * Enables analytical GGA and Atomic ZORA orbital-Hessian Pulay forces and virial stresses.
 */
KOKKOS_INLINE_FUNCTION void real_solid_harmonics_and_hess(double x, double y, double z, int l_max,
                                                          double* c_lm, double* dc_lm = nullptr,
                                                          double* d2c_lm = nullptr) {
    if (l_max == 0) {
        c_lm[0] = detail::solid_harmonic_norm(0, 0);
        if (dc_lm != nullptr) {
            dc_lm[0] = 0.0;
            dc_lm[1] = 0.0;
            dc_lm[2] = 0.0;
        }
        if (d2c_lm != nullptr) {
            for (int h = 0; h < 6; ++h) {
                d2c_lm[h] = 0.0;
            }
        }
        return;
    }

    constexpr int kS = kMaxHarmonicL + 1;
    constexpr int kN = kS * kS;
    double A[kN];
    double B[kN];
    double dAx[kN];
    double dAy[kN];
    double dAz[kN];
    double dBx[kN];
    double dBy[kN];
    double dBz[kN];
    double d2A[6][kN];
    double d2B[6][kN];

    auto idx = [](int l, int m) -> int { return l * kS + m; };
    const double r2 = x * x + y * y + z * z;
    const bool need_hess = (d2c_lm != nullptr);
    const bool need_grad = (dc_lm != nullptr) || need_hess;

    A[0] = 1.0;
    B[0] = 0.0;
    if (need_grad) {
        dAx[0] = 0.0;
        dAy[0] = 0.0;
        dAz[0] = 0.0;
        dBx[0] = 0.0;
        dBy[0] = 0.0;
        dBz[0] = 0.0;
    }
    if (need_hess) {
        for (int h = 0; h < 6; ++h) {
            d2A[h][0] = 0.0;
            d2B[h][0] = 0.0;
        }
    }
    for (int l = 0; l < l_max; ++l) {
        const double f = static_cast<double>(2 * l + 1);
        const int cur = idx(l, l);
        const int nxt = idx(l + 1, l + 1);
        A[nxt] = f * (x * A[cur] - y * B[cur]);
        B[nxt] = f * (x * B[cur] + y * A[cur]);
        if (need_grad) {
            dAx[nxt] = f * (A[cur] + x * dAx[cur] - y * dBx[cur]);
            dAy[nxt] = f * (x * dAy[cur] - B[cur] - y * dBy[cur]);
            dAz[nxt] = f * (x * dAz[cur] - y * dBz[cur]);
            dBx[nxt] = f * (B[cur] + x * dBx[cur] + y * dAx[cur]);
            dBy[nxt] = f * (x * dBy[cur] + A[cur] + y * dAy[cur]);
            dBz[nxt] = f * (x * dBz[cur] + y * dAz[cur]);
        }
        if (need_hess) {
            d2A[0][nxt] = f * (2.0 * dAx[cur] + x * d2A[0][cur] - y * d2B[0][cur]);
            d2A[1][nxt] = f * (dAy[cur] + x * d2A[1][cur] - dBx[cur] - y * d2B[1][cur]);
            d2A[2][nxt] = f * (dAz[cur] + x * d2A[2][cur] - y * d2B[2][cur]);
            d2A[3][nxt] = f * (x * d2A[3][cur] - 2.0 * dBy[cur] - y * d2B[3][cur]);
            d2A[4][nxt] = f * (x * d2A[4][cur] - dBz[cur] - y * d2B[4][cur]);
            d2A[5][nxt] = f * (x * d2A[5][cur] - y * d2B[5][cur]);

            d2B[0][nxt] = f * (2.0 * dBx[cur] + x * d2B[0][cur] + y * d2A[0][cur]);
            d2B[1][nxt] = f * (dBy[cur] + x * d2B[1][cur] + dAx[cur] + y * d2A[1][cur]);
            d2B[2][nxt] = f * (dBz[cur] + x * d2B[2][cur] + y * d2A[2][cur]);
            d2B[3][nxt] = f * (x * d2B[3][cur] + 2.0 * dAy[cur] + y * d2A[3][cur]);
            d2B[4][nxt] = f * (x * d2B[4][cur] + dAz[cur] + y * d2A[4][cur]);
            d2B[5][nxt] = f * (x * d2B[5][cur] + y * d2A[5][cur]);
        }
    }
    for (int m = 0; m < l_max; ++m) {
        const double f = static_cast<double>(2 * m + 1);
        const int cur = idx(m, m);
        const int nxt = idx(m + 1, m);
        A[nxt] = f * z * A[cur];
        B[nxt] = f * z * B[cur];
        if (need_grad) {
            dAx[nxt] = f * z * dAx[cur];
            dAy[nxt] = f * z * dAy[cur];
            dAz[nxt] = f * (A[cur] + z * dAz[cur]);
            dBx[nxt] = f * z * dBx[cur];
            dBy[nxt] = f * z * dBy[cur];
            dBz[nxt] = f * (B[cur] + z * dBz[cur]);
        }
        if (need_hess) {
            d2A[0][nxt] = f * z * d2A[0][cur];
            d2A[1][nxt] = f * z * d2A[1][cur];
            d2A[2][nxt] = f * (dAx[cur] + z * d2A[2][cur]);
            d2A[3][nxt] = f * z * d2A[3][cur];
            d2A[4][nxt] = f * (dAy[cur] + z * d2A[4][cur]);
            d2A[5][nxt] = f * (2.0 * dAz[cur] + z * d2A[5][cur]);

            d2B[0][nxt] = f * z * d2B[0][cur];
            d2B[1][nxt] = f * z * d2B[1][cur];
            d2B[2][nxt] = f * (dBx[cur] + z * d2B[2][cur]);
            d2B[3][nxt] = f * z * d2B[3][cur];
            d2B[4][nxt] = f * (dBy[cur] + z * d2B[4][cur]);
            d2B[5][nxt] = f * (2.0 * dBz[cur] + z * d2B[5][cur]);
        }
        for (int l = m + 1; l < l_max; ++l) {
            const double inv_denom = 1.0 / static_cast<double>(l + 1 - m);
            const double c1 = static_cast<double>(2 * l + 1) * inv_denom;
            const double c2 = static_cast<double>(l + m) * inv_denom;
            const int i_cur = idx(l, m);
            const int i_prev = idx(l - 1, m);
            const int i_nxt = idx(l + 1, m);
            A[i_nxt] = c1 * z * A[i_cur] - c2 * r2 * A[i_prev];
            B[i_nxt] = c1 * z * B[i_cur] - c2 * r2 * B[i_prev];
            if (need_grad) {
                dAx[i_nxt] = c1 * z * dAx[i_cur] - c2 * (2.0 * x * A[i_prev] + r2 * dAx[i_prev]);
                dAy[i_nxt] = c1 * z * dAy[i_cur] - c2 * (2.0 * y * A[i_prev] + r2 * dAy[i_prev]);
                dAz[i_nxt] = c1 * (A[i_cur] + z * dAz[i_cur]) -
                             c2 * (2.0 * z * A[i_prev] + r2 * dAz[i_prev]);
                dBx[i_nxt] = c1 * z * dBx[i_cur] - c2 * (2.0 * x * B[i_prev] + r2 * dBx[i_prev]);
                dBy[i_nxt] = c1 * z * dBy[i_cur] - c2 * (2.0 * y * B[i_prev] + r2 * dBy[i_prev]);
                dBz[i_nxt] = c1 * (B[i_cur] + z * dBz[i_cur]) -
                             c2 * (2.0 * z * B[i_prev] + r2 * dBz[i_prev]);
            }
            if (need_hess) {
                d2A[0][i_nxt] =
                    c1 * z * d2A[0][i_cur] -
                    c2 * (2.0 * A[i_prev] + 4.0 * x * dAx[i_prev] + r2 * d2A[0][i_prev]);
                d2A[1][i_nxt] =
                    c1 * z * d2A[1][i_cur] -
                    c2 * (2.0 * x * dAy[i_prev] + 2.0 * y * dAx[i_prev] + r2 * d2A[1][i_prev]);
                d2A[2][i_nxt] =
                    c1 * (dAx[i_cur] + z * d2A[2][i_cur]) -
                    c2 * (2.0 * x * dAz[i_prev] + 2.0 * z * dAx[i_prev] + r2 * d2A[2][i_prev]);
                d2A[3][i_nxt] =
                    c1 * z * d2A[3][i_cur] -
                    c2 * (2.0 * A[i_prev] + 4.0 * y * dAy[i_prev] + r2 * d2A[3][i_prev]);
                d2A[4][i_nxt] =
                    c1 * (dAy[i_cur] + z * d2A[4][i_cur]) -
                    c2 * (2.0 * y * dAz[i_prev] + 2.0 * z * dAy[i_prev] + r2 * d2A[4][i_prev]);
                d2A[5][i_nxt] =
                    c1 * (2.0 * dAz[i_cur] + z * d2A[5][i_cur]) -
                    c2 * (2.0 * A[i_prev] + 4.0 * z * dAz[i_prev] + r2 * d2A[5][i_prev]);

                d2B[0][i_nxt] =
                    c1 * z * d2B[0][i_cur] -
                    c2 * (2.0 * B[i_prev] + 4.0 * x * dBx[i_prev] + r2 * d2B[0][i_prev]);
                d2B[1][i_nxt] =
                    c1 * z * d2B[1][i_cur] -
                    c2 * (2.0 * x * dBy[i_prev] + 2.0 * y * dBx[i_prev] + r2 * d2B[1][i_prev]);
                d2B[2][i_nxt] =
                    c1 * (dBx[i_cur] + z * d2B[2][i_cur]) -
                    c2 * (2.0 * x * dBz[i_prev] + 2.0 * z * dBx[i_prev] + r2 * d2B[2][i_prev]);
                d2B[3][i_nxt] =
                    c1 * z * d2B[3][i_cur] -
                    c2 * (2.0 * B[i_prev] + 4.0 * y * dBy[i_prev] + r2 * d2B[3][i_prev]);
                d2B[4][i_nxt] =
                    c1 * (dBy[i_cur] + z * d2B[4][i_cur]) -
                    c2 * (2.0 * y * dBz[i_prev] + 2.0 * z * dBy[i_prev] + r2 * d2B[4][i_prev]);
                d2B[5][i_nxt] =
                    c1 * (2.0 * dBz[i_cur] + z * d2B[5][i_cur]) -
                    c2 * (2.0 * B[i_prev] + 4.0 * z * dBz[i_prev] + r2 * d2B[5][i_prev]);
            }
        }
    }

    for (int l = 0; l <= l_max; ++l) {
        for (int m = -l; m <= l; ++m) {
            const int am = (m < 0) ? -m : m;
            const double norm = detail::solid_harmonic_norm(l, am);
            const int out_idx = l * l + (m + l);
            const int tbl_idx = idx(l, am);
            const bool neg = (m < 0);
            c_lm[out_idx] = norm * (neg ? B[tbl_idx] : A[tbl_idx]);
            if (dc_lm != nullptr) {
                dc_lm[3 * out_idx + 0] = norm * (neg ? dBx[tbl_idx] : dAx[tbl_idx]);
                dc_lm[3 * out_idx + 1] = norm * (neg ? dBy[tbl_idx] : dAy[tbl_idx]);
                dc_lm[3 * out_idx + 2] = norm * (neg ? dBz[tbl_idx] : dAz[tbl_idx]);
            }
            if (need_hess) {
                for (int h = 0; h < 6; ++h) {
                    d2c_lm[6 * out_idx + h] = norm * (neg ? d2B[h][tbl_idx] : d2A[h][tbl_idx]);
                }
            }
        }
    }
}

/**
 * @brief Uniform-grid natural cubic spline interpolant with \f$O(1)\f$ evaluation.
 *
 * @par Theory
 * Evaluates piecewise \f$C^2\f$ cubic polynomials \f$f(r)\f$ and \f$f'(r)\f$ on uniform
 * spacing \f$\Delta r\f$ with natural boundary conditions \f$f''(0)=f''(r_{\max})=0\f$.
 *
 * @par Algorithm
 * Thomas tridiagonal factorization on construction, direct index clamping on evaluation.
 *
 * @par Invariants
 * - Returns 0 and 0 derivative for \f$r \ge r_{\text{cut}}\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c splift / \c splint in SIESTA \c radial.f for two-center radial tables.
 */
struct UniformCubicSpline {
    /// Uniform grid spacing \f$\Delta r\f$ in Bohr.
    double dr = 1.0;
    /// Strict cutoff radius \f$r_{\text{cut}}\f$ in Bohr.
    double rcut = 0.0;
    /// Tabulated values at uniform grid nodes.
    std::vector<double> y;
    /// Second derivatives at uniform grid nodes.
    std::vector<double> y2;

    /**
     * @brief Construct natural cubic spline from uniform radial samples on \f$[0, r_{\max}]\f$.
     *
     * @par Theory
     * Enforces natural curvature \f$y''_0 = y''_{N-1} = 0\f$ across uniform intervals.
     *
     * @par Algorithm
     * Executes the linear-time Thomas tridiagonal solver.
     *
     * @param vals Uniformly spaced function samples.
     * @param n Number of grid points.
     * @param r_max Maximum grid radius in Bohr.
     * @param r_cut Cutoff radius beyond which the spline evaluates to zero.
     *
     * @par Invariants
     * - Reproduces tabulated values at all interior nodes.
     *
     * @par SIESTA/AE Mapping
     * Replaces \c spline setup in \c radial.f.
     */
    void build(const double* vals, int n, double r_max, double r_cut);

    /**
     * @brief Evaluate \f$f(r)\f$ and optionally \f$f'(r)\f$ and \f$f''(r)\f$.
     *
     * @par Theory
     * Evaluates piecewise cubic Hermite form in normalized cell coordinate.
     *
     * @par Algorithm
     * \f$O(1)\f$ index lookup with analytic first and second derivatives.
     *
     * @param r Radial distance in Bohr.
     * @param dfdr Optional pointer receiving \f$f'(r)\f$.
     * @param d2fdr2 Optional pointer receiving \f$f''(r)\f$.
     * @return Interpolated value \f$f(r)\f$ (0 if \f$r \ge r_{\text{cut}}\f$).
     *
     * @par Invariants
     * - Strictly zero for \f$r \ge r_{\text{cut}}\f$.
     *
     * @par SIESTA/AE Mapping
     * Replaces \c splint in \c radial.f.
     */
    [[nodiscard]] double eval(double r, double* dfdr = nullptr, double* d2fdr2 = nullptr) const;
};

/**
 * @brief Build cubic-spline coefficients in logarithmic index coordinate \f$t = \ln(r/r_0)/h\f$.
 *
 * @par Theory
 * Populates \c RadialTable::{c1, c2, c3} so the reduced function \f$f(t) = R(r)/r^l\f$ on
 * \f$r_i = r_0 e^{ih}\f$ is represented on each interval \f$[i, i+1]\f$ by
 * \f$f(i + u) = y_i + c_{1,i} u + c_{2,i} u^2 + c_{3,i} u^3\f$ for \f$u \in [0, 1)\f$.
 *
 * @par Algorithm
 * Solves a natural cubic spline tridiagonal system in unit-spaced index coordinate \f$t\f$.
 *
 * @param table RadialTable with populated \c r0, \c h, \c n_pts, \c r_cut, and \c values.
 *
 * @par Invariants
 * - After return, \c c1, \c c2, \c c3 each have length \c n_pts.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA's \c splift / \c rad_setup on logarithmic meshes.
 */
void build_log_cubic_spline(RadialTable& table);

/**
 * @brief Evaluate reduced \c RadialTable \f$f(r) = R(r)/r^l\f$ and radial derivatives wrt \f$r\f$.
 *
 * @par Theory
 * Evaluates the cubic polynomial in \f$t = \ln(r/r_0)/h\f$ and transforms derivatives via
 * \f$df/dr = (df/dt)/(h r)\f$ and \f$d^2f/dr^2 = ((d^2f/dt^2)/h^2 - (df/dt)/h)/r^2\f$. For
 * \f$r < r_0\f$, smoothly extrapolates to the \f$r \to 0\f$ value.
 *
 * @par Algorithm
 * Performs \f$O(1)\f$ logarithmic coordinate lookup and Horner evaluation.
 *
 * @param table Populated and spline-built \c RadialTable.
 * @param r Radial distance in Bohr.
 * @param dfdr Optional output receiving \f$d(R/r^l)/dr\f$.
 * @param d2fdr2 Optional output receiving \f$d^2(R/r^l)/dr^2\f$.
 * @return Reduced function value \f$R(r)/r^l\f$ (0 if \f$r \ge r_{\text{cut}}\f$).
 *
 * @par Invariants
 * - Strictly vanishes for \f$r \ge r_{\text{cut}}\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c splint on logarithmic radial NAO/potential tables.
 */
[[nodiscard]] double eval_radial_table(const RadialTable& table, double r, double* dfdr = nullptr,
                                       double* d2fdr2 = nullptr);

} // namespace siesta_kokkos::core
