/**
 * @file two_center.cpp
 * @brief All-electron Fourier-Bessel two-center overlap, kinetic, and derivative implementation.
 */

#include "siesta_kokkos/integrals/two_center.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/math_utils.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

namespace siesta_kokkos::integrals {

namespace {

constexpr int kMaxOrbL = 4;
constexpr int kMaxBigL = 2 * kMaxOrbL;
constexpr double kStretchedK0 = 0.02;

class RealGauntTable {
public:
    RealGauntTable() {
        const int n_orb_all = (kMaxOrbL + 1) * (kMaxOrbL + 1);
        const int n_big = (kMaxBigL + 1) * (kMaxBigL + 1);
        table_.assign(static_cast<std::size_t>(n_orb_all * n_orb_all * n_big), 0.0);

        // 24-point Gauss-Legendre in mu = cos(theta) in [-1, 1] (exact up to deg 47)
        const int n_mu = 24;
        std::vector<double> mu_pts(static_cast<std::size_t>(n_mu));
        std::vector<double> mu_wts(static_cast<std::size_t>(n_mu));
        gauss_legendre(n_mu, mu_pts, mu_wts);

        const int n_phi = 48;
        const double dphi = 2.0 * core::kPi / static_cast<double>(n_phi);
        std::vector<double> c_lm(static_cast<std::size_t>(n_big));

        for (int imu = 0; imu < n_mu; ++imu) {
            const double z = mu_pts[static_cast<std::size_t>(imu)];
            const double sin_t = std::sqrt(std::max(0.0, 1.0 - z * z));
            const double w_mu = mu_wts[static_cast<std::size_t>(imu)];
            for (int iphi = 0; iphi < n_phi; ++iphi) {
                const double phi = static_cast<double>(iphi) * dphi;
                const double x = sin_t * std::cos(phi);
                const double y = sin_t * std::sin(phi);
                core::real_solid_harmonics_and_grad(x, y, z, kMaxBigL, c_lm.data(), nullptr);
                const double w = w_mu * dphi;
                for (int a = 0; a < n_orb_all; ++a) {
                    const double ya = c_lm[static_cast<std::size_t>(a)];
                    for (int b = 0; b < n_orb_all; ++b) {
                        const double yab = w * ya * c_lm[static_cast<std::size_t>(b)];
                        double* dst =
                            &table_[static_cast<std::size_t>((a * n_orb_all + b) * n_big)];
                        for (int c = 0; c < n_big; ++c) {
                            dst[c] += yab * c_lm[static_cast<std::size_t>(c)];
                        }
                    }
                }
            }
        }
    }

    [[nodiscard]] double get(int l1, int m1, int l2, int m2, int L, int M) const {
        const int n_orb_all = (kMaxOrbL + 1) * (kMaxOrbL + 1);
        const int n_big = (kMaxBigL + 1) * (kMaxBigL + 1);
        const int a = l1 * l1 + (m1 + l1);
        const int b = l2 * l2 + (m2 + l2);
        const int c = L * L + (M + L);
        return table_[static_cast<std::size_t>((a * n_orb_all + b) * n_big + c)];
    }

private:
    std::vector<double> table_;

    static void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
        const int m = (n + 1) / 2;
        for (int i = 0; i < m; ++i) {
            double z = std::cos(core::kPi * (static_cast<double>(i) + 0.75) /
                                (static_cast<double>(n) + 0.5));
            double pp = 0.0;
            for (int iter = 0; iter < 50; ++iter) {
                double p1 = 1.0;
                double p2 = 0.0;
                for (int j = 1; j <= n; ++j) {
                    const double p3 = p2;
                    p2 = p1;
                    p1 = ((2.0 * static_cast<double>(j) - 1.0) * z * p2 -
                          static_cast<double>(j - 1) * p3) /
                         static_cast<double>(j);
                }
                pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
                const double z1 = z;
                z = z1 - p1 / pp;
                if (std::abs(z - z1) < 1.0e-15) {
                    break;
                }
            }
            x[static_cast<std::size_t>(i)] = -z;
            x[static_cast<std::size_t>(n - 1 - i)] = z;
            const double wt = 2.0 / ((1.0 - z * z) * pp * pp);
            w[static_cast<std::size_t>(i)] = wt;
            w[static_cast<std::size_t>(n - 1 - i)] = wt;
        }
    }
};

struct ShellEntry {
    int species_idx = 0;
    int l = 0;
    double r_cut = 0.0;
    std::vector<double> f_k; // Hankel transform R~(k)
    core::UniformCubicSpline fk_u_spline;
    const core::RadialTable* table = nullptr;
};

// One-centre overlap int R1 R2 r^2 dr and kinetic (1/2) int [R1' R2' + l(l+1) R1 R2 / r^2] r^2 dr
// of two radial functions of the same l on the same atom (R = r^l f, f the reduced table), by
// composite Simpson in x = ln r on [r0, min(r_cut)] with 8 sub-intervals per table interval. The
// Fourier-Bessel value at R = 0 truncates the k integral at k_max; for ZORA s functions,
// R ~ r^(gamma - 1) with gamma = sqrt(1 - Z^2/c^2), k^4 |R~(k)|^2 decays only as k^(2 gamma - 4):
// the truncated kinetic energy misses ~180 Ha per Au 1s electron and its overlap 2.6e-5 (D-022).
std::pair<double, double> onsite_integrals(const core::RadialTable& t1,
                                           const core::RadialTable& t2) {
    const int l = t1.l;
    const double r_end = std::min(t1.r_cut, t2.r_cut);
    const double r_beg = std::max(t1.r0, t2.r0);
    if (r_end <= r_beg) {
        return {0.0, 0.0};
    }
    const double x0 = std::log(r_beg);
    const double x1 = std::log(r_end);
    int n = 8 * static_cast<int>(std::ceil((x1 - x0) / std::min(t1.h, t2.h)));
    n += n % 2;
    const double dx = (x1 - x0) / static_cast<double>(n);
    const double ll = static_cast<double>(l * (l + 1));
    double acc = 0.0;
    double acc_s = 0.0;
    for (int i = 0; i <= n; ++i) {
        const double r = std::exp(x0 + static_cast<double>(i) * dx);
        double d1 = 0.0;
        double d2 = 0.0;
        const double f1 = core::eval_radial_table(t1, r, &d1);
        const double f2 = core::eval_radial_table(t2, r, &d2);
        const double rl = (l == 0) ? 1.0 : std::pow(r, l);
        const double rlm1 = (l == 0) ? 0.0 : static_cast<double>(l) * std::pow(r, l - 1);
        const double R1 = rl * f1;
        const double R2 = rl * f2;
        const double dR1 = rlm1 * f1 + rl * d1;
        const double dR2 = rlm1 * f2 + rl * d2;
        const double integrand = (dR1 * dR2 * r * r + ll * R1 * R2) * r; // dr = r dx
        const double wq = (i == 0 || i == n) ? 1.0 : ((i % 2 != 0) ? 4.0 : 2.0);
        acc += wq * integrand;
        acc_s += wq * R1 * R2 * r * r * r;
    }
    return {acc_s * dx / 3.0, 0.5 * acc * dx / 3.0};
}

double factorial_int(int n) {
    double res = 1.0;
    for (int k = 2; k <= n; ++k) {
        res *= static_cast<double>(k);
    }
    return res;
}

void fft_radix2_forward(std::vector<std::complex<double>>& a,
                        std::vector<std::complex<double>>& tw_scratch) {
    const std::size_t n = a.size();
    if (n <= 1) {
        return;
    }
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; (j & bit) != 0; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }
    tw_scratch.resize(n >> 1);
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * core::kPi / static_cast<double>(len);
        const std::size_t half = len >> 1;
        for (std::size_t j = 0; j < half; ++j) {
            const double theta = ang * static_cast<double>(j);
            tw_scratch[j] = std::complex<double>(std::cos(theta), std::sin(theta));
        }
        for (std::size_t i = 0; i < n; i += len) {
            for (std::size_t j = 0; j < half; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + half] * tw_scratch[j];
                a[i + j] = u + v;
                a[i + j + half] = u - v;
            }
        }
    }
}

// Stretched logarithmic k-grid: k(u) = k0 * (exp(alpha * u) - 1), u in [0, n_k - 1]
// Resolves both diffuse valence (k ~ 0.05) and steep 1s core orbitals (k ~ 200+).
void build_stretched_k_grid(double k_max, int n_k, std::vector<double>& k_pts) {
    k_pts.resize(static_cast<std::size_t>(n_k));
    const double alpha = std::log(1.0 + k_max / kStretchedK0) / static_cast<double>(n_k - 1);
    for (int i = 0; i < n_k; ++i) {
        k_pts[static_cast<std::size_t>(i)] =
            kStretchedK0 * (std::exp(alpha * static_cast<double>(i)) - 1.0);
    }
}

std::vector<double> hankel_transform_log(const core::RadialTable& tbl,
                                         const std::vector<double>& k_pts) {
    const int n_k = static_cast<int>(k_pts.size());
    std::vector<double> fk(static_cast<std::size_t>(n_k), 0.0);
    const int n_r = tbl.n_pts;
    if (n_r < 2 || tbl.r_cut <= tbl.r0) {
        return fk;
    }

    const bool has_spline =
        (tbl.c1.size() == tbl.values.size() && tbl.c2.size() == tbl.values.size() &&
         tbl.c3.size() == tbl.values.size());

    struct LogPanel {
        double r_lo;
        double r_hi;
        double v0;
        double v1;
        double c1;
        double c2;
        double c3;
    };
    std::vector<LogPanel> panels;
    panels.reserve(static_cast<std::size_t>(n_r));

    for (int i = 0; i + 1 < n_r; ++i) {
        const double r_lo = tbl.r0 * std::exp(static_cast<double>(i) * tbl.h);
        if (r_lo >= tbl.r_cut) {
            break;
        }
        const double r_next = tbl.r0 * std::exp(static_cast<double>(i + 1) * tbl.h);
        const double r_hi = std::min(r_next, tbl.r_cut);
        if (r_hi <= r_lo) {
            break;
        }
        const auto iu = static_cast<std::size_t>(i);
        const double v0 = tbl.values[iu];
        const double v1 = tbl.values[iu + 1];
        const double c1 = has_spline ? tbl.c1[iu] : 0.0;
        const double c2 = has_spline ? tbl.c2[iu] : 0.0;
        const double c3 = has_spline ? tbl.c3[iu] : 0.0;
        if (v0 == 0.0 && v1 == 0.0 && c1 == 0.0 && c2 == 0.0 && c3 == 0.0) {
            continue;
        }
        panels.push_back({r_lo, r_hi, v0, v1, c1, c2, c3});
    }
    if (panels.empty()) {
        return fk;
    }

    // Integrate on [0, r0] leading tip assuming R(r) ~ v0 * (r/r0)^l
    const double v0_head = tbl.values[0];
    constexpr std::array<double, 2> x2 = {-0.57735026918962576451, 0.57735026918962576451};
    constexpr std::array<double, 4> x4 = {-0.86113631159405257522, -0.33998104358485630127,
                                          0.33998104358485630127, 0.86113631159405257522};
    constexpr std::array<double, 4> w4 = {0.34785484513745385737, 0.65214515486254614263,
                                          0.65214515486254614263, 0.34785484513745385737};

    Kokkos::parallel_for(
        "siesta_kokkos_hankel", Kokkos::RangePolicy<core::HostExecSpace>(0, n_k),
        [&](const int ik) {
            const double k = k_pts[static_cast<std::size_t>(ik)];
            std::vector<double> jl(static_cast<std::size_t>(tbl.l + 1), 0.0);
            double sum = 0.0;

            if (v0_head != 0.0 && tbl.l == 0) {
                // Smooth core r^2 * v0 * j_0(k r) integrated from 0 to r0
                const double half_r0 = 0.5 * tbl.r0;
                for (int q = 0; q < 2; ++q) {
                    const double r = half_r0 * (1.0 + x2[static_cast<std::size_t>(q)]);
                    core::spherical_bessel_jl(0, k * r, jl.data());
                    sum += half_r0 * r * r * v0_head * jl[0];
                }
            }

            auto eval_integrand = [&](const LogPanel& p, double r) {
                const double frac = std::clamp(std::log(r / p.r_lo) / tbl.h, 0.0, 1.0);
                const double f_red = has_spline
                                         ? (p.v0 + frac * (p.c1 + frac * (p.c2 + frac * p.c3)))
                                         : ((1.0 - frac) * p.v0 + frac * p.v1);
                const double rr = (tbl.l == 0) ? f_red : (f_red * std::pow(r, tbl.l));
                core::spherical_bessel_jl(tbl.l, k * r, jl.data());
                return r * r * rr * jl[static_cast<std::size_t>(tbl.l)];
            };

            for (const auto& p : panels) {
                const double dr = p.r_hi - p.r_lo;
                if (k * dr <= 0.05) {
                    const double mid = 0.5 * (p.r_lo + p.r_hi);
                    const double half = 0.5 * dr;
                    sum += half * (eval_integrand(p, mid + half * x2[0]) +
                                   eval_integrand(p, mid + half * x2[1]));
                } else {
                    const int n_sub = std::max(1, static_cast<int>(std::ceil((k * dr) / 0.6)));
                    const double sub_dr = dr / static_cast<double>(n_sub);
                    const double half = 0.5 * sub_dr;
                    for (int s = 0; s < n_sub; ++s) {
                        const double a = p.r_lo + static_cast<double>(s) * sub_dr;
                        const double mid = a + half;
                        double qsum = 0.0;
                        for (int q = 0; q < 4; ++q) {
                            const auto qu = static_cast<std::size_t>(q);
                            qsum += w4[qu] * eval_integrand(p, mid + half * x4[qu]);
                        }
                        sum += half * qsum;
                    }
                }
            }
            fk[static_cast<std::size_t>(ik)] = sum;
        });
    Kokkos::fence();
    return fk;
}

struct RadialPairSplines {
    std::vector<core::UniformCubicSpline> s_L; // S_L(R)/R^L for L = 0..l1+l2
    std::vector<core::UniformCubicSpline> t_L; // T_L(R)/R^L
    double r_cut = 0.0;
};

double double_factorial_odd(int L) {
    double df = 1.0;
    for (int k = 1; k <= 2 * L + 1; k += 2) {
        df *= static_cast<double>(k);
    }
    return df;
}

RadialPairSplines build_pair_splines(const ShellEntry& sh1, const ShellEntry& sh2, double k_max,
                                     int n_k) {
    RadialPairSplines ps;
    const int l_sum = sh1.l + sh2.l;
    ps.r_cut = sh1.r_cut + sh2.r_cut;
    ps.s_L.resize(static_cast<std::size_t>(l_sum + 1));
    ps.t_L.resize(static_cast<std::size_t>(l_sum + 1));
    if (ps.r_cut <= 0.0 || n_k < 2) {
        return ps;
    }

    int M = 1024;
    while ((k_max / static_cast<double>(M)) > (core::kPi / (3.0 * ps.r_cut)) && M < 65536) {
        M *= 2;
    }
    const double dk = k_max / static_cast<double>(M);
    int n_fft = 2 * M;
    while ((2.0 * core::kPi) / (static_cast<double>(n_fft) * dk) > 0.015 && n_fft < 131072) {
        n_fft *= 2;
    }
    const double dR = (2.0 * core::kPi) / (static_cast<double>(n_fft) * dk);
    const int n_r = static_cast<int>(std::ceil(ps.r_cut / dR)) + 1;

    const double alpha = std::log(1.0 + k_max / kStretchedK0) / static_cast<double>(n_k - 1);
    const double u_max_eval = static_cast<double>(n_k - 1) * (1.0 - 1.0e-12);
    std::vector<double> k_u(static_cast<std::size_t>(M + 1), 0.0);
    std::vector<double> f_s(static_cast<std::size_t>(M + 1), 0.0);
    std::vector<double> f_t(static_cast<std::size_t>(M + 1), 0.0);
    for (int j = 0; j <= M; ++j) {
        const auto ju = static_cast<std::size_t>(j);
        const double k = static_cast<double>(j) * dk;
        k_u[ju] = k;
        const double u = std::clamp(std::log(1.0 + k / kStretchedK0) / alpha, 0.0, u_max_eval);
        const double fk = sh1.fk_u_spline.eval(u) * sh2.fk_u_spline.eval(u);
        const double k2 = k * k;
        f_s[ju] = 8.0 * k2 * fk;
        f_t[ju] = 4.0 * k2 * k2 * fk;
    }

    std::vector<std::vector<std::complex<double>>> fs_m(
        static_cast<std::size_t>(l_sum + 1),
        std::vector<std::complex<double>>(static_cast<std::size_t>(n_r)));
    std::vector<std::vector<std::complex<double>>> ft_m(
        static_cast<std::size_t>(l_sum + 1),
        std::vector<std::complex<double>>(static_cast<std::size_t>(n_r)));
    std::vector<std::complex<double>> z_buf(static_cast<std::size_t>(n_fft));
    std::vector<std::complex<double>> tw_scratch;
    const auto n_fft_u = static_cast<std::size_t>(n_fft);

    for (int m = 0; m <= l_sum; ++m) {
        const auto mu = static_cast<std::size_t>(m);
        std::fill(z_buf.begin(), z_buf.end(), std::complex<double>(0.0, 0.0));
        for (int j = 1; j <= M; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const double inv_km1 = std::pow(k_u[ju], -(m + 1));
            const double wt = (j == M) ? 0.5 : 1.0;
            z_buf[ju] = std::complex<double>(wt * f_s[ju] * inv_km1, wt * f_t[ju] * inv_km1);
        }
        fft_radix2_forward(z_buf, tw_scratch);
        for (int n = 1; n < n_r; ++n) {
            const auto nu = static_cast<std::size_t>(n);
            const std::complex<double> zn = z_buf[nu];
            const std::complex<double> zc = std::conj(z_buf[n_fft_u - nu]);
            fs_m[mu][nu] = 0.5 * dk * (zn + zc);
            ft_m[mu][nu] = std::complex<double>(0.0, -0.5 * dk) * (zn - zc);
        }
    }

    const double r_max_spline = static_cast<double>(n_r - 1) * dR;
    std::vector<double> jl_local(static_cast<std::size_t>(l_sum + 1), 0.0);
    std::vector<double> s_vals(static_cast<std::size_t>(n_r), 0.0);
    std::vector<double> t_vals(static_cast<std::size_t>(n_r), 0.0);

    for (int L = std::abs(sh1.l - sh2.l); L <= l_sum; L += 2) {
        const auto lu = static_cast<std::size_t>(L);
        std::fill(s_vals.begin(), s_vals.end(), 0.0);
        std::fill(t_vals.begin(), t_vals.end(), 0.0);

        // R = 0 limit: lim_{R->0} j_L(kR) / R^L = k^L / (2L + 1)!!
        const double df_l = double_factorial_odd(L);
        double s0 = 0.0;
        double t0 = 0.0;
        for (int j = 0; j <= M; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const double wt = ((j == 0 || j == M) ? 0.5 : 1.0) * dk;
            const double kL_df = ((L == 0) ? 1.0 : std::pow(k_u[ju], L)) / df_l;
            s0 += wt * f_s[ju] * kL_df;
            t0 += wt * f_t[ju] * kL_df;
        }
        s_vals[0] = s0;
        t_vals[0] = t0;

        // Direct Bessel quadrature near R = 0 to avoid catastrophic Rayleigh cancellation for L >=
        // 1
        const double r_direct = (L == 0) ? 0.0 : (0.15 * static_cast<double>(L) + 0.05);
        const int ir_direct =
            (L == 0) ? 1 : std::min(n_r, static_cast<int>(std::ceil(r_direct / dR)));
        for (int ir = 1; ir < ir_direct; ++ir) {
            const double R = static_cast<double>(ir) * dR;
            const double inv_rL = (L == 0) ? 1.0 : std::pow(R, -L);
            double sv = 0.0;
            double tv = 0.0;
            for (int j = 0; j <= M; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                core::spherical_bessel_jl(L, k_u[ju] * R, jl_local.data());
                const double wt = ((j == 0 || j == M) ? 0.5 : 1.0) * dk * jl_local[lu] * inv_rL;
                sv += wt * f_s[ju];
                tv += wt * f_t[ju];
            }
            s_vals[static_cast<std::size_t>(ir)] = sv;
            t_vals[static_cast<std::size_t>(ir)] = tv;
        }

        // Exact FFT Rayleigh reconstruction for ir >= ir_direct
        for (int m = 0; m <= L; ++m) {
            const auto mu = static_cast<std::size_t>(m);
            const double coef = factorial_int(L + m) / (static_cast<double>(1 << m) *
                                                        factorial_int(m) * factorial_int(L - m));
            const int phase = (L - m) & 3;
            for (int ir = ir_direct; ir < n_r; ++ir) {
                const auto iru = static_cast<std::size_t>(ir);
                const double R = static_cast<double>(ir) * dR;
                const double r_pow = std::pow(R, -(L + m + 1));
                const auto& cs = fs_m[mu][iru];
                const auto& ct = ft_m[mu][iru];
                double trig_s = 0.0;
                double trig_t = 0.0;
                if (phase == 0) {
                    trig_s = -cs.imag();
                    trig_t = -ct.imag();
                } else if (phase == 1) {
                    trig_s = -cs.real();
                    trig_t = -ct.real();
                } else if (phase == 2) {
                    trig_s = cs.imag();
                    trig_t = ct.imag();
                } else {
                    trig_s = cs.real();
                    trig_t = ct.real();
                }
                s_vals[iru] += (coef * r_pow) * trig_s;
                t_vals[iru] += (coef * r_pow) * trig_t;
            }
        }

        ps.s_L[lu].build(s_vals.data(), n_r, r_max_spline, ps.r_cut);
        ps.t_L[lu].build(t_vals.data(), n_r, r_max_spline, ps.r_cut);
    }
    return ps;
}

} // namespace

TwoCenterEngine::TwoCenterEngine(std::vector<core::SpeciesData> species, double k_max, int n_k)
    : species_(std::move(species)), k_max_(k_max), n_k_(n_k) {
    if (species_.empty()) {
        throw std::invalid_argument("TwoCenterEngine requires at least one SpeciesData.");
    }
    int z_max = 1;
    for (const auto& sp : species_) {
        sp.validate();
        z_max = std::max(z_max, sp.atomic_number);
    }
    if (k_max_ <= 0.0) {
        k_max_ = std::max(200.0, 25.0 * static_cast<double>(z_max));
    }
}

core::TwoCenterResult TwoCenterEngine::evaluate(const core::Structure& structure,
                                                const core::BasisData& basis,
                                                const core::SparsePattern& pattern,
                                                const core::SCFConfig&) const {
    auto vals = evaluate_matrices(structure, basis, pattern, false);
    return {std::move(vals.overlap), std::move(vals.kinetic)};
}

TwoCenterDerivativeResult
TwoCenterEngine::evaluate_with_derivatives(const core::Structure& structure,
                                           const core::BasisData& basis,
                                           const core::SparsePattern& pattern) const {
    return evaluate_matrices(structure, basis, pattern, true);
}

TwoCenterDerivativeResult TwoCenterEngine::evaluate_matrices(const core::Structure& structure,
                                                             const core::BasisData& basis,
                                                             const core::SparsePattern& pattern,
                                                             bool with_derivatives) const {
    structure.validate();
    basis.validate();
    pattern.validate();

    static const RealGauntTable gaunt;
    const auto t_setup = std::chrono::steady_clock::now();
    std::vector<double> k_pts;
    build_stretched_k_grid(k_max_, n_k_, k_pts);

    // Map each orbital mu -> global shell index
    std::vector<ShellEntry> shells;
    std::vector<std::vector<int>> sp_shell_ids(species_.size());
    for (std::size_t isp = 0; isp < species_.size(); ++isp) {
        const auto& sp = species_[isp];
        auto add_shell = [&](const core::RadialTable& tbl) {
            if (tbl.l > kMaxOrbL) {
                throw std::invalid_argument("Orbital angular momentum exceeds kMaxOrbL=4.");
            }
            const int sid = static_cast<int>(shells.size());
            std::vector<double> fk = hankel_transform_log(tbl, k_pts);
            core::UniformCubicSpline fk_u;
            fk_u.build(fk.data(), n_k_, static_cast<double>(n_k_ - 1), static_cast<double>(n_k_));
            shells.push_back(
                {static_cast<int>(isp), tbl.l, tbl.r_cut, std::move(fk), std::move(fk_u), &tbl});
            sp_shell_ids[isp].push_back(sid);
        };
        for (const auto& tbl : sp.core_orbitals) {
            add_shell(tbl);
        }
        for (const auto& tbl : sp.valence_orbitals) {
            add_shell(tbl);
        }
    }

    // Map basis orbital mu -> shell index
    std::vector<int> orb_to_shell(static_cast<std::size_t>(basis.n_orb), 0);
    {
        std::vector<int> atom_orb_cursor(static_cast<std::size_t>(structure.n_atoms()), 0);
        // Count orbitals per species to map sequentially
        std::vector<int> sp_orb_to_shell_offset;
        std::vector<std::vector<int>> sp_orb_shell(species_.size());
        for (std::size_t isp = 0; isp < species_.size(); ++isp) {
            for (int sid : sp_shell_ids[isp]) {
                const int l = shells[static_cast<std::size_t>(sid)].l;
                for (int m = -l; m <= l; ++m) {
                    sp_orb_shell[isp].push_back(sid);
                }
            }
        }
        for (int mu = 0; mu < basis.n_orb; ++mu) {
            const int ia = basis.atom_of_orb[static_cast<std::size_t>(mu)];
            const int isp = basis.species_of_orb[static_cast<std::size_t>(mu)];
            const int local_idx = atom_orb_cursor[static_cast<std::size_t>(ia)]++;
            orb_to_shell[static_cast<std::size_t>(mu)] =
                sp_orb_shell[static_cast<std::size_t>(isp)][static_cast<std::size_t>(local_idx)];
        }
    }

    // Precompute pair splines in parallel for all unique shell pairs (s1 <= s2)
    const int n_sh = static_cast<int>(shells.size());
    std::vector<RadialPairSplines> pair_splines(static_cast<std::size_t>(n_sh * n_sh));
    std::vector<std::pair<int, int>> pair_idx;
    pair_idx.reserve(static_cast<std::size_t>(n_sh * (n_sh + 1) / 2));
    for (int s1 = 0; s1 < n_sh; ++s1) {
        for (int s2 = s1; s2 < n_sh; ++s2) {
            pair_idx.emplace_back(s1, s2);
        }
    }
    Kokkos::parallel_for(
        "siesta_kokkos_pair_splines",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
            0, pair_idx.size()),
        [&](const std::size_t pi) {
            const int s1 = pair_idx[pi].first;
            const int s2 = pair_idx[pi].second;
            pair_splines[static_cast<std::size_t>(s1 * n_sh + s2)] =
                build_pair_splines(shells[static_cast<std::size_t>(s1)],
                                   shells[static_cast<std::size_t>(s2)], k_max_, n_k_);
        });
    Kokkos::fence();
    for (int s1 = 0; s1 < n_sh; ++s1) {
        for (int s2 = s1 + 1; s2 < n_sh; ++s2) {
            pair_splines[static_cast<std::size_t>(s2 * n_sh + s1)] =
                pair_splines[static_cast<std::size_t>(s1 * n_sh + s2)];
        }
    }
    // Exact one-centre overlap and kinetic integrals for shell pairs of one species with equal l
    // (used for orbitals on the same atom at zero lattice shift instead of the R = 0 splines).
    std::vector<double> s_onsite(static_cast<std::size_t>(n_sh * n_sh), 0.0);
    std::vector<double> t_onsite(static_cast<std::size_t>(n_sh * n_sh), 0.0);
    Kokkos::parallel_for(
        "siesta_kokkos_onsite_kinetic",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
            0, pair_idx.size()),
        [&](const std::size_t pi) {
            const int s1 = pair_idx[pi].first;
            const int s2 = pair_idx[pi].second;
            const auto& e1 = shells[static_cast<std::size_t>(s1)];
            const auto& e2 = shells[static_cast<std::size_t>(s2)];
            if (e1.species_idx != e2.species_idx || e1.l != e2.l) {
                return;
            }
            const auto [ov, t] = onsite_integrals(*e1.table, *e2.table);
            s_onsite[static_cast<std::size_t>(s1 * n_sh + s2)] = ov;
            s_onsite[static_cast<std::size_t>(s2 * n_sh + s1)] = ov;
            t_onsite[static_cast<std::size_t>(s1 * n_sh + s2)] = t;
            t_onsite[static_cast<std::size_t>(s2 * n_sh + s1)] = t;
        });
    Kokkos::fence();
    last_setup_s_ =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_setup).count();

    TwoCenterDerivativeResult out;
    const auto nnz = static_cast<std::size_t>(pattern.nnz);
    out.overlap.assign(nnz, 0.0);
    out.kinetic.assign(nnz, 0.0);
    if (with_derivatives) {
        out.d_overlap.assign(nnz, {0.0, 0.0, 0.0});
        out.d_kinetic.assign(nnz, {0.0, 0.0, 0.0});
    }

    const auto& A = structure.cell;
    // Evaluate all CSR edges in parallel over rows on HostExecSpace (splines are host structs)
    Kokkos::parallel_for(
        "siesta_kokkos_two_center", Kokkos::RangePolicy<core::HostExecSpace>(0, pattern.n_orb),
        [&](const std::int64_t mu_i64) {
            const auto mu = static_cast<std::size_t>(mu_i64);
            const int ia = basis.atom_of_orb[mu];
            const auto& ra = structure.positions[static_cast<std::size_t>(ia)];
            const int l1 = basis.l_of_orb[mu];
            const int m1 = basis.m_of_orb[mu];
            const int s1 = orb_to_shell[mu];

            const std::int64_t row_beg = pattern.row_ptr[mu];
            const std::int64_t row_end = pattern.row_ptr[mu + 1];
            double c_lm[(kMaxBigL + 1) * (kMaxBigL + 1)]{};
            double dc_lm[3 * (kMaxBigL + 1) * (kMaxBigL + 1)]{};

            for (std::int64_t e = row_beg; e < row_end; ++e) {
                const auto eu = static_cast<std::size_t>(e);
                const auto nu = static_cast<std::size_t>(pattern.col_idx[eu]);
                const int jb = basis.atom_of_orb[nu];
                const auto& rb = structure.positions[static_cast<std::size_t>(jb)];
                const int l2 = basis.l_of_orb[nu];
                const int m2 = basis.m_of_orb[nu];
                const int s2 = orb_to_shell[nu];

                const int n1 = pattern.cell_shifts[3 * eu + 0];
                const int n2 = pattern.cell_shifts[3 * eu + 1];
                const int n3 = pattern.cell_shifts[3 * eu + 2];
                const double tx = n1 * A[0] + n2 * A[3] + n3 * A[6];
                const double ty = n1 * A[1] + n2 * A[4] + n3 * A[7];
                const double tz = n1 * A[2] + n2 * A[5] + n3 * A[8];

                const double rx = (rb[0] + tx) - ra[0];
                const double ry = (rb[1] + ty) - ra[1];
                const double rz = (rb[2] + tz) - ra[2];
                const double R = std::sqrt(rx * rx + ry * ry + rz * rz);

                const auto& ps = pair_splines[static_cast<std::size_t>(s1 * n_sh + s2)];
                if (R >= ps.r_cut) {
                    continue;
                }
                const int l_max = l1 + l2;
                core::real_solid_harmonics_and_grad(rx, ry, rz, l_max, c_lm,
                                                    with_derivatives ? dc_lm : nullptr);

                double s_val = 0.0;
                double t_val = 0.0;
                double ds[3]{0.0, 0.0, 0.0};
                double dt[3]{0.0, 0.0, 0.0};

                const double inv_R = (R > 1.0e-12) ? (1.0 / R) : 0.0;
                const double rhat[3] = {rx * inv_R, ry * inv_R, rz * inv_R};

                for (int L = std::abs(l1 - l2); L <= l_max; L += 2) {
                    const int parity_exp = (l1 - l2 - L) / 2;
                    const double phase = (parity_exp % 2 == 0) ? 1.0 : -1.0;
                    const auto lu = static_cast<std::size_t>(L);
                    double dgs = 0.0;
                    double dgt = 0.0;
                    const double gs = ps.s_L[lu].eval(R, with_derivatives ? &dgs : nullptr);
                    const double gt = ps.t_L[lu].eval(R, with_derivatives ? &dgt : nullptr);

                    for (int M = -L; M <= L; ++M) {
                        const double g_coeff = gaunt.get(l1, m1, l2, m2, L, M);
                        if (std::abs(g_coeff) < 1.0e-14) {
                            continue;
                        }
                        const double pre = phase * g_coeff;
                        const int cidx = L * L + (M + L);
                        const double clm = c_lm[cidx];
                        const double dcx = dc_lm[3 * cidx + 0];
                        const double dcy = dc_lm[3 * cidx + 1];
                        const double dcz = dc_lm[3 * cidx + 2];

                        s_val += pre * clm * gs;
                        t_val += pre * clm * gt;
                        if (!with_derivatives) {
                            continue;
                        }

                        ds[0] += pre * (gs * dcx + clm * dgs * rhat[0]);
                        ds[1] += pre * (gs * dcy + clm * dgs * rhat[1]);
                        ds[2] += pre * (gs * dcz + clm * dgs * rhat[2]);

                        dt[0] += pre * (gt * dcx + clm * dgt * rhat[0]);
                        dt[1] += pre * (gt * dcy + clm * dgt * rhat[1]);
                        dt[2] += pre * (gt * dcz + clm * dgt * rhat[2]);
                    }
                }
                if (ia == jb && n1 == 0 && n2 == 0 && n3 == 0) {
                    // Same orbital centre: exact radial one-centre integrals.
                    const bool same_lm = (l1 == l2 && m1 == m2);
                    const auto pu = static_cast<std::size_t>(s1 * n_sh + s2);
                    s_val = same_lm ? s_onsite[pu] : 0.0;
                    t_val = same_lm ? t_onsite[pu] : 0.0;
                }
                out.overlap[eu] = s_val;
                out.kinetic[eu] = t_val;
                if (with_derivatives) {
                    out.d_overlap[eu] = {ds[0], ds[1], ds[2]};
                    out.d_kinetic[eu] = {dt[0], dt[1], dt[2]};
                }
            }
        });
    Kokkos::fence();
    return out;
}

} // namespace siesta_kokkos::integrals
