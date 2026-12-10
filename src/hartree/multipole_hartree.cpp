/**
 * @file multipole_hartree.cpp
 * @brief Neutral-atom screening, 1D radial multipole Poisson, and periodic Ewald implementation.
 */

#include "siesta_kokkos/hartree/multipole_hartree.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/math_utils.hpp"

#include "multipole_kernels.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace siesta_kokkos::hartree {

namespace {

std::array<int, 3> compute_shift_bounds(const core::Structure& structure, double r_cut) {
    std::array<int, 3> n_max{0, 0, 0};
    if (!structure.is_periodic()) {
        return n_max;
    }
    const auto rec = structure.reciprocal_cell();
    for (int alpha = 0; alpha < 3; ++alpha) {
        if (!structure.pbc[static_cast<std::size_t>(alpha)]) {
            continue;
        }
        const double bx = rec[static_cast<std::size_t>(3 * alpha + 0)];
        const double by = rec[static_cast<std::size_t>(3 * alpha + 1)];
        const double bz = rec[static_cast<std::size_t>(3 * alpha + 2)];
        const double b_norm = std::sqrt(bx * bx + by * by + bz * bz);
        n_max[static_cast<std::size_t>(alpha)] =
            static_cast<int>(std::ceil(r_cut * b_norm / (2.0 * core::kPi))) + 1;
    }
    return n_max;
}

std::vector<std::array<int, 3>> enumerate_shift_list(const core::Structure& structure,
                                                     double r_cut) {
    const auto n_max = compute_shift_bounds(structure, r_cut);
    std::vector<std::array<int, 3>> shifts;
    for (int n1 = -n_max[0]; n1 <= n_max[0]; ++n1) {
        for (int n2 = -n_max[1]; n2 <= n_max[1]; ++n2) {
            for (int n3 = -n_max[2]; n3 <= n_max[2]; ++n3) {
                shifts.push_back({n1, n2, n3});
            }
        }
    }
    return shifts;
}

double choose_ewald_eta(const core::Structure& structure, double eta_override) {
    if (eta_override > 0.0) {
        return eta_override;
    }
    // Prefactor 2.25 (D-030): the point-sum cost is minimal near 1.5x the classic
    // 1.5 sqrt(pi) (n/Omega^2)^(1/6) on both backends (Si-64 PBE DZP, H100: Hartree 9.9 -> 6.3 s;
    // 18 host cores: 76 -> 42 s; 2x and 3x were slower again).
    const double omega = structure.volume();
    const double n_at = static_cast<double>(structure.n_atoms());
    return std::clamp(2.25 * std::sqrt(core::kPi) * std::pow(n_at / (omega * omega), 1.0 / 6.0),
                      0.15, 0.8);
}

// Cumulative O(hx^6) 6-point panel prefix integral on x_i = (i+1)/(N+1) with 3-zero padding
std::vector<double> prefix_integral_6th(int n, double hx, const std::vector<double>& f) {
    // Augment with 3 zeros at x<=0 and 3 zeros at x>=1 (f vanishes strongly at both ends)
    const int m = n + 2;
    std::vector<double> y(static_cast<std::size_t>(n + 6), 0.0);
    for (int i = 0; i < n; ++i) {
        y[static_cast<std::size_t>(i + 3)] = f[static_cast<std::size_t>(i)];
    }
    const double scale = hx / 1440.0;
    std::vector<double> prefix(static_cast<std::size_t>(m), 0.0);
    for (int i = 0; i < m - 1; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const double pan = scale * (11.0 * y[iu] - 93.0 * y[iu + 1] + 802.0 * y[iu + 2] +
                                    802.0 * y[iu + 3] - 93.0 * y[iu + 4] + 11.0 * y[iu + 5]);
        prefix[iu + 1] = prefix[iu] + pan;
    }
    return prefix;
}

std::vector<double> suffix_integral_6th(int n, double hx, const std::vector<double>& f) {
    std::vector<double> f_rev(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        f_rev[static_cast<std::size_t>(i)] = f[static_cast<std::size_t>(n - 1 - i)];
    }
    const auto rev_prefix = prefix_integral_6th(n, hx, f_rev);
    const int m = n + 2;
    std::vector<double> suffix(static_cast<std::size_t>(m), 0.0);
    for (int k = 0; k < m; ++k) {
        suffix[static_cast<std::size_t>(k)] = rev_prefix[static_cast<std::size_t>(n + 1 - k)];
    }
    return suffix;
}

std::vector<double> prefix_integral_6th_adj(int n, double hx,
                                            const std::vector<double>& bar_prefix) {
    const int m = n + 2;
    std::vector<double> bar_pan(static_cast<std::size_t>(m - 1), 0.0);
    double acc = 0.0;
    for (int i = m - 2; i >= 0; --i) {
        acc += bar_prefix[static_cast<std::size_t>(i + 1)];
        bar_pan[static_cast<std::size_t>(i)] = acc;
    }
    constexpr double kW[6] = {11.0, -93.0, 802.0, 802.0, -93.0, 11.0};
    const double scale = hx / 1440.0;
    std::vector<double> bar_y(static_cast<std::size_t>(n + 6), 0.0);
    for (int i = 0; i < m - 1; ++i) {
        const double bp = scale * bar_pan[static_cast<std::size_t>(i)];
        for (int t = 0; t < 6; ++t) {
            bar_y[static_cast<std::size_t>(i + t)] += bp * kW[t];
        }
    }
    std::vector<double> bar_f(static_cast<std::size_t>(n), 0.0);
    for (int j = 0; j < n; ++j) {
        bar_f[static_cast<std::size_t>(j)] = bar_y[static_cast<std::size_t>(j + 3)];
    }
    return bar_f;
}

std::vector<double> suffix_integral_6th_adj(int n, double hx,
                                            const std::vector<double>& bar_suffix) {
    const int m = n + 2;
    std::vector<double> bar_rev_prefix(static_cast<std::size_t>(m), 0.0);
    for (int k = 0; k < m; ++k) {
        bar_rev_prefix[static_cast<std::size_t>(n + 1 - k)] =
            bar_suffix[static_cast<std::size_t>(k)];
    }
    const auto bar_f_rev = prefix_integral_6th_adj(n, hx, bar_rev_prefix);
    std::vector<double> bar_f(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        bar_f[static_cast<std::size_t>(n - 1 - i)] = bar_f_rev[static_cast<std::size_t>(i)];
    }
    return bar_f;
}

double ipow_nonneg(double x, int exp) noexcept {
    double res = 1.0;
    for (int i = 0; i < exp; ++i) {
        res *= x;
    }
    return res;
}

void add_uniform_spline_build_adj(int m, double dr, std::vector<double>& bar_y,
                                  const std::vector<double>& bar_y2) {
    if (m < 3 || dr <= 0.0) {
        return;
    }
    const int m_int = m - 2;
    std::vector<double> c_prime(static_cast<std::size_t>(m_int), 0.0);
    std::vector<double> d_prime(static_cast<std::size_t>(m_int), 0.0);
    c_prime[0] = 0.25;
    d_prime[0] = 0.25 * bar_y2[1];
    for (int k = 1; k < m_int; ++k) {
        const double denom = 4.0 - c_prime[static_cast<std::size_t>(k - 1)];
        c_prime[static_cast<std::size_t>(k)] = 1.0 / denom;
        d_prime[static_cast<std::size_t>(k)] =
            (bar_y2[static_cast<std::size_t>(k + 1)] - d_prime[static_cast<std::size_t>(k - 1)]) /
            denom;
    }
    std::vector<double> lam(static_cast<std::size_t>(m), 0.0);
    lam[static_cast<std::size_t>(m_int)] = d_prime[static_cast<std::size_t>(m_int - 1)];
    for (int k = m_int - 2; k >= 0; --k) {
        lam[static_cast<std::size_t>(k + 1)] =
            d_prime[static_cast<std::size_t>(k)] -
            c_prime[static_cast<std::size_t>(k)] * lam[static_cast<std::size_t>(k + 2)];
    }
    const double scale = 6.0 / (dr * dr);
    for (int i = 1; i <= m - 2; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const double sl = scale * lam[iu];
        bar_y[iu - 1] += sl;
        bar_y[iu] -= 2.0 * sl;
        bar_y[iu + 1] += sl;
    }
}

} // namespace

EwaldResult eval_point_ewald(const core::Structure& structure, const std::vector<double>& charges,
                             double eta) {
    structure.validate();
    const int n_atoms = structure.n_atoms();
    if (charges.size() != static_cast<std::size_t>(n_atoms)) {
        throw std::invalid_argument(
            "eval_point_ewald charges size must match structure.n_atoms().");
    }

    EwaldResult res;
    res.forces_ha_per_bohr.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});

    if (!structure.is_periodic()) {
        for (int i = 0; i < n_atoms; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            for (int j = i + 1; j < n_atoms; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                const double rx = structure.positions[ju][0] - structure.positions[iu][0];
                const double ry = structure.positions[ju][1] - structure.positions[iu][1];
                const double rz = structure.positions[ju][2] - structure.positions[iu][2];
                const double r2 = rx * rx + ry * ry + rz * rz;
                const double r = std::sqrt(r2);
                const double qq = charges[iu] * charges[ju];
                res.energy_ha += qq / r;
                const double fac = -qq / (r2 * r);
                res.forces_ha_per_bohr[iu][0] += fac * rx;
                res.forces_ha_per_bohr[iu][1] += fac * ry;
                res.forces_ha_per_bohr[iu][2] += fac * rz;
                res.forces_ha_per_bohr[ju][0] -= fac * rx;
                res.forces_ha_per_bohr[ju][1] -= fac * ry;
                res.forces_ha_per_bohr[ju][2] -= fac * rz;
            }
        }
        return res;
    }

    const double e_param = choose_ewald_eta(structure, eta);
    const double omega = structure.volume();
    const double r_cut = 7.5 / e_param;
    const double r_cut2 = r_cut * r_cut;
    const double g_cut = 2.0 * e_param * 7.5;
    const double g_cut2 = g_cut * g_cut;

    // 1. Real-space sum
    const auto n_real = compute_shift_bounds(structure, r_cut);
    const auto& A = structure.cell;
    const double two_eta_sqrtpi = 2.0 * e_param / std::sqrt(core::kPi);

    for (int i = 0; i < n_atoms; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const auto& ri = structure.positions[iu];
        for (int j = 0; j < n_atoms; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const auto& rj = structure.positions[ju];
            const double qq = charges[iu] * charges[ju];
            for (int n1 = -n_real[0]; n1 <= n_real[0]; ++n1) {
                for (int n2 = -n_real[1]; n2 <= n_real[1]; ++n2) {
                    for (int n3 = -n_real[2]; n3 <= n_real[2]; ++n3) {
                        if (i == j && n1 == 0 && n2 == 0 && n3 == 0) {
                            continue;
                        }
                        const double tx = n1 * A[0] + n2 * A[3] + n3 * A[6];
                        const double ty = n1 * A[1] + n2 * A[4] + n3 * A[7];
                        const double tz = n1 * A[2] + n2 * A[5] + n3 * A[8];
                        const double rx = (rj[0] + tx) - ri[0];
                        const double ry = (rj[1] + ty) - ri[1];
                        const double rz = (rj[2] + tz) - ri[2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 >= r_cut2 || r2 < 1.0e-24) {
                            continue;
                        }
                        const double r = std::sqrt(r2);
                        const double erfc_val = std::erfc(e_param * r);
                        const double exp_val = std::exp(-(e_param * e_param) * r2);
                        res.energy_ha += 0.5 * qq * erfc_val / r;

                        const double dE_dR_over_R =
                            -(erfc_val + two_eta_sqrtpi * r * exp_val) / (r2 * r);
                        res.forces_ha_per_bohr[iu][0] += qq * dE_dR_over_R * rx;
                        res.forces_ha_per_bohr[iu][1] += qq * dE_dR_over_R * ry;
                        res.forces_ha_per_bohr[iu][2] += qq * dE_dR_over_R * rz;

                        const std::array<double, 3> rvec = {rx, ry, rz};
                        const double s_pre = (0.5 / omega) * qq * dE_dR_over_R;
                        for (int a = 0; a < 3; ++a) {
                            for (int b = 0; b < 3; ++b) {
                                res.stress_ha_per_bohr3[static_cast<std::size_t>(a + 3 * b)] +=
                                    s_pre * rvec[static_cast<std::size_t>(a)] *
                                    rvec[static_cast<std::size_t>(b)];
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Reciprocal-space sum
    const auto B = structure.reciprocal_cell();
    std::array<int, 3> m_max{0, 0, 0};
    for (int alpha = 0; alpha < 3; ++alpha) {
        const double ax = A[static_cast<std::size_t>(3 * alpha + 0)];
        const double ay = A[static_cast<std::size_t>(3 * alpha + 1)];
        const double az = A[static_cast<std::size_t>(3 * alpha + 2)];
        const double a_norm = std::sqrt(ax * ax + ay * ay + az * az);
        m_max[static_cast<std::size_t>(alpha)] =
            static_cast<int>(std::ceil(g_cut * a_norm / (2.0 * core::kPi))) + 1;
    }

    const double inv_4eta2 = 1.0 / (4.0 * e_param * e_param);
    const double two_pi_omega = 2.0 * core::kPi / omega;

    for (int m1 = -m_max[0]; m1 <= m_max[0]; ++m1) {
        for (int m2 = -m_max[1]; m2 <= m_max[1]; ++m2) {
            for (int m3 = -m_max[2]; m3 <= m_max[2]; ++m3) {
                if (m1 == 0 && m2 == 0 && m3 == 0) {
                    continue;
                }
                const double gx = m1 * B[0] + m2 * B[3] + m3 * B[6];
                const double gy = m1 * B[1] + m2 * B[4] + m3 * B[7];
                const double gz = m1 * B[2] + m2 * B[5] + m3 * B[8];
                const double g2 = gx * gx + gy * gy + gz * gz;
                if (g2 > g_cut2) {
                    continue;
                }
                double s_re = 0.0;
                double s_im = 0.0;
                for (int j = 0; j < n_atoms; ++j) {
                    const auto ju = static_cast<std::size_t>(j);
                    const double gr = gx * structure.positions[ju][0] +
                                      gy * structure.positions[ju][1] +
                                      gz * structure.positions[ju][2];
                    const double q = charges[ju];
                    s_re += q * std::cos(gr);
                    s_im -= q * std::sin(gr);
                }
                const double s2 = s_re * s_re + s_im * s_im;
                const double fac = two_pi_omega * std::exp(-g2 * inv_4eta2) / g2;
                res.energy_ha += fac * s2;

                const double f_pre = 2.0 * fac;
                for (int i = 0; i < n_atoms; ++i) {
                    const auto iu = static_cast<std::size_t>(i);
                    const double gr = gx * structure.positions[iu][0] +
                                      gy * structure.positions[iu][1] +
                                      gz * structure.positions[iu][2];
                    const double qi = charges[iu];
                    const double im_prod = std::sin(gr) * s_re + std::cos(gr) * s_im;
                    res.forces_ha_per_bohr[iu][0] += f_pre * qi * im_prod * gx;
                    res.forces_ha_per_bohr[iu][1] += f_pre * qi * im_prod * gy;
                    res.forces_ha_per_bohr[iu][2] += f_pre * qi * im_prod * gz;
                }

                const double s_term = fac * s2 / omega;
                const double g_coef = 2.0 * (1.0 / g2 + inv_4eta2);
                const std::array<double, 3> gvec = {gx, gy, gz};
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        const double delta = (a == b) ? -1.0 : 0.0;
                        res.stress_ha_per_bohr3[static_cast<std::size_t>(a + 3 * b)] +=
                            s_term * (delta + g_coef * gvec[static_cast<std::size_t>(a)] *
                                                  gvec[static_cast<std::size_t>(b)]);
                    }
                }
            }
        }
    }

    // 3. Self energy and neutralizing background term
    double q_sum = 0.0;
    double q_sq = 0.0;
    for (double q : charges) {
        q_sum += q;
        q_sq += q * q;
    }
    res.energy_ha -= (e_param / std::sqrt(core::kPi)) * q_sq;
    const double e_bg = -(core::kPi / (2.0 * omega * e_param * e_param)) * (q_sum * q_sum);
    res.energy_ha += e_bg;
    const double s_bg = -e_bg / omega;
    res.stress_ha_per_bohr3[0] += s_bg;
    res.stress_ha_per_bohr3[4] += s_bg;
    res.stress_ha_per_bohr3[8] += s_bg;
    return res;
}

std::vector<double> solve_radial_multipole_poisson(const std::vector<double>& r, double alpha,
                                                   int l, const std::vector<double>& rho_lm,
                                                   double* out_q_lm) {
    const int n = static_cast<int>(r.size());
    if (n < 2 || rho_lm.size() != r.size() || alpha <= 0.0 || l < 0) {
        throw std::invalid_argument("Invalid arguments to solve_radial_multipole_poisson.");
    }
    const double hx = 1.0 / static_cast<double>(n + 1);
    std::vector<double> f_in(static_cast<std::size_t>(n), 0.0);
    std::vector<double> f_out(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const double x = static_cast<double>(i + 1) * hx;
        const double x2 = x * x;
        const double omx3 = 1.0 - x2 * x;
        const double dr_dx = 3.0 * alpha * x2 / omx3;
        const double ri = r[iu];
        const double r_l = ipow_nonneg(ri, l);
        const double r_lp2 = r_l * ri * ri;
        const double r_1ml = (l <= 1) ? ((l == 0) ? ri : 1.0) : (ri / r_l);
        f_in[iu] = r_lp2 * dr_dx * rho_lm[iu];
        f_out[iu] = r_1ml * dr_dx * rho_lm[iu];
    }

    const auto p_in = prefix_integral_6th(n, hx, f_in);
    const auto s_out = suffix_integral_6th(n, hx, f_out);
    if (out_q_lm != nullptr) {
        *out_q_lm = p_in.back();
    }

    std::vector<double> v_lm(static_cast<std::size_t>(n), 0.0);
    const double pref = (4.0 * core::kPi) / static_cast<double>(2 * l + 1);
    for (int i = 0; i < n; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const double ri = r[iu];
        const double r_l = ipow_nonneg(ri, l);
        const double inv_r_lp1 = 1.0 / (r_l * ri);
        const double q_in_i = p_in[iu + 1];
        const double t_out_i = s_out[iu + 1];
        v_lm[iu] = pref * (q_in_i * inv_r_lp1 + r_l * t_out_i);
    }
    return v_lm;
}

void eval_gaussian_multipole_gamma(int l_max, double eta, double r, double* out) {
    detail::gaussian_multipole_gamma(l_max, eta, r, out);
}

void eval_gaussian_multipole_gamma_and_deriv(int l_max, double eta, double r, double* gam_out,
                                             double* d_hl_dr_over_r_out) {
    detail::gaussian_multipole_gamma_and_deriv(l_max, eta, r, gam_out, d_hl_dr_over_r_out);
}

MultipoleHartreeEngine::MultipoleHartreeEngine(std::vector<core::SpeciesData> species)
    : species_(std::move(species)) {
    if (species_.empty()) {
        throw std::invalid_argument("MultipoleHartreeEngine requires at least one SpeciesData.");
    }
    for (const auto& sp : species_) {
        sp.validate();
    }

    constexpr std::array<double, 4> x4 = {-0.86113631159405257522, -0.33998104358485630127,
                                          0.33998104358485630127, 0.86113631159405257522};
    constexpr std::array<double, 4> w4 = {0.34785484513745385737, 0.65214515486254614263,
                                          0.65214515486254614263, 0.34785484513745385737};

    v_free_antideriv_.resize(species_.size());
    g_at_r0_.assign(species_.size(), 0.0);

    for (std::size_t isp = 0; isp < species_.size(); ++isp) {
        const auto& vtbl = species_[isp].free_atom_potential;
        core::RadialTable fj;
        fj.l = 0;
        fj.r0 = vtbl.r0;
        fj.h = vtbl.h;
        fj.r_cut = vtbl.r_cut;
        fj.n_pts = vtbl.n_pts;
        fj.values.assign(static_cast<std::size_t>(fj.n_pts), 0.0);

        g_at_r0_[isp] = vtbl.r0 * core::eval_radial_table(vtbl, vtbl.r0);
        for (int i = fj.n_pts - 2; i >= 0; --i) {
            const auto iu = static_cast<std::size_t>(i);
            const double ra = fj.r0 * std::exp(static_cast<double>(i) * fj.h);
            double pan = 0.0;
            if (ra < fj.r_cut) {
                const double rb =
                    std::min(fj.r0 * std::exp(static_cast<double>(i + 1) * fj.h), fj.r_cut);
                if (rb > ra) {
                    const double mid = 0.5 * (ra + rb);
                    const double half = 0.5 * (rb - ra);
                    double qs = 0.0;
                    for (int q = 0; q < 4; ++q) {
                        const auto qu = static_cast<std::size_t>(q);
                        const double r_q = mid + half * x4[qu];
                        qs += w4[qu] * r_q * core::eval_radial_table(vtbl, r_q);
                    }
                    pan = half * qs;
                }
            }
            fj.values[iu] = fj.values[iu + 1] + pan;
        }
        core::build_log_cubic_spline(fj);
        v_free_antideriv_[isp] = std::move(fj);
    }
}

double MultipoleHartreeEngine::eval_f_antideriv(std::size_t jsp, double u, double* dfdu) const {
    const auto& fj = v_free_antideriv_[jsp];
    if (u >= fj.r_cut) {
        if (dfdu != nullptr) {
            *dfdu = 0.0;
        }
        return 0.0;
    }
    if (u <= fj.r0) {
        const double z_j = static_cast<double>(species_[jsp].atomic_number);
        const double g0 = g_at_r0_[jsp];
        if (dfdu != nullptr) {
            *dfdu = z_j - ((g0 + z_j) / fj.r0) * u;
        }
        return fj.values[0] + (fj.r0 - u) * (-z_j + ((g0 + z_j) / (2.0 * fj.r0)) * (fj.r0 + u));
    }
    return core::eval_radial_table(fj, u, dfdu);
}

double MultipoleHartreeEngine::eval_u_na_pair(std::size_t isp, std::size_t jsp, double R,
                                              double* du_dr) const {
    const auto& rho_tbl = species_[isp].free_atom_density;
    const auto& pot_tbl = species_[jsp].free_atom_potential;
    const double rc_i = rho_tbl.r_cut;
    const double rc_j = pot_tbl.r_cut;
    if (R >= rc_i + rc_j || R < 1.0e-12) {
        if (du_dr != nullptr) {
            *du_dr = 0.0;
        }
        return 0.0;
    }

    const double r_lo_dom = std::max(0.0, R - rc_j);
    const double r_hi_dom = std::min(rc_i, R + rc_j);
    if (r_hi_dom <= r_lo_dom) {
        if (du_dr != nullptr) {
            *du_dr = 0.0;
        }
        return 0.0;
    }

    constexpr std::array<double, 2> x2 = {-0.57735026918962576451, 0.57735026918962576451};
    constexpr std::array<double, 4> x4 = {-0.86113631159405257522, -0.33998104358485630127,
                                          0.33998104358485630127, 0.86113631159405257522};
    constexpr std::array<double, 4> w4 = {0.34785484513745385737, 0.65214515486254614263,
                                          0.65214515486254614263, 0.34785484513745385737};

    const bool need_d = (du_dr != nullptr);
    auto eval_integrand = [&](double r1, double rho_v) -> std::pair<double, double> {
        if (!need_d) {
            const double f_diff =
                eval_f_antideriv(jsp, std::abs(R - r1)) - eval_f_antideriv(jsp, R + r1);
            return {r1 * rho_v * f_diff, 0.0};
        }
        double df_lo = 0.0;
        double df_hi = 0.0;
        const double f_lo = eval_f_antideriv(jsp, std::abs(R - r1), &df_lo);
        const double f_hi = eval_f_antideriv(jsp, R + r1, &df_hi);
        const double sgn = (R >= r1) ? 1.0 : -1.0;
        return {r1 * rho_v * (f_lo - f_hi), r1 * rho_v * (df_lo * sgn - df_hi)};
    };

    auto quad2 = [&](double a, double b, bool tip_const) -> std::pair<double, double> {
        const double mid = 0.5 * (a + b);
        const double half = 0.5 * (b - a);
        const double r_a = mid + half * x2[0];
        const double r_b = mid + half * x2[1];
        const double rho_a = tip_const ? rho_tbl.values[0] : core::eval_radial_table(rho_tbl, r_a);
        const double rho_b = tip_const ? rho_tbl.values[0] : core::eval_radial_table(rho_tbl, r_b);
        const auto va = eval_integrand(r_a, rho_a);
        const auto vb = eval_integrand(r_b, rho_b);
        return {half * (va.first + vb.first), half * (va.second + vb.second)};
    };

    auto quad4 = [&](double a, double b, bool tip_const) -> std::pair<double, double> {
        const double mid = 0.5 * (a + b);
        const double half = 0.5 * (b - a);
        double qs = 0.0;
        double dq = 0.0;
        for (int q = 0; q < 4; ++q) {
            const auto qu = static_cast<std::size_t>(q);
            const double rq = mid + half * x4[qu];
            const double rh = tip_const ? rho_tbl.values[0] : core::eval_radial_table(rho_tbl, rq);
            const auto vq = eval_integrand(rq, rh);
            qs += w4[qu] * vq.first;
            dq += w4[qu] * vq.second;
        }
        return {half * qs, half * dq};
    };

    double integral = 0.0;
    double d_integral = 0.0;
    const double tip_hi = std::min(rho_tbl.r0, r_hi_dom);
    if (tip_hi > r_lo_dom) {
        if (r_lo_dom < R && R < tip_hi) {
            const auto q1 = quad4(r_lo_dom, R, true);
            const auto q2 = quad4(R, tip_hi, true);
            integral += q1.first + q2.first;
            d_integral += q1.second + q2.second;
        } else {
            const auto q1 = quad2(r_lo_dom, tip_hi, true);
            integral += q1.first;
            d_integral += q1.second;
        }
    }

    for (int i = 0; i + 1 < rho_tbl.n_pts; ++i) {
        const double ra_raw = rho_tbl.r0 * std::exp(static_cast<double>(i) * rho_tbl.h);
        if (ra_raw >= r_hi_dom) {
            break;
        }
        const double rb_raw = rho_tbl.r0 * std::exp(static_cast<double>(i + 1) * rho_tbl.h);
        const double a = std::max(ra_raw, r_lo_dom);
        const double b = std::min(rb_raw, r_hi_dom);
        if (b <= a) {
            continue;
        }
        if (a < R && R < b) {
            const auto q1 = quad4(a, R, false);
            const auto q2 = quad4(R, b, false);
            integral += q1.first + q2.first;
            d_integral += q1.second + q2.second;
        } else {
            const auto q1 = quad2(a, b, false);
            integral += q1.first;
            d_integral += q1.second;
        }
    }

    const double z_i = static_cast<double>(species_[isp].atomic_number);
    double dv_dr = 0.0;
    const double v_r = core::eval_radial_table(pot_tbl, R, need_d ? &dv_dr : nullptr);
    const double u_val = -z_i * v_r + (2.0 * core::kPi / R) * integral;
    if (need_d) {
        *du_dr = -z_i * dv_dr - (2.0 * core::kPi / (R * R)) * integral +
                 (2.0 * core::kPi / R) * d_integral;
    }
    return u_val;
}

std::pair<double, double>
MultipoleHartreeEngine::eval_na_pair_and_deriv(std::size_t isp, std::size_t jsp, double R) const {
    if (isp >= species_.size() || jsp >= species_.size()) {
        throw std::out_of_range("Species index out of range in eval_na_pair_and_deriv.");
    }
    double du = 0.0;
    const double u = eval_u_na_pair(isp, jsp, R, &du);
    return {u, du};
}

int MultipoleHartreeEngine::l_max(const core::SCFConfig& config) const {
    return config.l_hartree;
}

namespace {

using detail::FlatAtomSplines;
using detail::FlatSplineAdjoint;

struct FreeShiftAtom {
    int j;
    std::array<double, 3> pos;
    double r_max2;
};

/// Radius of the half cell diagonal: the largest distance from the cell centre to a corner.
double half_cell_radius_of(const core::Structure& structure) {
    double r = 0.0;
    if (!structure.is_periodic()) {
        return r;
    }
    const auto& A = structure.cell;
    for (int s0 : {-1, 1}) {
        for (int s1 : {-1, 1}) {
            for (int s2 : {-1, 1}) {
                const double vx = 0.5 * (s0 * A[0] + s1 * A[3] + s2 * A[6]);
                const double vy = 0.5 * (s0 * A[1] + s1 * A[4] + s2 * A[7]);
                const double vz = 0.5 * (s0 * A[2] + s1 * A[5] + s2 * A[8]);
                r = std::max(r, std::sqrt(vx * vx + vy * vy + vz * vz));
            }
        }
    }
    return r;
}

/// Periodic images of the free-atom fields that can reach the wrapped grid points.
std::vector<FreeShiftAtom> free_atom_images(const core::Structure& structure,
                                            const std::vector<core::SpeciesData>& species) {
    double max_rc_free = 0.0;
    for (const auto& sp : species) {
        max_rc_free = std::max(max_rc_free,
                               std::max(sp.free_atom_density.r_cut, sp.free_atom_potential.r_cut));
    }
    const double free_bound = max_rc_free + half_cell_radius_of(structure) + 1.0;
    const double free_bound2 = free_bound * free_bound;
    const auto& A = structure.cell;
    std::vector<FreeShiftAtom> list;
    for (const auto& sh : enumerate_shift_list(structure, free_bound)) {
        const double tx = sh[0] * A[0] + sh[1] * A[3] + sh[2] * A[6];
        const double ty = sh[0] * A[1] + sh[1] * A[4] + sh[2] * A[7];
        const double tz = sh[0] * A[2] + sh[1] * A[5] + sh[2] * A[8];
        for (int j = 0; j < structure.n_atoms(); ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const auto& sp = species[static_cast<std::size_t>(structure.species_indices[ju])];
            const std::array<double, 3> p_sh{structure.positions[ju][0] + tx,
                                             structure.positions[ju][1] + ty,
                                             structure.positions[ju][2] + tz};
            if (structure.is_periodic()) {
                const double n2 = p_sh[0] * p_sh[0] + p_sh[1] * p_sh[1] + p_sh[2] * p_sh[2];
                if (n2 > free_bound2) {
                    continue;
                }
            }
            const double rm = std::max(sp.free_atom_density.r_cut, sp.free_atom_potential.r_cut);
            list.push_back({j, p_sh, rm * rm});
        }
    }
    return list;
}

std::complex<double> neg_i_pow(int l) {
    const int lmod = l & 3;
    if (lmod == 0) {
        return {1.0, 0.0};
    }
    if (lmod == 1) {
        return {0.0, -1.0};
    }
    if (lmod == 2) {
        return {-1.0, 0.0};
    }
    return {0.0, 1.0};
}

const std::vector<double>& cached_lebedev_ylm(int n_ang, int l_hart) {
    static std::mutex mu;
    static std::map<std::pair<int, int>, std::vector<double>> cache;
    const std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(n_ang, l_hart);
    const auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    const auto leb = grid::lebedev_rule(n_ang);
    const int n_lm = (l_hart + 1) * (l_hart + 1);
    std::vector<double> y_lm(static_cast<std::size_t>(n_ang * n_lm), 0.0);
    std::vector<double> c_buf(static_cast<std::size_t>(n_lm), 0.0);
    for (int ka = 0; ka < n_ang; ++ka) {
        const auto ku = static_cast<std::size_t>(ka);
        core::real_solid_harmonics_and_grad(leb.coords[ku][0], leb.coords[ku][1], leb.coords[ku][2],
                                            l_hart, c_buf.data(), nullptr);
        for (int lm = 0; lm < n_lm; ++lm) {
            y_lm[ku * static_cast<std::size_t>(n_lm) + static_cast<std::size_t>(lm)] =
                c_buf[static_cast<std::size_t>(lm)];
        }
    }
    return cache.emplace(key, std::move(y_lm)).first->second;
}

/// Whether the Hartree point loops run on the default (device) execution space.
bool hartree_on_device(const core::SCFConfig& config) {
    switch (config.hartree_backend) {
    case core::HartreeBackend::Host:
        return false;
    case core::HartreeBackend::Device:
        return true;
    case core::HartreeBackend::Auto:
        break;
    }
    return !Kokkos::SpaceAccessibility<Kokkos::HostSpace, core::DeviceMemSpace>::accessible;
}

std::vector<FlatSplineAdjoint> alloc_flat_adj(int n_atoms, int n_lm, const grid::BeckeGrid& grid) {
    std::vector<FlatSplineAdjoint> adj(static_cast<std::size_t>(n_atoms));
    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto iu = static_cast<std::size_t>(ia);
        const std::size_t sp_len = static_cast<std::size_t>(grid.atom_n_rad[iu] + 2);
        const std::size_t flat_sz = sp_len * static_cast<std::size_t>(n_lm);
        adj[iu].bar_y_flat.assign(flat_sz, 0.0);
        adj[iu].bar_y2_flat.assign(flat_sz, 0.0);
        adj[iu].bar_v_at_r0.assign(static_cast<std::size_t>(n_lm), 0.0);
        adj[iu].bar_q_lm.assign(static_cast<std::size_t>(n_lm), 0.0);
    }
    return adj;
}

/// Bytes of one per-chunk FlatSplineAdjoint set (all atoms) as allocated by alloc_flat_adj.
std::size_t flat_adj_bytes(int n_atoms, int n_lm, const grid::BeckeGrid& grid) {
    std::size_t doubles = 0;
    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto sp_len =
            static_cast<std::size_t>(grid.atom_n_rad[static_cast<std::size_t>(ia)] + 2);
        doubles += 2 * sp_len * static_cast<std::size_t>(n_lm) + 2 * static_cast<std::size_t>(n_lm);
    }
    return doubles * sizeof(double);
}

/**
 * Grid-point chunk count for HostExecSpace point loops. Depends only on the grid (never on the
 * thread count or the memory), so the per-chunk partial-sum order is independent of both.
 * Targets ~128 points per chunk (enough parallel slack for symmetry-reduced irreducible grids of
 * a few thousand points; the former `n_points / 512` rule gave Si-64's 4,150-point grid only 8
 * chunks), at most 256. Loops with large per-chunk accumulators run the chunks in waves
 * (`chunk_wave_size`, `for_chunk_waves`), so the memory no longer limits the chunk count (R-E1:
 * a 512 MiB cap on all chunks at once left Si-216 with 46 chunks, the 48-core plateau of D-030).
 */
std::int64_t point_chunk_count(std::int64_t n_points) {
    constexpr std::int64_t kPointsPerChunk = 128;
    constexpr std::int64_t kMaxChunks = 256;
    return std::clamp<std::int64_t>(n_points / kPointsPerChunk, 1, kMaxChunks);
}

/// Number of per-chunk accumulators held at once (R-E1): as many as fit a budget of
/// max(512 MiB, 32 MiB per host thread). Only the parallelism depends on it, not the result.
std::int64_t chunk_wave_size(std::int64_t n_chunks, std::size_t bytes_per_chunk) {
    const auto n_thr = static_cast<std::size_t>(std::max(1, core::HostExecSpace::concurrency()));
    const std::size_t budget = std::max<std::size_t>(512ULL << 20, n_thr * (32ULL << 20));
    const auto by_mem =
        static_cast<std::int64_t>(budget / std::max<std::size_t>(1, bytes_per_chunk));
    return std::clamp<std::int64_t>(by_mem, 1, std::max<std::int64_t>(1, n_chunks));
}

/**
 * Runs chunks [0, n_chunks) in waves of at most \p wave (R-E1). \p compute(cid, slot) works on
 * chunk cid with accumulator slot = cid - first chunk of the wave, and must reset the slot
 * first; \p reduce(n_used) then adds slots 0 .. n_used - 1 in order. The chunks therefore reach
 * the totals in index order for every wave size: bitwise identical to holding all of them.
 */
template <class Compute, class Reduce>
void for_chunk_waves(const char* label, std::int64_t n_chunks, std::int64_t wave, Compute&& compute,
                     Reduce&& reduce) {
    for (std::int64_t c0 = 0; c0 < n_chunks; c0 += wave) {
        const std::int64_t c1 = std::min(n_chunks, c0 + wave);
        Kokkos::parallel_for(
            label,
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(c0, c1),
            [&](const std::int64_t cid) { compute(cid, static_cast<std::size_t>(cid - c0)); });
        Kokkos::fence();
        reduce(static_cast<std::size_t>(c1 - c0));
    }
}

/// Sets every entry of one per-chunk adjoint set to zero.
void zero_flat_adj(std::vector<FlatSplineAdjoint>& adj) {
    for (auto& a : adj) {
        std::fill(a.bar_y_flat.begin(), a.bar_y_flat.end(), 0.0);
        std::fill(a.bar_y2_flat.begin(), a.bar_y2_flat.end(), 0.0);
        std::fill(a.bar_v_at_r0.begin(), a.bar_v_at_r0.end(), 0.0);
        std::fill(a.bar_q_lm.begin(), a.bar_q_lm.end(), 0.0);
    }
}

/// Deterministic parallel reduction of per-chunk spline adjoints into `dst`: parallel over atoms,
/// chunks summed in index order per element (bitwise identical to sequential reduce_flat_adj).
/// \p get(c) returns the adjoint set of slot c < n_used.
template <class Get>
void reduce_flat_adj_chunks(int n_atoms, int n_lm, std::size_t n_used, Get&& get,
                            std::vector<FlatSplineAdjoint>& dst) {
    Kokkos::parallel_for(
        "siesta_kokkos_reduce_chunk_adj",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_atoms),
        [&](const int ia) {
            const auto iu = static_cast<std::size_t>(ia);
            auto& d = dst[iu];
            for (std::size_t c = 0; c < n_used; ++c) {
                const FlatSplineAdjoint& src = get(c)[iu];
                for (int lm = 0; lm < n_lm; ++lm) {
                    const auto lmu = static_cast<std::size_t>(lm);
                    d.bar_q_lm[lmu] += src.bar_q_lm[lmu];
                    d.bar_v_at_r0[lmu] += src.bar_v_at_r0[lmu];
                }
                const std::size_t flat_sz = d.bar_y_flat.size();
                for (std::size_t k = 0; k < flat_sz; ++k) {
                    d.bar_y_flat[k] += src.bar_y_flat[k];
                    d.bar_y2_flat[k] += src.bar_y2_flat[k];
                }
            }
        });
    Kokkos::fence();
}

void store_uniform_spline_col(const double* vx, int n_sp, double r_max, int lmu, int n_lm,
                              std::vector<double>& y_flat, std::vector<double>& y2_flat,
                              std::vector<double>& y2_buf, std::vector<double>& u_buf) {
    y2_buf.assign(static_cast<std::size_t>(n_sp), 0.0);
    if (n_sp >= 3 && r_max > 0.0) {
        const double dr = r_max / static_cast<double>(n_sp - 1);
        const double inv_dr2 = 1.0 / (dr * dr);
        u_buf.assign(static_cast<std::size_t>(n_sp), 0.0);
        for (int i = 1; i < n_sp - 1; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            const double p = 0.5 * y2_buf[idx - 1] + 2.0;
            y2_buf[idx] = -0.5 / p;
            const double rhs = (vx[idx + 1] - 2.0 * vx[idx] + vx[idx - 1]) * inv_dr2;
            u_buf[idx] = (3.0 * rhs - 0.5 * u_buf[idx - 1]) / p;
        }
        for (int k = n_sp - 2; k >= 0; --k) {
            const auto idx = static_cast<std::size_t>(k);
            y2_buf[idx] = y2_buf[idx] * y2_buf[idx + 1] + u_buf[idx];
        }
    }
    for (int i = 0; i < n_sp; ++i) {
        const std::size_t dst_idx = static_cast<std::size_t>(i * n_lm + lmu);
        y_flat[dst_idx] = vx[i];
        y2_flat[dst_idx] = y2_buf[static_cast<std::size_t>(i)];
    }
}

void rotate_multipole_vec(int l_hart, const double* const* d_blocks, const double* in_ptr,
                          int in_stride, double* out_ptr, int out_stride, bool transpose,
                          double scale, bool accumulate) {
    for (int l = 0; l <= l_hart; ++l) {
        const int dim = 2 * l + 1;
        const int lm0 = l * l;
        const double* dm = d_blocks[l];
        for (int a = 0; a < dim; ++a) {
            double acc = 0.0;
            for (int b = 0; b < dim; ++b) {
                const double w = transpose ? dm[static_cast<std::size_t>(b * dim + a)]
                                           : dm[static_cast<std::size_t>(a * dim + b)];
                acc +=
                    w *
                    in_ptr[static_cast<std::size_t>(lm0 + b) * static_cast<std::size_t>(in_stride)];
            }
            const auto out_idx =
                static_cast<std::size_t>(lm0 + a) * static_cast<std::size_t>(out_stride);
            if (accumulate) {
                out_ptr[out_idx] += scale * acc;
            } else {
                out_ptr[out_idx] = scale * acc;
            }
        }
    }
}

void build_atom_multipole_splines(const grid::BeckeGrid& grid, const std::vector<double>& delta_rho,
                                  int l_hart, std::vector<std::vector<double>>& q_lm_out,
                                  std::vector<FlatAtomSplines>& atom_splines_out,
                                  std::vector<const std::vector<double>*>& atom_ylm_ptrs_out,
                                  const MultipoleSymmetryMap* sym_map = nullptr) {
    const int n_atoms = static_cast<int>(grid.atom_n_rad.size());
    const int n_lm = (l_hart + 1) * (l_hart + 1);
    q_lm_out.assign(static_cast<std::size_t>(n_atoms),
                    std::vector<double>(static_cast<std::size_t>(n_lm), 0.0));
    atom_splines_out.resize(static_cast<std::size_t>(n_atoms));
    atom_ylm_ptrs_out.resize(static_cast<std::size_t>(n_atoms), nullptr);

    std::vector<grid::LebedevRule> atom_leb(static_cast<std::size_t>(n_atoms));
    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto iu = static_cast<std::size_t>(ia);
        const int n_ang = grid.atom_n_ang[iu];
        atom_leb[iu] = grid::lebedev_rule(n_ang);
        atom_ylm_ptrs_out[iu] = &cached_lebedev_ylm(n_ang, l_hart);
    }

    const bool use_sym = (sym_map != nullptr && !sym_map->irred_atoms.empty() &&
                          sym_map->n_atoms == n_atoms && sym_map->l_max >= l_hart);
    std::vector<int> solve_atoms;
    if (use_sym) {
        solve_atoms = sym_map->irred_atoms;
    } else {
        solve_atoms.resize(static_cast<std::size_t>(n_atoms));
        for (int ia = 0; ia < n_atoms; ++ia) {
            solve_atoms[static_cast<std::size_t>(ia)] = ia;
        }
    }

    Kokkos::parallel_for(
        "siesta_kokkos_multipole_poisson",
        Kokkos::RangePolicy<core::HostExecSpace>(0, solve_atoms.size()),
        [&](const std::size_t u_idx) {
            const int ia = solve_atoms[u_idx];
            const auto iu = static_cast<std::size_t>(ia);
            const int n_rad = grid.atom_n_rad[iu];
            const int n_ang = grid.atom_n_ang[iu];
            const auto& leb = atom_leb[iu];
            const auto& y_lm = *atom_ylm_ptrs_out[iu];
            const auto& r_vec = grid.atom_r[iu];
            const auto& pt_map = grid.atom_shell_point_idx[iu];

            std::vector<std::vector<double>> rho_lm(
                static_cast<std::size_t>(n_lm),
                std::vector<double>(static_cast<std::size_t>(n_rad), 0.0));
            int ir_last = -1;
            for (int ir = 0; ir < n_rad; ++ir) {
                const auto iru = static_cast<std::size_t>(ir);
                for (int ka = 0; ka < n_ang; ++ka) {
                    const std::int64_t gp = pt_map[static_cast<std::size_t>(ir * n_ang + ka)];
                    if (gp < 0) {
                        continue;
                    }
                    const auto gpu = static_cast<std::size_t>(gp);
                    const double w_ang = leb.weights[static_cast<std::size_t>(ka)];
                    const double dr_val = w_ang * grid.ssf_weights[gpu] * delta_rho[gpu];
                    const double* yptr = &y_lm[static_cast<std::size_t>(ka * n_lm)];
                    for (int lm = 0; lm < n_lm; ++lm) {
                        rho_lm[static_cast<std::size_t>(lm)][iru] += dr_val * yptr[lm];
                    }
                }
                double max_rho_shell = 0.0;
                for (int lm = 0; lm < n_lm; ++lm) {
                    max_rho_shell = std::max(max_rho_shell,
                                             std::abs(rho_lm[static_cast<std::size_t>(lm)][iru]));
                }
                if (max_rho_shell > 1.0e-14) {
                    ir_last = ir;
                }
            }

            auto& asp = atom_splines_out[iu];
            const int n_sp = n_rad + 2;
            asp.n_sp = n_sp;
            asp.n_lm = n_lm;
            asp.dr = 1.0 / static_cast<double>(n_rad + 1);
            asp.inv_dr = static_cast<double>(n_rad + 1);
            asp.dr2_6 = (asp.dr * asp.dr) / 6.0;
            asp.t_out_0.assign(static_cast<std::size_t>(n_lm), 0.0);
            asp.v_at_r0.assign(static_cast<std::size_t>(n_lm), 0.0);
            asp.y_flat.assign(static_cast<std::size_t>(n_sp * n_lm), 0.0);
            asp.y2_flat.assign(static_cast<std::size_t>(n_sp * n_lm), 0.0);
            asp.r0 = r_vec.front();
            asp.r_max = r_vec.back();
            asp.r_active = (ir_last >= 0)
                               ? r_vec[static_cast<std::size_t>(std::min(n_rad - 1, ir_last + 2))]
                               : r_vec.front();
            asp.alpha = grid.atom_alpha[iu];

            const double hx = asp.dr;
            std::vector<double> vx(static_cast<std::size_t>(n_sp), 0.0);
            std::vector<double> y2_buf(static_cast<std::size_t>(n_sp), 0.0);
            std::vector<double> u_buf(static_cast<std::size_t>(n_sp), 0.0);
            std::vector<double> f_out_0(static_cast<std::size_t>(n_rad), 0.0);

            for (int l = 0; l <= l_hart; ++l) {
                for (int m = -l; m <= l; ++m) {
                    const int lmu_i = l * l + (m + l);
                    const auto lmu = static_cast<std::size_t>(lmu_i);
                    double qlm = 0.0;
                    const auto v_lm =
                        solve_radial_multipole_poisson(r_vec, asp.alpha, l, rho_lm[lmu], &qlm);
                    q_lm_out[iu][lmu] = qlm;
                    asp.v_at_r0[lmu] = v_lm.front();

                    if (l == 0) {
                        for (int ir = 0; ir < n_rad; ++ir) {
                            const double x = static_cast<double>(ir + 1) * hx;
                            const double dr_dx = 3.0 * asp.alpha * x * x / (1.0 - x * x * x);
                            f_out_0[static_cast<std::size_t>(ir)] =
                                r_vec[static_cast<std::size_t>(ir)] * dr_dx *
                                rho_lm[lmu][static_cast<std::size_t>(ir)];
                        }
                        vx[0] = 4.0 * core::kPi * prefix_integral_6th(n_rad, hx, f_out_0).back();
                        asp.t_out_0[lmu] = vx[0];
                    } else {
                        vx[0] = 0.0;
                    }
                    for (int ir = 0; ir < n_rad; ++ir) {
                        vx[static_cast<std::size_t>(ir + 1)] = v_lm[static_cast<std::size_t>(ir)];
                    }
                    vx.back() = 0.0;
                    store_uniform_spline_col(vx.data(), n_sp, 1.0, lmu_i, n_lm, asp.y_flat,
                                             asp.y2_flat, y2_buf, u_buf);
                }
            }
        });
    Kokkos::fence();

    if (use_sym) {
        std::vector<const double*> d_ptrs(static_cast<std::size_t>(l_hart + 1));
        for (std::size_t u = 0; u < sym_map->irred_atoms.size(); ++u) {
            const int ia = sym_map->irred_atoms[u];
            const auto iu = static_cast<std::size_t>(ia);
            const auto& site_ops = sym_map->irred_site_ops[u];
            if (site_ops.size() <= 1) {
                continue;
            }
            const double inv_site = 1.0 / static_cast<double>(site_ops.size());
            auto& asp = atom_splines_out[iu];
            const std::vector<double> q_src = q_lm_out[iu];
            const std::vector<double> vr0_src = asp.v_at_r0;
            const std::vector<double> t0_src = asp.t_out_0;
            const std::vector<double> y_src = asp.y_flat;
            const std::vector<double> y2_src = asp.y2_flat;
            std::fill(q_lm_out[iu].begin(), q_lm_out[iu].end(), 0.0);
            std::fill(asp.v_at_r0.begin(), asp.v_at_r0.end(), 0.0);
            std::fill(asp.t_out_0.begin(), asp.t_out_0.end(), 0.0);
            std::fill(asp.y_flat.begin(), asp.y_flat.end(), 0.0);
            std::fill(asp.y2_flat.begin(), asp.y2_flat.end(), 0.0);
            for (int op : site_ops) {
                for (int l = 0; l <= l_hart; ++l) {
                    const int dim = 2 * l + 1;
                    d_ptrs[static_cast<std::size_t>(l)] =
                        &sym_map->wigner_d_mats[static_cast<std::size_t>(l)]
                                               [static_cast<std::size_t>(op * dim * dim)];
                }
                rotate_multipole_vec(l_hart, d_ptrs.data(), q_src.data(), 1, q_lm_out[iu].data(), 1,
                                     false, inv_site, true);
                rotate_multipole_vec(l_hart, d_ptrs.data(), vr0_src.data(), 1, asp.v_at_r0.data(),
                                     1, false, inv_site, true);
                rotate_multipole_vec(l_hart, d_ptrs.data(), t0_src.data(), 1, asp.t_out_0.data(), 1,
                                     false, inv_site, true);
                for (int i = 0; i < asp.n_sp; ++i) {
                    const std::size_t row_off = static_cast<std::size_t>(i * n_lm);
                    rotate_multipole_vec(l_hart, d_ptrs.data(), &y_src[row_off], 1,
                                         &asp.y_flat[row_off], 1, false, inv_site, true);
                    rotate_multipole_vec(l_hart, d_ptrs.data(), &y2_src[row_off], 1,
                                         &asp.y2_flat[row_off], 1, false, inv_site, true);
                }
            }
        }

        for (int ja = 0; ja < n_atoms; ++ja) {
            const auto ju = static_cast<std::size_t>(ja);
            const int u = sym_map->atom_to_irred_idx[ju];
            const int ia = sym_map->irred_atoms[static_cast<std::size_t>(u)];
            if (ja == ia) {
                continue;
            }
            const auto iu = static_cast<std::size_t>(ia);
            const int op = sym_map->atom_from_irred_op[ju];
            for (int l = 0; l <= l_hart; ++l) {
                const int dim = 2 * l + 1;
                d_ptrs[static_cast<std::size_t>(l)] =
                    &sym_map->wigner_d_mats[static_cast<std::size_t>(l)]
                                           [static_cast<std::size_t>(op * dim * dim)];
            }
            const auto& src = atom_splines_out[iu];
            auto& dst = atom_splines_out[ju];
            dst.n_sp = src.n_sp;
            dst.n_lm = src.n_lm;
            dst.dr = src.dr;
            dst.inv_dr = src.inv_dr;
            dst.dr2_6 = src.dr2_6;
            dst.r0 = src.r0;
            dst.r_max = src.r_max;
            dst.r_active = src.r_active;
            dst.alpha = src.alpha;
            dst.y_flat.resize(src.y_flat.size());
            dst.y2_flat.resize(src.y2_flat.size());
            dst.v_at_r0.resize(src.v_at_r0.size());
            dst.t_out_0.resize(src.t_out_0.size());

            rotate_multipole_vec(l_hart, d_ptrs.data(), q_lm_out[iu].data(), 1, q_lm_out[ju].data(),
                                 1, false, 1.0, false);
            rotate_multipole_vec(l_hart, d_ptrs.data(), src.v_at_r0.data(), 1, dst.v_at_r0.data(),
                                 1, false, 1.0, false);
            rotate_multipole_vec(l_hart, d_ptrs.data(), src.t_out_0.data(), 1, dst.t_out_0.data(),
                                 1, false, 1.0, false);
            for (int i = 0; i < src.n_sp; ++i) {
                const std::size_t row_off = static_cast<std::size_t>(i * n_lm);
                rotate_multipole_vec(l_hart, d_ptrs.data(), &src.y_flat[row_off], 1,
                                     &dst.y_flat[row_off], 1, false, 1.0, false);
                rotate_multipole_vec(l_hart, d_ptrs.data(), &src.y2_flat[row_off], 1,
                                     &dst.y2_flat[row_off], 1, false, 1.0, false);
            }
        }
    }
}

template <bool HasGauss, bool NeedDeriv, bool HasAdj>
double accum_atom_dv_flat(const FlatAtomSplines& asp, const std::vector<double>& q_atom, int l_hart,
                          double r, double dx, double dy, double dz, double a_p,
                          const double* c_buf, const double* dc_buf, const double* gam_buf,
                          const double* dhl_over_r, FlatSplineAdjoint* acc, double& grad_dx,
                          double& grad_dy, double& grad_dz) {
    const detail::AdjRef aref =
        (HasAdj && acc != nullptr) ? detail::make_adj_ref(*acc) : detail::AdjRef{};
    return detail::accum_atom_dv<HasGauss, NeedDeriv, HasAdj, detail::PlainAdd>(
        detail::make_spline_ref(asp), q_atom.data(), l_hart, r, dx, dy, dz, a_p, c_buf, dc_buf,
        gam_buf, dhl_over_r, aref, grad_dx, grad_dy, grad_dz);
}

void fill_phase_tables(double w0, double w1, double w2, const std::array<int, 3>& m_max,
                       std::vector<std::complex<double>>& e0, std::vector<std::complex<double>>& e1,
                       std::vector<std::complex<double>>& e2) {
    const double p0 = 2.0 * core::kPi * w0;
    const double p1 = 2.0 * core::kPi * w1;
    const double p2 = 2.0 * core::kPi * w2;
    const std::complex<double> u0(std::cos(p0), std::sin(p0));
    const std::complex<double> u1(std::cos(p1), std::sin(p1));
    const std::complex<double> u2(std::cos(p2), std::sin(p2));

    e0[0] = {1.0, 0.0};
    for (int k = 1; k <= m_max[0]; ++k) {
        e0[static_cast<std::size_t>(k)] = e0[static_cast<std::size_t>(k - 1)] * u0;
    }
    auto fill_sym = [](int mmax, const std::complex<double>& u,
                       std::vector<std::complex<double>>& arr) {
        arr[static_cast<std::size_t>(mmax)] = {1.0, 0.0};
        for (int k = 1; k <= mmax; ++k) {
            const auto pos = static_cast<std::size_t>(mmax + k);
            const auto neg = static_cast<std::size_t>(mmax - k);
            const std::complex<double> v = arr[static_cast<std::size_t>(mmax + k - 1)] * u;
            arr[pos] = v;
            arr[neg] = std::conj(v);
        }
    };
    fill_sym(m_max[1], u1, e1);
    fill_sym(m_max[2], u2, e2);
}

std::array<double, 3> wrap_pbc_point(const core::Structure& structure,
                                     const std::array<double, 9>& B_cell,
                                     const std::array<double, 3>& pt_raw,
                                     std::array<double, 3>* out_wrapped_frac = nullptr) {
    if (!structure.is_periodic()) {
        return pt_raw;
    }
    const auto& A = structure.cell;
    const double f0 =
        (pt_raw[0] * B_cell[0] + pt_raw[1] * B_cell[1] + pt_raw[2] * B_cell[2]) / (2.0 * core::kPi);
    const double f1 =
        (pt_raw[0] * B_cell[3] + pt_raw[1] * B_cell[4] + pt_raw[2] * B_cell[5]) / (2.0 * core::kPi);
    const double f2 =
        (pt_raw[0] * B_cell[6] + pt_raw[1] * B_cell[7] + pt_raw[2] * B_cell[8]) / (2.0 * core::kPi);
    const double w0 = f0 - std::round(f0);
    const double w1 = f1 - std::round(f1);
    const double w2 = f2 - std::round(f2);
    if (out_wrapped_frac != nullptr) {
        *out_wrapped_frac = {w0, w1, w2};
    }
    return {
        w0 * A[0] + w1 * A[3] + w2 * A[6],
        w0 * A[1] + w1 * A[4] + w2 * A[7],
        w0 * A[2] + w1 * A[5] + w2 * A[8],
    };
}

std::vector<double> compute_phi_adj_from_accum(
    const grid::BeckeGrid& grid, const std::vector<FlatAtomSplines>& atom_splines,
    const std::vector<const std::vector<double>*>& atom_ylm, int l_hart,
    std::vector<FlatSplineAdjoint>& adj_acc, const MultipoleSymmetryMap* sym_map = nullptr) {
    const int n_atoms = static_cast<int>(atom_splines.size());
    const int n_lm = (l_hart + 1) * (l_hart + 1);
    std::vector<double> phi_adj_grid(static_cast<std::size_t>(grid.n_points), 0.0);

    const bool use_sym = (sym_map != nullptr && !sym_map->irred_atoms.empty() &&
                          sym_map->n_atoms == n_atoms && sym_map->l_max >= l_hart);
    std::vector<int> solve_atoms;
    if (use_sym) {
        solve_atoms = sym_map->irred_atoms;
        std::vector<const double*> d_ptrs(static_cast<std::size_t>(l_hart + 1));
        for (int ja = 0; ja < n_atoms; ++ja) {
            const auto ju = static_cast<std::size_t>(ja);
            const int u = sym_map->atom_to_irred_idx[ju];
            const int ia = sym_map->irred_atoms[static_cast<std::size_t>(u)];
            if (ja == ia) {
                continue;
            }
            const auto iu = static_cast<std::size_t>(ia);
            const int op = sym_map->atom_from_irred_op[ju];
            for (int l = 0; l <= l_hart; ++l) {
                const int dim = 2 * l + 1;
                d_ptrs[static_cast<std::size_t>(l)] =
                    &sym_map->wigner_d_mats[static_cast<std::size_t>(l)]
                                           [static_cast<std::size_t>(op * dim * dim)];
            }
            rotate_multipole_vec(l_hart, d_ptrs.data(), adj_acc[ju].bar_q_lm.data(), 1,
                                 adj_acc[iu].bar_q_lm.data(), 1, true, 1.0, true);
            rotate_multipole_vec(l_hart, d_ptrs.data(), adj_acc[ju].bar_v_at_r0.data(), 1,
                                 adj_acc[iu].bar_v_at_r0.data(), 1, true, 1.0, true);
            const int n_sp = atom_splines[iu].n_sp;
            for (int i = 0; i < n_sp; ++i) {
                const std::size_t row_off = static_cast<std::size_t>(i * n_lm);
                rotate_multipole_vec(l_hart, d_ptrs.data(), &adj_acc[ju].bar_y_flat[row_off], 1,
                                     &adj_acc[iu].bar_y_flat[row_off], 1, true, 1.0, true);
                rotate_multipole_vec(l_hart, d_ptrs.data(), &adj_acc[ju].bar_y2_flat[row_off], 1,
                                     &adj_acc[iu].bar_y2_flat[row_off], 1, true, 1.0, true);
            }
        }
        for (std::size_t u = 0; u < sym_map->irred_atoms.size(); ++u) {
            const int ia = sym_map->irred_atoms[u];
            const auto iu = static_cast<std::size_t>(ia);
            const auto& site_ops = sym_map->irred_site_ops[u];
            if (site_ops.size() <= 1) {
                continue;
            }
            const double inv_site = 1.0 / static_cast<double>(site_ops.size());
            auto& acc = adj_acc[iu];
            const std::vector<double> bq_src = acc.bar_q_lm;
            const std::vector<double> bvr_src = acc.bar_v_at_r0;
            const std::vector<double> by_src = acc.bar_y_flat;
            const std::vector<double> by2_src = acc.bar_y2_flat;
            std::fill(acc.bar_q_lm.begin(), acc.bar_q_lm.end(), 0.0);
            std::fill(acc.bar_v_at_r0.begin(), acc.bar_v_at_r0.end(), 0.0);
            std::fill(acc.bar_y_flat.begin(), acc.bar_y_flat.end(), 0.0);
            std::fill(acc.bar_y2_flat.begin(), acc.bar_y2_flat.end(), 0.0);
            const int n_sp = atom_splines[iu].n_sp;
            for (int op : site_ops) {
                for (int l = 0; l <= l_hart; ++l) {
                    const int dim = 2 * l + 1;
                    d_ptrs[static_cast<std::size_t>(l)] =
                        &sym_map->wigner_d_mats[static_cast<std::size_t>(l)]
                                               [static_cast<std::size_t>(op * dim * dim)];
                }
                rotate_multipole_vec(l_hart, d_ptrs.data(), bq_src.data(), 1, acc.bar_q_lm.data(),
                                     1, true, inv_site, true);
                rotate_multipole_vec(l_hart, d_ptrs.data(), bvr_src.data(), 1,
                                     acc.bar_v_at_r0.data(), 1, true, inv_site, true);
                for (int i = 0; i < n_sp; ++i) {
                    const std::size_t row_off = static_cast<std::size_t>(i * n_lm);
                    rotate_multipole_vec(l_hart, d_ptrs.data(), &by_src[row_off], 1,
                                         &acc.bar_y_flat[row_off], 1, true, inv_site, true);
                    rotate_multipole_vec(l_hart, d_ptrs.data(), &by2_src[row_off], 1,
                                         &acc.bar_y2_flat[row_off], 1, true, inv_site, true);
                }
            }
        }
    } else {
        solve_atoms.resize(static_cast<std::size_t>(n_atoms));
        for (int ia = 0; ia < n_atoms; ++ia) {
            solve_atoms[static_cast<std::size_t>(ia)] = ia;
        }
    }

    Kokkos::parallel_for(
        "siesta_kokkos_poisson_adj",
        Kokkos::RangePolicy<core::HostExecSpace>(0, solve_atoms.size()),
        [&](const std::size_t u_idx) {
            const int ia = solve_atoms[u_idx];
            const auto iu = static_cast<std::size_t>(ia);
            const int n_rad = grid.atom_n_rad[iu];
            const int n_ang = grid.atom_n_ang[iu];
            const auto& r_vec = grid.atom_r[iu];
            const auto& w_rad = grid.atom_w_rad[iu];
            const auto& pt_map = grid.atom_shell_point_idx[iu];
            const double alpha = atom_splines[iu].alpha;
            const double hx = 1.0 / static_cast<double>(n_rad + 1);
            const auto& y_lm = *atom_ylm[iu];
            const auto& acc = adj_acc[iu];
            const double atom_scale =
                (iu < grid.atom_weight_scale.size() && grid.atom_weight_scale[iu] > 0.0)
                    ? grid.atom_weight_scale[iu]
                    : 1.0;

            std::vector<double> bar_rho_flat(static_cast<std::size_t>(n_rad * n_lm), 0.0);
            std::vector<double> bar_vx(static_cast<std::size_t>(n_rad + 2), 0.0);
            std::vector<double> bar_y2_col(static_cast<std::size_t>(n_rad + 2), 0.0);
            std::vector<double> bar_v_lm(static_cast<std::size_t>(n_rad), 0.0);
            std::vector<double> bar_p_in(static_cast<std::size_t>(n_rad + 2), 0.0);
            std::vector<double> bar_s_out(static_cast<std::size_t>(n_rad + 2), 0.0);

            for (int l = 0; l <= l_hart; ++l) {
                const double pref = (4.0 * core::kPi) / static_cast<double>(2 * l + 1);
                for (int m = -l; m <= l; ++m) {
                    const auto lmu = static_cast<std::size_t>(l * l + (m + l));
                    for (int k = 0; k < n_rad + 2; ++k) {
                        const auto ku = static_cast<std::size_t>(k);
                        const std::size_t fidx = ku * static_cast<std::size_t>(n_lm) + lmu;
                        bar_vx[ku] = acc.bar_y_flat[fidx];
                        bar_y2_col[ku] = acc.bar_y2_flat[fidx];
                    }
                    add_uniform_spline_build_adj(n_rad + 2, hx, bar_vx, bar_y2_col);

                    for (int ir = 0; ir < n_rad; ++ir) {
                        bar_v_lm[static_cast<std::size_t>(ir)] =
                            bar_vx[static_cast<std::size_t>(ir + 1)];
                    }
                    bar_v_lm[0] += acc.bar_v_at_r0[lmu];

                    std::fill(bar_p_in.begin(), bar_p_in.end(), 0.0);
                    std::fill(bar_s_out.begin(), bar_s_out.end(), 0.0);
                    for (int ir = 0; ir < n_rad; ++ir) {
                        const auto iru = static_cast<std::size_t>(ir);
                        const double ri = r_vec[iru];
                        const double r_l = ipow_nonneg(ri, l);
                        const double inv_r_lp1 = 1.0 / (r_l * ri);
                        bar_p_in[iru + 1] = pref * bar_v_lm[iru] * inv_r_lp1;
                        bar_s_out[iru + 1] = pref * bar_v_lm[iru] * r_l;
                    }
                    bar_p_in.back() += acc.bar_q_lm[lmu];
                    if (l == 0) {
                        bar_s_out[0] += 4.0 * core::kPi * bar_vx[0];
                    }

                    const auto bar_f_in = prefix_integral_6th_adj(n_rad, hx, bar_p_in);
                    const auto bar_f_out = suffix_integral_6th_adj(n_rad, hx, bar_s_out);

                    for (int ir = 0; ir < n_rad; ++ir) {
                        const auto iru = static_cast<std::size_t>(ir);
                        const double x = static_cast<double>(ir + 1) * hx;
                        const double dr_dx = 3.0 * alpha * x * x / (1.0 - x * x * x);
                        const double ri = r_vec[iru];
                        const double r_l = ipow_nonneg(ri, l);
                        const double r_lp2 = r_l * ri * ri;
                        const double r_1ml = (l <= 1) ? ((l == 0) ? ri : 1.0) : (ri / r_l);
                        bar_rho_flat[iru * static_cast<std::size_t>(n_lm) + lmu] =
                            dr_dx * (r_lp2 * bar_f_in[iru] + r_1ml * bar_f_out[iru]);
                    }
                }
            }

            for (int ir = 0; ir < n_rad; ++ir) {
                const auto iru = static_cast<std::size_t>(ir);
                const double inv_half_wrad = 2.0 / (atom_scale * w_rad[iru]);
                const double* br_ptr = &bar_rho_flat[iru * static_cast<std::size_t>(n_lm)];
                for (int ka = 0; ka < n_ang; ++ka) {
                    const std::int64_t gp = pt_map[static_cast<std::size_t>(ir * n_ang + ka)];
                    if (gp < 0) {
                        continue;
                    }
                    const double* yptr = &y_lm[static_cast<std::size_t>(ka * n_lm)];
                    double sum = 0.0;
                    for (int lm = 0; lm < n_lm; ++lm) {
                        sum += br_ptr[lm] * yptr[lm];
                    }
                    phi_adj_grid[static_cast<std::size_t>(gp)] = inv_half_wrad * sum;
                }
            }
        });
    Kokkos::fence();
    return phi_adj_grid;
}

} // namespace

MultipoleHartreeResult
MultipoleHartreeEngine::evaluate_free_atom_fields(const core::Structure& structure,
                                                  const grid::BeckeGrid& grid) const {
    structure.validate();
    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    const int n_atoms = structure.n_atoms();

    MultipoleHartreeResult res;
    res.v_free_grid.assign(n_pts, 0.0);
    res.rho_free_grid.assign(n_pts, 0.0);
    res.v_zora_grid.assign(n_pts, 0.0);
    res.zora_s2_grid.assign(n_pts, 0.0);
    res.delta_vh_grid.assign(n_pts, 0.0);

    const auto& A = structure.cell;
    const double half_cell_radius = half_cell_radius_of(structure);
    const auto B_cell =
        structure.is_periodic() ? structure.reciprocal_cell() : std::array<double, 9>{};

    double max_rc_free = 0.0;
    for (const auto& sp : species_) {
        max_rc_free = std::max(max_rc_free,
                               std::max(sp.free_atom_density.r_cut, sp.free_atom_potential.r_cut));
    }
    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto isp =
            static_cast<std::size_t>(structure.species_indices[static_cast<std::size_t>(ia)]);
        res.e_one_centre_ha += species_[isp].one_centre_self_energy;
    }

    const auto na_shifts = compute_shift_bounds(structure, 2.0 * max_rc_free + 1.0);
    // Pair sums per first atom in parallel, added in atom order: independent of the thread count.
    std::vector<double> e_na_atom(static_cast<std::size_t>(n_atoms), 0.0);
    Kokkos::parallel_for(
        "siesta_kokkos_na_pair_energy",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_atoms),
        [&](const int i) {
            double e_na_i = 0.0;
            const auto iu = static_cast<std::size_t>(i);
            const auto isp = static_cast<std::size_t>(structure.species_indices[iu]);
            const auto& ri = structure.positions[iu];
            for (int j = 0; j < n_atoms; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                const auto jsp = static_cast<std::size_t>(structure.species_indices[ju]);
                const auto& rj = structure.positions[ju];
                const double rcut_pair = std::max(species_[isp].free_atom_density.r_cut +
                                                      species_[jsp].free_atom_potential.r_cut,
                                                  species_[jsp].free_atom_density.r_cut +
                                                      species_[isp].free_atom_potential.r_cut);
                for (int n1 = -na_shifts[0]; n1 <= na_shifts[0]; ++n1) {
                    for (int n2 = -na_shifts[1]; n2 <= na_shifts[1]; ++n2) {
                        for (int n3 = -na_shifts[2]; n3 <= na_shifts[2]; ++n3) {
                            if (i == j && n1 == 0 && n2 == 0 && n3 == 0) {
                                continue;
                            }
                            const double tx = n1 * A[0] + n2 * A[3] + n3 * A[6];
                            const double ty = n1 * A[1] + n2 * A[4] + n3 * A[7];
                            const double tz = n1 * A[2] + n2 * A[5] + n3 * A[8];
                            const double rx = (rj[0] + tx) - ri[0];
                            const double ry = (rj[1] + ty) - ri[1];
                            const double rz = (rj[2] + tz) - ri[2];
                            const double R = std::sqrt(rx * rx + ry * ry + rz * rz);
                            if (R >= rcut_pair || R < 1.0e-12) {
                                continue;
                            }
                            const double u_ij = (isp == jsp) ? eval_u_na_pair(isp, jsp, R)
                                                             : 0.5 * (eval_u_na_pair(isp, jsp, R) +
                                                                      eval_u_na_pair(jsp, isp, R));
                            e_na_i += 0.5 * u_ij;
                        }
                    }
                }
            }
            e_na_atom[iu] = e_na_i;
        });
    Kokkos::fence();
    double e_na_pair = 0.0;
    for (const double e : e_na_atom) {
        e_na_pair += e;
    }
    res.e_na_pair_ha = e_na_pair;

    const double free_bound = max_rc_free + half_cell_radius + 1.0;
    const double free_bound2 = free_bound * free_bound;
    const auto free_shifts = enumerate_shift_list(structure, free_bound);
    std::vector<FreeShiftAtom> free_atom_list;
    for (const auto& sh : free_shifts) {
        const double tx = sh[0] * A[0] + sh[1] * A[3] + sh[2] * A[6];
        const double ty = sh[0] * A[1] + sh[1] * A[4] + sh[2] * A[7];
        const double tz = sh[0] * A[2] + sh[1] * A[5] + sh[2] * A[8];
        for (int j = 0; j < n_atoms; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const auto jsp = static_cast<std::size_t>(structure.species_indices[ju]);
            const auto& sp = species_[jsp];
            const std::array<double, 3> p_sh{structure.positions[ju][0] + tx,
                                             structure.positions[ju][1] + ty,
                                             structure.positions[ju][2] + tz};
            if (structure.is_periodic()) {
                const double n2 = p_sh[0] * p_sh[0] + p_sh[1] * p_sh[1] + p_sh[2] * p_sh[2];
                if (n2 > free_bound2) {
                    continue;
                }
            }
            const double rm = std::max(sp.free_atom_density.r_cut, sp.free_atom_potential.r_cut);
            free_atom_list.push_back({j, p_sh, rm * rm});
        }
    }

    const std::int64_t n_chunks = point_chunk_count(grid.n_points);
    Kokkos::parallel_for(
        "siesta_kokkos_vfree_grid",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_chunks),
        [&](const std::int64_t cid) {
            const std::int64_t p_beg = (cid * grid.n_points) / n_chunks;
            const std::int64_t p_end = ((cid + 1) * grid.n_points) / n_chunks;
            for (std::int64_t p = p_beg; p < p_end; ++p) {
                const auto pu = static_cast<std::size_t>(p);
                const auto pt = wrap_pbc_point(structure, B_cell, grid.coords[pu]);
                double rf_sum = 0.0;
                double vf_sum = 0.0;
                double vf_s2 = 0.0;
                double vf_s3 = 0.0;
                for (const auto& fa : free_atom_list) {
                    const double dx = pt[0] - fa.pos[0];
                    const double dy = pt[1] - fa.pos[1];
                    const double dz = pt[2] - fa.pos[2];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= fa.r_max2) {
                        continue;
                    }
                    const auto jsp = static_cast<std::size_t>(
                        structure.species_indices[static_cast<std::size_t>(fa.j)]);
                    const auto& sp = species_[jsp];
                    const double r = std::sqrt(r2);
                    if (r < sp.free_atom_density.r_cut) {
                        rf_sum += core::eval_radial_table(sp.free_atom_density, r);
                    }
                    if (r < sp.free_atom_potential.r_cut) {
                        const double va = core::eval_radial_table(sp.free_atom_potential, r);
                        vf_sum += va;
                        vf_s2 += va * va;
                        vf_s3 += va * va * va;
                    }
                }
                res.rho_free_grid[pu] = rf_sum;
                res.v_free_grid[pu] = vf_sum;
                res.v_zora_grid[pu] = (vf_s2 > 0.0) ? vf_s3 / vf_s2 : 0.0;
                res.zora_s2_grid[pu] = vf_s2;
            }
        });
    Kokkos::fence();
    return res;
}

MultipoleHartreeResult
MultipoleHartreeEngine::evaluate(const core::Structure& structure, const grid::BeckeGrid& grid,
                                 const std::vector<double>& rho_tot, const core::SCFConfig& config,
                                 double eta_override, const MultipoleHartreeResult* free_atom_cache,
                                 bool compute_sym_potential,
                                 const MultipoleSymmetryMap* sym_map) const {
    structure.validate();
    config.validate();
    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    if (rho_tot.size() != n_pts) {
        throw std::invalid_argument(
            "MultipoleHartreeEngine rho_tot size must equal grid.n_points.");
    }

    const int n_atoms = structure.n_atoms();
    const int l_hart = config.l_hartree;
    if (l_hart > core::kMaxHarmonicL) {
        throw std::invalid_argument("l_hartree exceeds core::kMaxHarmonicL=10.");
    }

    const bool use_free_cache =
        (free_atom_cache != nullptr && free_atom_cache->v_free_grid.size() == n_pts &&
         free_atom_cache->rho_free_grid.size() == n_pts);

    MultipoleHartreeResult res;
    if (use_free_cache) {
        res.e_one_centre_ha = free_atom_cache->e_one_centre_ha;
        res.e_na_pair_ha = free_atom_cache->e_na_pair_ha;
        res.v_free_grid = free_atom_cache->v_free_grid;
        res.rho_free_grid = free_atom_cache->rho_free_grid;
        res.v_zora_grid = free_atom_cache->v_zora_grid;
        res.zora_s2_grid = free_atom_cache->zora_s2_grid;
        res.delta_vh_grid.assign(n_pts, 0.0);
    } else {
        res = evaluate_free_atom_fields(structure, grid);
    }

    const auto& A = structure.cell;
    const double half_cell_radius = half_cell_radius_of(structure);
    const auto B_cell =
        structure.is_periodic() ? structure.reciprocal_cell() : std::array<double, 9>{};

    std::vector<double> delta_rho(n_pts, 0.0);
    double e_na_dr = 0.0;
    for (std::size_t p = 0; p < n_pts; ++p) {
        delta_rho[p] = rho_tot[p] - res.rho_free_grid[p];
        e_na_dr += grid.weights[p] * res.v_free_grid[p] * delta_rho[p];
    }
    res.e_na_delta_rho_ha = e_na_dr;

    // 3. Project delta_rho_I = w_I * delta_rho onto real Y_lm and solve 1D radial Poisson
    const int n_lm = (l_hart + 1) * (l_hart + 1);
    using StageClock = std::chrono::steady_clock;
    auto t_stage = StageClock::now();
    const auto lap = [&t_stage]() {
        const auto now = StageClock::now();
        const double s = std::chrono::duration<double>(now - t_stage).count();
        t_stage = now;
        return s;
    };
    std::vector<FlatAtomSplines> atom_splines;
    std::vector<const std::vector<double>*> atom_ylm;
    build_atom_multipole_splines(grid, delta_rho, l_hart, res.q_lm, atom_splines, atom_ylm,
                                 sym_map);
    res.stage_s[0] = lap();

    // 4. Evaluate delta V_H(r_p) at all grid points (direct or periodic multipole Ewald)
    //    and optionally accumulate Step 3-4 transpose adjoints for delta_vh_sym_grid.
    //    Host: per-chunk accumulators (thread-count independent order). Device: one point per
    //    thread with atomic adjoint accumulation (multipole_device.cpp).
    const bool on_device = hartree_on_device(config);
    std::vector<FlatSplineAdjoint> adj_acc;
    const std::int64_t n_chunks = point_chunk_count(grid.n_points);
    std::vector<std::vector<FlatSplineAdjoint>> chunk_adjs;
    if (compute_sym_potential) {
        adj_acc = alloc_flat_adj(n_atoms, n_lm, grid);
    }
    // Chunks per wave (R-E1); the periodic loop also keeps one n_g reciprocal sum per chunk.
    const auto alloc_chunk_adjs = [&](std::size_t extra_bytes) {
        const std::int64_t wave = chunk_wave_size(
            n_chunks,
            compute_sym_potential ? flat_adj_bytes(n_atoms, n_lm, grid) + extra_bytes : 0);
        if (compute_sym_potential) {
            chunk_adjs.resize(static_cast<std::size_t>(wave));
            for (auto& cadj : chunk_adjs) {
                cadj = alloc_flat_adj(n_atoms, n_lm, grid);
            }
        }
        return wave;
    };
    detail::DevicePointProblem dprob;
    dprob.coords = &grid.coords;
    dprob.weights = &grid.weights;
    dprob.delta_rho = &delta_rho;
    dprob.splines = &atom_splines;
    dprob.q_lm = &res.q_lm;
    dprob.l_hart = l_hart;
    dprob.adjoint = compute_sym_potential;

    if (!structure.is_periodic() && on_device) {
        for (int j = 0; j < n_atoms; ++j) {
            dprob.img_atom.push_back(j);
            dprob.img_pos.push_back(structure.positions[static_cast<std::size_t>(j)]);
        }
        dprob.r_cut2 = std::numeric_limits<double>::infinity();
        res.device_s = detail::dvh_points_device(
            dprob, res.delta_vh_grid, compute_sym_potential ? &adj_acc : nullptr, nullptr);
    } else if (!structure.is_periodic()) {
        const std::int64_t wave = alloc_chunk_adjs(0);
        const auto mol_chunk = [&](const std::int64_t cid, const std::size_t slot) {
            const std::int64_t p_beg = (cid * grid.n_points) / n_chunks;
            const std::int64_t p_end = ((cid + 1) * grid.n_points) / n_chunks;
            auto* cadj_ptr = compute_sym_potential ? &chunk_adjs[slot] : nullptr;
            if (cadj_ptr != nullptr) {
                zero_flat_adj(*cadj_ptr);
            }
            std::vector<double> c_buf(static_cast<std::size_t>(n_lm));
            double dummy_gx = 0.0, dummy_gy = 0.0, dummy_gz = 0.0;

            for (std::int64_t p = p_beg; p < p_end; ++p) {
                const auto pu = static_cast<std::size_t>(p);
                const auto& pt = grid.coords[pu];
                const double a_p = 0.5 * grid.weights[pu] * delta_rho[pu];
                double vh = 0.0;
                for (int j = 0; j < n_atoms; ++j) {
                    const auto ju = static_cast<std::size_t>(j);
                    const double dx = pt[0] - structure.positions[ju][0];
                    const double dy = pt[1] - structure.positions[ju][1];
                    const double dz = pt[2] - structure.positions[ju][2];
                    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    core::real_solid_harmonics_and_grad(dx, dy, dz, l_hart, c_buf.data(), nullptr);
                    if (cadj_ptr != nullptr) {
                        vh += accum_atom_dv_flat<false, false, true>(
                            atom_splines[ju], res.q_lm[ju], l_hart, r, dx, dy, dz, a_p,
                            c_buf.data(), nullptr, nullptr, nullptr, &(*cadj_ptr)[ju], dummy_gx,
                            dummy_gy, dummy_gz);
                    } else {
                        vh += accum_atom_dv_flat<false, false, false>(
                            atom_splines[ju], res.q_lm[ju], l_hart, r, dx, dy, dz, a_p,
                            c_buf.data(), nullptr, nullptr, nullptr, nullptr, dummy_gx, dummy_gy,
                            dummy_gz);
                    }
                }
                res.delta_vh_grid[pu] = vh;
            }
        };
        for_chunk_waves(
            "siesta_kokkos_dvh_mol", n_chunks, wave, mol_chunk, [&](const std::size_t n_used) {
                if (compute_sym_potential) {
                    reduce_flat_adj_chunks(
                        n_atoms, n_lm, n_used,
                        [&](std::size_t c) -> const auto& { return chunk_adjs[c]; }, adj_acc);
                }
            });
    } else {
        const double e_param = choose_ewald_eta(structure, eta_override);
        const double omega = structure.volume();
        double r_rho_active = 0.0;
        for (int j = 0; j < n_atoms; ++j) {
            r_rho_active =
                std::max(r_rho_active, atom_splines[static_cast<std::size_t>(j)].r_active);
        }
        const double r_cut_real = std::max(7.2 / e_param, r_rho_active + 0.5);
        const double r_cut_real2 = r_cut_real * r_cut_real;
        const double real_bound = r_cut_real + half_cell_radius + 0.5;
        const double real_bound2 = real_bound * real_bound;
        const auto real_shifts = enumerate_shift_list(structure, real_bound);

        struct RealShiftAtom {
            int j;
            std::array<double, 3> pos;
        };
        std::vector<RealShiftAtom> real_atom_list;
        for (const auto& sh : real_shifts) {
            const double tx = sh[0] * A[0] + sh[1] * A[3] + sh[2] * A[6];
            const double ty = sh[0] * A[1] + sh[1] * A[4] + sh[2] * A[7];
            const double tz = sh[0] * A[2] + sh[1] * A[5] + sh[2] * A[8];
            for (int j = 0; j < n_atoms; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                const std::array<double, 3> p_sh{structure.positions[ju][0] + tx,
                                                 structure.positions[ju][1] + ty,
                                                 structure.positions[ju][2] + tz};
                const double n2 = p_sh[0] * p_sh[0] + p_sh[1] * p_sh[1] + p_sh[2] * p_sh[2];
                if (n2 <= real_bound2) {
                    real_atom_list.push_back({j, p_sh});
                }
            }
        }
        const double g_cut = 2.0 * e_param * 7.5;
        const double g_cut2 = g_cut * g_cut;

        const auto& B = B_cell;
        std::array<int, 3> m_max{0, 0, 0};
        for (int alpha = 0; alpha < 3; ++alpha) {
            const double ax = A[static_cast<std::size_t>(3 * alpha + 0)];
            const double ay = A[static_cast<std::size_t>(3 * alpha + 1)];
            const double az = A[static_cast<std::size_t>(3 * alpha + 2)];
            const double a_norm = std::sqrt(ax * ax + ay * ay + az * az);
            m_max[static_cast<std::size_t>(alpha)] =
                static_cast<int>(std::ceil(g_cut * a_norm / (2.0 * core::kPi))) + 1;
        }

        // Canonical half-space G vectors (m1>0 || (m1==0 && (m2>0 || (m2==0 && m3>0))))
        struct GTerm {
            int m1, m2_off, m3_off;
            double gx, gy, gz, env, s_re, s_im;
            std::vector<double> c_g;
        };
        std::vector<GTerm> g_terms;
        std::vector<double> double_fact(static_cast<std::size_t>(l_hart + 1), 1.0);
        for (int l = 1; l <= l_hart; ++l) {
            double_fact[static_cast<std::size_t>(l)] =
                double_fact[static_cast<std::size_t>(l - 1)] * static_cast<double>(2 * l + 1);
        }
        const double inv_4eta2 = 1.0 / (4.0 * e_param * e_param);
        const double four_pi_omega = 4.0 * core::kPi / omega;

        for (int m1 = 0; m1 <= m_max[0]; ++m1) {
            const int m2_start = (m1 == 0) ? 0 : -m_max[1];
            for (int m2 = m2_start; m2 <= m_max[1]; ++m2) {
                const int m3_start = (m1 == 0 && m2 == 0) ? 1 : -m_max[2];
                for (int m3 = m3_start; m3 <= m_max[2]; ++m3) {
                    const double gx = m1 * B[0] + m2 * B[3] + m3 * B[6];
                    const double gy = m1 * B[1] + m2 * B[4] + m3 * B[7];
                    const double gz = m1 * B[2] + m2 * B[5] + m3 * B[8];
                    const double g2 = gx * gx + gy * gy + gz * gz;
                    if (g2 > g_cut2) {
                        continue;
                    }
                    std::vector<double> c_g(static_cast<std::size_t>(n_lm));
                    core::real_solid_harmonics_and_grad(gx, gy, gz, l_hart, c_g.data(), nullptr);
                    const double env = four_pi_omega * std::exp(-g2 * inv_4eta2) / g2;

                    std::complex<double> s_tot(0.0, 0.0);
                    for (int j = 0; j < n_atoms; ++j) {
                        const auto ju = static_cast<std::size_t>(j);
                        std::complex<double> m_atom(0.0, 0.0);
                        for (int l = 0; l <= l_hart; ++l) {
                            const double pref =
                                4.0 * core::kPi / double_fact[static_cast<std::size_t>(l)];
                            double sum_m = 0.0;
                            for (int m = -l; m <= l; ++m) {
                                const auto idx = static_cast<std::size_t>(l * l + (m + l));
                                sum_m += res.q_lm[ju][idx] * c_g[idx];
                            }
                            m_atom += neg_i_pow(l) * (pref * sum_m);
                        }
                        const double gr = gx * structure.positions[ju][0] +
                                          gy * structure.positions[ju][1] +
                                          gz * structure.positions[ju][2];
                        const std::complex<double> phase(std::cos(gr), -std::sin(gr));
                        s_tot += phase * m_atom;
                    }
                    g_terms.push_back(
                        {m1, m2 + m_max[1], m3 + m_max[2], gx, gy, gz, env, env * s_tot.real(),
                         env * s_tot.imag(),
                         compute_sym_potential ? std::move(c_g) : std::vector<double>{}});
                }
            }
        }

        // G=0 neutralizing background shift if net residual charge != 0
        double q_tot_00 = 0.0;
        for (int j = 0; j < n_atoms; ++j) {
            q_tot_00 += std::sqrt(4.0 * core::kPi) * res.q_lm[static_cast<std::size_t>(j)][0];
        }
        const double v_bg = -(core::kPi / (omega * e_param * e_param)) * q_tot_00;

        const std::size_t n_g = g_terms.size();
        std::vector<std::complex<double>> w_tot_all(n_g, std::complex<double>(0.0, 0.0));
        if (on_device) {
            for (const auto& ra : real_atom_list) {
                dprob.img_atom.push_back(ra.j);
                dprob.img_pos.push_back(ra.pos);
            }
            dprob.r_cut2 = r_cut_real2;
            dprob.periodic = true;
            dprob.eta = e_param;
            dprob.cell = A;
            dprob.rec_cell = B_cell;
            dprob.m_max = m_max;
            dprob.g_m.reserve(3 * n_g);
            dprob.g_s.reserve(2 * n_g);
            for (const auto& gt : g_terms) {
                dprob.g_m.insert(dprob.g_m.end(), {gt.m1, gt.m2_off, gt.m3_off});
                dprob.g_s.insert(dprob.g_s.end(), {gt.s_re, gt.s_im});
            }
            dprob.v_bg = v_bg;
            std::vector<double> w_dev;
            res.device_s = detail::dvh_points_device(
                dprob, res.delta_vh_grid, compute_sym_potential ? &adj_acc : nullptr, &w_dev);
            if (compute_sym_potential && n_g > 0) {
                for (std::size_t gi = 0; gi < n_g; ++gi) {
                    w_tot_all[gi] = {w_dev[2 * gi], w_dev[2 * gi + 1]};
                }
            }
        } else {
            const std::int64_t wave = alloc_chunk_adjs(n_g * sizeof(std::complex<double>));
            std::vector<std::vector<std::complex<double>>> chunk_wtot;
            if (compute_sym_potential && n_g > 0) {
                chunk_wtot.assign(
                    static_cast<std::size_t>(wave),
                    std::vector<std::complex<double>>(n_g, std::complex<double>(0.0, 0.0)));
            }

            const auto pbc_chunk = [&](const std::int64_t cid, const std::size_t slot) {
                const std::int64_t p_beg = (cid * grid.n_points) / n_chunks;
                const std::int64_t p_end = ((cid + 1) * grid.n_points) / n_chunks;
                auto* cadj_ptr = compute_sym_potential ? &chunk_adjs[slot] : nullptr;
                auto* wtot_ptr = (compute_sym_potential && n_g > 0) ? &chunk_wtot[slot] : nullptr;
                if (cadj_ptr != nullptr) {
                    zero_flat_adj(*cadj_ptr);
                }
                if (wtot_ptr != nullptr) {
                    std::fill(wtot_ptr->begin(), wtot_ptr->end(), std::complex<double>(0.0, 0.0));
                }
                std::vector<double> c_buf(static_cast<std::size_t>(n_lm));
                std::vector<double> gam_buf(static_cast<std::size_t>(l_hart + 1));
                std::vector<std::complex<double>> e0(static_cast<std::size_t>(m_max[0] + 1));
                std::vector<std::complex<double>> e1(static_cast<std::size_t>(2 * m_max[1] + 1));
                std::vector<std::complex<double>> e2(static_cast<std::size_t>(2 * m_max[2] + 1));
                double dummy_gx = 0.0, dummy_gy = 0.0, dummy_gz = 0.0;

                for (std::int64_t p = p_beg; p < p_end; ++p) {
                    const auto pu = static_cast<std::size_t>(p);
                    std::array<double, 3> w_frac{0.0, 0.0, 0.0};
                    const auto pt = wrap_pbc_point(structure, B_cell, grid.coords[pu], &w_frac);
                    const double a_p = 0.5 * grid.weights[pu] * delta_rho[pu];

                    double vh_real = 0.0;
                    for (const auto& ra : real_atom_list) {
                        const double dx = pt[0] - ra.pos[0];
                        const double dy = pt[1] - ra.pos[1];
                        const double dz = pt[2] - ra.pos[2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > r_cut_real2) {
                            continue;
                        }
                        const int j = ra.j;
                        const auto ju = static_cast<std::size_t>(j);
                        const double r = std::sqrt(r2);
                        core::real_solid_harmonics_and_grad(dx, dy, dz, l_hart, c_buf.data(),
                                                            nullptr);
                        eval_gaussian_multipole_gamma(l_hart, e_param, r, gam_buf.data());
                        if (cadj_ptr != nullptr) {
                            vh_real += accum_atom_dv_flat<true, false, true>(
                                atom_splines[ju], res.q_lm[ju], l_hart, r, dx, dy, dz, a_p,
                                c_buf.data(), nullptr, gam_buf.data(), nullptr, &(*cadj_ptr)[ju],
                                dummy_gx, dummy_gy, dummy_gz);
                        } else {
                            vh_real += accum_atom_dv_flat<true, false, false>(
                                atom_splines[ju], res.q_lm[ju], l_hart, r, dx, dy, dz, a_p,
                                c_buf.data(), nullptr, gam_buf.data(), nullptr, nullptr, dummy_gx,
                                dummy_gy, dummy_gz);
                        }
                    }

                    fill_phase_tables(w_frac[0], w_frac[1], w_frac[2], m_max, e0, e1, e2);
                    double vh_rec = 0.0;
                    if (wtot_ptr != nullptr) {
                        for (std::size_t gi = 0; gi < n_g; ++gi) {
                            const auto& gt = g_terms[gi];
                            const std::complex<double> ep =
                                e0[static_cast<std::size_t>(gt.m1)] *
                                (e1[static_cast<std::size_t>(gt.m2_off)] *
                                 e2[static_cast<std::size_t>(gt.m3_off)]);
                            vh_rec += 2.0 * (ep.real() * gt.s_re - ep.imag() * gt.s_im);
                            (*wtot_ptr)[gi] += a_p * ep;
                        }
                    } else {
                        for (std::size_t gi = 0; gi < n_g; ++gi) {
                            const auto& gt = g_terms[gi];
                            const std::complex<double> ep =
                                e0[static_cast<std::size_t>(gt.m1)] *
                                (e1[static_cast<std::size_t>(gt.m2_off)] *
                                 e2[static_cast<std::size_t>(gt.m3_off)]);
                            vh_rec += 2.0 * (ep.real() * gt.s_re - ep.imag() * gt.s_im);
                        }
                    }
                    res.delta_vh_grid[pu] = vh_real + vh_rec + v_bg;
                }
            };
            for_chunk_waves(
                "siesta_kokkos_dvh_pbc", n_chunks, wave, pbc_chunk, [&](const std::size_t n_used) {
                    if (!compute_sym_potential) {
                        return;
                    }
                    reduce_flat_adj_chunks(
                        n_atoms, n_lm, n_used,
                        [&](std::size_t c) -> const auto& { return chunk_adjs[c]; }, adj_acc);
                    for (std::size_t c = 0; c < n_used && n_g > 0; ++c) {
                        for (std::size_t gi = 0; gi < n_g; ++gi) {
                            w_tot_all[gi] += chunk_wtot[c][gi];
                        }
                    }
                });
        } // host point loop

        if (compute_sym_potential) {
            if (n_g > 0) {
                for (std::size_t gi = 0; gi < n_g; ++gi) {
                    const auto& gt = g_terms[gi];
                    const std::complex<double> w_tot = w_tot_all[gi];
                    for (int j = 0; j < n_atoms; ++j) {
                        const auto ju = static_cast<std::size_t>(j);
                        const double gr = gt.gx * structure.positions[ju][0] +
                                          gt.gy * structure.positions[ju][1] +
                                          gt.gz * structure.positions[ju][2];
                        const std::complex<double> phase(std::cos(gr), -std::sin(gr));
                        const std::complex<double> w_ph = w_tot * phase;
                        for (int l = 0; l <= l_hart; ++l) {
                            const double pref =
                                4.0 * core::kPi / double_fact[static_cast<std::size_t>(l)];
                            const double re_w_il =
                                2.0 * gt.env * pref * (w_ph * neg_i_pow(l)).real();
                            for (int m = -l; m <= l; ++m) {
                                const auto idx = static_cast<std::size_t>(l * l + (m + l));
                                adj_acc[ju].bar_q_lm[idx] += gt.c_g[idx] * re_w_il;
                            }
                        }
                    }
                }
            }

            double sum_a = 0.0;
            for (std::size_t p = 0; p < n_pts; ++p) {
                sum_a += 0.5 * grid.weights[p] * delta_rho[p];
            }
            const double dq00_bg =
                sum_a * (-(core::kPi / (omega * e_param * e_param)) * std::sqrt(4.0 * core::kPi));
            for (int j = 0; j < n_atoms; ++j) {
                adj_acc[static_cast<std::size_t>(j)].bar_q_lm[0] += dq00_bg;
            }
        }
    }

    res.stage_s[1] = lap();
    if (compute_sym_potential) {
        const std::vector<double> phi_adj_grid =
            compute_phi_adj_from_accum(grid, atom_splines, atom_ylm, l_hart, adj_acc, sym_map);
        res.delta_vh_sym_grid.resize(n_pts);
        for (std::size_t p = 0; p < n_pts; ++p) {
            res.delta_vh_sym_grid[p] = 0.5 * (res.delta_vh_grid[p] + phi_adj_grid[p]);
        }
    }

    res.stage_s[2] = lap();

    double e_hd = 0.0;
    for (std::size_t p = 0; p < n_pts; ++p) {
        e_hd += 0.5 * grid.weights[p] * delta_rho[p] * res.delta_vh_grid[p];
    }
    res.e_hartree_delta_ha = e_hd;
    res.e_electrostatic_total_ha =
        res.e_na_pair_ha + res.e_one_centre_ha + res.e_na_delta_rho_ha + res.e_hartree_delta_ha;
    return res;
}

MultipoleHartreeForceData MultipoleHartreeEngine::evaluate_with_forces(
    const core::Structure& structure, const grid::BeckeGrid& grid,
    const std::vector<double>& rho_tot, const core::SCFConfig& config,
    const std::vector<double>& tau_grad, bool atomic_zora, double eta_override,
    const MultipoleHartreeResult* free_atom_cache, const MultipoleSymmetryMap* sym_map,
    bool free_field_forces) const {
    structure.validate();
    config.validate();
    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    if (rho_tot.size() != n_pts) {
        throw std::invalid_argument(
            "MultipoleHartreeEngine rho_tot size must equal grid.n_points.");
    }
    if (!tau_grad.empty() && tau_grad.size() != n_pts) {
        throw std::invalid_argument("tau_grad size must be empty or grid.n_points.");
    }

    const int n_atoms = structure.n_atoms();
    const int l_hart = config.l_hartree;
    if (l_hart > core::kMaxHarmonicL) {
        throw std::invalid_argument("l_hartree exceeds core::kMaxHarmonicL=10.");
    }

    MultipoleHartreeForceData out;
    out.f_na_pair.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});
    out.f_free_fields.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});
    out.f_hartree_geom.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});
    out.phi_adj_grid.assign(n_pts, 0.0);

    auto& res = out.eval;
    res.delta_vh_grid.assign(n_pts, 0.0);

    const auto& A = structure.cell;
    const double omega = structure.volume();
    const double half_cell_radius = half_cell_radius_of(structure);
    const auto B_cell =
        structure.is_periodic() ? structure.reciprocal_cell() : std::array<double, 9>{};

    // 1. Neutral-atom pair energy, forces, and virial stress
    double max_rc_free = 0.0;
    for (const auto& sp : species_) {
        max_rc_free = std::max(max_rc_free,
                               std::max(sp.free_atom_density.r_cut, sp.free_atom_potential.r_cut));
    }
    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto isp =
            static_cast<std::size_t>(structure.species_indices[static_cast<std::size_t>(ia)]);
        res.e_one_centre_ha += species_[isp].one_centre_self_energy;
    }

    const auto na_shifts = compute_shift_bounds(structure, 2.0 * max_rc_free + 1.0);
    double e_na_pair = 0.0;
    for (int i = 0; i < n_atoms; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const auto isp = static_cast<std::size_t>(structure.species_indices[iu]);
        const auto& ri = structure.positions[iu];
        for (int j = 0; j < n_atoms; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const auto jsp = static_cast<std::size_t>(structure.species_indices[ju]);
            const auto& rj = structure.positions[ju];
            const double rcut_pair = std::max(
                species_[isp].free_atom_density.r_cut + species_[jsp].free_atom_potential.r_cut,
                species_[jsp].free_atom_density.r_cut + species_[isp].free_atom_potential.r_cut);
            for (int n1 = -na_shifts[0]; n1 <= na_shifts[0]; ++n1) {
                for (int n2 = -na_shifts[1]; n2 <= na_shifts[1]; ++n2) {
                    for (int n3 = -na_shifts[2]; n3 <= na_shifts[2]; ++n3) {
                        if (i == j && n1 == 0 && n2 == 0 && n3 == 0) {
                            continue;
                        }
                        const double tx = n1 * A[0] + n2 * A[3] + n3 * A[6];
                        const double ty = n1 * A[1] + n2 * A[4] + n3 * A[7];
                        const double tz = n1 * A[2] + n2 * A[5] + n3 * A[8];
                        const double rx = (rj[0] + tx) - ri[0];
                        const double ry = (rj[1] + ty) - ri[1];
                        const double rz = (rj[2] + tz) - ri[2];
                        const double R = std::sqrt(rx * rx + ry * ry + rz * rz);
                        if (R >= rcut_pair || R < 1.0e-12) {
                            continue;
                        }
                        double du_ij = 0.0;
                        const double u_ij_raw = eval_u_na_pair(isp, jsp, R, &du_ij);
                        double u_sym = u_ij_raw;
                        double du_sym = du_ij;
                        if (isp != jsp) {
                            double du_ji = 0.0;
                            const double u_ji = eval_u_na_pair(jsp, isp, R, &du_ji);
                            u_sym = 0.5 * (u_ij_raw + u_ji);
                            du_sym = 0.5 * (du_ij + du_ji);
                        }
                        e_na_pair += 0.5 * u_sym;
                        const double fac = 0.5 * (du_sym / R);
                        const double gx = fac * rx;
                        const double gy = fac * ry;
                        const double gz = fac * rz;
                        out.f_na_pair[ju][0] -= gx;
                        out.f_na_pair[ju][1] -= gy;
                        out.f_na_pair[ju][2] -= gz;
                        out.f_na_pair[iu][0] += gx;
                        out.f_na_pair[iu][1] += gy;
                        out.f_na_pair[iu][2] += gz;

                        const std::array<double, 3> gvec = {gx, gy, gz};
                        const std::array<double, 3> rvec = {rx, ry, rz};
                        for (int al = 0; al < 3; ++al) {
                            for (int be = 0; be < 3; ++be) {
                                out.raw_stress_na_pair[static_cast<std::size_t>(al + 3 * be)] +=
                                    (gvec[static_cast<std::size_t>(al)] *
                                     rvec[static_cast<std::size_t>(be)]) /
                                    omega;
                            }
                        }
                    }
                }
            }
        }
    }
    res.e_na_pair_ha = e_na_pair;

    // 2. Superpose rho_free and V_free onto grid (reusing cache when provided)
    const std::vector<FreeShiftAtom> free_atom_list = free_atom_images(structure, species_);

    const std::int64_t n_chunks = point_chunk_count(grid.n_points);
    const bool use_free_cache =
        (free_atom_cache != nullptr && free_atom_cache->v_free_grid.size() == n_pts &&
         free_atom_cache->rho_free_grid.size() == n_pts);
    if (use_free_cache && free_atom_cache->v_zora_grid.size() == n_pts) {
        res.v_free_grid = free_atom_cache->v_free_grid;
        res.rho_free_grid = free_atom_cache->rho_free_grid;
        res.v_zora_grid = free_atom_cache->v_zora_grid;
        res.zora_s2_grid = free_atom_cache->zora_s2_grid;
    } else {
        res.v_free_grid.assign(n_pts, 0.0);
        res.rho_free_grid.assign(n_pts, 0.0);
        res.v_zora_grid.assign(n_pts, 0.0);
        res.zora_s2_grid.assign(n_pts, 0.0);
        Kokkos::parallel_for(
            "siesta_kokkos_vfree_grid_fs",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0,
                                                                                        n_chunks),
            [&](const std::int64_t cid) {
                const std::int64_t p_beg = (cid * grid.n_points) / n_chunks;
                const std::int64_t p_end = ((cid + 1) * grid.n_points) / n_chunks;
                for (std::int64_t p = p_beg; p < p_end; ++p) {
                    const auto pu = static_cast<std::size_t>(p);
                    const auto pt = wrap_pbc_point(structure, B_cell, grid.coords[pu]);
                    double rf_sum = 0.0;
                    double vf_sum = 0.0;
                    double vf_s2 = 0.0;
                    double vf_s3 = 0.0;
                    for (const auto& fa : free_atom_list) {
                        const double dx = pt[0] - fa.pos[0];
                        const double dy = pt[1] - fa.pos[1];
                        const double dz = pt[2] - fa.pos[2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 >= fa.r_max2) {
                            continue;
                        }
                        const auto jsp = static_cast<std::size_t>(
                            structure.species_indices[static_cast<std::size_t>(fa.j)]);
                        const auto& sp = species_[jsp];
                        const double r = std::sqrt(r2);
                        if (r < sp.free_atom_density.r_cut) {
                            rf_sum += core::eval_radial_table(sp.free_atom_density, r);
                        }
                        if (r < sp.free_atom_potential.r_cut) {
                            const double va = core::eval_radial_table(sp.free_atom_potential, r);
                            vf_sum += va;
                            vf_s2 += va * va;
                            vf_s3 += va * va * va;
                        }
                    }
                    res.rho_free_grid[pu] = rf_sum;
                    res.v_free_grid[pu] = vf_sum;
                    res.v_zora_grid[pu] = (vf_s2 > 0.0) ? vf_s3 / vf_s2 : 0.0;
                    res.zora_s2_grid[pu] = vf_s2;
                }
            });
        Kokkos::fence();
    }

    std::vector<double> delta_rho(n_pts, 0.0);
    double e_na_dr = 0.0;
    for (std::size_t p = 0; p < n_pts; ++p) {
        delta_rho[p] = rho_tot[p] - res.rho_free_grid[p];
        e_na_dr += grid.weights[p] * res.v_free_grid[p] * delta_rho[p];
    }
    res.e_na_delta_rho_ha = e_na_dr;

    // 3. Project delta_rho_I onto real Y_lm and solve 1D radial Poisson
    const int n_lm = (l_hart + 1) * (l_hart + 1);
    using StageClock = std::chrono::steady_clock;
    auto t_stage = StageClock::now();
    const auto lap = [&t_stage]() {
        const auto now = StageClock::now();
        const double s = std::chrono::duration<double>(now - t_stage).count();
        t_stage = now;
        return s;
    };
    std::vector<FlatAtomSplines> atom_splines;
    std::vector<const std::vector<double>*> atom_ylm;
    build_atom_multipole_splines(grid, delta_rho, l_hart, res.q_lm, atom_splines, atom_ylm,
                                 sym_map);
    res.stage_s[0] = lap();

    // Master spline adjoint storage indexed [atom]
    std::vector<FlatSplineAdjoint> adj_acc = alloc_flat_adj(n_atoms, n_lm, grid);

    // Device backend (multipole_device.cpp): same point loop with pair-geometry forces, virial
    // and owner-resolved reciprocal sums; the reciprocal force/stress G loop stays on the host.
    const bool on_device = hartree_on_device(config);
    detail::DevicePointProblem dprob;
    dprob.coords = &grid.coords;
    dprob.weights = &grid.weights;
    dprob.delta_rho = &delta_rho;
    dprob.splines = &atom_splines;
    dprob.q_lm = &res.q_lm;
    dprob.l_hart = l_hart;
    dprob.adjoint = true;
    dprob.owner = &grid.atom_of_point;
    dprob.atom_pos = structure.positions;
    dprob.omega = omega;
    const auto add_device_forces = [&](const detail::DeviceForceOut& dfo) {
        for (int ia = 0; ia < n_atoms; ++ia) {
            const auto iu = static_cast<std::size_t>(ia);
            for (std::size_t c = 0; c < 3; ++c) {
                out.f_hartree_geom[iu][c] += dfo.f[iu][c];
            }
        }
        for (std::size_t k = 0; k < 9; ++k) {
            out.raw_stress_hartree_geom[k] += dfo.raw_stress[k];
        }
    };

    // 4. Evaluate delta_vh_grid, Term B geometry forces/virials, and Step 4 adjoint
    if (!structure.is_periodic() && on_device) {
        for (int j = 0; j < n_atoms; ++j) {
            dprob.img_atom.push_back(j);
            dprob.img_pos.push_back(structure.positions[static_cast<std::size_t>(j)]);
        }
        dprob.r_cut2 = std::numeric_limits<double>::infinity();
        detail::DeviceForceOut dfo;
        res.device_s = detail::dvh_points_device(dprob, res.delta_vh_grid, &adj_acc, nullptr, &dfo);
        add_device_forces(dfo);
    } else if (!structure.is_periodic()) {
        struct ChunkMol {
            std::vector<std::array<double, 3>> f;
            std::array<double, 9> raw_stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            std::vector<FlatSplineAdjoint> adj;
        };
        const std::int64_t wave = chunk_wave_size(n_chunks, flat_adj_bytes(n_atoms, n_lm, grid) +
                                                                static_cast<std::size_t>(n_atoms) *
                                                                    sizeof(std::array<double, 3>));
        std::vector<ChunkMol> chunks(static_cast<std::size_t>(wave));
        for (auto& ch : chunks) {
            ch.f.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});
            ch.adj = alloc_flat_adj(n_atoms, n_lm, grid);
        }

        const auto mol_fs_chunk = [&](const std::int64_t cid, const std::size_t slot) {
            auto& ch = chunks[slot];
            std::fill(ch.f.begin(), ch.f.end(), std::array<double, 3>{0.0, 0.0, 0.0});
            ch.raw_stress.fill(0.0);
            zero_flat_adj(ch.adj);
            const std::int64_t p_beg = (cid * grid.n_points) / n_chunks;
            const std::int64_t p_end = ((cid + 1) * grid.n_points) / n_chunks;
            std::vector<double> c_buf(static_cast<std::size_t>(n_lm));
            std::vector<double> dc_buf(static_cast<std::size_t>(3 * n_lm));

            for (std::int64_t p = p_beg; p < p_end; ++p) {
                const auto pu = static_cast<std::size_t>(p);
                const auto& pt = grid.coords[pu];
                const int ia_owner = grid.atom_of_point[pu];
                const auto ia_ownu = static_cast<std::size_t>(ia_owner);
                const double a_p = 0.5 * grid.weights[pu] * delta_rho[pu];
                double vh = 0.0;

                for (int j = 0; j < n_atoms; ++j) {
                    const auto ju = static_cast<std::size_t>(j);
                    const double dx = pt[0] - structure.positions[ju][0];
                    const double dy = pt[1] - structure.positions[ju][1];
                    const double dz = pt[2] - structure.positions[ju][2];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    const double r = std::sqrt(r2);
                    const bool active_geom = (j != ia_owner) && (r > 1.0e-12);
                    core::real_solid_harmonics_and_grad(dx, dy, dz, l_hart, c_buf.data(),
                                                        active_geom ? dc_buf.data() : nullptr);

                    double grad_dx = 0.0, grad_dy = 0.0, grad_dz = 0.0;
                    if (active_geom) {
                        vh += accum_atom_dv_flat<false, true, true>(
                            atom_splines[ju], res.q_lm[ju], l_hart, r, dx, dy, dz, a_p,
                            c_buf.data(), dc_buf.data(), nullptr, nullptr, &ch.adj[ju], grad_dx,
                            grad_dy, grad_dz);

                        const double gx = a_p * grad_dx;
                        const double gy = a_p * grad_dy;
                        const double gz = a_p * grad_dz;
                        ch.f[ia_ownu][0] -= gx;
                        ch.f[ia_ownu][1] -= gy;
                        ch.f[ia_ownu][2] -= gz;
                        ch.f[ju][0] += gx;
                        ch.f[ju][1] += gy;
                        ch.f[ju][2] += gz;

                        const double vx =
                            structure.positions[ia_ownu][0] - structure.positions[ju][0];
                        const double vy =
                            structure.positions[ia_ownu][1] - structure.positions[ju][1];
                        const double vz =
                            structure.positions[ia_ownu][2] - structure.positions[ju][2];
                        const double gvec[3] = {gx, gy, gz};
                        const double vvec[3] = {vx, vy, vz};
                        for (int al = 0; al < 3; ++al) {
                            for (int be = 0; be < 3; ++be) {
                                ch.raw_stress[static_cast<std::size_t>(al + 3 * be)] +=
                                    (gvec[al] * vvec[be]) / omega;
                            }
                        }
                    } else {
                        vh += accum_atom_dv_flat<false, false, true>(
                            atom_splines[ju], res.q_lm[ju], l_hart, r, dx, dy, dz, a_p,
                            c_buf.data(), nullptr, nullptr, nullptr, &ch.adj[ju], grad_dx, grad_dy,
                            grad_dz);
                    }
                }
                res.delta_vh_grid[pu] = vh;
            }
        };
        for_chunk_waves("siesta_kokkos_dvh_mol_fs", n_chunks, wave, mol_fs_chunk,
                        [&](const std::size_t n_used) {
                            for (std::size_t c = 0; c < n_used; ++c) {
                                const auto& ch = chunks[c];
                                for (int ia = 0; ia < n_atoms; ++ia) {
                                    const auto iu = static_cast<std::size_t>(ia);
                                    out.f_hartree_geom[iu][0] += ch.f[iu][0];
                                    out.f_hartree_geom[iu][1] += ch.f[iu][1];
                                    out.f_hartree_geom[iu][2] += ch.f[iu][2];
                                }
                                for (std::size_t k = 0; k < 9; ++k) {
                                    out.raw_stress_hartree_geom[k] += ch.raw_stress[k];
                                }
                            }
                            reduce_flat_adj_chunks(
                                n_atoms, n_lm, n_used,
                                [&](std::size_t c) -> const auto& { return chunks[c].adj; },
                                adj_acc);
                        });
    } else {
        const double e_param = choose_ewald_eta(structure, eta_override);
        double r_rho_active = 0.0;
        for (int j = 0; j < n_atoms; ++j) {
            r_rho_active =
                std::max(r_rho_active, atom_splines[static_cast<std::size_t>(j)].r_active);
        }
        const double r_cut_real = std::max(7.2 / e_param, r_rho_active + 0.5);
        const double r_cut_real2 = r_cut_real * r_cut_real;
        const double real_bound = r_cut_real + half_cell_radius + 0.5;
        const double real_bound2 = real_bound * real_bound;
        const auto real_shifts = enumerate_shift_list(structure, real_bound);

        struct RealShiftAtom {
            int j;
            std::array<double, 3> pos;
        };
        std::vector<RealShiftAtom> real_atom_list;
        for (const auto& sh : real_shifts) {
            const double tx = sh[0] * A[0] + sh[1] * A[3] + sh[2] * A[6];
            const double ty = sh[0] * A[1] + sh[1] * A[4] + sh[2] * A[7];
            const double tz = sh[0] * A[2] + sh[1] * A[5] + sh[2] * A[8];
            for (int j = 0; j < n_atoms; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                const std::array<double, 3> p_sh{structure.positions[ju][0] + tx,
                                                 structure.positions[ju][1] + ty,
                                                 structure.positions[ju][2] + tz};
                const double n2 = p_sh[0] * p_sh[0] + p_sh[1] * p_sh[1] + p_sh[2] * p_sh[2];
                if (n2 <= real_bound2) {
                    real_atom_list.push_back({j, p_sh});
                }
            }
        }

        const double g_cut = 2.0 * e_param * 7.5;
        const double g_cut2 = g_cut * g_cut;
        const auto& B = B_cell;
        std::array<int, 3> m_max{0, 0, 0};
        for (int alpha = 0; alpha < 3; ++alpha) {
            const double ax = A[static_cast<std::size_t>(3 * alpha + 0)];
            const double ay = A[static_cast<std::size_t>(3 * alpha + 1)];
            const double az = A[static_cast<std::size_t>(3 * alpha + 2)];
            const double a_norm = std::sqrt(ax * ax + ay * ay + az * az);
            m_max[static_cast<std::size_t>(alpha)] =
                static_cast<int>(std::ceil(g_cut * a_norm / (2.0 * core::kPi))) + 1;
        }

        struct GTermFS {
            int m1, m2_off, m3_off;
            double gx, gy, gz, g2, env, s_re, s_im;
            std::vector<double> c_g;
            std::vector<double> dc_g;
        };
        std::vector<GTermFS> g_terms;
        std::vector<double> double_fact(static_cast<std::size_t>(l_hart + 1), 1.0);
        for (int l = 1; l <= l_hart; ++l) {
            double_fact[static_cast<std::size_t>(l)] =
                double_fact[static_cast<std::size_t>(l - 1)] * static_cast<double>(2 * l + 1);
        }
        const double inv_4eta2 = 1.0 / (4.0 * e_param * e_param);
        const double four_pi_omega = 4.0 * core::kPi / omega;

        for (int m1 = 0; m1 <= m_max[0]; ++m1) {
            const int m2_start = (m1 == 0) ? 0 : -m_max[1];
            for (int m2 = m2_start; m2 <= m_max[1]; ++m2) {
                const int m3_start = (m1 == 0 && m2 == 0) ? 1 : -m_max[2];
                for (int m3 = m3_start; m3 <= m_max[2]; ++m3) {
                    const double gx = m1 * B[0] + m2 * B[3] + m3 * B[6];
                    const double gy = m1 * B[1] + m2 * B[4] + m3 * B[7];
                    const double gz = m1 * B[2] + m2 * B[5] + m3 * B[8];
                    const double g2 = gx * gx + gy * gy + gz * gz;
                    if (g2 > g_cut2) {
                        continue;
                    }
                    std::vector<double> c_g(static_cast<std::size_t>(n_lm));
                    std::vector<double> dc_g(static_cast<std::size_t>(3 * n_lm));
                    core::real_solid_harmonics_and_grad(gx, gy, gz, l_hart, c_g.data(),
                                                        dc_g.data());
                    const double env = four_pi_omega * std::exp(-g2 * inv_4eta2) / g2;

                    std::complex<double> s_tot(0.0, 0.0);
                    for (int j = 0; j < n_atoms; ++j) {
                        const auto ju = static_cast<std::size_t>(j);
                        std::complex<double> m_atom(0.0, 0.0);
                        for (int l = 0; l <= l_hart; ++l) {
                            const double pref =
                                4.0 * core::kPi / double_fact[static_cast<std::size_t>(l)];
                            double sum_m = 0.0;
                            for (int m = -l; m <= l; ++m) {
                                const auto idx = static_cast<std::size_t>(l * l + (m + l));
                                sum_m += res.q_lm[ju][idx] * c_g[idx];
                            }
                            m_atom += neg_i_pow(l) * (pref * sum_m);
                        }
                        const double gr = gx * structure.positions[ju][0] +
                                          gy * structure.positions[ju][1] +
                                          gz * structure.positions[ju][2];
                        const std::complex<double> phase(std::cos(gr), -std::sin(gr));
                        s_tot += phase * m_atom;
                    }
                    g_terms.push_back({m1, m2 + m_max[1], m3 + m_max[2], gx, gy, gz, g2, env,
                                       env * s_tot.real(), env * s_tot.imag(), std::move(c_g),
                                       std::move(dc_g)});
                }
            }
        }

        double q_tot_00 = 0.0;
        for (int j = 0; j < n_atoms; ++j) {
            q_tot_00 += std::sqrt(4.0 * core::kPi) * res.q_lm[static_cast<std::size_t>(j)][0];
        }
        const double v_bg = -(core::kPi / (omega * e_param * e_param)) * q_tot_00;

        const std::size_t n_g = g_terms.size();
        const auto nat_u = static_cast<std::size_t>(n_atoms);
        const std::int64_t n_pbc_chunks = point_chunk_count(grid.n_points);
        // Fused reciprocal sums: n_g * (n_atoms + 3) per chunk, held per wave (R-E1). Every point
        // adds to n_g entries strided by n_atoms, so a buffer beyond the caches makes the point
        // loop memory bound: Si-64 force points (n_g 14443, 15.5 MB per chunk) took about 19 s
        // fused against 12 s unfused (20 cores). 4 MiB per chunk is the old 128 MiB / 32 chunks.
        const std::size_t rec_bytes = n_g * (nat_u + 3) * sizeof(std::complex<double>);
        const bool fuse_rec = (n_g > 0 && (on_device || rec_bytes <= 4ULL * 1024ULL * 1024ULL));
        std::vector<std::complex<double>> w_atom_all;
        std::vector<std::complex<double>> u_beta_all;
        if (fuse_rec) {
            w_atom_all.assign(n_g * nat_u, std::complex<double>(0.0, 0.0));
            u_beta_all.assign(n_g * 3, std::complex<double>(0.0, 0.0));
        }
        if (on_device) {
            for (const auto& ra : real_atom_list) {
                dprob.img_atom.push_back(ra.j);
                dprob.img_pos.push_back(ra.pos);
            }
            dprob.r_cut2 = r_cut_real2;
            dprob.periodic = true;
            dprob.eta = e_param;
            dprob.cell = A;
            dprob.rec_cell = B_cell;
            dprob.m_max = m_max;
            dprob.g_m.reserve(3 * n_g);
            dprob.g_s.reserve(2 * n_g);
            for (const auto& gt : g_terms) {
                dprob.g_m.insert(dprob.g_m.end(), {gt.m1, gt.m2_off, gt.m3_off});
                dprob.g_s.insert(dprob.g_s.end(), {gt.s_re, gt.s_im});
            }
            dprob.v_bg = v_bg;
            detail::DeviceForceOut dfo;
            res.device_s =
                detail::dvh_points_device(dprob, res.delta_vh_grid, &adj_acc, nullptr, &dfo);
            add_device_forces(dfo);
            for (std::size_t gi = 0; gi < n_g; ++gi) {
                for (std::size_t a = 0; a < nat_u; ++a) {
                    const std::size_t k = gi * nat_u + a;
                    w_atom_all[k] = {dfo.w_atom[2 * k], dfo.w_atom[2 * k + 1]};
                }
                for (std::size_t c = 0; c < 3; ++c) {
                    const std::size_t k = gi * 3 + c;
                    u_beta_all[k] = {dfo.u_beta[2 * k], dfo.u_beta[2 * k + 1]};
                }
            }
        } else {

            // Forward delta_vh_grid + real-space forces/stress/adjoint (+ optional fused rec accum)
            struct ChunkPbcReal {
                std::vector<std::array<double, 3>> f;
                std::array<double, 9> raw_stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                std::vector<FlatSplineAdjoint> adj;
                std::vector<std::complex<double>> w_atom; // n_g * n_atoms
                std::vector<std::complex<double>> u_beta; // n_g * 3
            };
            const std::int64_t wave =
                chunk_wave_size(n_pbc_chunks, flat_adj_bytes(n_atoms, n_lm, grid) +
                                                  nat_u * sizeof(std::array<double, 3>) +
                                                  (fuse_rec ? rec_bytes : 0));
            std::vector<ChunkPbcReal> rchunks(static_cast<std::size_t>(wave));
            for (auto& ch : rchunks) {
                ch.f.assign(nat_u, {0.0, 0.0, 0.0});
                ch.adj = alloc_flat_adj(n_atoms, n_lm, grid);
                if (fuse_rec) {
                    ch.w_atom.assign(n_g * nat_u, std::complex<double>(0.0, 0.0));
                    ch.u_beta.assign(n_g * 3, std::complex<double>(0.0, 0.0));
                }
            }

            const auto pbc_fs_chunk = [&](const std::int64_t cid, const std::size_t slot) {
                auto& ch = rchunks[slot];
                std::fill(ch.f.begin(), ch.f.end(), std::array<double, 3>{0.0, 0.0, 0.0});
                ch.raw_stress.fill(0.0);
                zero_flat_adj(ch.adj);
                std::fill(ch.w_atom.begin(), ch.w_atom.end(), std::complex<double>(0.0, 0.0));
                std::fill(ch.u_beta.begin(), ch.u_beta.end(), std::complex<double>(0.0, 0.0));
                const std::int64_t p_beg = (cid * grid.n_points) / n_pbc_chunks;
                const std::int64_t p_end = ((cid + 1) * grid.n_points) / n_pbc_chunks;
                std::vector<double> c_buf(static_cast<std::size_t>(n_lm));
                std::vector<double> dc_buf(static_cast<std::size_t>(3 * n_lm));
                std::vector<double> gam_buf(static_cast<std::size_t>(l_hart + 1));
                std::vector<double> dhl_over_r(static_cast<std::size_t>(l_hart + 1));
                std::vector<std::complex<double>> e0(static_cast<std::size_t>(m_max[0] + 1));
                std::vector<std::complex<double>> e1(static_cast<std::size_t>(2 * m_max[1] + 1));
                std::vector<std::complex<double>> e2(static_cast<std::size_t>(2 * m_max[2] + 1));

                for (std::int64_t p = p_beg; p < p_end; ++p) {
                    const auto pu = static_cast<std::size_t>(p);
                    const auto& pt_raw = grid.coords[pu];
                    std::array<double, 3> w_frac{0.0, 0.0, 0.0};
                    const auto pt = wrap_pbc_point(structure, B_cell, pt_raw, &w_frac);
                    const int ia_owner = grid.atom_of_point[pu];
                    const auto ia_ownu = static_cast<std::size_t>(ia_owner);
                    const double ux_p = pt_raw[0] - structure.positions[ia_ownu][0];
                    const double uy_p = pt_raw[1] - structure.positions[ia_ownu][1];
                    const double uz_p = pt_raw[2] - structure.positions[ia_ownu][2];
                    const double a_p = 0.5 * grid.weights[pu] * delta_rho[pu];

                    double vh_real = 0.0;
                    for (const auto& ra : real_atom_list) {
                        const double dx = pt[0] - ra.pos[0];
                        const double dy = pt[1] - ra.pos[1];
                        const double dz = pt[2] - ra.pos[2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > r_cut_real2) {
                            continue;
                        }
                        const int j = ra.j;
                        const auto ju = static_cast<std::size_t>(j);
                        const double vx = dx - ux_p;
                        const double vy = dy - uy_p;
                        const double vz = dz - uz_p;
                        const bool is_self =
                            (j == ia_owner) && ((vx * vx + vy * vy + vz * vz) < 1.0e-24);
                        const double r = std::sqrt(r2);
                        const bool active_geom = (!is_self) && (r > 1.0e-12);

                        core::real_solid_harmonics_and_grad(dx, dy, dz, l_hart, c_buf.data(),
                                                            active_geom ? dc_buf.data() : nullptr);
                        if (active_geom) {
                            eval_gaussian_multipole_gamma_and_deriv(
                                l_hart, e_param, r, gam_buf.data(), dhl_over_r.data());
                        } else {
                            eval_gaussian_multipole_gamma(l_hart, e_param, r, gam_buf.data());
                        }

                        double grad_dx = 0.0, grad_dy = 0.0, grad_dz = 0.0;
                        if (active_geom) {
                            vh_real += accum_atom_dv_flat<true, true, true>(
                                atom_splines[ju], res.q_lm[ju], l_hart, r, dx, dy, dz, a_p,
                                c_buf.data(), dc_buf.data(), gam_buf.data(), dhl_over_r.data(),
                                &ch.adj[ju], grad_dx, grad_dy, grad_dz);

                            const double gx = a_p * grad_dx;
                            const double gy = a_p * grad_dy;
                            const double gz = a_p * grad_dz;
                            ch.f[ia_ownu][0] -= gx;
                            ch.f[ia_ownu][1] -= gy;
                            ch.f[ia_ownu][2] -= gz;
                            ch.f[ju][0] += gx;
                            ch.f[ju][1] += gy;
                            ch.f[ju][2] += gz;
                            const double gvec[3] = {gx, gy, gz};
                            const double vvec[3] = {vx, vy, vz};
                            for (int al = 0; al < 3; ++al) {
                                for (int be = 0; be < 3; ++be) {
                                    ch.raw_stress[static_cast<std::size_t>(al + 3 * be)] +=
                                        (gvec[al] * vvec[be]) / omega;
                                }
                            }
                        } else {
                            vh_real += accum_atom_dv_flat<true, false, true>(
                                atom_splines[ju], res.q_lm[ju], l_hart, r, dx, dy, dz, a_p,
                                c_buf.data(), nullptr, gam_buf.data(), nullptr, &ch.adj[ju],
                                grad_dx, grad_dy, grad_dz);
                        }
                    }

                    fill_phase_tables(w_frac[0], w_frac[1], w_frac[2], m_max, e0, e1, e2);
                    double vh_rec = 0.0;
                    if (fuse_rec) {
                        for (std::size_t gi = 0; gi < n_g; ++gi) {
                            const auto& gt = g_terms[gi];
                            const std::complex<double> ep =
                                e0[static_cast<std::size_t>(gt.m1)] *
                                (e1[static_cast<std::size_t>(gt.m2_off)] *
                                 e2[static_cast<std::size_t>(gt.m3_off)]);
                            vh_rec += 2.0 * (ep.real() * gt.s_re - ep.imag() * gt.s_im);
                            const std::complex<double> e_p = a_p * ep;
                            ch.w_atom[gi * nat_u + ia_ownu] += e_p;
                            ch.u_beta[gi * 3 + 0] += e_p * ux_p;
                            ch.u_beta[gi * 3 + 1] += e_p * uy_p;
                            ch.u_beta[gi * 3 + 2] += e_p * uz_p;
                        }
                    } else {
                        for (std::size_t gi = 0; gi < n_g; ++gi) {
                            const auto& gt = g_terms[gi];
                            const std::complex<double> ep =
                                e0[static_cast<std::size_t>(gt.m1)] *
                                (e1[static_cast<std::size_t>(gt.m2_off)] *
                                 e2[static_cast<std::size_t>(gt.m3_off)]);
                            vh_rec += 2.0 * (ep.real() * gt.s_re - ep.imag() * gt.s_im);
                        }
                    }
                    res.delta_vh_grid[pu] = vh_real + vh_rec + v_bg;
                }
            };
            for_chunk_waves(
                "siesta_kokkos_dvh_pbc_fs", n_pbc_chunks, wave, pbc_fs_chunk,
                [&](const std::size_t n_used) {
                    for (std::size_t c = 0; c < n_used; ++c) {
                        const auto& ch = rchunks[c];
                        for (int ia = 0; ia < n_atoms; ++ia) {
                            const auto iu = static_cast<std::size_t>(ia);
                            out.f_hartree_geom[iu][0] += ch.f[iu][0];
                            out.f_hartree_geom[iu][1] += ch.f[iu][1];
                            out.f_hartree_geom[iu][2] += ch.f[iu][2];
                        }
                        for (std::size_t k = 0; k < 9; ++k) {
                            out.raw_stress_hartree_geom[k] += ch.raw_stress[k];
                        }
                        for (std::size_t i = 0; i < u_beta_all.size(); ++i) {
                            u_beta_all[i] += ch.u_beta[i];
                        }
                    }
                    reduce_flat_adj_chunks(
                        n_atoms, n_lm, n_used,
                        [&](std::size_t c) -> const auto& { return rchunks[c].adj; }, adj_acc);
                    if (fuse_rec) {
                        // Chunks in order per entry, parallel over the G vectors.
                        Kokkos::parallel_for("siesta_kokkos_reduce_chunk_watom",
                                             Kokkos::RangePolicy<core::HostExecSpace>(0, n_g),
                                             [&](const std::size_t gi) {
                                                 for (std::size_t c = 0; c < n_used; ++c) {
                                                     const auto* src =
                                                         rchunks[c].w_atom.data() + gi * nat_u;
                                                     auto* dst = w_atom_all.data() + gi * nat_u;
                                                     for (std::size_t a = 0; a < nat_u; ++a) {
                                                         dst[a] += src[a];
                                                     }
                                                 }
                                             });
                        Kokkos::fence();
                    }
                });
        } // host point loop

        // Reciprocal-space Term B forces, strain virials, and q_lm adjoint (half-space x 2)
        if (n_g > 0) {
            // At most 256 G chunks (was 64, R-E1); each holds n_atoms * (n_lm + 3) doubles.
            const std::size_t n_gchunks = std::min<std::size_t>(n_g, 256);
            struct ChunkG {
                std::vector<std::array<double, 3>> f;
                std::array<double, 9> raw_stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                std::vector<std::vector<double>> bar_q;
            };
            std::vector<ChunkG> gchunks(n_gchunks);
            for (auto& gch : gchunks) {
                gch.f.assign(nat_u, {0.0, 0.0, 0.0});
                gch.bar_q.assign(nat_u, std::vector<double>(static_cast<std::size_t>(n_lm), 0.0));
            }

            Kokkos::parallel_for(
                "siesta_kokkos_ewald_rec_fs",
                Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
                    0, n_gchunks),
                [&](const std::size_t gcid) {
                    auto& gch = gchunks[gcid];
                    const std::size_t g_beg = (gcid * n_g) / n_gchunks;
                    const std::size_t g_end = ((gcid + 1) * n_g) / n_gchunks;
                    std::vector<std::complex<double>> w_atom_local;
                    if (!fuse_rec) {
                        w_atom_local.resize(nat_u);
                    }

                    for (std::size_t gi = g_beg; gi < g_end; ++gi) {
                        const auto& gt = g_terms[gi];
                        const std::complex<double>* w_atom_ptr = nullptr;
                        std::array<std::complex<double>, 3> u_beta{};
                        if (fuse_rec) {
                            w_atom_ptr = &w_atom_all[gi * nat_u];
                            u_beta[0] = u_beta_all[gi * 3 + 0];
                            u_beta[1] = u_beta_all[gi * 3 + 1];
                            u_beta[2] = u_beta_all[gi * 3 + 2];
                        } else {
                            std::fill(w_atom_local.begin(), w_atom_local.end(),
                                      std::complex<double>(0.0, 0.0));
                            for (std::size_t p = 0; p < n_pts; ++p) {
                                const auto& pt_raw = grid.coords[p];
                                const int ia_own = grid.atom_of_point[p];
                                const auto ia_ownu = static_cast<std::size_t>(ia_own);
                                const double a_p = 0.5 * grid.weights[p] * delta_rho[p];
                                const double gr =
                                    gt.gx * pt_raw[0] + gt.gy * pt_raw[1] + gt.gz * pt_raw[2];
                                const std::complex<double> e_p(a_p * std::cos(gr),
                                                               a_p * std::sin(gr));
                                w_atom_local[ia_ownu] += e_p;
                                u_beta[0] += e_p * (pt_raw[0] - structure.positions[ia_ownu][0]);
                                u_beta[1] += e_p * (pt_raw[1] - structure.positions[ia_ownu][1]);
                                u_beta[2] += e_p * (pt_raw[2] - structure.positions[ia_ownu][2]);
                            }
                            w_atom_ptr = w_atom_local.data();
                        }

                        std::complex<double> w_tot(0.0, 0.0);
                        for (int ia = 0; ia < n_atoms; ++ia) {
                            w_tot += w_atom_ptr[static_cast<std::size_t>(ia)];
                        }
                        const std::complex<double> z_g(gt.s_re, gt.s_im);
                        const std::complex<double> i_unit(0.0, 1.0);
                        for (int ia = 0; ia < n_atoms; ++ia) {
                            const auto iu = static_cast<std::size_t>(ia);
                            const double fi = 2.0 * (i_unit * w_atom_ptr[iu] * z_g).real();
                            gch.f[iu][0] -= fi * gt.gx;
                            gch.f[iu][1] -= fi * gt.gy;
                            gch.f[iu][2] -= fi * gt.gz;
                        }

                        const double e_g = (w_tot * z_g).real();
                        const double g_coef = 2.0 * (1.0 / gt.g2 + inv_4eta2);
                        const double gvec[3] = {gt.gx, gt.gy, gt.gz};
                        for (int al = 0; al < 3; ++al) {
                            for (int be = 0; be < 3; ++be) {
                                const double delta = (al == be) ? -1.0 : 0.0;
                                const double d_u = (-i_unit * gvec[al] *
                                                    u_beta[static_cast<std::size_t>(be)] * z_g)
                                                       .real();
                                const double d_env = e_g * (delta + g_coef * gvec[al] * gvec[be]);
                                gch.raw_stress[static_cast<std::size_t>(al + 3 * be)] +=
                                    2.0 * (d_u + d_env) / omega;
                            }
                        }

                        std::array<std::complex<double>, 3> d_tot{};
                        for (int j = 0; j < n_atoms; ++j) {
                            const auto ju = static_cast<std::size_t>(j);
                            const double gr = gt.gx * structure.positions[ju][0] +
                                              gt.gy * structure.positions[ju][1] +
                                              gt.gz * structure.positions[ju][2];
                            const std::complex<double> phase(std::cos(gr), -std::sin(gr));
                            const std::complex<double> w_ph = w_tot * phase;
                            std::complex<double> m_atom(0.0, 0.0);
                            std::array<std::complex<double>, 3> dm_atom{};

                            for (int l = 0; l <= l_hart; ++l) {
                                const std::complex<double> il = neg_i_pow(l);
                                const double pref =
                                    4.0 * core::kPi / double_fact[static_cast<std::size_t>(l)];
                                const double re_w_il = 2.0 * gt.env * pref * (w_ph * il).real();
                                double sum_m = 0.0;
                                double dsum[3] = {0.0, 0.0, 0.0};
                                for (int m = -l; m <= l; ++m) {
                                    const auto idx = static_cast<std::size_t>(l * l + (m + l));
                                    const double qval = res.q_lm[ju][idx];
                                    sum_m += qval * gt.c_g[idx];
                                    dsum[0] += qval * gt.dc_g[3 * idx + 0];
                                    dsum[1] += qval * gt.dc_g[3 * idx + 1];
                                    dsum[2] += qval * gt.dc_g[3 * idx + 2];
                                    gch.bar_q[ju][idx] += gt.c_g[idx] * re_w_il;
                                }
                                m_atom += il * (pref * sum_m);
                                dm_atom[0] += il * (pref * dsum[0]);
                                dm_atom[1] += il * (pref * dsum[1]);
                                dm_atom[2] += il * (pref * dsum[2]);
                            }

                            const double fj = 2.0 * gt.env * (-i_unit * w_ph * m_atom).real();
                            gch.f[ju][0] -= fj * gt.gx;
                            gch.f[ju][1] -= fj * gt.gy;
                            gch.f[ju][2] -= fj * gt.gz;
                            d_tot[0] += phase * dm_atom[0];
                            d_tot[1] += phase * dm_atom[1];
                            d_tot[2] += phase * dm_atom[2];
                        }

                        for (int al = 0; al < 3; ++al) {
                            for (int be = 0; be < 3; ++be) {
                                const double d_clm = gt.env * (w_tot * (-gvec[al]) *
                                                               d_tot[static_cast<std::size_t>(be)])
                                                                  .real();
                                gch.raw_stress[static_cast<std::size_t>(al + 3 * be)] +=
                                    2.0 * d_clm / omega;
                            }
                        }
                    }
                });
            Kokkos::fence();

            for (const auto& gch : gchunks) {
                for (int ia = 0; ia < n_atoms; ++ia) {
                    const auto iu = static_cast<std::size_t>(ia);
                    out.f_hartree_geom[iu][0] += gch.f[iu][0];
                    out.f_hartree_geom[iu][1] += gch.f[iu][1];
                    out.f_hartree_geom[iu][2] += gch.f[iu][2];
                    for (int lm = 0; lm < n_lm; ++lm) {
                        adj_acc[iu].bar_q_lm[static_cast<std::size_t>(lm)] +=
                            gch.bar_q[iu][static_cast<std::size_t>(lm)];
                    }
                }
                for (std::size_t k = 0; k < 9; ++k) {
                    out.raw_stress_hartree_geom[k] += gch.raw_stress[k];
                }
            }
        }

        // G=0 neutralizing background strain and q_00 adjoint
        double sum_a = 0.0;
        for (std::size_t p = 0; p < n_pts; ++p) {
            sum_a += 0.5 * grid.weights[p] * delta_rho[p];
        }
        const double e_bg = sum_a * v_bg;
        const double s_bg = -e_bg / omega;
        out.raw_stress_hartree_geom[0] += s_bg;
        out.raw_stress_hartree_geom[4] += s_bg;
        out.raw_stress_hartree_geom[8] += s_bg;
        const double dq00_bg =
            sum_a * (-(core::kPi / (omega * e_param * e_param)) * std::sqrt(4.0 * core::kPi));
        for (int j = 0; j < n_atoms; ++j) {
            adj_acc[static_cast<std::size_t>(j)].bar_q_lm[0] += dq00_bg;
        }
    }

    double e_hd = 0.0;
    for (std::size_t p = 0; p < n_pts; ++p) {
        e_hd += 0.5 * grid.weights[p] * delta_rho[p] * res.delta_vh_grid[p];
    }
    res.e_hartree_delta_ha = e_hd;
    res.e_electrostatic_total_ha =
        res.e_na_pair_ha + res.e_one_centre_ha + res.e_na_delta_rho_ha + res.e_hartree_delta_ha;

    res.stage_s[1] = lap();
    // 5. Reverse-mode Step 3 adjoint -> phi_adj_grid & delta_vh_sym_grid
    out.phi_adj_grid =
        compute_phi_adj_from_accum(grid, atom_splines, atom_ylm, l_hart, adj_acc, sym_map);
    res.delta_vh_sym_grid.resize(n_pts);
    for (std::size_t p = 0; p < n_pts; ++p) {
        res.delta_vh_sym_grid[p] = 0.5 * (res.delta_vh_grid[p] + out.phi_adj_grid[p]);
    }

    res.stage_s[2] = lap();
    if (free_field_forces) {
        add_free_field_forces(structure, grid, rho_tot, tau_grad, atomic_zora, out);
    }
    return out;
}

void MultipoleHartreeEngine::add_free_field_forces(const core::Structure& structure,
                                                   const grid::BeckeGrid& grid,
                                                   const std::vector<double>& rho_tot,
                                                   const std::vector<double>& tau_grad,
                                                   bool atomic_zora,
                                                   MultipoleHartreeForceData& out) const {
    const auto t_start = std::chrono::steady_clock::now();
    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    const int n_atoms = structure.n_atoms();
    const auto& res = out.eval;
    if (rho_tot.size() != n_pts || res.delta_vh_grid.size() != n_pts ||
        out.phi_adj_grid.size() != n_pts || res.v_zora_grid.size() != n_pts) {
        throw std::invalid_argument(
            "add_free_field_forces needs rho_tot and an evaluate_with_forces result on grid.");
    }
    if (!tau_grad.empty() && tau_grad.size() != n_pts) {
        throw std::invalid_argument("tau_grad size must be empty or grid.n_points.");
    }
    const double omega = structure.volume();
    const auto B_cell =
        structure.is_periodic() ? structure.reciprocal_cell() : std::array<double, 9>{};
    const std::vector<FreeShiftAtom> free_atom_list = free_atom_images(structure, species_);
    const std::int64_t n_chunks = point_chunk_count(grid.n_points);
    std::vector<double> delta_rho(n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        delta_rho[p] = rho_tot[p] - res.rho_free_grid[p];
    }
    out.f_free_fields.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});
    out.raw_stress_free_fields.fill(0.0);

    // 6. Rigid-grid V_free and rho_free motion forces and virials
    const double two_c2 = 2.0 * core::kSpeedOfLightAu * core::kSpeedOfLightAu;
    const double c2 = core::kSpeedOfLightAu * core::kSpeedOfLightAu;
    // alpha_v multiplies dV_a/dR (electrostatics); alpha_z multiplies dV^Z/dV_a dV_a/dR (ZORA,
    // V^Z = S3/S2 with dV^Z/dV_a = (3 V_a^2 - 2 V_a V^Z) / S2).
    std::vector<double> alpha_v(n_pts, 0.0);
    std::vector<double> alpha_z(n_pts, 0.0);
    std::vector<double> alpha_rho(n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        const double v_h_sym = 0.5 * (res.delta_vh_grid[p] + out.phi_adj_grid[p]);
        if (atomic_zora && !tau_grad.empty() && res.zora_s2_grid[p] > 0.0) {
            const double v_at = res.v_zora_grid[p];
            const double raw_d = two_c2 - v_at;
            const double denom = std::max(1.0, raw_d);
            const double dkw_dv = (raw_d > 1.0) ? (c2 / (denom * denom)) : 0.5;
            alpha_z[p] = grid.weights[p] * dkw_dv * tau_grad[p] / res.zora_s2_grid[p];
        }
        alpha_v[p] = grid.weights[p] * delta_rho[p];
        alpha_rho[p] = -grid.weights[p] * (res.v_free_grid[p] + v_h_sym);
    }

    struct ChunkFree {
        std::vector<std::array<double, 3>> f;
        std::array<double, 9> raw_stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    };
    std::vector<ChunkFree> fchunks(static_cast<std::size_t>(n_chunks));
    for (auto& ch : fchunks) {
        ch.f.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});
    }

    Kokkos::parallel_for(
        "siesta_kokkos_free_field_fs",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_chunks),
        [&](const std::int64_t cid) {
            auto& ch = fchunks[static_cast<std::size_t>(cid)];
            const std::int64_t p_beg = (cid * grid.n_points) / n_chunks;
            const std::int64_t p_end = ((cid + 1) * grid.n_points) / n_chunks;

            for (std::int64_t p = p_beg; p < p_end; ++p) {
                const auto pu = static_cast<std::size_t>(p);
                const auto& pt_raw = grid.coords[pu];
                const auto pt = wrap_pbc_point(structure, B_cell, pt_raw);
                const int ia_owner = grid.atom_of_point[pu];
                const auto ia_ownu = static_cast<std::size_t>(ia_owner);
                const double ux_p = pt_raw[0] - structure.positions[ia_ownu][0];
                const double uy_p = pt_raw[1] - structure.positions[ia_ownu][1];
                const double uz_p = pt_raw[2] - structure.positions[ia_ownu][2];
                const double av = alpha_v[pu];
                const double az = alpha_z[pu];
                const double v_zp = res.v_zora_grid[pu];
                const double ar = alpha_rho[pu];

                for (const auto& fa : free_atom_list) {
                    const double dx = pt[0] - fa.pos[0];
                    const double dy = pt[1] - fa.pos[1];
                    const double dz = pt[2] - fa.pos[2];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= fa.r_max2) {
                        continue;
                    }
                    const auto ju = static_cast<std::size_t>(fa.j);
                    const double vx = dx - ux_p;
                    const double vy = dy - uy_p;
                    const double vz = dz - uz_p;
                    if (fa.j == ia_owner && (vx * vx + vy * vy + vz * vz) < 1.0e-24) {
                        continue;
                    }
                    const double r = std::sqrt(r2);
                    if (r <= 1.0e-12) {
                        continue;
                    }
                    const auto jsp = static_cast<std::size_t>(structure.species_indices[ju]);
                    const auto& sp = species_[jsp];
                    double df_rho = 0.0;
                    double df_v = 0.0;
                    double v_a = 0.0;
                    if (r < sp.free_atom_density.r_cut) {
                        (void)core::eval_radial_table(sp.free_atom_density, r, &df_rho);
                    }
                    if (r < sp.free_atom_potential.r_cut) {
                        v_a = core::eval_radial_table(sp.free_atom_potential, r, &df_v);
                    }
                    const double dvz_dva = (3.0 * v_a * v_a - 2.0 * v_a * v_zp);
                    const double g_rad = ((av + az * dvz_dva) * df_v + ar * df_rho) / r;
                    const double gx = g_rad * dx;
                    const double gy = g_rad * dy;
                    const double gz = g_rad * dz;
                    ch.f[ia_ownu][0] -= gx;
                    ch.f[ia_ownu][1] -= gy;
                    ch.f[ia_ownu][2] -= gz;
                    ch.f[ju][0] += gx;
                    ch.f[ju][1] += gy;
                    ch.f[ju][2] += gz;

                    const double gvec[3] = {gx, gy, gz};
                    const double vvec[3] = {vx, vy, vz};
                    for (int al = 0; al < 3; ++al) {
                        for (int be = 0; be < 3; ++be) {
                            ch.raw_stress[static_cast<std::size_t>(al + 3 * be)] +=
                                (gvec[al] * vvec[be]) / omega;
                        }
                    }
                }
            }
        });
    Kokkos::fence();

    for (const auto& ch : fchunks) {
        for (int ia = 0; ia < n_atoms; ++ia) {
            const auto iu = static_cast<std::size_t>(ia);
            out.f_free_fields[iu][0] += ch.f[iu][0];
            out.f_free_fields[iu][1] += ch.f[iu][1];
            out.f_free_fields[iu][2] += ch.f[iu][2];
        }
        for (std::size_t k = 0; k < 9; ++k) {
            out.raw_stress_free_fields[k] += ch.raw_stress[k];
        }
    }

    out.free_field_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
}

} // namespace siesta_kokkos::hartree
