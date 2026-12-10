/**
 * @file radial_solver.cpp
 * @brief 1D logarithmic-grid spherical all-electron & atomic-ZORA Kohn-Sham solver.
 */

#include "siesta_kokkos/species/radial_solver.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/xc/kokkos_xc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace siesta_kokkos::species {

namespace {

struct ShellOccDef {
    int n;
    int l;
    double occ;
    double occ_up;
    double occ_dn;
    bool is_core;
};

struct ElementConfig {
    const char* symbol;
    std::vector<ShellOccDef> shells;
};

// Standard neutral ground-state electron configurations (Aufbau + Hund's rule for Z=1..86).
// Core vs valence partition follows chemical noble-gas + d/f valence conventions: shells below
// n_max - 1 and the (n_max - 1) s/p shells are core (n_max from the period), except the
// lanthanide 4f; the period's ns shell is always listed, empty for Pd.
ElementConfig default_element_config(int z) {
    if (z < 1 || z > 86) {
        throw std::invalid_argument("Atomic number Z must be in [1, 86].");
    }
    static const char* kSymbols[87] = {
        "",   "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si",
        "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
        "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru",
        "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr",
        "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
        "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    };

    struct SubshellOrder {
        int n;
        int l;
        int cap;
    };
    static constexpr SubshellOrder kOrder[19] = {
        {1, 0, 2}, {2, 0, 2}, {2, 1, 6},  {3, 0, 2},  {3, 1, 6}, {4, 0, 2},  {3, 2, 10},
        {4, 1, 6}, {5, 0, 2}, {4, 2, 10}, {5, 1, 6},  {6, 0, 2}, {4, 3, 14}, {5, 2, 10},
        {6, 1, 6}, {7, 0, 2}, {5, 3, 14}, {6, 2, 10}, {7, 1, 6},
    };

    std::array<int, 19> occs{};
    int rem = z;
    for (int i = 0; i < 19 && rem > 0; ++i) {
        const int take = std::min(rem, kOrder[i].cap);
        occs[static_cast<std::size_t>(i)] = take;
        rem -= take;
    }
    // Standard d/f exceptions (Cr 24, Cu 29, Nb 41, Mo 42, Ru 44, Rh 45, Pd 46, Ag 47, La 57, Ce
    // 58, Gd 64, Pt 78, Au 79)
    auto set_pair = [&](int idx_s, int new_s, int idx_d, int new_d) {
        occs[static_cast<std::size_t>(idx_s)] = new_s;
        occs[static_cast<std::size_t>(idx_d)] = new_d;
    };
    if (z == 24) {
        set_pair(5, 1, 6, 5);
    } else if (z == 29) {
        set_pair(5, 1, 6, 10);
    } else if (z == 41) {
        set_pair(8, 1, 9, 4);
    } else if (z == 42) {
        set_pair(8, 1, 9, 5);
    } else if (z == 44) {
        set_pair(8, 1, 9, 7);
    } else if (z == 45) {
        set_pair(8, 1, 9, 8);
    } else if (z == 46) {
        set_pair(8, 0, 9, 10);
    } else if (z == 47) {
        set_pair(8, 1, 9, 10);
    } else if (z == 57) {
        set_pair(12, 0, 13, 1);
    } else if (z == 58) {
        set_pair(12, 1, 13, 1);
    } else if (z == 64) {
        set_pair(12, 7, 13, 1);
    } else if (z == 78) {
        set_pair(11, 1, 13, 9);
    } else if (z == 79) {
        set_pair(11, 1, 13, 10);
    }

    // Outermost n from the period, not from the occupied shells (OPEN_ISSUES P5): Pd ([Kr] 4d10)
    // keeps an empty 5s valence shell, so it gets 4s/4p semicore, a 5s basis and 5p polarization.
    const int max_n = (z <= 2)    ? 1
                      : (z <= 10) ? 2
                      : (z <= 18) ? 3
                      : (z <= 36) ? 4
                      : (z <= 54) ? 5
                                  : 6;

    ElementConfig cfg;
    cfg.symbol = kSymbols[z];
    for (int i = 0; i < 19; ++i) {
        const int occ = occs[static_cast<std::size_t>(i)];
        const int n = kOrder[i].n;
        const int l = kOrder[i].l;
        if (occ <= 0 && !(n == max_n && l == 0)) {
            continue;
        }
        const int half = 2 * l + 1;
        const int up = std::min(occ, half);
        const int dn = occ - up;
        // Lanthanide 4f (Ce-Lu) is valence: open (or, for Lu, just closed) and as shallow as 5d.
        const bool lanthanide_4f = (z >= 58 && z <= 71 && n == 4 && l == 3);
        const bool is_core =
            !lanthanide_4f && ((n < max_n - 1) || (n == max_n - 1 && l <= 1 && z > 4));
        cfg.shells.push_back({n, l, static_cast<double>(occ), static_cast<double>(up),
                              static_cast<double>(dn), is_core});
    }
    return cfg;
}

// 4th-order cumulative integral of uniform-step sequence f[i] in index coordinate x=i.
// Outward: I[i+1] = I[i] + (1/24)*(-f[i-1] + 13*f[i] + 13*f[i+1] - f[i+2])
void cumulative_integral_forward_4th(const std::vector<double>& f, double init_val,
                                     std::vector<double>& out) {
    const int n = static_cast<int>(f.size());
    out.assign(static_cast<std::size_t>(n), init_val);
    if (n < 2) {
        return;
    }
    out[1] = out[0] + 0.5 * (f[0] + f[1]);
    if (n == 2) {
        return;
    }
    for (int i = 1; i < n - 2; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        out[iu + 1] =
            out[iu] + (1.0 / 24.0) * (-f[iu - 1] + 13.0 * f[iu] + 13.0 * f[iu + 1] - f[iu + 2]);
    }
    out[static_cast<std::size_t>(n - 1)] =
        out[static_cast<std::size_t>(n - 2)] +
        0.5 * (f[static_cast<std::size_t>(n - 2)] + f[static_cast<std::size_t>(n - 1)]);
}

void cumulative_integral_backward_4th(const std::vector<double>& f, std::vector<double>& out) {
    const int n = static_cast<int>(f.size());
    out.assign(static_cast<std::size_t>(n), 0.0);
    if (n < 2) {
        return;
    }
    out[static_cast<std::size_t>(n - 2)] =
        0.5 * (f[static_cast<std::size_t>(n - 2)] + f[static_cast<std::size_t>(n - 1)]);
    for (int i = n - 2; i >= 2; --i) {
        const auto iu = static_cast<std::size_t>(i);
        out[iu - 1] =
            out[iu] + (1.0 / 24.0) * (-f[iu + 1] + 13.0 * f[iu] + 13.0 * f[iu - 1] - f[iu - 2]);
    }
    if (n >= 3) {
        out[0] = out[1] + 0.5 * (f[0] + f[1]);
    }
}

double integrate_log_4th(const std::vector<double>& f_x, double tail0 = 0.0) {
    // 4th-order Simpson/cubic integration on uniform x = 0..N-1 with endpoint correction
    const int n = static_cast<int>(f_x.size());
    if (n < 2) {
        return tail0;
    }
    if (n < 8) {
        double s = tail0 + 0.5 * (f_x.front() + f_x.back());
        for (int i = 1; i < n - 1; ++i) {
            s += f_x[static_cast<std::size_t>(i)];
        }
        return s;
    }
    double sum = tail0;
    // Gregory 4th-order rule: trapezoidal + (1/24) endpoint corrections
    sum += (9.0 / 24.0) * f_x[0] + (28.0 / 24.0) * f_x[1] + (23.0 / 24.0) * f_x[2];
    for (int i = 3; i < n - 3; ++i) {
        sum += f_x[static_cast<std::size_t>(i)];
    }
    sum += (23.0 / 24.0) * f_x[static_cast<std::size_t>(n - 3)] +
           (28.0 / 24.0) * f_x[static_cast<std::size_t>(n - 2)] +
           (9.0 / 24.0) * f_x[static_cast<std::size_t>(n - 1)];
    return sum;
}

void compute_radial_hartree(const std::vector<double>& r, double h, const std::vector<double>& rho,
                            std::vector<double>& vh) {
    const int n = static_cast<int>(r.size());
    std::vector<double> f_in(static_cast<std::size_t>(n));
    std::vector<double> f_out(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const double ri = r[iu];
        f_in[iu] = 4.0 * core::kPi * h * ri * ri * ri * rho[iu];
        f_out[iu] = 4.0 * core::kPi * h * ri * ri * rho[iu];
    }
    const double q0 = (4.0 * core::kPi / 3.0) * r[0] * r[0] * r[0] * rho[0];
    std::vector<double> q_in, tail_out;
    cumulative_integral_forward_4th(f_in, q0, q_in);
    cumulative_integral_backward_4th(f_out, tail_out);
    vh.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        vh[iu] = q_in[iu] / r[iu] + tail_out[iu];
    }
}

void differentiate_log_4th(const std::vector<double>& f, double h, std::vector<double>& dfdx) {
    const int n = static_cast<int>(f.size());
    dfdx.assign(static_cast<std::size_t>(n), 0.0);
    if (n < 5) {
        return;
    }
    const double inv_12h = 1.0 / (12.0 * h);
    dfdx[0] = (-25.0 * f[0] + 48.0 * f[1] - 36.0 * f[2] + 16.0 * f[3] - 3.0 * f[4]) * inv_12h;
    dfdx[1] = (-3.0 * f[0] - 10.0 * f[1] + 18.0 * f[2] - 6.0 * f[3] + f[4]) * inv_12h;
    for (int i = 2; i < n - 2; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        dfdx[iu] = (f[iu - 2] - 8.0 * f[iu - 1] + 8.0 * f[iu + 1] - f[iu + 2]) * inv_12h;
    }
    const auto nm = static_cast<std::size_t>(n);
    dfdx[nm - 2] =
        (-f[nm - 5] + 6.0 * f[nm - 4] - 18.0 * f[nm - 3] + 10.0 * f[nm - 2] + 3.0 * f[nm - 1]) *
        inv_12h;
    dfdx[nm - 1] = (3.0 * f[nm - 5] - 16.0 * f[nm - 4] + 36.0 * f[nm - 3] - 48.0 * f[nm - 2] +
                    25.0 * f[nm - 1]) *
                   inv_12h;
}

struct NumerovPrecomp {
    std::vector<double> w;       // kinetic weight w(r) (0.5 nonrel, c^2/(2c^2-v) ZORA)
    std::vector<double> g_base;  // h^2 * G_base(x) independent of eps
    std::vector<double> g_eps;   // h^2 * r^2 / w(r) multiplying (-eps)
    std::vector<double> sqrt_rw; // sqrt(r / w(r))
    double nu_origin = 0.5;
};

NumerovPrecomp build_numerov_precomp(const std::vector<double>& r, double h,
                                     const std::vector<double>& v_eff, int l,
                                     core::RelativisticMode rel_mode, int n_active,
                                     const std::vector<double>* v_zora_pot = nullptr) {
    const auto n = static_cast<std::size_t>(n_active);
    NumerovPrecomp p;
    p.w.assign(n, 0.5);
    p.g_base.assign(n, 0.0);
    p.g_eps.assign(n, 0.0);
    p.sqrt_rw.assign(n, 0.0);

    const double h2 = h * h;
    if (rel_mode == core::RelativisticMode::NonRelativistic) {
        const double llp = (static_cast<double>(l) + 0.5) * (static_cast<double>(l) + 0.5);
        p.nu_origin = static_cast<double>(l) + 0.5;
        for (std::size_t i = 0; i < n; ++i) {
            const double ri = r[i];
            p.sqrt_rw[i] = std::sqrt(2.0 * ri);
            p.g_eps[i] = h2 * (2.0 * ri * ri);
            p.g_base[i] = h2 * (llp + 2.0 * ri * ri * v_eff[i]);
        }
        return p;
    }

    // Scalar-relativistic Atomic ZORA: w(r) = c^2 / (2c^2 - V_zora(r))
    const auto& vz = (v_zora_pot != nullptr && v_zora_pot->size() >= n) ? *v_zora_pot : v_eff;
    const double c2 = core::kSpeedOfLightAu * core::kSpeedOfLightAu;
    std::vector<double> r_act(r.begin(), r.begin() + n_active);
    std::vector<double> sqrt_alpha(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double denom = std::max(1.0, 2.0 * c2 - vz[i]);
        p.w[i] = c2 / denom;
        p.sqrt_rw[i] = std::sqrt(r[i] / p.w[i]);
        sqrt_alpha[i] = std::sqrt(p.w[i] / r[i]);
    }
    std::vector<double> dw_dx, dsa_dx, d2sa_dx2;
    differentiate_log_4th(p.w, h, dw_dx);
    differentiate_log_4th(sqrt_alpha, h, dsa_dx);
    differentiate_log_4th(dsa_dx, h, d2sa_dx2);

    const double ll = static_cast<double>(l * (l + 1));
    for (std::size_t i = 0; i < n; ++i) {
        const double ri = r[i];
        const double wi = p.w[i];
        const double w_prime = dw_dx[i] / ri; // dw/dr
        const double alpha_term = d2sa_dx2[i] / sqrt_alpha[i];
        p.g_eps[i] = h2 * (ri * ri / wi);
        p.g_base[i] =
            h2 * (alpha_term + (ri * ri / wi) * (wi * ll / (ri * ri) + w_prime / ri + v_eff[i]));
    }
    p.nu_origin = std::sqrt(std::max(1.0e-6, p.g_base[0] / h2));
    return p;
}

// Clean implementation with dedicated y_out / y_in buffers (zero aliasing at itp)
bool solve_numerov_clean(const std::vector<double>& r, double h, const std::vector<double>& v_eff,
                         int n_qn, int l, core::RelativisticMode rel_mode, double e_lo_init,
                         double e_hi_init, int n_active, bool hard_wall_at_rc, double& out_eps,
                         std::vector<double>& out_u,
                         const std::vector<double>* v_zora_pot = nullptr) {
    const int target_nodes = n_qn - l - 1;
    if (target_nodes < 0 || n_active < 20) {
        return false;
    }
    const NumerovPrecomp pre =
        build_numerov_precomp(r, h, v_eff, l, rel_mode, n_active, v_zora_pot);
    std::vector<double> y_out(static_cast<std::size_t>(n_active), 0.0);
    std::vector<double> y_in(static_cast<std::size_t>(n_active), 0.0);
    std::vector<double> g(static_cast<std::size_t>(n_active), 0.0);

    double e_lo = e_lo_init;
    double e_hi = e_hi_init;
    double eps = 0.5 * (e_lo + e_hi);

    for (int iter = 0; iter < 120; ++iter) {
        for (int i = 0; i < n_active; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            g[iu] = pre.g_base[iu] - pre.g_eps[iu] * eps;
        }
        int itp = n_active - 6;
        while (itp > 10 && g[static_cast<std::size_t>(itp)] >= 0.0) {
            --itp;
        }
        if (itp <= 10) {
            itp = n_active / 2;
        }

        // Outward integration 0 -> itp+1
        y_out[0] = 1.0e-12;
        y_out[1] = y_out[0] * std::exp(pre.nu_origin * h);
        int nodes = 0;
        for (int i = 1; i <= itp; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const double c_next = 1.0 - g[iu + 1] / 12.0;
            const double y_next = (2.0 * (1.0 + (5.0 / 12.0) * g[iu]) * y_out[iu] -
                                   (1.0 - g[iu - 1] / 12.0) * y_out[iu - 1]) /
                                  c_next;
            y_out[iu + 1] = y_next;
            if (i < itp &&
                ((y_next > 0.0 && y_out[iu] <= 0.0) || (y_next < 0.0 && y_out[iu] >= 0.0))) {
                ++nodes;
            }
            if (std::abs(y_next) > 1.0e15) {
                const double inv = 1.0 / std::abs(y_next);
                for (int k = 0; k <= i + 1; ++k) {
                    y_out[static_cast<std::size_t>(k)] *= inv;
                }
            }
        }

        if (nodes > target_nodes) {
            e_hi = eps;
            eps = 0.5 * (e_lo + e_hi);
            continue;
        }
        if (nodes < target_nodes) {
            e_lo = eps;
            eps = 0.5 * (e_lo + e_hi);
            continue;
        }

        // Inward integration from n_active-1 down to itp-1
        const int m_end = n_active - 1;
        if (hard_wall_at_rc) {
            y_in[static_cast<std::size_t>(m_end)] = 0.0;
            y_in[static_cast<std::size_t>(m_end - 1)] = 1.0e-12;
        } else {
            const double g_end = std::max(0.01, g[static_cast<std::size_t>(m_end)]);
            y_in[static_cast<std::size_t>(m_end)] = 1.0e-20;
            y_in[static_cast<std::size_t>(m_end - 1)] = 1.0e-20 * std::exp(std::sqrt(g_end));
        }
        for (int i = m_end - 1; i >= itp; --i) {
            const auto iu = static_cast<std::size_t>(i);
            const double c_prev = 1.0 - g[iu - 1] / 12.0;
            const double y_prev = (2.0 * (1.0 + (5.0 / 12.0) * g[iu]) * y_in[iu] -
                                   (1.0 - g[iu + 1] / 12.0) * y_in[iu + 1]) /
                                  c_prev;
            y_in[iu - 1] = y_prev;
            if (std::abs(y_prev) > 1.0e15) {
                const double inv = 1.0 / std::abs(y_prev);
                for (int k = i - 1; k <= m_end; ++k) {
                    y_in[static_cast<std::size_t>(k)] *= inv;
                }
            }
        }

        const auto itp_u = static_cast<std::size_t>(itp);
        if (std::abs(y_in[itp_u]) < 1.0e-300 || std::abs(y_out[itp_u]) < 1.0e-300) {
            e_lo = eps;
            eps = 0.5 * (e_lo + e_hi);
            continue;
        }

        // Match at itp
        const double match_scale = y_out[itp_u] / y_in[itp_u];
        for (int i = itp - 1; i < n_active; ++i) {
            y_in[static_cast<std::size_t>(i)] *= match_scale;
        }

        // Assemble full u(r) = sqrt(r/w) * y and compute norm integral int (r^2 / w) y^2 dx = int
        // (r / h) u^2 dx Wait: dy/dx where x is index step (dx = 1, actual x_log = i * h): y''_x =
        // (g / h^2) y, where partial(g/h^2)/partial(eps) = -r^2/w(r) Integral in log coordinate
        // dx_log = h * di:
        std::vector<double> norm_integrand(static_cast<std::size_t>(n_active), 0.0);
        for (int i = 0; i < n_active; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const double yi = (i <= itp) ? y_out[iu] : y_in[iu];
            const double u_val = pre.sqrt_rw[iu] * yi;
            // int u^2 dr = int h * r * u^2 di = int (h * r^2 / w) * y^2 di
            norm_integrand[iu] = h * r[iu] * u_val * u_val;
        }
        const double norm_sq = integrate_log_4th(norm_integrand, 0.0);

        const double dy_out = (y_out[itp_u + 1] - y_out[itp_u - 1]) / (2.0 * h);
        const double dy_in = (y_in[itp_u + 1] - y_in[itp_u - 1]) / (2.0 * h);
        const double d_eps = y_out[itp_u] * (dy_out - dy_in) / std::max(norm_sq, 1.0e-30);

        if (d_eps > 0.0) {
            e_lo = std::max(e_lo, eps);
        } else {
            e_hi = std::min(e_hi, eps);
        }

        if (std::abs(d_eps) < 1.0e-12 * std::max(1.0, std::abs(eps))) {
            out_eps = eps + d_eps;
            out_u.assign(r.size(), 0.0);
            const double inv_norm = 1.0 / std::sqrt(norm_sq);
            const double sign_flip = (y_out[2] < 0.0) ? -1.0 : 1.0;
            for (int i = 0; i < n_active; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                const double yi = (i <= itp) ? y_out[iu] : y_in[iu];
                out_u[iu] = sign_flip * inv_norm * pre.sqrt_rw[iu] * yi;
            }
            return true;
        }

        double next_eps = eps + d_eps;
        if (next_eps <= e_lo || next_eps >= e_hi) {
            next_eps = 0.5 * (e_lo + e_hi);
        }
        eps = next_eps;
    }
    return false;
}

} // namespace

std::vector<double> radial_hartree_potential(const std::vector<double>& r, double h,
                                             const std::vector<double>& rho) {
    std::vector<double> vh;
    compute_radial_hartree(r, h, rho, vh);
    return vh;
}

std::vector<double> radial_xc_potential(const std::vector<double>& r, double h,
                                        core::XCFunctional xc, const std::vector<double>& rho,
                                        std::vector<double>* exc_density) {
    const std::size_t n = r.size();
    if (rho.size() != n) {
        throw std::invalid_argument("radial_xc_potential: rho must have the grid length.");
    }
    const bool gga = (xc == core::XCFunctional::GgaPbe || xc == core::XCFunctional::GgaPbesol);
    if (!gga && xc != core::XCFunctional::LdaPz81 && xc != core::XCFunctional::LdaPw92 &&
        xc != core::XCFunctional::LdaVwn5) {
        throw std::invalid_argument("radial_xc_potential: LDA (PZ81, PW92, VWN5), PBE or PBEsol.");
    }
    std::vector<double> v(n, 0.0);
    std::vector<double> e(n, 0.0);
    std::vector<double> drho_dx;
    if (gga) {
        differentiate_log_4th(rho, h, drho_dx);
    }
    std::vector<double> flux(n, 0.0); // r^2 * 2 * dE/dsigma_tot * drho/dr (unpolarized)
    for (std::size_t i = 0; i < n; ++i) {
        const double ri = r[i];
        const double half = 0.5 * std::max(rho[i], 0.0);
        double s_half = 0.0;
        double drho = 0.0;
        if (gga) {
            drho = drho_dx[i] / ri;
            s_half = 0.25 * drho * drho; // sigma of each spin channel
        }
        double vr[2]{};
        double vs[3]{};
        xc::eval_semilocal_xc_point(xc, 1, half, half, s_half, s_half, s_half, &e[i], vr, vs);
        v[i] = vr[0];
        if (gga) {
            // Same low-density taper as the all-electron atom (solve_all_electron_atom).
            const double t_tap =
                std::clamp((std::log10(std::max(rho[i], 1.0e-30)) - (-11.7)) / 1.7, 0.0, 1.0);
            const double s_taper = t_tap * t_tap * t_tap * (10.0 + t_tap * (-15.0 + 6.0 * t_tap));
            const double dru = 0.5 * drho;
            flux[i] = s_taper * ri * ri * (2.0 * vs[0] * dru + vs[1] * dru);
        }
    }
    if (gga) {
        std::vector<double> div;
        differentiate_log_4th(flux, h, div);
        for (std::size_t i = 2; i < n; ++i) {
            v[i] -= div[i] / (r[i] * r[i] * r[i]);
        }
        v[1] = v[2];
        v[0] = v[2];
    }
    if (exc_density != nullptr) {
        *exc_density = std::move(e);
    }
    return v;
}

std::vector<double> solve_confined_orbital(const std::vector<double>& r, double h,
                                           const std::vector<double>& v_eff, int n, int l,
                                           core::RelativisticMode rel_mode, double r_cut,
                                           double v0_ha, double ri_bohr, double* out_eps,
                                           const std::vector<double>* v_zora) {
    const int n_total = static_cast<int>(r.size());
    int n_active = 0;
    while (n_active < n_total && r[static_cast<std::size_t>(n_active)] < r_cut) {
        ++n_active;
    }
    n_active = std::clamp(n_active + 1, 20, n_total);

    std::vector<double> v_conf(v_eff.begin(), v_eff.begin() + n_active);
    if (v0_ha > 0.0 && ri_bohr < r_cut) {
        for (int i = 0; i < n_active; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const double ri = r[iu];
            if (ri > ri_bohr && ri < r_cut - 1.0e-8) {
                const double expo = -(r_cut - ri_bohr) / std::max(ri - ri_bohr, 1.0e-12);
                if (expo > -500.0) {
                    v_conf[iu] += (v0_ha / (r_cut - ri)) * std::exp(expo);
                }
            }
        }
    }

    double v_min = v_conf[0];
    for (double val : v_conf) {
        v_min = std::min(v_min, val);
    }
    const double e_lo = std::min(-10.0, 1.2 * v_min);
    const double e_hi = v_conf.back() + 10.0;
    double eps = 0.0;
    std::vector<double> u;
    if (!solve_numerov_clean(r, h, v_conf, n, l, rel_mode, e_lo, e_hi, n_active, true, eps, u,
                             v_zora)) {
        throw std::runtime_error("solve_confined_orbital failed to converge Numerov eigenstate.");
    }
    if (out_eps != nullptr) {
        *out_eps = eps;
    }
    std::vector<double> rad(r.size(), 0.0);
    for (int i = 0; i < n_active - 1; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        rad[iu] = u[iu] / r[iu];
    }
    return rad;
}

std::vector<AtomicShellState> element_shell_configuration(int atomic_number) {
    const ElementConfig cfg = default_element_config(atomic_number);
    std::vector<AtomicShellState> shells(cfg.shells.size());
    for (std::size_t s = 0; s < cfg.shells.size(); ++s) {
        shells[s].n = cfg.shells[s].n;
        shells[s].l = cfg.shells[s].l;
        shells[s].occ = cfg.shells[s].occ;
        shells[s].occ_up = cfg.shells[s].occ_up;
        shells[s].occ_dn = cfg.shells[s].occ_dn;
        shells[s].is_core = cfg.shells[s].is_core;
    }
    return shells;
}

RadialAtomResult solve_all_electron_atom(int atomic_number, core::XCFunctional xc,
                                         core::RelativisticMode rel_mode, bool spin_polarized,
                                         double h_step, double r_max) {
    const core::XCFunctional atom_xc =
        (xc == core::XCFunctional::MggaR2Scan || xc == core::XCFunctional::LibxcCustom)
            ? core::XCFunctional::GgaPbe
            : xc;
    const ElementConfig cfg = default_element_config(atomic_number);
    const double z = static_cast<double>(atomic_number);
    const double r0 = 1.0e-6 / z;
    const int n_pts = static_cast<int>(std::ceil(std::log(r_max / r0) / h_step)) + 1;

    RadialAtomResult res;
    res.symbol = cfg.symbol;
    res.atomic_number = atomic_number;
    res.relativistic_mode = rel_mode;
    res.r0 = r0;
    res.h = h_step;
    res.r.resize(static_cast<std::size_t>(n_pts));
    for (int i = 0; i < n_pts; ++i) {
        res.r[static_cast<std::size_t>(i)] = r0 * std::exp(static_cast<double>(i) * h_step);
    }

    // Thomas-Fermi / screened hydrogenic initial potential guess
    std::vector<double> v_up(static_cast<std::size_t>(n_pts), 0.0);
    std::vector<double> v_dn(static_cast<std::size_t>(n_pts), 0.0);
    const double tf_a = 0.88534 / std::cbrt(z);
    for (int i = 0; i < n_pts; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const double ri = res.r[iu];
        const double x_tf = ri / tf_a;
        const double phi_tf = 1.0 / (1.0 + 0.25 * std::sqrt(x_tf) + 0.4 * x_tf);
        const double v0 = -((z - 1.0) * phi_tf + 1.0) / ri;
        v_up[iu] = v0;
        v_dn[iu] = v0;
    }

    std::vector<double> rho_up(static_cast<std::size_t>(n_pts), 0.0);
    std::vector<double> rho_dn(static_cast<std::size_t>(n_pts), 0.0);
    std::vector<double> vh(static_cast<std::size_t>(n_pts), 0.0);
    std::vector<double> vx_up(static_cast<std::size_t>(n_pts), 0.0);
    std::vector<double> vx_dn(static_cast<std::size_t>(n_pts), 0.0);

    // Simple Anderson/DIIS history on concatenated [v_up] (or [v_up, v_dn])
    const int hist_max = 6;
    std::vector<std::vector<double>> hist_in;
    std::vector<std::vector<double>> hist_res;

    res.shells.resize(cfg.shells.size());
    for (std::size_t s = 0; s < cfg.shells.size(); ++s) {
        res.shells[s].n = cfg.shells[s].n;
        res.shells[s].l = cfg.shells[s].l;
        res.shells[s].occ = cfg.shells[s].occ;
        res.shells[s].occ_up = cfg.shells[s].occ_up;
        res.shells[s].occ_dn = cfg.shells[s].occ_dn;
        res.shells[s].is_core = cfg.shells[s].is_core;
    }

    double prev_etot = 0.0;
    std::vector<double> u_buf;
    std::vector<double> v_zora_coul = v_up;
    const double e_floor = -(z * z) - 50.0;

    // Last input potential whose shells could all be bound, and its output potential: a DIIS step
    // that extrapolates to a potential without a bound state for some shell (seen for Au/Hg with
    // GGA + ZORA, where the low-density GGA tail is delicate) is rejected and replaced by a damped
    // linear step from it.
    std::vector<double> v_good_up, v_good_dn, v_good_out_up, v_good_out_dn;
    int n_rejected = 0;
    constexpr int kMaxRejected = 20;

    for (int scf = 1; scf <= 200; ++scf) {
        std::fill(rho_up.begin(), rho_up.end(), 0.0);
        std::fill(rho_dn.begin(), rho_dn.end(), 0.0);
        double e_eig_sum = 0.0;
        std::string failed_msg;

        for (std::size_t s = 0; s < cfg.shells.size(); ++s) {
            const auto& sh = cfg.shells[s];
            const double e_top = -1.0e-5;
            double eps_u = 0.0;
            if (!solve_numerov_clean(res.r, h_step, v_up, sh.n, sh.l, rel_mode, e_floor, e_top,
                                     n_pts, false, eps_u, u_buf, &v_zora_coul)) {
                failed_msg =
                    "Atomic Numerov solver failed to bracket shell n=" + std::to_string(sh.n) +
                    " l=" + std::to_string(sh.l) + " (Z=" + std::to_string(atomic_number) +
                    ", SCF iteration " + std::to_string(scf) + ").";
                break;
            }
            res.shells[s].eigenvalue_ha = eps_u;
            res.shells[s].radial_r.resize(static_cast<std::size_t>(n_pts));
            for (int i = 0; i < n_pts; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                const double ri = res.r[iu];
                const double rr = u_buf[iu] / ri;
                res.shells[s].radial_r[iu] = rr;
                const double w_occ = spin_polarized ? sh.occ_up : (0.5 * sh.occ);
                rho_up[iu] += w_occ * (rr * rr) / (4.0 * core::kPi);
            }

            if (spin_polarized && sh.occ_dn > 0.0) {
                double eps_d = 0.0;
                if (!solve_numerov_clean(res.r, h_step, v_dn, sh.n, sh.l, rel_mode, e_floor, e_top,
                                         n_pts, false, eps_d, u_buf, &v_zora_coul)) {
                    failed_msg =
                        "Atomic spin-down Numerov solver failed (n=" + std::to_string(sh.n) +
                        " l=" + std::to_string(sh.l) + ", Z=" + std::to_string(atomic_number) +
                        ").";
                    break;
                }
                res.shells[s].eigenvalue_dn_ha = eps_d;
                e_eig_sum += sh.occ_up * eps_u + sh.occ_dn * eps_d;
                for (int i = 0; i < n_pts; ++i) {
                    const auto iu = static_cast<std::size_t>(i);
                    const double rr = u_buf[iu] / res.r[iu];
                    rho_dn[iu] += sh.occ_dn * (rr * rr) / (4.0 * core::kPi);
                }
            } else {
                res.shells[s].eigenvalue_dn_ha = eps_u;
                if (!spin_polarized) {
                    for (int i = 0; i < n_pts; ++i) {
                        const auto iu = static_cast<std::size_t>(i);
                        rho_dn[iu] = rho_up[iu];
                    }
                    e_eig_sum += sh.occ * eps_u;
                } else {
                    e_eig_sum += sh.occ_up * eps_u;
                }
            }
        }

        if (!failed_msg.empty()) {
            if (v_good_out_up.empty() || ++n_rejected > kMaxRejected) {
                throw std::runtime_error(failed_msg);
            }
            constexpr double kSafeMix = 0.1;
            for (int i = 0; i < n_pts; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                v_up[iu] = v_good_up[iu] + kSafeMix * (v_good_out_up[iu] - v_good_up[iu]);
                v_dn[iu] = v_good_dn[iu] + kSafeMix * (v_good_out_dn[iu] - v_good_dn[iu]);
            }
            v_good_up = v_up;
            v_good_dn = v_dn;
            v_good_out_up.clear();
            v_good_out_dn.clear();
            hist_in.clear();
            hist_res.clear();
            continue;
        }

        std::vector<double> rho_tot(static_cast<std::size_t>(n_pts));
        for (int i = 0; i < n_pts; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            rho_tot[iu] = rho_up[iu] + rho_dn[iu];
        }
        compute_radial_hartree(res.r, h_step, rho_tot, vh);
        for (int i = 0; i < n_pts; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            v_zora_coul[iu] = -z / res.r[iu] + vh[iu];
        }

        // Compute radial density gradients for GGA
        std::vector<double> dru_dx, drd_dx;
        if (atom_xc == core::XCFunctional::GgaPbe || atom_xc == core::XCFunctional::GgaPbesol) {
            differentiate_log_4th(rho_up, h_step, dru_dx);
            differentiate_log_4th(rho_dn, h_step, drd_dx);
        }

        std::vector<double> exc_dens(static_cast<std::size_t>(n_pts), 0.0);
        std::vector<double> v_sig_ru(static_cast<std::size_t>(n_pts), 0.0);
        std::vector<double> v_sig_rd(static_cast<std::size_t>(n_pts), 0.0);
        const int n_spin_pol = spin_polarized ? 2 : 1;

        for (int i = 0; i < n_pts; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const double ri = res.r[iu];
            double suu = 0.0, sud = 0.0, sdd = 0.0;
            double dru = 0.0, drd = 0.0;
            if (!dru_dx.empty()) {
                dru = dru_dx[iu] / ri;
                drd = drd_dx[iu] / ri;
                suu = dru * dru;
                sud = dru * drd;
                sdd = drd * drd;
            }
            double vr[2]{}, vs[3]{};
            xc::eval_semilocal_xc_point(atom_xc, n_spin_pol, rho_up[iu], rho_dn[iu], suu, sud, sdd,
                                        &exc_dens[iu], vr, vs);
            vx_up[iu] = vr[0];
            vx_dn[iu] = vr[1];
            if (!dru_dx.empty()) {
                const double rho_tot_i = rho_up[iu] + rho_dn[iu];
                const double t_tap = std::clamp(
                    (std::log10(std::max(rho_tot_i, 1.0e-30)) - (-11.7)) / 1.7, 0.0, 1.0);
                const double s_taper =
                    t_tap * t_tap * t_tap * (10.0 + t_tap * (-15.0 + 6.0 * t_tap));
                v_sig_ru[iu] = s_taper * ri * ri * (2.0 * vs[0] * dru + vs[1] * drd);
                v_sig_rd[iu] = s_taper * ri * ri * (2.0 * vs[2] * drd + vs[1] * dru);
            }
        }
        if (!dru_dx.empty()) {
            std::vector<double> div_u, div_d;
            differentiate_log_4th(v_sig_ru, h_step, div_u);
            differentiate_log_4th(v_sig_rd, h_step, div_d);
            const double r_cusp = 1.0e-3 / z;
            for (int i = 2; i < n_pts; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                const double ri = res.r[iu];
                const double inv_r2 = 1.0 / (ri * ri * ri);
                const double inner_w = (ri < r_cusp) ? (ri / r_cusp) * (ri / r_cusp) : 1.0;
                vx_up[iu] -= inner_w * div_u[iu] * inv_r2;
                vx_dn[iu] -= inner_w * div_d[iu] * inv_r2;
            }
            vx_up[1] = vx_up[2];
            vx_up[0] = vx_up[2];
            vx_dn[1] = vx_dn[2];
            vx_dn[0] = vx_dn[2];
        }

        // Compute total energy terms via 4th-order radial integration
        std::vector<double> f_enuc(static_cast<std::size_t>(n_pts));
        std::vector<double> f_coul(static_cast<std::size_t>(n_pts));
        std::vector<double> f_xc(static_cast<std::size_t>(n_pts));
        std::vector<double> f_vxrho(static_cast<std::size_t>(n_pts));
        for (int i = 0; i < n_pts; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const double ri = res.r[iu];
            const double w_vol = 4.0 * core::kPi * h_step * ri * ri * ri;
            f_enuc[iu] = -z * rho_tot[iu] * (4.0 * core::kPi * h_step * ri * ri);
            f_coul[iu] = 0.5 * rho_tot[iu] * vh[iu] * w_vol;
            f_xc[iu] = exc_dens[iu] * w_vol;
            f_vxrho[iu] = (rho_up[iu] * vx_up[iu] + rho_dn[iu] * vx_dn[iu]) * w_vol;
        }
        const double t_enuc = -2.0 * core::kPi * z * r0 * r0 * rho_tot[0];
        const double t_coul = (2.0 * core::kPi / 3.0) * r0 * r0 * r0 * rho_tot[0] * vh[0];
        const double t_xc = (4.0 * core::kPi / 3.0) * r0 * r0 * r0 * exc_dens[0];
        const double t_vx =
            (4.0 * core::kPi / 3.0) * r0 * r0 * r0 * (rho_up[0] * vx_up[0] + rho_dn[0] * vx_dn[0]);

        const double e_enuc = integrate_log_4th(f_enuc, t_enuc);
        const double e_coul = integrate_log_4th(f_coul, t_coul);
        const double e_xc = integrate_log_4th(f_xc, t_xc);
        const double int_vxrho = integrate_log_4th(f_vxrho, t_vx);
        const double e_kin = e_eig_sum - e_enuc - 2.0 * e_coul - int_vxrho;
        const double e_tot = e_kin + e_enuc + e_coul + e_xc;

        // Build output potentials & check convergence
        std::vector<double> v_out_up(static_cast<std::size_t>(n_pts));
        std::vector<double> v_out_dn(static_cast<std::size_t>(n_pts));
        double max_dv = 0.0;
        for (int i = 0; i < n_pts; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const double vnuc = -z / res.r[iu];
            v_out_up[iu] = vnuc + vh[iu] + vx_up[iu];
            v_out_dn[iu] = vnuc + vh[iu] + vx_dn[iu];
            // Weight by min(1, r) so -Z/r ULP noise at r_0 ~ 1e-6/Z does not mask convergence
            const double w_dv = std::min(1.0, res.r[iu]);
            max_dv = std::max(max_dv, w_dv * std::abs(v_out_up[iu] - v_up[iu]));
            if (spin_polarized) {
                max_dv = std::max(max_dv, w_dv * std::abs(v_out_dn[iu] - v_dn[iu]));
            }
        }

        v_good_up = v_up;
        v_good_dn = v_dn;
        v_good_out_up = v_out_up;
        v_good_out_dn = v_out_dn;

        res.rho_total = rho_tot;
        res.v_eff = v_up;
        res.v_hartree = vh;
        res.e_kin_ha = e_kin;
        res.e_enuc_ha = e_enuc;
        res.e_coul_ha = e_coul;
        res.e_xc_ha = e_xc;
        res.e_total_ha = e_tot;
        res.virial_ratio = -2.0 * e_kin / (e_enuc + e_coul + e_xc);
        res.scf_iterations = scf;

        if (scf > 3 && std::abs(e_tot - prev_etot) < 1.0e-10 && max_dv < 1.0e-7) {
            res.converged = true;
            break;
        }
        prev_etot = e_tot;

        // Pulay/DIIS mixing on potential residual (screened by 1/(1 + r) weight for stability)
        const std::size_t dim =
            spin_polarized ? static_cast<std::size_t>(2 * n_pts) : static_cast<std::size_t>(n_pts);
        std::vector<double> x_in(dim), r_vec(dim);
        for (int i = 0; i < n_pts; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            x_in[iu] = v_up[iu];
            r_vec[iu] = v_out_up[iu] - v_up[iu];
            if (spin_polarized) {
                x_in[static_cast<std::size_t>(n_pts) + iu] = v_dn[iu];
                r_vec[static_cast<std::size_t>(n_pts) + iu] = v_out_dn[iu] - v_dn[iu];
            }
        }
        hist_in.push_back(std::move(x_in));
        hist_res.push_back(std::move(r_vec));
        if (static_cast<int>(hist_in.size()) > hist_max) {
            hist_in.erase(hist_in.begin());
            hist_res.erase(hist_res.begin());
        }

        const int m = static_cast<int>(hist_in.size());
        const double alpha_mix = 0.25;
        if (m < 2) {
            for (int i = 0; i < n_pts; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                v_up[iu] += alpha_mix * (v_out_up[iu] - v_up[iu]);
                v_dn[iu] += alpha_mix * (v_out_dn[iu] - v_dn[iu]);
            }
            continue;
        }

        // Solve (m+1) x (m+1) DIIS normal equations with Tikhonov regularization
        const int sz = m + 1;
        std::vector<double> B(static_cast<std::size_t>(sz * sz), 0.0);
        std::vector<double> rhs(static_cast<std::size_t>(sz), 0.0);
        rhs[static_cast<std::size_t>(m)] = -1.0;
        for (int a = 0; a < m; ++a) {
            B[static_cast<std::size_t>(a * sz + m)] = -1.0;
            B[static_cast<std::size_t>(m * sz + a)] = -1.0;
            for (int b = a; b < m; ++b) {
                double dot = 0.0;
                for (int i = 0; i < n_pts; ++i) {
                    const auto iu = static_cast<std::size_t>(i);
                    const double s_r = res.r[iu] / (1.0 + 0.1 * res.r[iu]);
                    const double wt = s_r * s_r * h_step;
                    dot += wt * hist_res[static_cast<std::size_t>(a)][iu] *
                           hist_res[static_cast<std::size_t>(b)][iu];
                    if (spin_polarized) {
                        const auto j = static_cast<std::size_t>(n_pts) + iu;
                        dot += wt * hist_res[static_cast<std::size_t>(a)][j] *
                               hist_res[static_cast<std::size_t>(b)][j];
                    }
                }
                B[static_cast<std::size_t>(a * sz + b)] = dot;
                B[static_cast<std::size_t>(b * sz + a)] = dot;
            }
            B[static_cast<std::size_t>(a * sz + a)] += 1.0e-12;
        }
        // Gaussian elimination
        for (int i = 0; i < sz; ++i) {
            int piv = i;
            double mv = std::abs(B[static_cast<std::size_t>(i * sz + i)]);
            for (int r_idx = i + 1; r_idx < sz; ++r_idx) {
                const double v = std::abs(B[static_cast<std::size_t>(r_idx * sz + i)]);
                if (v > mv) {
                    mv = v;
                    piv = r_idx;
                }
            }
            if (piv != i) {
                for (int c = i; c < sz; ++c) {
                    std::swap(B[static_cast<std::size_t>(i * sz + c)],
                              B[static_cast<std::size_t>(piv * sz + c)]);
                }
                std::swap(rhs[static_cast<std::size_t>(i)], rhs[static_cast<std::size_t>(piv)]);
            }
            const double diag = B[static_cast<std::size_t>(i * sz + i)];
            if (std::abs(diag) < 1.0e-18) {
                continue;
            }
            for (int r_idx = i + 1; r_idx < sz; ++r_idx) {
                const double fac = B[static_cast<std::size_t>(r_idx * sz + i)] / diag;
                for (int c = i; c < sz; ++c) {
                    B[static_cast<std::size_t>(r_idx * sz + c)] -=
                        fac * B[static_cast<std::size_t>(i * sz + c)];
                }
                rhs[static_cast<std::size_t>(r_idx)] -= fac * rhs[static_cast<std::size_t>(i)];
            }
        }
        std::vector<double> c_diis(static_cast<std::size_t>(sz), 0.0);
        for (int i = sz - 1; i >= 0; --i) {
            const double diag = B[static_cast<std::size_t>(i * sz + i)];
            if (std::abs(diag) < 1.0e-18) {
                c_diis[static_cast<std::size_t>(i)] = 0.0;
                continue;
            }
            double s = rhs[static_cast<std::size_t>(i)];
            for (int j = i + 1; j < sz; ++j) {
                s -= B[static_cast<std::size_t>(i * sz + j)] * c_diis[static_cast<std::size_t>(j)];
            }
            c_diis[static_cast<std::size_t>(i)] = s / diag;
        }
        for (int i = 0; i < n_pts; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            double vu_new = 0.0;
            double vd_new = 0.0;
            for (int a = 0; a < m; ++a) {
                const double ca = c_diis[static_cast<std::size_t>(a)];
                vu_new += ca * (hist_in[static_cast<std::size_t>(a)][iu] +
                                alpha_mix * hist_res[static_cast<std::size_t>(a)][iu]);
                if (spin_polarized) {
                    const auto j = static_cast<std::size_t>(n_pts) + iu;
                    vd_new += ca * (hist_in[static_cast<std::size_t>(a)][j] +
                                    alpha_mix * hist_res[static_cast<std::size_t>(a)][j]);
                }
            }
            v_up[iu] = vu_new;
            v_dn[iu] = spin_polarized ? vd_new : vu_new;
        }
    }

    return res;
}

std::vector<double> zora_soc_radial_potential(const std::vector<double>& r, double h,
                                              const std::vector<double>& v_coulomb) {
    const std::size_t n = r.size();
    const double c2 = core::kSpeedOfLightAu * core::kSpeedOfLightAu;
    std::vector<double> a_fac(n);
    for (std::size_t i = 0; i < n; ++i) {
        a_fac[i] = c2 / std::max(1.0, 2.0 * c2 - v_coulomb[i]);
    }
    std::vector<double> out(n, 0.0);
    for (std::size_t i = 1; i + 1 < n; ++i) {
        out[i] = (a_fac[i + 1] - a_fac[i - 1]) / (2.0 * h) / (r[i] * r[i]);
    }
    if (n > 1) {
        out[0] = out[1];
    }
    return out;
}

std::vector<AtomicSocLevel> solve_atom_zora_soc_levels(int atomic_number, core::XCFunctional xc) {
    const RadialAtomResult atom =
        solve_all_electron_atom(atomic_number, xc, core::RelativisticMode::AtomicZora);
    const std::size_t n = atom.r.size();
    std::vector<double> v_coul(n);
    for (std::size_t i = 0; i < n; ++i) {
        v_coul[i] = -static_cast<double>(atomic_number) / atom.r[i] + atom.v_hartree[i];
    }
    const std::vector<double> v_so = zora_soc_radial_potential(atom.r, atom.h, v_coul);
    const double r_box = std::min(atom.r.back(), 40.0);
    std::vector<AtomicSocLevel> out;
    out.reserve(atom.shells.size());
    for (const auto& sh : atom.shells) {
        AtomicSocLevel lv;
        lv.n = sh.n;
        lv.l = sh.l;
        lv.eps_scalar_ha = sh.eigenvalue_ha;
        lv.eps_j_minus_ha = sh.eigenvalue_ha;
        lv.eps_j_plus_ha = sh.eigenvalue_ha;
        if (sh.l > 0) {
            for (const int jm : {-1, +1}) {
                const double chi =
                    (jm > 0) ? static_cast<double>(sh.l) : -static_cast<double>(sh.l + 1);
                std::vector<double> v_tot(atom.v_eff);
                for (std::size_t i = 0; i < n; ++i) {
                    v_tot[i] += chi * v_so[i];
                }
                double eps = 0.0;
                (void)solve_confined_orbital(atom.r, atom.h, v_tot, sh.n, sh.l,
                                             core::RelativisticMode::AtomicZora, r_box, 0.0, r_box,
                                             &eps, &v_coul);
                (jm > 0 ? lv.eps_j_plus_ha : lv.eps_j_minus_ha) = eps;
            }
        }
        out.push_back(lv);
    }
    return out;
}

} // namespace siesta_kokkos::species
