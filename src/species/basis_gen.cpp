/**
 * @file basis_gen.cpp
 * @brief Confined all-electron NAO, split-valence, polarization, and neutral-atom table builder.
 */

#include "siesta_kokkos/species/basis_gen.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/math_utils.hpp"
#include "siesta_kokkos/species/radial_basis_tools.hpp"
#include "siesta_kokkos/species/radial_solver.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace siesta_kokkos::species {

double radial_inner_product(const std::vector<double>& r, double h, const std::vector<double>& a,
                            const std::vector<double>& b) {
    double sum = 0.0;
    const std::size_t n = r.size();
    for (std::size_t i = 0; i < n; ++i) {
        const double ri = r[i];
        const double w = (i == 0 || i + 1 == n) ? 0.5 * h : h;
        sum += w * ri * ri * ri * a[i] * b[i];
    }
    return sum;
}

double radial_l2_norm(const std::vector<double>& r, double h, const std::vector<double>& rad) {
    return std::sqrt(std::max(0.0, radial_inner_product(r, h, rad, rad)));
}

namespace {

/// Minimum norm of the j = 1/2 radial function after projecting out the shell's zetas (D-018).
constexpr double kMinJResidual = 5.0e-3;
/// Radius below which R(r)/r^l is held constant in the reduced tables (Bohr).
constexpr double kReducedClampR = 1.0e-6;

void cumulative_forward_4th(const std::vector<double>& f, double init_val,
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

void cumulative_backward_4th(const std::vector<double>& f, std::vector<double>& out) {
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

double integrate_gregory_4th(const std::vector<double>& f_x, double tail0 = 0.0) {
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
    double sum = tail0 + (9.0 / 24.0) * f_x[0] + (28.0 / 24.0) * f_x[1] + (23.0 / 24.0) * f_x[2];
    for (int i = 3; i < n - 3; ++i) {
        sum += f_x[static_cast<std::size_t>(i)];
    }
    sum += (23.0 / 24.0) * f_x[static_cast<std::size_t>(n - 3)] +
           (28.0 / 24.0) * f_x[static_cast<std::size_t>(n - 2)] +
           (9.0 / 24.0) * f_x[static_cast<std::size_t>(n - 1)];
    return sum;
}

} // namespace

void apply_smooth_cutoff_taper(const std::vector<double>& r, double h, double r_cut,
                               double onset_ratio, std::vector<double>& rad) {
    if (r.empty() || rad.size() != r.size()) {
        return;
    }
    std::size_t i_zero = r.size() - 1;
    for (std::size_t i = 0; i < r.size(); ++i) {
        if (r[i] >= r_cut) {
            i_zero = i;
            break;
        }
    }
    const double r_cut_snapped = r[i_zero];
    const double r_on = onset_ratio * r_cut_snapped;
    const double span = r_cut_snapped - r_on;
    if (span > 0.0) {
        for (std::size_t i = 0; i < i_zero; ++i) {
            if (r[i] > r_on) {
                const double t = (r[i] - r_on) / span;
                const double q = 1.0 - t;
                const double s7 = q * q * q * q * (1.0 + t * (4.0 + t * (10.0 + 20.0 * t)));
                rad[i] *= s7 * s7;
            }
        }
    }
    for (std::size_t i = i_zero; i < rad.size(); ++i) {
        rad[i] = 0.0;
    }
    const double norm = radial_l2_norm(r, h, rad);
    if (norm > 1.0e-12) {
        for (double& v : rad) {
            v /= norm;
        }
    }
}

namespace {

core::RadialTable make_reduced_table(const std::vector<double>& r, double r0, double h, int n_qn,
                                     int l, int zeta, bool is_pol, bool is_core, double r_cut,
                                     const std::vector<double>& rad) {
    // Snap r_cut to the first radial grid node >= r_cut where rad[i] == 0 so cubic splines
    // vanish continuously at tbl.r_cut instead of truncating mid-interval with a step jump.
    std::size_t i_zero = r.size() - 1;
    for (std::size_t i = 0; i < r.size(); ++i) {
        if (r[i] >= r_cut) {
            i_zero = i;
            break;
        }
    }
    const double r_cut_snapped = r[i_zero];

    core::RadialTable tbl;
    tbl.r0 = r0;
    tbl.h = h;
    tbl.n_pts = static_cast<int>(r.size());
    tbl.l = l;
    tbl.r_cut = r_cut_snapped;
    tbl.n_quantum = n_qn;
    tbl.zeta = zeta;
    tbl.is_polarization = is_pol;
    tbl.is_core = is_core;
    tbl.values.resize(r.size(), 0.0);
    for (std::size_t i = 0; i < i_zero; ++i) {
        if (l == 0) {
            tbl.values[i] = rad[i];
        } else {
            tbl.values[i] = rad[i] / std::pow(r[i], l);
        }
    }
    // Hold R/r^l constant below kReducedClampR for l > 0 (the first nodes of the log grid, r0 =
    // 1e-6/Z). R-A2: at 1e-3 Bohr the clamp cut the r^(gamma-1-l) region of heavy ZORA p functions
    // (Pb atom 43 mHa scalar, 85 mHa with spin-orbit); from 1e-5 Bohr down the energy is converged
    // to 1e-6 Ha.
    if (l > 0 && tbl.n_pts > 4) {
        for (std::size_t i = 0; i < r.size(); ++i) {
            if (r[i] > kReducedClampR && i + 2 < r.size()) {
                for (std::size_t k = 0; k < i; ++k) {
                    tbl.values[k] = tbl.values[i];
                }
                break;
            }
        }
    }
    core::build_log_cubic_spline(tbl);
    return tbl;
}

} // namespace

std::vector<double> split_parabola_zeta(const std::vector<double>& r, double h,
                                        const std::vector<double>& rad_1z, int l,
                                        double target_split_norm, double& out_rc_z) {
    const std::size_t n = r.size();
    // Tail norm(i) = int_{r_i}^{r_cut} r^2 R_{1z}(r)^2 dr = int h r^3 R^2 di
    std::vector<double> tail(n, 0.0);
    double acc = 0.0;
    for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
        const auto iu = static_cast<std::size_t>(i);
        const double ri = r[iu];
        acc += h * ri * ri * ri * rad_1z[iu] * rad_1z[iu];
        tail[iu] = acc;
    }
    std::size_t im = 3;
    for (std::size_t i = 3; i + 3 < n; ++i) {
        if (tail[i] <= target_split_norm) {
            im = i;
            break;
        }
    }
    const double rm = r[im];
    out_rc_z = rm;
    const double r_val = rad_1z[im];
    const double dr_val = (rad_1z[im + 1] - rad_1z[im - 1]) / (r[im + 1] - r[im - 1]);
    const double rm_l = (l == 0) ? 1.0 : std::pow(rm, l);
    const double c1 = (rm * dr_val - static_cast<double>(l) * r_val) / (2.0 * rm_l * rm * rm);
    const double c2 = (r_val / rm_l) - c1 * rm * rm;

    std::vector<double> rad_z(n, 0.0);
    for (std::size_t i = 0; i < im; ++i) {
        const double ri = r[i];
        const double rl = (l == 0) ? 1.0 : std::pow(ri, l);
        rad_z[i] = rad_1z[i] - (c1 * ri * ri + c2) * rl;
    }
    const double norm = radial_l2_norm(r, h, rad_z);
    if (norm > 1.0e-12) {
        for (double& v : rad_z) {
            v /= norm;
        }
    }
    return rad_z;
}

namespace {

std::vector<double> solve_perturbative_polarization(const std::vector<double>& r, double h,
                                                    const std::vector<double>& v_eff, int l_parent,
                                                    double eps_parent,
                                                    const std::vector<double>& rad_parent,
                                                    double rc_parent, double v0_ha,
                                                    double ri_bohr) {
    // SIESTA POLgen on log grid: (H_{l+1} + V_conf - eps_parent) u_pol = -r u_parent
    const int l_pol = l_parent + 1;
    std::size_t n_act = 0;
    while (n_act < r.size() && r[n_act] < rc_parent) {
        ++n_act;
    }
    if (n_act < 12) {
        return std::vector<double>(r.size(), 0.0);
    }

    // Discretize radial Sturm-Liouville H_{l+1} in Euclidean measure psi_i = sqrt(h * r_i) * u_i
    const std::size_t m = n_act - 2;
    std::vector<double> w(n_act);
    for (std::size_t i = 0; i < n_act; ++i) {
        w[i] = h * r[i];
    }
    std::vector<double> diag(m, 0.0), off_u(m, 0.0), off_l(m, 0.0), rhs(m, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
        const std::size_t i = k + 1;
        const double ri = r[i];
        double v_c = v_eff[i];
        if (v0_ha > 0.0 && ri > ri_bohr && ri < rc_parent - 1.0e-8) {
            const double expo = -(rc_parent - ri_bohr) / std::max(ri - ri_bohr, 1.0e-12);
            if (expo > -500.0) {
                v_c += (v0_ha / (rc_parent - ri)) * std::exp(expo);
            }
        }
        const double c_left = 0.5 / std::max(r[i] - r[i - 1], 1.0e-18);
        const double c_right = 0.5 / std::max(r[i + 1] - r[i], 1.0e-18);
        diag[k] = 0.5 * static_cast<double>(l_pol * (l_pol + 1)) / (ri * ri) + v_c - eps_parent +
                  (c_left + c_right) / w[i];
        if (k + 1 < m) {
            const double off = -c_right / std::sqrt(w[i] * w[i + 1]);
            off_u[k] = off;
            off_l[k + 1] = off;
        }
        const double u_par = ri * rad_parent[i];
        rhs[k] = -ri * u_par * std::sqrt(w[i]);
    }

    // Thomas tridiagonal solve (with small diagonal shift guard)
    for (std::size_t k = 1; k < m; ++k) {
        const double d_prev = (std::abs(diag[k - 1]) > 1.0e-12) ? diag[k - 1] : 1.0e-12;
        const double fac = off_l[k] / d_prev;
        diag[k] -= fac * off_u[k - 1];
        rhs[k] -= fac * rhs[k - 1];
    }
    std::vector<double> psi(m, 0.0);
    psi[m - 1] = rhs[m - 1] / ((std::abs(diag[m - 1]) > 1.0e-12) ? diag[m - 1] : 1.0e-12);
    for (int k = static_cast<int>(m) - 2; k >= 0; --k) {
        const auto ku = static_cast<std::size_t>(k);
        psi[ku] = (rhs[ku] - off_u[ku] * psi[ku + 1]) /
                  ((std::abs(diag[ku]) > 1.0e-12) ? diag[ku] : 1.0e-12);
    }

    std::vector<double> rad_pol(r.size(), 0.0);
    for (std::size_t k = 0; k < m; ++k) {
        const std::size_t i = k + 1;
        rad_pol[i] = psi[k] / (r[i] * std::sqrt(w[i]));
    }
    const double norm = radial_l2_norm(r, h, rad_pol);
    if (norm > 1.0e-12) {
        for (double& v : rad_pol) {
            v /= norm;
        }
    }
    return rad_pol;
}

core::SpeciesData build_species_impl(const std::string& symbol, int atomic_number,
                                     const core::SCFConfig& config, const BasisGenOptions& opts,
                                     const std::vector<double>* explicit_rcuts) {
    const core::RelativisticMode atom_rel =
        (config.relativistic_mode == core::RelativisticMode::NonRelativistic)
            ? core::RelativisticMode::NonRelativistic
            : core::RelativisticMode::AtomicZora;

    const RadialAtomResult atom =
        solve_all_electron_atom(atomic_number, config.xc_functional, atom_rel, false);

    core::SpeciesData sp;
    sp.symbol = symbol.empty() ? atom.symbol : symbol;
    sp.atomic_number = atomic_number;
    sp.relativistic_mode = atom_rel;
    sp.frozen_core = opts.frozen_core;

    const int n_pts = static_cast<int>(atom.r.size());
    std::vector<double> v_zora_coul(static_cast<std::size_t>(n_pts), 0.0);
    for (int i = 0; i < n_pts; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        v_zora_coul[iu] = -static_cast<double>(atomic_number) / atom.r[iu] + atom.v_hartree[iu];
    }
    // Spin-orbit potential per unit <sigma.L> of the radial ZORA equation, (dA/dr) / r with
    // A = c^2 / (2c^2 - V_Coulomb); used for the j = l - 1/2 radial functions of ZORA-SOC bases.
    const bool soc_basis = (config.relativistic_mode == core::RelativisticMode::ZoraSoc);
    const bool core_j_half = opts.soc_core_j_half;
    const std::vector<double> v_so_unit =
        soc_basis ? zora_soc_radial_potential(atom.r, atom.h, v_zora_coul) : std::vector<double>{};
    std::vector<double> rho_free(static_cast<std::size_t>(n_pts), 0.0);
    std::vector<double> rho_core(static_cast<std::size_t>(n_pts), 0.0);
    double n_core_electrons = 0.0;
    double r_cut_max = 4.0;

    int n_val_shells = 0;
    // SIESTA convention: the polarization shell (l + 1) is attached to the outermost valence shell
    // (largest n, then largest l): 3s for Na/Mg, 3p for Al-Ar, 4s for Fe-Zn, 6p for Tl-Rn.
    int pol_n = 0;
    int pol_l = -1;
    for (const auto& sh : atom.shells) {
        if (!sh.is_core) {
            ++n_val_shells;
            if (sh.n > pol_n || (sh.n == pol_n && sh.l > pol_l)) {
                pol_n = sh.n;
                pol_l = sh.l;
            }
        }
    }
    const std::vector<int> spectrum_per_l =
        !opts.spectrum_per_l.empty()
            ? opts.spectrum_per_l
            : (opts.spectrum_tier > 0 ? spectrum_tier_counts(atomic_number, opts.spectrum_tier)
                                      : std::vector<int>{});
    const bool spectrum = !spectrum_per_l.empty();
    if (spectrum && explicit_rcuts != nullptr) {
        throw std::invalid_argument(
            "explicit valence_rcuts_bohr cannot be combined with a confined-spectrum basis.");
    }
    if (explicit_rcuts != nullptr && static_cast<int>(explicit_rcuts->size()) != n_val_shells) {
        throw std::invalid_argument(
            "explicit valence_rcuts_bohr size does not match element valence shell count.");
    }

    // Confinement radius at which the soft-confined shell rises by the energy shift shift_ha.
    auto energy_shift_radius = [&](const AtomicShellState& sh, double shift_ha) {
        double rc_lo = 3.5;
        double rc_hi = 12.0;
        double rc = 7.0;
        const double target_eps = sh.eigenvalue_ha + shift_ha;
        for (int b = 0; b < 28; ++b) {
            const double rc_mid = 0.5 * (rc_lo + rc_hi);
            double eps_mid = 0.0;
            (void)solve_confined_orbital(atom.r, atom.h, atom.v_eff, sh.n, sh.l, atom_rel, rc_mid,
                                         opts.soft_v0_ha, opts.soft_ri_ratio * rc_mid, &eps_mid,
                                         &v_zora_coul);
            if (eps_mid > target_eps) {
                rc_lo = rc_mid;
            } else {
                rc_hi = rc_mid;
            }
            rc = rc_mid;
        }
        return rc;
    };

    if (opts.semicore_zeta < 1 || opts.semicore_zeta > 3) {
        throw std::invalid_argument("semicore_zeta must be 1, 2 or 3.");
    }
    if (!(opts.taper_onset_ratio > 0.5 && opts.taper_onset_ratio <= 1.0)) {
        throw std::invalid_argument("taper_onset_ratio must be in (0.5, 1].");
    }
    int max_n = 0;
    for (const auto& sh : atom.shells) {
        max_n = std::max(max_n, sh.n);
    }
    // ZORA-SOC: j = l - 1/2 radial function of shell (n_qn, l) from the radial ZORA equation,
    // orthogonalised to the channel's functions chan and appended as zeta `zeta` (and to chan)
    // when enough of it is left (D-018: the scalar-relativistic functions shared by p1/2 and p3/2
    // underestimate 6p splittings by ~25 %; cf. p1/2 local orbitals in LAPW codes).
    auto add_j_half = [&](int n_qn, int l, double rc, std::vector<std::vector<double>>& chan,
                          int zeta) {
        std::vector<double> v_j(atom.v_eff);
        for (int i = 0; i < n_pts; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            v_j[iu] -= static_cast<double>(l + 1) * v_so_unit[iu]; // <sigma.L> = -(l + 1)
        }
        double eps_j = 0.0;
        auto rad_j =
            solve_confined_orbital(atom.r, atom.h, v_j, n_qn, l, atom_rel, rc, opts.soft_v0_ha,
                                   opts.soft_ri_ratio * rc, &eps_j, &v_zora_coul);
        apply_smooth_cutoff_taper(atom.r, atom.h, rc, opts.taper_onset_ratio, rad_j);
        // Orthonormal copy of the channel's functions, then project them out of rad_j.
        std::vector<std::vector<double>> ortho;
        for (std::vector<double> f : chan) {
            for (const auto& o : ortho) {
                const double ov = radial_inner_product(atom.r, atom.h, o, f);
                for (std::size_t i = 0; i < f.size(); ++i) {
                    f[i] -= ov * o[i];
                }
            }
            const double nf = radial_l2_norm(atom.r, atom.h, f);
            if (nf > 1.0e-10) {
                for (double& v : f) {
                    v /= nf;
                }
                ortho.push_back(std::move(f));
            }
        }
        for (const auto& o : ortho) {
            const double ov = radial_inner_product(atom.r, atom.h, o, rad_j);
            for (std::size_t i = 0; i < rad_j.size(); ++i) {
                rad_j[i] -= ov * o[i];
            }
        }
        const double resid = radial_l2_norm(atom.r, atom.h, rad_j);
        if (resid > kMinJResidual) {
            for (double& v : rad_j) {
                v /= resid;
            }
            sp.valence_orbitals.push_back(make_reduced_table(atom.r, atom.r0, atom.h, n_qn, l, zeta,
                                                             false, false, rc, rad_j));
            chan.push_back(std::move(rad_j));
        }
    };
    int val_idx = 0;
    for (const auto& sh : atom.shells) {
        if (sh.is_core) {
            double rc_core = 3.0;
            for (int i = n_pts - 1; i >= 0; --i) {
                const auto iu = static_cast<std::size_t>(i);
                if (std::abs(atom.r[iu] * sh.radial_r[iu]) > 1.0e-8) {
                    rc_core = std::clamp(atom.r[iu], 2.0, 5.0);
                    break;
                }
            }
            double eps_c = sh.eigenvalue_ha;
            auto rad_c = solve_confined_orbital(atom.r, atom.h, atom.v_eff, sh.n, sh.l, atom_rel,
                                                rc_core, opts.soft_v0_ha,
                                                opts.soft_ri_ratio * rc_core, &eps_c, &v_zora_coul);
            apply_smooth_cutoff_taper(atom.r, atom.h, rc_core, opts.taper_onset_ratio, rad_c);
            sp.core_orbitals.push_back(make_reduced_table(atom.r, atom.r0, atom.h, sh.n, sh.l, 1,
                                                          false, true, rc_core, rad_c));
            sp.core_eigenvalues_ha.push_back(eps_c);
            // Semicore split-norm zetas (A4): radial freedom for n_max - 1 s/p shells to relax.
            std::vector<std::vector<double>> core_chan{rad_c};
            int core_zeta = 1;
            if (sh.n == max_n - 1 && sh.l <= 1) {
                for (int zeta = 2; zeta <= opts.semicore_zeta; ++zeta) {
                    double rc_z = rc_core;
                    auto rad_z = split_parabola_zeta(
                        atom.r, atom.h, rad_c, sh.l,
                        zeta == 2 ? opts.split_norm_2z : opts.split_norm_3z, rc_z);
                    sp.valence_orbitals.push_back(make_reduced_table(
                        atom.r, atom.r0, atom.h, sh.n, sh.l, zeta, false, false, rc_z, rad_z));
                    core_chan.push_back(std::move(rad_z));
                    core_zeta = zeta;
                }
            }
            // ZORA-SOC: j = l - 1/2 function of every core shell with l >= 1 (2p1/2 ... 4f5/2).
            // With one scalar function shared by both j the core spinors are far from complete
            // (Bi atom 1.2 keV, W 0.64 keV, Fe 0.7 eV), and any neighbouring function with weight
            // at the nucleus lowers the energy variationally - a distance-dependent "spin-orbit
            // superposition error" (Bi2Se3: sigma_zz +132 GPa at tier2, +1.5 GPa scalar ZORA).
            if (soc_basis && core_j_half && sh.l >= 1) {
                add_j_half(sh.n, sh.l, rc_core, core_chan, core_zeta + 1);
            }
            n_core_electrons += sh.occ;
            for (int i = 0; i < n_pts; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                const double contrib = sh.occ * rad_c[iu] * rad_c[iu] / (4.0 * core::kPi);
                rho_free[iu] += contrib;
                rho_core[iu] += contrib;
            }
            r_cut_max = std::max(r_cut_max, sp.core_orbitals.back().r_cut);
            continue;
        }

        if (spectrum) {
            continue; // valence functions are built below from the confined spectrum
        }
        double rc_1z = 7.0;
        if (explicit_rcuts != nullptr) {
            rc_1z = std::clamp((*explicit_rcuts)[static_cast<std::size_t>(val_idx)], 2.5, 14.0);
        } else {
            rc_1z = energy_shift_radius(sh, energy_shift_for_species(atomic_number, opts));
        }
        ++val_idx;

        double eps_1z = 0.0;
        auto rad_1z = solve_confined_orbital(atom.r, atom.h, atom.v_eff, sh.n, sh.l, atom_rel,
                                             rc_1z, opts.soft_v0_ha, opts.soft_ri_ratio * rc_1z,
                                             &eps_1z, &v_zora_coul);
        apply_smooth_cutoff_taper(atom.r, atom.h, rc_1z, opts.taper_onset_ratio, rad_1z);
        sp.valence_orbitals.push_back(make_reduced_table(atom.r, atom.r0, atom.h, sh.n, sh.l, 1,
                                                         false, false, rc_1z, rad_1z));
        std::size_t n_zeta_shell = 1;
        std::vector<std::vector<double>> shell_rads{rad_1z};
        for (int i = 0; i < n_pts; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            rho_free[iu] += sh.occ * rad_1z[iu] * rad_1z[iu] / (4.0 * core::kPi);
        }
        r_cut_max = std::max(r_cut_max, sp.valence_orbitals.back().r_cut);

        // Multiple-zeta splitting (DZ / TZ)
        if (opts.tier != BasisTier::SZ) {
            double rc_2z = rc_1z;
            auto rad_2z =
                split_parabola_zeta(atom.r, atom.h, rad_1z, sh.l, opts.split_norm_2z, rc_2z);
            sp.valence_orbitals.push_back(make_reduced_table(atom.r, atom.r0, atom.h, sh.n, sh.l, 2,
                                                             false, false, rc_2z, rad_2z));
            ++n_zeta_shell;
            shell_rads.push_back(rad_2z);
        }
        if (opts.tier == BasisTier::TZP) {
            double rc_3z = rc_1z;
            auto rad_3z =
                split_parabola_zeta(atom.r, atom.h, rad_1z, sh.l, opts.split_norm_3z, rc_3z);
            sp.valence_orbitals.push_back(make_reduced_table(atom.r, atom.r0, atom.h, sh.n, sh.l, 3,
                                                             false, false, rc_3z, rad_3z));
            ++n_zeta_shell;
            shell_rads.push_back(rad_3z);
        }

        // ZORA-SOC: j = 1/2 radial function for valence p shells. The scalar-relativistic radial
        // functions are shared by p1/2 and p3/2, which underestimates 6p splittings by ~25 %
        // (D-018); the j = 1/2 solution of the radial ZORA equation, orthogonalised to the shell's
        // zetas, restores the missing radial freedom (cf. p1/2 local orbitals in LAPW codes).
        if (soc_basis && sh.l == 1) {
            add_j_half(sh.n, sh.l, rc_1z, shell_rads, static_cast<int>(n_zeta_shell) + 1);
        }

        // Polarization shell on the outermost valence shell for DZP/TZP
        if ((opts.tier == BasisTier::DZP || opts.tier == BasisTier::TZP) && sh.l <= 1 &&
            sh.n >= 1) {
            if (sh.n == pol_n && sh.l == pol_l) {
                auto rad_pol = solve_perturbative_polarization(
                    atom.r, atom.h, atom.v_eff, sh.l, eps_1z, rad_1z, rc_1z, opts.soft_v0_ha,
                    opts.soft_ri_ratio * rc_1z);
                apply_smooth_cutoff_taper(atom.r, atom.h, rc_1z, opts.taper_onset_ratio, rad_pol);
                sp.valence_orbitals.push_back(make_reduced_table(
                    atom.r, atom.r0, atom.h, sh.n, sh.l + 1, 1, true, false, rc_1z, rad_pol));
            }
        }
    }

    // Confined-spectrum basis (A8): for each l the lowest N_l eigenstates (above the core shells)
    // of the free-atom radial Hamiltonian in one soft-confining sphere. Per l they are orthogonal
    // and complete inside the sphere as N_l grows; the occupied valence shells are the lowest ones.
    if (spectrum) {
        double rc_s = opts.spectrum_rc_bohr;
        if (rc_s <= 0.0) {
            for (const auto& sh : atom.shells) {
                if (!sh.is_core && sh.n == pol_n && sh.l == pol_l) {
                    rc_s = energy_shift_radius(sh, opts.spectrum_shift_ha);
                }
            }
        }
        rc_s = std::clamp(rc_s, 2.5, 14.0);
        int l_top = static_cast<int>(spectrum_per_l.size()) - 1;
        for (const auto& sh : atom.shells) {
            l_top = std::max(l_top, sh.is_core ? -1 : sh.l);
        }
        for (int l = 0; l <= l_top; ++l) {
            int n_core_l = 0;
            int n_val_l = 0;
            for (const auto& sh : atom.shells) {
                if (sh.l == l) {
                    ++(sh.is_core ? n_core_l : n_val_l);
                }
            }
            const int requested = (static_cast<std::size_t>(l) < spectrum_per_l.size())
                                      ? spectrum_per_l[static_cast<std::size_t>(l)]
                                      : 0;
            const int count = std::max(requested, n_val_l);
            std::vector<std::vector<double>> chan_rads;
            for (int k = 0; k < count; ++k) {
                const int n_qn = l + 1 + n_core_l + k;
                double eps_k = 0.0;
                auto rad = solve_confined_orbital(atom.r, atom.h, atom.v_eff, n_qn, l, atom_rel,
                                                  rc_s, opts.soft_v0_ha, opts.soft_ri_ratio * rc_s,
                                                  &eps_k, &v_zora_coul);
                apply_smooth_cutoff_taper(atom.r, atom.h, rc_s, opts.taper_onset_ratio, rad);
                const AtomicShellState* occ_shell = nullptr;
                for (const auto& sh : atom.shells) {
                    if (!sh.is_core && sh.n == n_qn && sh.l == l) {
                        occ_shell = &sh;
                    }
                }
                sp.valence_orbitals.push_back(make_reduced_table(atom.r, atom.r0, atom.h, n_qn, l,
                                                                 k + 1, occ_shell == nullptr, false,
                                                                 rc_s, rad));
                chan_rads.push_back(rad);
                if (occ_shell != nullptr) {
                    for (int i = 0; i < n_pts; ++i) {
                        const auto iu = static_cast<std::size_t>(i);
                        rho_free[iu] += occ_shell->occ * rad[iu] * rad[iu] / (4.0 * core::kPi);
                    }
                }
                r_cut_max = std::max(r_cut_max, sp.valence_orbitals.back().r_cut);
            }
            // ZORA-SOC: j = 1/2 functions of the occupied valence p shells, as in DZP/TZP (R-P8).
            if (soc_basis && l == 1) {
                for (int k = 0; k < n_val_l; ++k) {
                    add_j_half(l + 1 + n_core_l + k, l, rc_s, chan_rads, count + 1 + k);
                }
            }
        }
    }

    if (n_core_electrons > 0.0) {
        double q_core_int = 0.0;
        for (int i = 0; i < n_pts; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const double ri = atom.r[iu];
            const double w_v = 4.0 * core::kPi * atom.h * ri * ri * ri;
            q_core_int += w_v * rho_core[iu];
        }
        if (q_core_int > 0.0) {
            const double core_sc = n_core_electrons / q_core_int;
            for (double& v : rho_core) {
                v *= core_sc;
            }
        }
        double rc_core_dens = r_cut_max;
        for (int i = n_pts - 1; i >= 0; --i) {
            if (rho_core[static_cast<std::size_t>(i)] > 1.0e-12) {
                rc_core_dens = std::clamp(atom.r[static_cast<std::size_t>(i)], 2.0, r_cut_max);
                break;
            }
        }
        sp.core_density = make_reduced_table(atom.r, atom.r0, atom.h, 0, 0, 1, false, true,
                                             rc_core_dens, rho_core);
    }

    // Recompute exact Hartree potential of confined neutral free-atom density
    std::vector<double> f_in(static_cast<std::size_t>(n_pts));
    std::vector<double> f_out(static_cast<std::size_t>(n_pts));
    for (int i = 0; i < n_pts; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const double ri = atom.r[iu];
        f_in[iu] = 4.0 * core::kPi * atom.h * ri * ri * ri * rho_free[iu];
        f_out[iu] = 4.0 * core::kPi * atom.h * ri * ri * rho_free[iu];
    }
    const double q0 = (4.0 * core::kPi / 3.0) * atom.r0 * atom.r0 * atom.r0 * rho_free[0];
    std::vector<double> q_in;
    std::vector<double> t_out;
    cumulative_forward_4th(f_in, q0, q_in);
    cumulative_backward_4th(f_out, t_out);

    const double q_total = q_in.back();
    const double norm_scale =
        (q_total > 0.0) ? (static_cast<double>(atomic_number) / q_total) : 1.0;
    std::vector<double> v_free(static_cast<std::size_t>(n_pts), 0.0);
    std::vector<double> f_coul(static_cast<std::size_t>(n_pts), 0.0);
    std::vector<double> f_enuc(static_cast<std::size_t>(n_pts), 0.0);
    const double z_d = static_cast<double>(atomic_number);
    double vh_0 = 0.0;
    for (int i = 0; i < n_pts; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        rho_free[iu] *= norm_scale;
        const double ri = atom.r[iu];
        const double vh_i = norm_scale * (q_in[iu] / ri + t_out[iu]);
        if (i == 0) {
            vh_0 = vh_i;
        }
        const double vnuc_i = -z_d / ri;
        v_free[iu] = (ri < r_cut_max) ? (vnuc_i + vh_i) : 0.0;
        const double w_v = 4.0 * core::kPi * atom.h * ri * ri * ri;
        f_coul[iu] = 0.5 * rho_free[iu] * vh_i * w_v;
        f_enuc[iu] = rho_free[iu] * vnuc_i * w_v;
    }
    const double tip_coul =
        0.5 * (4.0 * core::kPi / 3.0) * atom.r0 * atom.r0 * atom.r0 * rho_free[0] * vh_0;
    const double tip_enuc = -2.0 * core::kPi * z_d * atom.r0 * atom.r0 * rho_free[0];
    const double e_coul_free = integrate_gregory_4th(f_coul, tip_coul);
    const double e_enuc_free = integrate_gregory_4th(f_enuc, tip_enuc);

    sp.one_centre_self_energy = e_coul_free + e_enuc_free;
    sp.free_atom_density =
        make_reduced_table(atom.r, atom.r0, atom.h, 0, 0, 1, false, false, r_cut_max, rho_free);
    sp.free_atom_potential =
        make_reduced_table(atom.r, atom.r0, atom.h, 0, 0, 1, false, false, r_cut_max, v_free);
    sp.validate();
    return sp;
}

} // namespace

AllElectronSpeciesGenerator::AllElectronSpeciesGenerator(BasisGenOptions options)
    : options_(std::move(options)) {}

double energy_shift_for_species(int z, const BasisGenOptions& options) noexcept {
    if ((z >= 21 && z <= 30) || (z >= 39 && z <= 48) || (z >= 72 && z <= 80)) {
        return options.energy_shift_tm_ha;
    }
    if ((z >= 57 && z <= 71) || (z >= 89 && z <= 103)) {
        return options.energy_shift_heavy_ha;
    }
    return options.energy_shift_ha;
}

std::vector<int> spectrum_tier_counts(int atomic_number, int tier) {
    if (tier < 1) {
        throw std::invalid_argument("confined-spectrum tier must be >= 1.");
    }
    constexpr int kMaxSpectrumL = 4;
    std::vector<int> n_val(kMaxSpectrumL + 1, 0);
    int l_val = 0;
    for (const auto& sh : element_shell_configuration(atomic_number)) {
        if (!sh.is_core) {
            ++n_val[static_cast<std::size_t>(sh.l)];
            l_val = std::max(l_val, sh.l);
        }
    }
    std::vector<int> counts;
    for (int l = 0; l <= kMaxSpectrumL; ++l) {
        const int c =
            (l <= l_val) ? n_val[static_cast<std::size_t>(l)] + tier : tier + l_val - l + 1;
        if (c <= 0) {
            break;
        }
        counts.push_back(c);
    }
    return counts;
}

core::SpeciesData
AllElectronSpeciesGenerator::generate_species(const std::string& symbol, int atomic_number,
                                              const core::SCFConfig& config) const {
    return build_species_impl(symbol, atomic_number, config, options_, nullptr);
}

core::SpeciesData AllElectronSpeciesGenerator::generate_species_with_rcuts(
    const std::string& symbol, int atomic_number, const core::SCFConfig& config,
    const std::vector<double>& valence_rcuts_bohr) const {
    return build_species_impl(symbol, atomic_number, config, options_, &valence_rcuts_bohr);
}

std::vector<double>
AllElectronSpeciesGenerator::default_valence_rcuts(int atomic_number,
                                                   const core::SCFConfig& config) const {
    const core::SpeciesData sp = generate_species("", atomic_number, config);
    std::vector<double> rcuts;
    for (const auto& orb : sp.valence_orbitals) {
        if (orb.zeta == 1 && !orb.is_polarization) {
            rcuts.push_back(orb.r_cut);
        }
    }
    return rcuts;
}

void select_frozen_core_electrons(core::SpeciesData& species, int n_core_electrons) {
    if (n_core_electrons < 0) {
        throw std::invalid_argument("frozen core electron count must be >= 0.");
    }
    const std::size_t n_sh = species.core_orbitals.size();
    species.core_shell_frozen.assign(n_sh, 0);
    species.frozen_core = n_core_electrons > 0;
    if (n_core_electrons == 0) {
        return;
    }
    std::vector<std::size_t> order(n_sh);
    for (std::size_t i = 0; i < n_sh; ++i) {
        order[i] = i;
    }
    // Innermost shells first in (n, l) order, as pseudopotential cores are defined (W: 4f is in
    // the PseudoDojo core although it lies above 5s5p in energy).
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const auto& sa = species.core_orbitals[a];
        const auto& sb = species.core_orbitals[b];
        return sa.n_quantum != sb.n_quantum ? sa.n_quantum < sb.n_quantum : sa.l < sb.l;
    });
    int n_e = 0;
    for (const std::size_t i : order) {
        if (n_e == n_core_electrons) {
            break;
        }
        species.core_shell_frozen[i] = 1;
        n_e += 2 * (2 * species.core_orbitals[i].l + 1);
    }
    if (n_e != n_core_electrons) {
        int n_all = 0;
        for (const auto& sh : species.core_orbitals) {
            n_all += 2 * (2 * sh.l + 1);
        }
        throw std::invalid_argument(
            "frozen core of " + std::to_string(n_core_electrons) + " electrons for species '" +
            species.symbol + "' does not end at a closed core shell (core shells in (n, l) " +
            "order hold up to " + std::to_string(n_all) + " electrons).");
    }
}

core::BasisData
AllElectronSpeciesGenerator::build_basis(const core::Structure& structure,
                                         const std::vector<core::SpeciesData>& species) const {
    structure.validate();
    for (const auto& sp : species) {
        sp.validate();
    }

    core::BasisData basis;
    const int nat = structure.n_atoms();
    for (int ia = 0; ia < nat; ++ia) {
        const int isp = structure.species_indices[static_cast<std::size_t>(ia)];
        const auto& sp = species[static_cast<std::size_t>(isp)];
        auto append_shells = [&](const std::vector<core::RadialTable>& shells, bool is_core) {
            for (std::size_t ish = 0; ish < shells.size(); ++ish) {
                const auto& sh = shells[ish];
                const bool frozen =
                    is_core && sp.frozen_core &&
                    (sp.core_shell_frozen.empty() || sp.core_shell_frozen[ish] != 0);
                for (int m = -sh.l; m <= sh.l; ++m) {
                    basis.atom_of_orb.push_back(ia);
                    basis.species_of_orb.push_back(isp);
                    basis.l_of_orb.push_back(sh.l);
                    basis.m_of_orb.push_back(m);
                    basis.zeta_of_orb.push_back(sh.zeta);
                    basis.is_core_orb.push_back(is_core ? 1 : 0);
                    basis.is_frozen_orb.push_back(frozen ? 1 : 0);
                    basis.rcut_of_orb.push_back(sh.r_cut);
                    ++basis.n_orb;
                }
            }
        };
        append_shells(sp.core_orbitals, true);
        append_shells(sp.valence_orbitals, false);
    }
    basis.sync_to_device();
    return basis;
}

} // namespace siesta_kokkos::species
