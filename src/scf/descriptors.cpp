/**
 * @file descriptors.cpp
 * @brief Physics-informed SCF conditioning descriptors and cold-start parameter recommender.
 */

#include "siesta_kokkos/scf/descriptors.hpp"
#include "siesta_kokkos/core/constants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace siesta_kokkos::scf {

namespace {

constexpr double kVacuumAtomRadiusBohr = 3.0;

/// Pauling electronegativity of Z = 1-86 (CRC Handbook; values in parentheses there, Pm Eu Tb
/// Yb, are estimates). He, Ne and Ar have none and take Kr's 3.00 (OPEN_ISSUES R-A6: the table
/// covered 15 elements, the rest defaulted to 1.90).
double pauling_en(int z) noexcept {
    static constexpr std::array<double, 87> kEn = {
        0.0,                                                                    // -
        2.20, 3.00,                                                             // H-He
        0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, 3.00,                         // Li-Ne
        0.93, 1.31, 1.61, 1.90, 2.19, 2.58, 3.16, 3.00,                         // Na-Ar
        0.82, 1.00, 1.36, 1.54, 1.63, 1.66, 1.55, 1.83, 1.88, 1.91, 1.90, 1.65, // K-Zn
        1.81, 2.01, 2.18, 2.55, 2.96, 3.00,                                     // Ga-Kr
        0.82, 0.95, 1.22, 1.33, 1.60, 2.16, 1.90, 2.20, 2.28, 2.20, 1.93, 1.69, // Rb-Cd
        1.78, 1.96, 2.05, 2.10, 2.66, 2.60,                                     // In-Xe
        0.79, 0.89, 1.10, 1.12, 1.13, 1.14, 1.13, 1.17, 1.20, 1.20, 1.10, 1.22, // Cs-Dy
        1.23, 1.24, 1.25, 1.10, 1.27,                                           // Ho-Lu
        1.30, 1.50, 2.36, 1.90, 2.20, 2.20, 2.28, 2.54, 2.00,                   // Hf-Hg
        1.62, 2.33, 2.02, 2.00, 2.20, 2.20,                                     // Tl-Rn
    };
    return (z >= 1 && z <= 86) ? kEn[static_cast<std::size_t>(z)] : 1.90;
}

} // namespace

double estimate_vacuum_fraction(const core::Structure& structure) {
    structure.validate();
    const auto B = structure.reciprocal_cell();
    const int n_atoms = structure.n_atoms();

    double keep = 1.0;
    for (int alpha = 0; alpha < 3; ++alpha) {
        const auto au = static_cast<std::size_t>(alpha);
        // Plane spacing d_alpha = 2*pi / ||B_alpha|| (since A^T B = 2*pi I)
        const double bx = B[3 * au + 0];
        const double by = B[3 * au + 1];
        const double bz = B[3 * au + 2];
        const double b_norm = std::sqrt(bx * bx + by * by + bz * bz);
        const double d_alpha = (2.0 * core::kPi) / std::max(b_norm, 1.0e-12);

        double max_gap = 1.0;
        if (n_atoms > 0) {
            std::vector<double> frac(static_cast<std::size_t>(n_atoms), 0.0);
            for (int ia = 0; ia < n_atoms; ++ia) {
                const auto& pos = structure.positions[static_cast<std::size_t>(ia)];
                const double s = (bx * pos[0] + by * pos[1] + bz * pos[2]) / (2.0 * core::kPi);
                double w = s - std::floor(s);
                if (w >= 1.0) {
                    w -= 1.0;
                }
                frac[static_cast<std::size_t>(ia)] = w;
            }
            std::sort(frac.begin(), frac.end());
            max_gap = 0.0;
            for (int ia = 0; ia + 1 < n_atoms; ++ia) {
                max_gap = std::max(max_gap, frac[static_cast<std::size_t>(ia + 1)] -
                                                frac[static_cast<std::size_t>(ia)]);
            }
            max_gap = std::max(max_gap, (frac.front() + 1.0) - frac.back());
        }

        const double empty = std::max(0.0, max_gap * d_alpha - 2.0 * kVacuumAtomRadiusBohr);
        keep *= 1.0 - std::min(empty / d_alpha, 1.0);
    }

    return std::clamp(1.0 - keep, 0.0, 0.95);
}

ConditioningDescriptors estimate_conditioning_descriptors(const core::Structure& structure,
                                                          const core::BasisData& basis,
                                                          const core::SCFConfig& config,
                                                          double net_charge) {
    structure.validate();
    basis.validate();
    config.validate();

    const auto& A = structure.cell;
    double l_eff = 0.0;
    for (int col = 0; col < 3; ++col) {
        const double ax = A[static_cast<std::size_t>(3 * col + 0)];
        const double ay = A[static_cast<std::size_t>(3 * col + 1)];
        const double az = A[static_cast<std::size_t>(3 * col + 2)];
        l_eff = std::max(l_eff, std::sqrt(ax * ax + ay * ay + az * az));
    }
    const double vol = std::max(structure.volume(), 1.0);
    const double vac_frac = estimate_vacuum_fraction(structure);

    // Valence electrons set the Thomas-Fermi screening: nuclear charges minus the core shells
    // (two electrons per core orbital of the basis; OPEN_ISSUES R-A6, the total Z was used).
    double n_elec = 0.0;
    for (int z : structure.atomic_numbers) {
        n_elec += static_cast<double>(z);
    }
    for (int c : basis.is_core_orb) {
        n_elec -= (c != 0) ? 2.0 : 0.0;
    }
    n_elec = std::max(n_elec - net_charge, 0.5);
    const double active_vol = vol * std::max(1.0 - vac_frac, 0.1);
    const double n_avg = n_elec / active_vol;
    const double k_f = std::cbrt(3.0 * core::kPi * core::kPi * n_avg);
    const double k_tf = std::sqrt(4.0 * k_f / core::kPi);
    const double ratio = (k_tf * l_eff) / (2.0 * core::kPi);
    const double kappa_eps = 1.0 + ratio * ratio;

    const int n_orb = std::max(basis.n_orb, 1);
    int n_d = 0;
    int n_f = 0;
    for (int l : basis.l_of_orb) {
        if (l == 2) {
            ++n_d;
        } else if (l >= 3) {
            ++n_f;
        }
    }
    const double f_d = static_cast<double>(n_d) / static_cast<double>(n_orb);
    const double f_f = static_cast<double>(n_f) / static_cast<double>(n_orb);
    const double df_stiff = f_d + 1.5 * f_f;

    double en_var = 0.0;
    const int n_atoms = structure.n_atoms();
    if (n_atoms > 1) {
        double mean = 0.0;
        for (int z : structure.atomic_numbers) {
            mean += pauling_en(z);
        }
        mean /= static_cast<double>(n_atoms);
        for (int z : structure.atomic_numbers) {
            const double diff = pauling_en(z) - mean;
            en_var += diff * diff;
        }
        en_var /= static_cast<double>(n_atoms);
    }

    const bool all_pbc = structure.pbc[0] && structure.pbc[1] && structure.pbc[2];
    const bool is_slab_or_mol = (!all_pbc) || (vac_frac > 0.35);

    ConditioningDescriptors desc;
    desc.kappa_eps = kappa_eps;
    desc.l_eff_bohr = l_eff;
    desc.df_stiffness = df_stiff;
    desc.vacuum_fraction = vac_frac;
    desc.en_variance = en_var;
    desc.is_slab_or_molecule = is_slab_or_mol;
    desc.nspin = config.nspin;
    return desc;
}

RecommendedSCFParams recommend_scf_defaults(const core::Structure& structure,
                                            const core::BasisData& basis,
                                            const core::SCFConfig& config, double net_charge) {
    const auto desc = estimate_conditioning_descriptors(structure, basis, config, net_charge);

    double denom =
        1.0 + 0.55 * std::log1p(desc.kappa_eps) + 2.2 * desc.df_stiffness + 0.5 * desc.en_variance;
    if (desc.nspin == 4 || desc.nspin == 8) {
        denom += 0.4;
    }
    const double w_auto = std::clamp(0.28 / denom, 0.020, 0.250);

    int n_hist_auto = 6;
    if (desc.kappa_eps > 4.0 || desc.df_stiffness > 0.15 || desc.is_slab_or_molecule) {
        n_hist_auto = 8;
    }
    if (desc.nspin == 4 || desc.nspin == 8 || (desc.df_stiffness > 0.25 && desc.kappa_eps > 6.0)) {
        n_hist_auto = 10;
    }
    n_hist_auto = std::clamp(n_hist_auto, 4, 12);

    const double reg = (desc.is_slab_or_molecule || desc.nspin >= 4) ? 1.5e-3 : 1.0e-3;

    RecommendedSCFParams rec;
    rec.w_base = w_auto;
    rec.n_hist = n_hist_auto;
    rec.tikhonov_reg = reg;
    rec.mixing_mode = core::MixingMode::Hamiltonian;
    rec.spin_mixing_mode =
        (config.nspin > 1) ? core::SpinMixingMode::Decoupled : core::SpinMixingMode::Coupled;
    rec.descriptors = desc;
    return rec;
}

} // namespace siesta_kokkos::scf
