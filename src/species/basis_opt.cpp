/**
 * @file basis_opt.cpp
 * @brief Junquera basis-enthalpy optimizer implementation (Nelder-Mead simplex & Powell).
 */

#include "siesta_kokkos/species/basis_opt.hpp"
#include "siesta_kokkos/core/constants.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace siesta_kokkos::species {

namespace {

struct OptLayout {
    int n_species = 0;
    std::vector<int> species_z;
    std::vector<int> species_mult;
    std::vector<std::pair<int, int>> param_ranges; // [begin, end) per species
    int dim = 0;
};

OptLayout build_opt_layout(const core::Structure& structure, const core::SCFConfig& config,
                           const AllElectronSpeciesGenerator& gen, std::vector<double>& init_x) {
    OptLayout layout;
    layout.n_species = static_cast<int>(structure.species_labels.size());
    layout.species_z.assign(static_cast<std::size_t>(layout.n_species), -1);
    layout.species_mult.assign(static_cast<std::size_t>(layout.n_species), 0);
    for (int ia = 0; ia < structure.n_atoms(); ++ia) {
        const auto iu = static_cast<std::size_t>(ia);
        const int isp = structure.species_indices[iu];
        const auto ispu = static_cast<std::size_t>(isp);
        const int z = structure.atomic_numbers[iu];
        if (layout.species_z[ispu] < 0) {
            layout.species_z[ispu] = z;
        } else if (layout.species_z[ispu] != z) {
            throw std::invalid_argument(
                "Inconsistent atomic numbers for atoms sharing species index.");
        }
        ++layout.species_mult[ispu];
    }

    init_x.clear();
    layout.param_ranges.resize(static_cast<std::size_t>(layout.n_species));
    for (int isp = 0; isp < layout.n_species; ++isp) {
        const auto ispu = static_cast<std::size_t>(isp);
        if (layout.species_z[ispu] < 1) {
            throw std::invalid_argument("Every species index must correspond to an atom.");
        }
        const int beg = static_cast<int>(init_x.size());
        const auto rcs = gen.default_valence_rcuts(layout.species_z[ispu], config);
        init_x.insert(init_x.end(), rcs.begin(), rcs.end());
        const int end = static_cast<int>(init_x.size());
        layout.param_ranges[ispu] = {beg, end};
    }
    layout.dim = static_cast<int>(init_x.size());
    return layout;
}

} // namespace

BasisOptResult optimize_basis_enthalpy(const core::Structure& structure,
                                       const core::SCFConfig& config,
                                       const scf::SCFRunOptions& scf_options,
                                       const BasisOptConfig& opt_config) {
    structure.validate();
    config.validate();
    if (opt_config.pressure_ha_per_bohr3 < 0.0 || opt_config.max_evals < 1 ||
        opt_config.tol_ha <= 0.0 || opt_config.min_rcut_bohr < 2.5 ||
        opt_config.max_rcut_bohr <= opt_config.min_rcut_bohr) {
        throw std::invalid_argument("Invalid BasisOptConfig parameter bounds.");
    }

    AllElectronSpeciesGenerator gen(opt_config.base_basis_options);
    std::vector<double> init_x;
    const OptLayout layout = build_opt_layout(structure, config, gen, init_x);
    const int d = layout.dim;
    if (d == 0) {
        throw std::invalid_argument("No optimizable valence shells found.");
    }

    scf::SCFRunOptions eval_opts = scf_options;
    eval_opts.basis_options = opt_config.base_basis_options;
    eval_opts.compute_forces_stress = false;
    const scf::SCFDriver driver;

    auto clamp_vec = [&](std::vector<double> v) {
        for (double& x : v) {
            x = std::clamp(x, opt_config.min_rcut_bohr, opt_config.max_rcut_bohr);
        }
        return v;
    };

    BasisOptResult res;
    res.species_param_ranges = layout.param_ranges;
    res.initial_rcuts = clamp_vec(init_x);
    res.optimal_rcuts = res.initial_rcuts;
    res.optimal_enthalpy_ha = std::numeric_limits<double>::infinity();

    auto evaluate_candidate = [&](const std::vector<double>& raw_x, double& out_e) -> double {
        const auto x = clamp_vec(raw_x);
        std::vector<core::SpeciesData> sp_vec(static_cast<std::size_t>(layout.n_species));
        double pv_term = 0.0;
        const double four_pi_3 = (4.0 / 3.0) * core::kPi;
        for (int isp = 0; isp < layout.n_species; ++isp) {
            const auto ispu = static_cast<std::size_t>(isp);
            const auto [beg, end] = layout.param_ranges[ispu];
            const std::vector<double> rc_sp(x.begin() + beg, x.begin() + end);
            sp_vec[ispu] = gen.generate_species_with_rcuts(structure.species_labels[ispu],
                                                           layout.species_z[ispu], config, rc_sp);
            // Per-species frozen cores (D-026), as SCFDriver::run applies them.
            const auto fc = scf_options.frozen_core_electrons.find(structure.species_labels[ispu]);
            if (fc != scf_options.frozen_core_electrons.end()) {
                select_frozen_core_electrons(sp_vec[ispu], fc->second);
            }
            for (double rc : rc_sp) {
                pv_term += opt_config.pressure_ha_per_bohr3 *
                           static_cast<double>(layout.species_mult[ispu]) * four_pi_3 * rc * rc *
                           rc;
            }
        }
        const auto scf_res = driver.run_with_species(structure, sp_vec, config, eval_opts);
        ++res.n_evals;
        if (scf_res.state.outcome == core::SCFOutcome::NumericalBreakdown ||
            !std::isfinite(scf_res.observables.final_post_scf_free_e)) {
            out_e = 1.0e12;
            return 1.0e12;
        }
        out_e = scf_res.observables.energy_components.e_total;
        const double enthal = out_e + pv_term;
        if (enthal < res.optimal_enthalpy_ha) {
            res.optimal_enthalpy_ha = enthal;
            res.optimal_energy_ha = out_e;
            res.optimal_rcuts = x;
            res.optimal_species = std::move(sp_vec);
        }
        return enthal;
    };

    double e0 = 0.0;
    res.initial_enthalpy_ha = evaluate_candidate(res.initial_rcuts, e0);
    res.initial_energy_ha = e0;

    if (opt_config.max_evals == 1) {
        return res;
    }

    if (opt_config.use_powell) {
        std::vector<double> x = res.initial_rcuts;
        double fx = res.initial_enthalpy_ha;
        double step = opt_config.initial_step_bohr;
        while (res.n_evals < opt_config.max_evals && step > 0.02) {
            bool improved = false;
            const double prev_f = fx;
            for (int k = 0; k < d && res.n_evals < opt_config.max_evals; ++k) {
                const auto ku = static_cast<std::size_t>(k);
                double e_tmp = 0.0;
                for (double sgn : {-1.0, 1.0}) {
                    if (res.n_evals >= opt_config.max_evals) {
                        break;
                    }
                    auto cand = x;
                    cand[ku] = std::clamp(cand[ku] + sgn * step, opt_config.min_rcut_bohr,
                                          opt_config.max_rcut_bohr);
                    if (std::abs(cand[ku] - x[ku]) < 1.0e-8) {
                        continue;
                    }
                    const double fc = evaluate_candidate(cand, e_tmp);
                    if (fc < fx) {
                        fx = fc;
                        x = std::move(cand);
                        improved = true;
                        break;
                    }
                }
            }
            if (improved && (prev_f - fx) < opt_config.tol_ha) {
                res.converged = true;
                break;
            }
            if (!improved) {
                step *= 0.5;
            }
        }
        return res;
    }

    // Bounded Nelder-Mead simplex
    const std::size_t du = static_cast<std::size_t>(d);
    const std::size_t n_vert = du + 1;
    std::vector<std::vector<double>> simplex(n_vert, res.initial_rcuts);
    std::vector<double> fvals(n_vert, res.initial_enthalpy_ha);
    for (std::size_t k = 0; k < du && res.n_evals < opt_config.max_evals; ++k) {
        double trial = simplex[k + 1][k] - opt_config.initial_step_bohr;
        if (trial < opt_config.min_rcut_bohr) {
            trial = simplex[k + 1][k] + opt_config.initial_step_bohr;
        }
        simplex[k + 1][k] = std::clamp(trial, opt_config.min_rcut_bohr, opt_config.max_rcut_bohr);
        double e_tmp = 0.0;
        fvals[k + 1] = evaluate_candidate(simplex[k + 1], e_tmp);
    }

    std::vector<double> centroid(du, 0.0);
    std::vector<double> xr(du, 0.0);
    std::vector<double> xe(du, 0.0);
    std::vector<double> xc(du, 0.0);

    while (res.n_evals < opt_config.max_evals) {
        std::vector<std::size_t> order(n_vert);
        for (std::size_t i = 0; i < n_vert; ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(),
                  [&](std::size_t a, std::size_t b) { return fvals[a] < fvals[b]; });

        const double f_best = fvals[order[0]];
        const double f_worst = fvals[order[n_vert - 1]];
        const double f_second = fvals[order[n_vert - 2]];
        if ((f_worst - f_best) <= opt_config.tol_ha) {
            res.converged = true;
            break;
        }

        std::fill(centroid.begin(), centroid.end(), 0.0);
        for (std::size_t i = 0; i < du; ++i) {
            const auto idx = order[i];
            for (std::size_t k = 0; k < du; ++k) {
                centroid[k] += simplex[idx][k];
            }
        }
        for (std::size_t k = 0; k < du; ++k) {
            centroid[k] /= static_cast<double>(du);
        }

        const auto iw = order[n_vert - 1];
        for (std::size_t k = 0; k < du; ++k) {
            xr[k] = centroid[k] + (centroid[k] - simplex[iw][k]);
        }
        xr = clamp_vec(xr);
        double e_tmp = 0.0;
        const double fr = evaluate_candidate(xr, e_tmp);

        if (fr >= f_best && fr < f_second) {
            simplex[iw] = xr;
            fvals[iw] = fr;
            continue;
        }

        if (fr < f_best && res.n_evals < opt_config.max_evals) {
            for (std::size_t k = 0; k < du; ++k) {
                xe[k] = centroid[k] + 2.0 * (xr[k] - centroid[k]);
            }
            xe = clamp_vec(xe);
            const double fe = evaluate_candidate(xe, e_tmp);
            if (fe < fr) {
                simplex[iw] = xe;
                fvals[iw] = fe;
            } else {
                simplex[iw] = xr;
                fvals[iw] = fr;
            }
            continue;
        }

        if (res.n_evals < opt_config.max_evals) {
            for (std::size_t k = 0; k < du; ++k) {
                xc[k] = centroid[k] + 0.5 * (simplex[iw][k] - centroid[k]);
            }
            xc = clamp_vec(xc);
            const double fc = evaluate_candidate(xc, e_tmp);
            if (fc < f_worst) {
                simplex[iw] = xc;
                fvals[iw] = fc;
                continue;
            }
        }

        const auto ib = order[0];
        for (std::size_t i = 1; i < n_vert && res.n_evals < opt_config.max_evals; ++i) {
            const auto idx = order[i];
            for (std::size_t k = 0; k < du; ++k) {
                simplex[idx][k] = 0.5 * (simplex[ib][k] + simplex[idx][k]);
            }
            simplex[idx] = clamp_vec(simplex[idx]);
            fvals[idx] = evaluate_candidate(simplex[idx], e_tmp);
        }
    }

    return res;
}

} // namespace siesta_kokkos::species