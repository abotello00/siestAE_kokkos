/**
 * @file siesta_kokkos_run.cpp
 * @brief CLI entry point for \c siesta_kokkos backend inspection, validation, and Phase 1 parity
 * runners.
 */

#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/math_utils.hpp"
#include "siesta_kokkos/grid/becke_grid.hpp"
#include "siesta_kokkos/grid/grid_kernels.hpp"
#include "siesta_kokkos/hartree/multipole_hartree.hpp"
#include "siesta_kokkos/integrals/neighbor_list.hpp"
#include "siesta_kokkos/integrals/two_center.hpp"
#include "siesta_kokkos/io/case_json.hpp"
#include "siesta_kokkos/io/observables_json.hpp"
#include "siesta_kokkos/scf/driver.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"
#include "siesta_kokkos/species/basis_opt.hpp"
#include "siesta_kokkos/species/pseudo_atom.hpp"
#include "siesta_kokkos/species/radial_solver.hpp"
#include "siesta_kokkos/symmetry/engine.hpp"
#include "siesta_kokkos/xc/libxc_bridge.hpp"
#include "siesta_kokkos/xc/rvv10.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

siesta_kokkos::core::RadialTable build_gaussian_radial(int l, double r_cut,
                                                       const std::vector<double>& alphas,
                                                       const std::vector<double>& coeffs) {
    siesta_kokkos::core::RadialTable tbl;
    tbl.r0 = 1.0e-6;
    tbl.h = 0.005;
    tbl.n_pts = static_cast<int>(std::ceil(std::log(r_cut / tbl.r0) / tbl.h)) + 1;
    tbl.l = l;
    tbl.r_cut = r_cut;
    tbl.values.assign(static_cast<std::size_t>(tbl.n_pts), 0.0);

    std::vector<double> prim_norms(alphas.size(), 1.0);
    for (std::size_t k = 0; k < alphas.size(); ++k) {
        double n2 = 0.0;
        for (int i = 0; i < tbl.n_pts; ++i) {
            const double r = tbl.r0 * std::exp(static_cast<double>(i) * tbl.h);
            const double val = ((l == 0) ? 1.0 : std::pow(r, l)) * std::exp(-alphas[k] * r * r);
            const double w = (i == 0 || i + 1 == tbl.n_pts) ? 0.5 * tbl.h : tbl.h;
            n2 += w * r * r * r * val * val;
        }
        prim_norms[k] = 1.0 / std::sqrt(n2);
    }
    double total_n2 = 0.0;
    for (int i = 0; i < tbl.n_pts; ++i) {
        const double r = tbl.r0 * std::exp(static_cast<double>(i) * tbl.h);
        if (r >= r_cut) {
            continue;
        }
        double f_red = 0.0;
        for (std::size_t k = 0; k < alphas.size(); ++k) {
            f_red += coeffs[k] * prim_norms[k] * std::exp(-alphas[k] * r * r);
        }
        tbl.values[static_cast<std::size_t>(i)] = f_red;
        const double rr = (l == 0) ? f_red : (f_red * std::pow(r, l));
        const double w = (i == 0 || i + 1 == tbl.n_pts) ? 0.5 * tbl.h : tbl.h;
        total_n2 += w * r * r * r * rr * rr;
    }
    const double inv = 1.0 / std::sqrt(total_n2);
    for (double& v : tbl.values) {
        v *= inv;
    }
    siesta_kokkos::core::build_log_cubic_spline(tbl);
    return tbl;
}

int run_eval_atom(int z, bool zora) {
    const auto mode = zora ? siesta_kokkos::core::RelativisticMode::AtomicZora
                           : siesta_kokkos::core::RelativisticMode::NonRelativistic;
    const auto res = siesta_kokkos::species::solve_all_electron_atom(
        z, siesta_kokkos::core::XCFunctional::LdaVwn5, mode);
    json out;
    out["symbol"] = res.symbol;
    out["atomic_number"] = res.atomic_number;
    out["converged"] = res.converged;
    out["e_total_ha"] = res.e_total_ha;
    out["e_kin_ha"] = res.e_kin_ha;
    out["e_coul_ha"] = res.e_coul_ha;
    out["e_enuc_ha"] = res.e_enuc_ha;
    out["e_xc_ha"] = res.e_xc_ha;
    out["virial_ratio"] = res.virial_ratio;
    out["shells"] = json::array();
    for (const auto& sh : res.shells) {
        out["shells"].push_back({{"n", sh.n}, {"l", sh.l}, {"eigenvalue_ha", sh.eigenvalue_ha}});
    }
    std::cout << out.dump(2) << '\n';
    return 0;
}

/// Free-atom ZORA spin-orbit splittings without a basis: the scalar-ZORA LDA (VWN5) atom's
/// potential, with the radial ZORA equation solved separately for j = l -/+ 1/2 by adding the
/// spin-orbit term (dA/dr / r) <sigma.L>, A = c^2 / (2c^2 - V_Coulomb), <sigma.L> = l (j = l +
/// 1/2), -(l + 1) (j = l - 1/2).
int run_eval_atom_soc(int z) {
    const auto levels = siesta_kokkos::species::solve_atom_zora_soc_levels(z);
    json out;
    out["atomic_number"] = z;
    out["xc"] = "lda_vwn5";
    out["shells"] = json::array();
    for (const auto& lv : levels) {
        out["shells"].push_back({{"n", lv.n},
                                 {"l", lv.l},
                                 {"eigenvalue_scalar_ha", lv.eps_scalar_ha},
                                 {"eigenvalue_j_minus_ha", lv.eps_j_minus_ha},
                                 {"eigenvalue_j_plus_ha", lv.eps_j_plus_ha}});
    }
    std::cout << out.dump(2) << '\n';
    return 0;
}

int run_eval_rvv10(const std::string& json_path) {
    const json inp = json::parse(read_text_file(json_path));
    const int n1 = inp.at("n1").get<int>();
    const int n2 = inp.at("n2").get<int>();
    const int n3 = inp.at("n3").get<int>();
    const auto cell = inp.at("cell").get<std::array<double, 9>>();
    const auto rho = inp.at("rho").get<std::vector<double>>();

    siesta_kokkos::xc::RVV10Evaluator eval;
    const double e_ha = eval.compute_energy(rho, n1, n2, n3, cell);
    json out = {{"energy_ha", e_ha}, {"energy_ry", e_ha * 2.0}};
    std::cout << out.dump(2) << '\n';
    return 0;
}

int run_eval_gaussian_two_center(const std::string& json_path) {
    const json inp = json::parse(read_text_file(json_path));
    siesta_kokkos::core::Structure st;
    st.pbc = {false, false, false};
    st.cell = {50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0};
    st.positions = inp.at("positions_bohr").get<std::vector<std::array<double, 3>>>();
    st.species_indices = inp.at("species_indices").get<std::vector<int>>();
    st.atomic_numbers = inp.at("atomic_numbers").get<std::vector<int>>();
    st.species_labels = inp.at("species_labels").get<std::vector<std::string>>();

    std::vector<siesta_kokkos::core::SpeciesData> species;
    for (const auto& sp_j : inp.at("species")) {
        siesta_kokkos::core::SpeciesData sp;
        sp.symbol = sp_j.at("symbol").get<std::string>();
        sp.atomic_number = sp_j.at("atomic_number").get<int>();
        sp.free_atom_density = build_gaussian_radial(0, 12.0, {1.0}, {1.0});
        sp.free_atom_potential = build_gaussian_radial(0, 12.0, {1.0}, {1.0});
        for (const auto& sh_j : sp_j.at("shells")) {
            sp.valence_orbitals.push_back(
                build_gaussian_radial(sh_j.at("l").get<int>(), sh_j.at("r_cut").get<double>(),
                                      sh_j.at("alphas").get<std::vector<double>>(),
                                      sh_j.at("coeffs").get<std::vector<double>>()));
        }
        species.push_back(std::move(sp));
    }

    siesta_kokkos::species::AllElectronSpeciesGenerator gen;
    const auto basis = gen.build_basis(st, species);
    const auto pat = siesta_kokkos::integrals::build_neighbor_pattern(st, basis);
    siesta_kokkos::integrals::TwoCenterEngine engine(species);
    const auto res = engine.evaluate(st, basis, pat, siesta_kokkos::core::SCFConfig{});

    const int n = basis.n_orb;
    std::vector<std::vector<double>> S(static_cast<std::size_t>(n),
                                       std::vector<double>(static_cast<std::size_t>(n), 0.0));
    std::vector<std::vector<double>> T(static_cast<std::size_t>(n),
                                       std::vector<double>(static_cast<std::size_t>(n), 0.0));
    for (int mu = 0; mu < n; ++mu) {
        for (std::int64_t e = pat.row_ptr[static_cast<std::size_t>(mu)];
             e < pat.row_ptr[static_cast<std::size_t>(mu + 1)]; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const int nu = static_cast<int>(pat.col_idx[eu]);
            S[static_cast<std::size_t>(mu)][static_cast<std::size_t>(nu)] = res.overlap[eu];
            T[static_cast<std::size_t>(mu)][static_cast<std::size_t>(nu)] = res.kinetic[eu];
        }
    }
    json out = {{"n_orb", n}, {"S", S}, {"T", T}};
    std::cout << out.dump(2) << '\n';
    return 0;
}

int run_eval_grid_hartree(const std::string& json_path) {
    const json inp = json::parse(read_text_file(json_path));
    siesta_kokkos::core::Structure st;
    st.pbc = {false, false, false};
    st.cell = {50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0};
    st.positions = inp.at("positions_bohr").get<std::vector<std::array<double, 3>>>();
    st.species_indices = inp.at("species_indices").get<std::vector<int>>();
    st.atomic_numbers = inp.at("atomic_numbers").get<std::vector<int>>();
    st.species_labels = inp.at("species_labels").get<std::vector<std::string>>();

    siesta_kokkos::core::SCFConfig cfg;
    cfg.nspin = 1;
    cfg.xc_functional = siesta_kokkos::core::XCFunctional::GgaPbe;
    cfg.relativistic_mode = siesta_kokkos::core::RelativisticMode::NonRelativistic;
    const std::string tier_str = inp.value("grid_tier", "Tight");
    if (tier_str == "Light") {
        cfg.grid_tier = siesta_kokkos::core::GridTier::Light;
    } else if (tier_str == "Intermediate") {
        cfg.grid_tier = siesta_kokkos::core::GridTier::Intermediate;
    } else if (tier_str == "Tight") {
        cfg.grid_tier = siesta_kokkos::core::GridTier::Tight;
    } else if (tier_str == "ReallyTight") {
        cfg.grid_tier = siesta_kokkos::core::GridTier::ReallyTight;
    } else {
        throw std::invalid_argument("Unsupported grid_tier: " + tier_str);
    }
    cfg.l_hartree = inp.value("l_hartree", 8);

    siesta_kokkos::species::AllElectronSpeciesGenerator gen;
    std::vector<siesta_kokkos::core::SpeciesData> species;
    for (const auto& sp_j : inp.at("species")) {
        const std::string sym = sp_j.at("symbol").get<std::string>();
        const int z = sp_j.at("atomic_number").get<int>();
        // Generate genuine AE free-atom neutral density and screened V_free, then attach basis
        // shells
        siesta_kokkos::core::SpeciesData sp = gen.generate_species(sym, z, cfg);
        sp.valence_orbitals.clear();
        sp.core_orbitals.clear();
        sp.core_eigenvalues_ha.clear();
        for (const auto& sh_j : sp_j.at("shells")) {
            sp.valence_orbitals.push_back(
                build_gaussian_radial(sh_j.at("l").get<int>(), sh_j.at("r_cut").get<double>(),
                                      sh_j.at("alphas").get<std::vector<double>>(),
                                      sh_j.at("coeffs").get<std::vector<double>>()));
        }
        sp.validate();
        species.push_back(std::move(sp));
    }

    const auto basis = gen.build_basis(st, species);
    const auto pat = siesta_kokkos::integrals::build_neighbor_pattern(st, basis);
    const int n = basis.n_orb;
    const auto dm_dense = inp.at("dm").get<std::vector<std::vector<double>>>();
    std::vector<double> dm_sparse(static_cast<std::size_t>(pat.nnz), 0.0);
    for (int mu = 0; mu < n; ++mu) {
        for (std::int64_t e = pat.row_ptr[static_cast<std::size_t>(mu)];
             e < pat.row_ptr[static_cast<std::size_t>(mu + 1)]; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const int nu = static_cast<int>(pat.col_idx[eu]);
            dm_sparse[eu] = dm_dense[static_cast<std::size_t>(mu)][static_cast<std::size_t>(nu)];
        }
    }

    siesta_kokkos::grid::BeckeGridGenerator grid_gen;
    const auto grid = grid_gen.build_becke_grid(st, basis, cfg);
    const auto dens =
        siesta_kokkos::grid::compute_density_on_grid(st, species, basis, pat, grid, dm_sparse, 1);

    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    std::vector<double> rho_tot(n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        rho_tot[p] = dens.rho[p] + dens.rho[n_pts + p];
    }

    siesta_kokkos::xc::XCFunctionalDispatcher xc_disp;
    const auto xc_res = xc_disp.evaluate_pointwise(dens.rho, dens.sigma, {}, cfg);
    double e_xc = 0.0;
    std::vector<double> v_xc_loc(n_pts, 0.0);
    std::vector<double> grad_pot(3 * n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        e_xc += grid.weights[p] * xc_res.exc_density[p];
        v_xc_loc[p] = xc_res.v_rho[p];
        // For unpolarized GGA, v_sigma_tot = v_sigma_uu = 0.25 * (v_uu + 2*v_ud + v_dd) ?
        // Note eval_xc_kokkos returns v_rho = (v, v), v_sigma = (w, 2w, w) so grad E_xc wrt
        // grad_rho_tot uses 2 * g_tot * w, while grad_pot contracts with grad(2 * rho_up) =
        // grad(rho_tot): g_up = 2*vs_uu*g_up + vs_ud*g_dn = 2*w*0.5*g_tot + 2*w*0.5*g_tot = 2 * w *
        // g_tot
        const double w_eff = xc_res.v_sigma[p];
        const double grx = 2.0 * dens.grad_rho[0 * n_pts + p];
        const double gry = 2.0 * dens.grad_rho[1 * n_pts + p];
        const double grz = 2.0 * dens.grad_rho[2 * n_pts + p];
        grad_pot[0 * n_pts + p] = 2.0 * w_eff * grx;
        grad_pot[1 * n_pts + p] = 2.0 * w_eff * gry;
        grad_pot[2 * n_pts + p] = 2.0 * w_eff * grz;
    }

    siesta_kokkos::hartree::MultipoleHartreeEngine hartree(species);
    const auto hres = hartree.evaluate(st, grid, rho_tot, cfg);
    std::vector<double> v_es_loc(n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        v_es_loc[p] = hres.v_free_grid[p] + hres.delta_vh_grid[p];
    }

    const auto vxc_sparse = siesta_kokkos::grid::assemble_potential_matrix(
        st, species, basis, pat, grid, v_xc_loc, grad_pot, 1);
    const auto ves_sparse = siesta_kokkos::grid::assemble_potential_matrix(st, species, basis, pat,
                                                                           grid, v_es_loc, {}, 1);

    auto to_dense = [&](const std::vector<double>& sp_m) {
        std::vector<std::vector<double>> mat(static_cast<std::size_t>(n),
                                             std::vector<double>(static_cast<std::size_t>(n), 0.0));
        for (int mu = 0; mu < n; ++mu) {
            for (std::int64_t e = pat.row_ptr[static_cast<std::size_t>(mu)];
                 e < pat.row_ptr[static_cast<std::size_t>(mu + 1)]; ++e) {
                const auto eu = static_cast<std::size_t>(e);
                const int nu = static_cast<int>(pat.col_idx[eu]);
                mat[static_cast<std::size_t>(mu)][static_cast<std::size_t>(nu)] = sp_m[eu];
            }
        }
        return mat;
    };

    json out = {
        {"n_points", grid.n_points},
        {"total_electrons", dens.total_electrons},
        {"e_xc_ha", e_xc},
        {"e_na_pair_ha", hres.e_na_pair_ha},
        {"e_one_centre_ha", hres.e_one_centre_ha},
        {"e_na_delta_rho_ha", hres.e_na_delta_rho_ha},
        {"e_hartree_delta_ha", hres.e_hartree_delta_ha},
        {"e_electrostatic_total_ha", hres.e_electrostatic_total_ha},
        {"v_xc", to_dense(vxc_sparse)},
        {"v_es", to_dense(ves_sparse)},
    };
    std::cout << out.dump(2) << '\n';
    return 0;
}

siesta_kokkos::core::GridTier parse_grid_tier_any(const std::string& s) {
    if (s == "Light" || s == "light") {
        return siesta_kokkos::core::GridTier::Light;
    }
    if (s == "Intermediate" || s == "intermediate") {
        return siesta_kokkos::core::GridTier::Intermediate;
    }
    if (s == "Tight" || s == "tight") {
        return siesta_kokkos::core::GridTier::Tight;
    }
    if (s == "ReallyTight" || s == "really_tight") {
        return siesta_kokkos::core::GridTier::ReallyTight;
    }
    throw std::invalid_argument("Unsupported grid_tier: " + s);
}

siesta_kokkos::core::XCFunctional parse_xc_any(const std::string& s) {
    if (s == "lda_pz81") {
        return siesta_kokkos::core::XCFunctional::LdaPz81;
    }
    if (s == "lda_pw92" || s == "lda_pw") {
        return siesta_kokkos::core::XCFunctional::LdaPw92;
    }
    if (s == "lda_vwn5") {
        return siesta_kokkos::core::XCFunctional::LdaVwn5;
    }
    if (s == "gga_pbe" || s == "pbe") {
        return siesta_kokkos::core::XCFunctional::GgaPbe;
    }
    if (s == "gga_pbesol" || s == "pbesol") {
        return siesta_kokkos::core::XCFunctional::GgaPbesol;
    }
    if (s == "mgga_r2scan" || s == "r2scan") {
        return siesta_kokkos::core::XCFunctional::MggaR2Scan;
    }
    throw std::invalid_argument("Unsupported xc_functional: " + s);
}

siesta_kokkos::core::MixerKind parse_mixer_any(const std::string& s) {
    if (s == "tikhonov_pulay") {
        return siesta_kokkos::core::MixerKind::TikhonovPulay;
    }
    if (s == "broyden") {
        return siesta_kokkos::core::MixerKind::Broyden;
    }
    if (s == "adiis_to_pulay") {
        return siesta_kokkos::core::MixerKind::AdiisToPulay;
    }
    throw std::invalid_argument("Unsupported mixer_kind: " + s);
}

siesta_kokkos::species::BasisTier parse_basis_tier_any(const std::string& s) {
    if (s == "sz" || s == "SZ") {
        return siesta_kokkos::species::BasisTier::SZ;
    }
    if (s == "dz" || s == "DZ") {
        return siesta_kokkos::species::BasisTier::DZ;
    }
    if (s == "dzp" || s == "DZP") {
        return siesta_kokkos::species::BasisTier::DZP;
    }
    if (s == "tzp" || s == "TZP") {
        return siesta_kokkos::species::BasisTier::TZP;
    }
    throw std::invalid_argument("Unsupported basis_tier: " + s);
}

struct CLIScfFlags {
    bool profile_scf = false;
    bool audit_transfers = false;
    bool force_stream = false;
    std::size_t grid_cache_bytes = 0; // 0: automatic (grid::default_grid_cache_bytes)
    int stream_chunk_batches = 0;
};

json profile_to_json(const siesta_kokkos::scf::SCFProfileTimings& p) {
    return json{
        {"symmetry_s", p.symmetry_s},
        {"neighbor_two_center_s", p.neighbor_two_center_s},
        {"two_center_setup_s", p.two_center_setup_s},
        {"eigen_dense_s", p.eigen_dense_s},
        {"eigen_device_alloc_s", p.eigen_device_alloc_s},
        {"eigen_device_h2d_s", p.eigen_device_h2d_s},
        {"eigen_device_solve_s", p.eigen_device_solve_s},
        {"eigen_device_d2h_s", p.eigen_device_d2h_s},
        {"species_s", p.species_s},
        {"neighbor_pattern_s", p.neighbor_pattern_s},
        {"symmetry_group_s", p.symmetry_group_s},
        {"symmetry_engine_s", p.symmetry_engine_s},
        {"free_atom_fields_s", p.free_atom_fields_s},
        {"zora_grid_matrices_s", p.zora_grid_matrices_s},
        {"zora_onsite_s", p.zora_onsite_s},
        {"becke_grid_s", p.becke_grid_s},
        {"grid_context_s", p.grid_context_s},
        {"free_atom_zora_s", p.free_atom_zora_s},
        {"eigensolver_prepare_s", p.eigensolver_prepare_s},
        {"scf_grid_density_s", p.scf_grid_density_s},
        {"scf_xc_s", p.scf_xc_s},
        {"scf_hartree_s", p.scf_hartree_s},
        {"scf_hartree_project_s", p.scf_hartree_project_s},
        {"scf_hartree_points_s", p.scf_hartree_points_s},
        {"scf_hartree_adjoint_s", p.scf_hartree_adjoint_s},
        {"scf_hartree_dev_upload_s", p.scf_hartree_dev_upload_s},
        {"scf_hartree_dev_kernel_s", p.scf_hartree_dev_kernel_s},
        {"scf_hartree_dev_wg_s", p.scf_hartree_dev_wg_s},
        {"scf_hartree_dev_download_s", p.scf_hartree_dev_download_s},
        {"scf_vmat_s", p.scf_vmat_s},
        {"scf_symmetry_proj_s", p.scf_symmetry_proj_s},
        {"scf_mixer_s", p.scf_mixer_s},
        {"scf_eigensolve_s", p.scf_eigensolve_s},
        {"post_scf_dm_out_s", p.post_scf_dm_out_s},
        {"forces_stress_s", p.forces_stress_s},
        {"forces_two_center_s", p.forces_two_center_s},
        {"forces_density_xc_s", p.forces_density_xc_s},
        {"forces_hartree_s", p.forces_hartree_s},
        {"forces_hartree_points_s", p.forces_hartree_points_s},
        {"forces_hartree_free_field_s", p.forces_hartree_free_field_s},
        {"forces_orbital_grid_s", p.forces_orbital_grid_s},
        {"forces_weights_s", p.forces_weights_s},
        {"total_s", p.total_s},
        {"scf_device_to_host_copies", p.scf_device_to_host_copies},
        {"scf_total_deep_copies", p.scf_total_deep_copies},
        {"grid_orbitals_cached", p.grid_orbitals_cached},
        {"grid_use_pinned_streaming", p.grid_use_pinned_streaming},
        {"grid_stream_num_chunks", p.grid_stream_num_chunks},
        {"grid_total_orbital_bytes", p.grid_total_orbital_bytes},
        {"grid_on_device", p.grid_on_device},
        {"grid_device_kernels", p.grid_device_kernels},
        {"eigen_on_device", p.eigen_on_device},
        {"hartree_on_device", p.hartree_on_device},
        {"hartree_device_kernels", p.hartree_device_kernels},
    };
}

/// "auto", "host" or "device" for the Hartree, grid and eigensolver backend enums (same order).
template <class Backend> const char* backend_name(Backend b) {
    switch (static_cast<int>(b)) {
    case 1:
        return "host";
    case 2:
        return "device";
    default:
        return "auto";
    }
}

/// Reshape a flat `[block][k][band]` eigenvalue array into nested JSON arrays.
json nest_eigenvalues(const std::vector<double>& flat, std::size_t n_blk, std::size_t n_k) {
    json blocks = json::array();
    if (n_blk == 0 || n_k == 0 || flat.empty()) {
        return blocks;
    }
    const std::size_t n_band = flat.size() / (n_blk * n_k);
    for (std::size_t b = 0; b < n_blk; ++b) {
        json kk = json::array();
        for (std::size_t k = 0; k < n_k; ++k) {
            const auto beg = flat.begin() + static_cast<std::ptrdiff_t>((b * n_k + k) * n_band);
            kk.push_back(std::vector<double>(beg, beg + static_cast<std::ptrdiff_t>(n_band)));
        }
        blocks.push_back(std::move(kk));
    }
    return blocks;
}

/// User-facing run summary: convergence, sizes, k-points, eigenvalues, Fermi level, basis.
void append_run_summary(json& out, const siesta_kokkos::scf::SCFRunResult& res,
                        const siesta_kokkos::core::Structure& structure,
                        const siesta_kokkos::core::SCFConfig& config) {
    const bool is_nc = (config.nspin == 4 || config.nspin == 8);
    const std::size_t n_blk = is_nc ? 1 : static_cast<std::size_t>(config.nspin);
    out["iterations"] = res.state.iteration;
    out["n_orb"] = res.basis.n_orb;
    out["nnz"] = res.pattern.nnz;
    out["n_grid_points"] = res.grid.n_points;
    out["n_ibz_kpoints"] = static_cast<int>(res.kgrid.k_frac.size());
    out["kpoints"] = res.kgrid.k_frac;
    out["kweights"] = res.kgrid.weights;
    out["n_electrons"] = res.n_electrons;
    out["overlap_rcond_min"] = res.overlap_rcond_min;
    out["n_frozen_core_orbitals"] = res.n_frozen_core_orbitals;
    out["overlap_lowdin_kpoints"] = res.overlap_lowdin_kpoints;
    out["nspin"] = config.nspin;
    out["fermi_energy_ha"] = res.state.fermi_energy;
    out["total_magnetic_moment"] = res.state.total_magnetic_moment;
    out["eigenvalues_ha"] = nest_eigenvalues(res.eigenvalues_ha, n_blk, res.kgrid.k_frac.size());
    out["total_time_s"] = res.profile.total_s;
    out["mixing_mode"] = (res.mixing_mode_used == siesta_kokkos::core::MixingMode::DensityMatrix)
                             ? "density_matrix"
                             : "hamiltonian";
    json hist = json::array();
    for (const auto& h : res.history) {
        hist.push_back({{"iteration", h.iteration},
                        {"free_energy_ha", h.free_energy_ha},
                        {"harris_energy_ha", h.harris_energy_ha},
                        {"dm_max", h.dm_max},
                        {"h_max", h.h_max},
                        {"mixing_weight", h.mixing_weight},
                        {"temperature_k", h.temperature_k}});
    }
    out["scf_history"] = hist;

    // Radial functions of each species, read off the orbitals of its first atom.
    json species = json::array();
    for (std::size_t isp = 0; isp < structure.species_labels.size(); ++isp) {
        int first_atom = -1;
        for (int ia = 0; ia < structure.n_atoms(); ++ia) {
            if (structure.species_indices[static_cast<std::size_t>(ia)] == static_cast<int>(isp)) {
                first_atom = ia;
                break;
            }
        }
        json shells = json::array();
        int n_orb_atom = 0;
        for (int mu = 0; mu < res.basis.n_orb; ++mu) {
            const auto mu_u = static_cast<std::size_t>(mu);
            if (res.basis.atom_of_orb[mu_u] != first_atom) {
                continue;
            }
            ++n_orb_atom;
            const int l = res.basis.l_of_orb[mu_u];
            if (res.basis.m_of_orb[mu_u] != -l) {
                continue; // one entry per radial function
            }
            shells.push_back(
                {{"l", l},
                 {"zeta", res.basis.zeta_of_orb[mu_u]},
                 {"core", res.basis.is_core_orb[mu_u] != 0},
                 {"frozen", !res.basis.is_frozen_orb.empty() && res.basis.is_frozen_orb[mu_u] != 0},
                 {"rcut_bohr", res.basis.rcut_of_orb[mu_u]}});
        }
        const int z =
            (first_atom >= 0) ? structure.atomic_numbers[static_cast<std::size_t>(first_atom)] : 0;
        species.push_back({{"label", structure.species_labels[isp]},
                           {"atomic_number", z},
                           {"orbitals_per_atom", n_orb_atom},
                           {"radial_functions", shells}});
    }
    out["basis"] = species;
}

/// Pseudo-atom PAO basis for a SIESTA `.ion.nc` file (OPEN_ISSUES F4, D-027). Input JSON: the
/// pseudopotential tables of an ion file (Rydberg), the valence shells with their basis request
/// and options; output JSON: the orbital tables, V_na (Rydberg) and diagnostics.
int run_pseudo_atom(const std::string& path) {
    namespace sp = siesta_kokkos::species;
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open pseudo-atom input " + path);
    }
    const json in = json::parse(ifs);
    auto table = [](const json& j) {
        sp::UniformRadialTable t;
        if (!j.is_null()) {
            t.delta = j.at("delta").get<double>();
            t.f = j.at("f").get<std::vector<double>>();
            t.cutoff = t.delta * static_cast<double>(t.f.size() - 1);
        }
        return t;
    };
    sp::PseudoAtomInput pin;
    pin.z_valence = in.at("z_valence").get<double>();
    pin.reduced_vlocal_ry = table(in.at("reduced_vlocal"));
    pin.core_density = table(in.value("core_density", json()));
    for (const auto& pj : in.at("projectors")) {
        sp::KbProjectorTable kb;
        kb.l = pj.at("l").get<int>();
        kb.ekb_ry = pj.at("ekb_ry").get<double>();
        kb.table = table(pj);
        pin.projectors.push_back(std::move(kb));
    }
    for (const auto& sj : in.at("shells")) {
        sp::PseudoShellSpec sh;
        sh.n = sj.at("n").get<int>();
        sh.l = sj.at("l").get<int>();
        sh.population = sj.at("population").get<double>();
        sh.rc_bohr = sj.value("rc_bohr", 0.0);
        sh.nzeta = sj.value("nzeta", 1);
        sh.polarize = sj.value("polarize", false);
        pin.shells.push_back(sh);
    }
    const json oj = in.value("options", json::object());
    auto& o = pin.options;
    o.xc = parse_xc_any(oj.value("xc", std::string("gga_pbe")));
    o.soft_v0_ha = oj.value("soft_v0_ha", o.soft_v0_ha);
    o.soft_ri_ratio = oj.value("soft_ri_ratio", o.soft_ri_ratio);
    o.hard_confinement = oj.value("hard_confinement", o.hard_confinement);
    o.taper_onset = oj.value("taper_onset", o.taper_onset);
    o.energy_shift_ha = oj.value("energy_shift_ha", o.energy_shift_ha);
    o.split_norm_2z = oj.value("split_norm_2z", o.split_norm_2z);
    o.split_norm_3z = oj.value("split_norm_3z", o.split_norm_3z);
    o.grid_h = oj.value("grid_h", o.grid_h);
    o.r0 = oj.value("r0", o.r0);
    o.r_max_free = oj.value("r_max_free", o.r_max_free);
    o.n_table = oj.value("n_table", o.n_table);
    o.siesta_pol_b = oj.value("siesta_pol_b", o.siesta_pol_b);
    o.spectrum_tier = oj.value("spectrum_tier", o.spectrum_tier);
    o.spectrum_per_l = oj.value("spectrum_per_l", o.spectrum_per_l);
    o.spectrum_lmax = oj.value("spectrum_lmax", o.spectrum_lmax);
    o.spectrum_rc_bohr = oj.value("spectrum_rc_bohr", o.spectrum_rc_bohr);
    o.spectrum_shift_ha = oj.value("spectrum_shift_ha", o.spectrum_shift_ha);

    const sp::PseudoAtomResult r = sp::generate_pseudo_basis(pin);
    json out;
    out["orbitals"] = json::array();
    for (const auto& orb : r.orbitals) {
        out["orbitals"].push_back({{"n", orb.n},
                                   {"l", orb.l},
                                   {"zeta", orb.zeta},
                                   {"polarization", orb.polarization},
                                   {"population", orb.population},
                                   {"eigenvalue_ha", orb.eigenvalue_ha},
                                   {"cutoff", orb.table.cutoff},
                                   {"delta", orb.table.delta},
                                   {"f", orb.table.f}});
    }
    out["vna"] = {{"cutoff", r.vna_ry.cutoff}, {"delta", r.vna_ry.delta}, {"f", r.vna_ry.f}};
    out["free_eigenvalues_ha"] = r.free_eigenvalues_ha;
    out["rc_bohr"] = r.rc_bohr;
    out["basis_charge"] = r.basis_charge;
    out["scf_iterations"] = r.scf_iterations;
    std::cout << out.dump() << '\n';
    return 0;
}

/// Process start (static initialization), for the engine's elapsed time (review S-8).
const std::chrono::steady_clock::time_point kProcessStart = std::chrono::steady_clock::now();

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/// Overlap factors kept per band chunk: at most this many bytes (complex n_orb x n_orb per
/// k-point), so long band paths of large cells do not hold every k-point at once (review S-5).
constexpr std::size_t kBandChunkBytes = std::size_t{256} << 20;

/// Non-self-consistent eigenvalues of the converged \f$H[D_{\text{out}}]\f$ at given k-points:
/// eigenvalues only (no vectors, occupations or density matrices), in chunks of k-points of at
/// most \c kBandChunkBytes of overlap factors, or \p chunk_k points when positive.
json compute_band_eigenvalues(const siesta_kokkos::scf::SCFRunResult& res,
                              const siesta_kokkos::core::Structure& structure,
                              const siesta_kokkos::core::SCFConfig& config,
                              const std::vector<std::array<double, 3>>& k_frac, int chunk_k = 0) {
    json bands = {{"kpoints", k_frac}};
    if (k_frac.empty()) {
        bands["eigenvalues_ha"] = json::array();
        return bands;
    }
    const bool is_nc = (config.nspin == 4 || config.nspin == 8);
    const std::size_t n_blk = is_nc ? 1 : static_cast<std::size_t>(config.nspin);
    const auto n_orb = static_cast<std::size_t>(res.basis.n_orb);
    std::size_t chunk = chunk_k > 0
                            ? static_cast<std::size_t>(chunk_k)
                            : std::max<std::size_t>(1, kBandChunkBytes / (16 * n_orb * n_orb));
    chunk = std::min(chunk, k_frac.size());

    siesta_kokkos::scf::LapackEigenSolver solver;
    solver.set_backend(config.eigen_backend); // S-4: the SCF's eigensolver backend, not Auto
    // Route from the process default (SIESTA_KOKKOS_EIGEN_ROUTE); the device generalized solve
    // is collinear only.
    if (is_nc) {
        solver.set_device_factor(false);
    }
    solver.set_estimate_rcond(false); // not reported for bands; S(k) factored only on the device
    const auto eig_t0 = siesta_kokkos::scf::eigen_stage_times();
    const auto t_bands = std::chrono::steady_clock::now();
    double prepare_s = 0.0;
    int host_fallbacks = 0;
    // Per chunk the values come [block][k][state]; gather them into [block][k][state] overall.
    std::vector<std::vector<double>> per_blk(n_blk);
    std::size_t n_states = 0;
    for (std::size_t k0 = 0; k0 < k_frac.size(); k0 += chunk) {
        const std::size_t k1 = std::min(k_frac.size(), k0 + chunk);
        siesta_kokkos::scf::KPointGrid kg;
        kg.k_frac.assign(k_frac.begin() + static_cast<std::ptrdiff_t>(k0),
                         k_frac.begin() + static_cast<std::ptrdiff_t>(k1));
        kg.weights.assign(k1 - k0, 1.0 / static_cast<double>(k_frac.size()));
        const auto t_prep = std::chrono::steady_clock::now();
        if (k0 == 0) {
            solver.prepare(structure, res.basis, res.pattern, res.s_sparse, kg);
        } else {
            solver.prepare_kpoints(kg); // same geometry, pattern and overlap (T-4)
        }
        prepare_s += seconds_since(t_prep);
        std::vector<double> ev;
        try {
            ev = solver.eigenvalues(res.h_out, config.nspin);
        } catch (const siesta_kokkos::scf::OverlapFactorError& e) {
            // S(k) not positive definite on the device: this and later chunks on the host
            // (Cholesky with the Lowdin fallback).
            std::cerr << "siesta_kokkos: warning: " << e.what()
                      << "; band k-points solved with the host overlap factor\n";
            ++host_fallbacks;
            solver.set_device_factor(false);
            solver.prepare_kpoints(kg);
            ev = solver.eigenvalues(res.h_out, config.nspin);
        }
        n_states = ev.size() / (n_blk * (k1 - k0));
        const std::size_t per = (k1 - k0) * n_states;
        for (std::size_t b = 0; b < n_blk; ++b) {
            per_blk[b].insert(per_blk[b].end(), ev.begin() + static_cast<std::ptrdiff_t>(b * per),
                              ev.begin() + static_cast<std::ptrdiff_t>((b + 1) * per));
        }
    }
    std::vector<double> flat;
    flat.reserve(n_blk * k_frac.size() * n_states);
    for (const auto& v : per_blk) {
        flat.insert(flat.end(), v.begin(), v.end());
    }
    bands["eigenvalues_ha"] = nest_eigenvalues(flat, n_blk, k_frac.size());
    bands["eigen_on_device"] = solver.uses_device_eigen(solver.solve_dimension(config.nspin));
    bands["chunk_kpoints"] = chunk;
    // Stage split of the band solve (T-6): overlap preparation, time inside syevd/heevd, cuSOLVER
    // buffer setup, copies and solve; the rest is Bloch assembly and the Cholesky transforms.
    const auto eig_t1 = siesta_kokkos::scf::eigen_stage_times();
    bands["stage_s"] = {{"total", seconds_since(t_bands)},
                        {"prepare", prepare_s},
                        {"dense", eig_t1.dense_s - eig_t0.dense_s},
                        {"device_alloc", eig_t1.device_alloc_s - eig_t0.device_alloc_s},
                        {"device_h2d", eig_t1.device_h2d_s - eig_t0.device_h2d_s},
                        {"device_solve", eig_t1.device_solve_s - eig_t0.device_solve_s},
                        {"device_d2h", eig_t1.device_d2h_s - eig_t0.device_d2h_s},
                        {"assemble", eig_t1.assemble_s - eig_t0.assemble_s},
                        {"reduce", eig_t1.reduce_s - eig_t0.reduce_s}};
    bands["route"] =
        siesta_kokkos::scf::eigen_route_name(siesta_kokkos::scf::default_eigen_route());
    bands["device_factor"] = solver.device_factor() && host_fallbacks == 0 &&
                             !solver.prepared_overlaps().empty() &&
                             solver.prepared_overlaps().front().device_factor;
    bands["parallel_k"] = solver.parallel_k();
    bands["device_factor_host_fallbacks"] = host_fallbacks;
    return bands;
}

// Ab initio tight-binding model of the converged calculation (OPEN_ISSUES F3): H(T) and S(T) on the
// CSR pattern with orbital and geometry metadata. M(k) = sum_T exp(+2 pi i k.T) M(T), T =
// cell_shifts of the column orbital (lattice units), as in LapackEigenSolver.
void write_tight_binding(const std::string& path, const siesta_kokkos::scf::SCFRunResult& res,
                         const siesta_kokkos::core::Structure& st,
                         const siesta_kokkos::core::SCFConfig& config) {
    const auto& b = res.basis;
    json orbs = json::array();
    for (int mu = 0; mu < b.n_orb; ++mu) {
        const auto u = static_cast<std::size_t>(mu);
        orbs.push_back({{"atom", b.atom_of_orb[u]},
                        {"l", b.l_of_orb[u]},
                        {"m", b.m_of_orb[u]},
                        {"zeta", b.zeta_of_orb[u]},
                        {"core", b.is_core_orb[u] != 0},
                        {"frozen", !b.is_frozen_orb.empty() && b.is_frozen_orb[u] != 0},
                        {"rcut_bohr", b.rcut_of_orb[u]}});
    }
    const json tb = {
        {"format", "siesta_kokkos_tight_binding_v1"},
        {"units", {{"energy", "Hartree"}, {"length", "Bohr"}}},
        {"phase_convention",
         "M(k) = sum_T exp(+2 pi i k.T) M(T); T = cell_shifts (lattice units) of the "
         "column orbital; k in fractional reciprocal coordinates"},
        {"h_layout", "nspin 1: [nnz]; nspin 2: [up nnz, down nnz]; nspin 4/8: engine spin blocks"},
        {"cell_bohr", st.cell},
        {"pbc", st.pbc},
        {"positions_bohr", st.positions},
        {"atomic_numbers", st.atomic_numbers},
        {"species_labels", st.species_labels},
        {"species_indices", st.species_indices},
        {"nspin", config.nspin},
        {"n_electrons", res.n_electrons},
        {"fermi_energy_ha", res.state.fermi_energy},
        {"electronic_temperature_k", config.electronic_temperature_k},
        {"orbitals", orbs},
        {"row_ptr", res.pattern.row_ptr},
        {"col_idx", res.pattern.col_idx},
        {"cell_shifts", res.pattern.cell_shifts},
        {"h", res.h_out},
        {"s", res.s_sparse},
    };
    std::ofstream os(path);
    if (!os) {
        throw std::runtime_error("cannot write tight-binding file " + path);
    }
    os << tb.dump() << '\n';
}

/// Run options of a case.json "config" object (shared by --run-scf and --optimize-basis).
void apply_config_options(const json& jc, siesta_kokkos::scf::SCFRunOptions& opts,
                          siesta_kokkos::io::CaseInput& case_in) {
    // SCFConfig keys (mixing included) are parsed by io::parse_case_json_string; the run options
    // below are the rest. Unknown keys are reported, not silently dropped (OPEN_ISSUES R-U5).
    static const std::set<std::string> kKnown = {
        // SCFConfig (case_json.cpp)
        "nspin", "electronic_temperature_k", "mixing_mode", "mixer_kind", "spin_mixing_mode",
        "w_base", "n_hist", "max_scf_iter", "dm_tol", "h_tol", "enable_annealing",
        "enable_symmetry", "l_hartree", "ewald_lmax", "relativistic_mode", "hartree_backend",
        "grid_backend", "eigen_backend", "ewald_eta", "grid_tier", "xc_functional", "dispersion",
        "libxc_x_id", "libxc_c_id",
        // run options (here and in the run modes)
        "basis_tier", "kmesh", "use_recommended_defaults", "frozen_core", "frozen_core_electrons",
        "compute_forces_stress", "kshift", "net_charge", "energy_shift_ha", "energy_shift_tm_ha",
        "energy_shift_heavy_ha", "split_norm", "semicore_zeta", "soc_core_j_half", "taper_onset",
        "spectrum_tier", "spectrum_per_l", "spectrum_rc_bohr", "valence_rcuts_bohr", "grid_n_rad",
        "grid_n_ang", "e_tol_ha", "tight_binding_output", "band_kpoints", "band_chunk_kpoints",
        "provisional_exports", "pressure_ha_per_bohr3", "max_opt_evals"};
    std::vector<std::string> unknown;
    for (const auto& item : jc.items()) {
        if (kKnown.count(item.key()) == 0) {
            unknown.push_back(item.key());
        }
    }
    if (!unknown.empty()) {
        std::cerr << "Warning: unknown case.json config key(s) ignored:";
        for (const auto& k : unknown) {
            std::cerr << ' ' << k;
        }
        std::cerr << '\n';
    }
    if (jc.contains("basis_tier")) {
        opts.basis_options.tier = parse_basis_tier_any(jc.at("basis_tier").get<std::string>());
    }
    if (jc.contains("kmesh")) {
        opts.kmesh = jc.at("kmesh").get<std::array<int, 3>>();
    }
    if (jc.contains("use_recommended_defaults")) {
        opts.use_recommended_defaults = jc.at("use_recommended_defaults").get<bool>();
    }
    if (jc.contains("enable_symmetry")) {
        case_in.config.enable_symmetry = jc.at("enable_symmetry").get<bool>();
    }
    if (jc.contains("frozen_core")) {
        opts.basis_options.frozen_core = jc.at("frozen_core").get<bool>();
    }
    if (jc.contains("compute_forces_stress")) {
        opts.compute_forces_stress = jc.at("compute_forces_stress").get<bool>();
    }
    if (jc.contains("kshift")) {
        opts.kshift = jc.at("kshift").get<std::array<double, 3>>();
    }
    if (jc.contains("net_charge")) {
        opts.net_charge = jc.at("net_charge").get<double>();
    }
    if (jc.contains("energy_shift_ha")) {
        // An explicit shift applies to every species (main-group and d/f-block alike).
        opts.basis_options.energy_shift_ha = jc.at("energy_shift_ha").get<double>();
        opts.basis_options.energy_shift_tm_ha = opts.basis_options.energy_shift_ha;
        opts.basis_options.energy_shift_heavy_ha = opts.basis_options.energy_shift_ha;
    }
    if (jc.contains("energy_shift_tm_ha")) {
        opts.basis_options.energy_shift_tm_ha = jc.at("energy_shift_tm_ha").get<double>();
    }
    if (jc.contains("energy_shift_heavy_ha")) {
        opts.basis_options.energy_shift_heavy_ha = jc.at("energy_shift_heavy_ha").get<double>();
    }
    if (jc.contains("split_norm")) {
        opts.basis_options.split_norm_2z = jc.at("split_norm").get<double>();
    }
    if (jc.contains("soc_core_j_half")) {
        opts.basis_options.soc_core_j_half = jc.at("soc_core_j_half").get<bool>();
    }
    // Confined-spectrum basis (A8): a tier, or explicit radial functions per l, and one radius.
    if (jc.contains("semicore_zeta")) {
        opts.basis_options.semicore_zeta = jc.at("semicore_zeta").get<int>();
    }
    if (jc.contains("taper_onset")) {
        opts.basis_options.taper_onset_ratio = jc.at("taper_onset").get<double>();
    }
    if (jc.contains("spectrum_tier")) {
        opts.basis_options.spectrum_tier = jc.at("spectrum_tier").get<int>();
    }
    if (jc.contains("spectrum_per_l")) {
        opts.basis_options.spectrum_per_l = jc.at("spectrum_per_l").get<std::vector<int>>();
    }
    if (jc.contains("frozen_core_electrons")) {
        opts.frozen_core_electrons =
            jc.at("frozen_core_electrons").get<std::map<std::string, int>>();
    }
    if (jc.contains("valence_rcuts_bohr")) {
        opts.valence_rcuts_bohr =
            jc.at("valence_rcuts_bohr").get<std::map<std::string, std::vector<double>>>();
    }
    if (jc.contains("spectrum_rc_bohr")) {
        opts.basis_options.spectrum_rc_bohr = jc.at("spectrum_rc_bohr").get<double>();
    }
    if (jc.contains("e_tol_ha")) {
        opts.e_tol_ha = jc.at("e_tol_ha").get<double>();
    }
    // Becke grid overrides of the tier's radial shell count / Lebedev order.
    if (jc.contains("grid_n_rad")) {
        opts.n_rad_override = jc.at("grid_n_rad").get<int>();
    }
    if (jc.contains("grid_n_ang")) {
        opts.n_ang_override = jc.at("grid_n_ang").get<int>();
    }
}

int run_scf_case(const std::string& case_path, const CLIScfFlags& flags) {
    const std::string raw = read_text_file(case_path);
    const json root = json::parse(raw);
    auto case_in = siesta_kokkos::io::parse_case_json_string(raw);

    siesta_kokkos::scf::SCFRunOptions opts;
    opts.grid_max_cache_bytes = flags.grid_cache_bytes;
    opts.force_pinned_streaming = flags.force_stream;
    opts.stream_chunk_batches = flags.stream_chunk_batches;
    opts.audit_scf_transfers = flags.audit_transfers || flags.profile_scf;
    if (root.contains("config")) {
        apply_config_options(root.at("config"), opts, case_in);
    }
    // Nothing reads the energy-density matrix of an energy-only run here (review S-6).
    opts.keep_edm = false;

    siesta_kokkos::scf::SCFDriver driver;
    const auto res = driver.run(case_in.structure, case_in.config, opts);
    json out = json::parse(siesta_kokkos::io::to_observables_json_string(
        res.observables, case_in.structure.n_atoms()));
    append_run_summary(out, res, case_in.structure, case_in.config);

    // Bands and the tight-binding model come from H[D_out]: only from a converged run, unless the
    // case asks for provisional exports; never after a breakdown (review S-3). A provisional
    // tight-binding file gets the suffix ".provisional" so it cannot replace a converged one.
    const json jcfg = root.value("config", json::object());
    using siesta_kokkos::core::SCFOutcome;
    const SCFOutcome outcome = res.observables.outcome;
    const bool converged = outcome == SCFOutcome::Converged;
    const bool usable = outcome != SCFOutcome::NumericalBreakdown &&
                        outcome != SCFOutcome::InvalidInput && outcome != SCFOutcome::NotRun;
    const bool provisional = !converged && usable && jcfg.value("provisional_exports", false);
    const bool exports_allowed = converged || provisional;
    json skipped = json::array();
    double tight_binding_s = 0.0;
    double bands_s = 0.0;
    if (jcfg.contains("tight_binding_output")) {
        if (exports_allowed) {
            const auto t_tb = std::chrono::steady_clock::now();
            auto tb_path = jcfg.at("tight_binding_output").get<std::string>();
            if (provisional) {
                tb_path += ".provisional";
            }
            write_tight_binding(tb_path, res, case_in.structure, case_in.config);
            out["tight_binding_output"] = tb_path;
            tight_binding_s = seconds_since(t_tb);
        } else {
            skipped.push_back("tight_binding");
        }
    }
    if (jcfg.contains("band_kpoints")) {
        if (exports_allowed) {
            const auto t_bands = std::chrono::steady_clock::now();
            const auto band_k = jcfg.at("band_kpoints").get<std::vector<std::array<double, 3>>>();
            out["bands"] = compute_band_eigenvalues(res, case_in.structure, case_in.config, band_k,
                                                    jcfg.value("band_chunk_kpoints", 0));
            bands_s = seconds_since(t_bands);
        } else {
            skipped.push_back("bands");
        }
    }
    if (provisional && (jcfg.contains("tight_binding_output") || jcfg.contains("band_kpoints"))) {
        out["exports_provisional"] = true;
    }
    if (!skipped.empty()) {
        out["exports_skipped"] = {{"items", skipped},
                                  {"reason", (usable ? "SCF not converged: " : "SCF failed: ") +
                                                 out["outcome"].get<std::string>()}};
    }
    // Requested and actual backend per stage, in every run (S-4). on_device means an accelerator
    // ran the stage; device_kernels that the device implementation was used, which on CPU builds
    // runs on host threads; execution_space is where the stage ran (T-1).
    const auto binfo = siesta_kokkos::core::query_backend_info();
    const auto& cfg = case_in.config;
    const auto space = [&binfo](bool on_device) {
        return on_device ? binfo.execution_space : binfo.host_execution_space;
    };
    const auto& prof = res.profile;
    out["backends"] = {
        {"execution_space", binfo.execution_space},
        {"device_memory_space", binfo.device_memory_space},
        {"concurrency", binfo.concurrency},
        {"host_concurrency", binfo.host_concurrency},
        {"hartree",
         {{"requested", backend_name(cfg.hartree_backend)},
          {"on_device", prof.hartree_on_device},
          {"device_kernels", prof.hartree_device_kernels},
          {"execution_space", space(prof.hartree_on_device)}}},
        {"grid",
         {{"requested", backend_name(cfg.grid_backend)},
          {"on_device", prof.grid_on_device},
          {"device_kernels", prof.grid_device_kernels},
          {"orbitals_cached", prof.grid_orbitals_cached},
          {"execution_space", space(prof.grid_on_device)}}},
        {"eigen",
         {{"requested", backend_name(cfg.eigen_backend)},
          {"on_device", prof.eigen_on_device},
          {"solver", prof.eigen_on_device ? "cuSOLVER" : "LAPACK"},
          {"route",
           siesta_kokkos::scf::eigen_route_name(siesta_kokkos::scf::default_eigen_route())},
          {"device_factor", prof.eigen_device_factor},
          {"parallel_k", prof.eigen_parallel_k}}},
    };
    if (out.contains("bands")) {
        const bool b_dev = out["bands"]["eigen_on_device"].get<bool>();
        out["backends"]["bands_eigen"] = {{"requested", backend_name(cfg.eigen_backend)},
                                          {"on_device", b_dev},
                                          {"solver", b_dev ? "cuSOLVER" : "LAPACK"},
                                          {"route", out["bands"]["route"]},
                                          {"device_factor", out["bands"]["device_factor"]},
                                          {"parallel_k", out["bands"]["parallel_k"]}};
    }
    if (flags.profile_scf || flags.audit_transfers) {
        out["n_grid_batches"] = res.grid.batch_plan.n_batches;
        out["profile"] = profile_to_json(res.profile);
        out["backend"] = {
            {"execution_space", binfo.execution_space},
            {"device_memory_space", binfo.device_memory_space},
            {"concurrency", binfo.concurrency},
        };
    }
    // S-8: driver time (total_time_s) excludes the exports; engine_s runs from process start
    // (Kokkos initialization, input) to here, before the JSON is written.
    out["timing"] = {{"driver_s", res.profile.total_s},
                     {"species_s", res.profile.species_s}, // before the driver clock (T-2)
                     {"bands_s", bands_s},
                     {"tight_binding_s", tight_binding_s},
                     {"engine_s", seconds_since(kProcessStart)},
                     {"threads", binfo.host_concurrency}}; // host threads, also on GPU builds
    std::cout << out.dump(2) << '\n';
    return 0;
}

int run_scf_gaussian(const std::string& json_path, const CLIScfFlags& flags) {
    const json inp = json::parse(read_text_file(json_path));
    siesta_kokkos::core::Structure st;
    st.pbc = inp.value("pbc", std::array<bool, 3>{false, false, false});
    st.cell =
        inp.value("cell", std::array<double, 9>{50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0});
    st.positions = inp.at("positions_bohr").get<std::vector<std::array<double, 3>>>();
    st.species_indices = inp.at("species_indices").get<std::vector<int>>();
    st.atomic_numbers = inp.at("atomic_numbers").get<std::vector<int>>();
    st.species_labels = inp.at("species_labels").get<std::vector<std::string>>();
    if (inp.contains("initial_moments")) {
        st.initial_moments = inp.at("initial_moments").get<std::vector<std::array<double, 3>>>();
    }

    siesta_kokkos::core::SCFConfig cfg;
    cfg.nspin = inp.value("nspin", 1);
    cfg.xc_functional = parse_xc_any(inp.value("xc_functional", std::string("gga_pbe")));
    const std::string rel_str = inp.value("relativistic_mode", std::string("non_relativistic"));
    if (rel_str == "non_relativistic") {
        cfg.relativistic_mode = siesta_kokkos::core::RelativisticMode::NonRelativistic;
    } else if (rel_str == "atomic_zora") {
        cfg.relativistic_mode = siesta_kokkos::core::RelativisticMode::AtomicZora;
    } else if (rel_str == "zora_soc") {
        cfg.relativistic_mode = siesta_kokkos::core::RelativisticMode::ZoraSoc;
    } else {
        throw std::invalid_argument("Unsupported relativistic_mode: " + rel_str);
    }
    cfg.grid_tier = parse_grid_tier_any(inp.value("grid_tier", std::string("Tight")));
    cfg.l_hartree = inp.value("l_hartree", 8);
    cfg.ewald_lmax = inp.value("ewald_lmax", cfg.l_hartree);
    cfg.electronic_temperature_k = inp.value("electronic_temperature_k", 0.0);
    cfg.max_scf_iter = inp.value("max_scf_iter", 80);
    cfg.dm_tol = inp.value("dm_tol", 1.0e-7);
    cfg.h_tol = inp.value("h_tol", 1.0e-7);
    cfg.w_base = inp.value("w_base", 0.2);
    cfg.n_hist = inp.value("n_hist", 8);
    cfg.enable_symmetry = inp.value("enable_symmetry", true);
    if (inp.contains("mixer_kind")) {
        cfg.mixer_kind = parse_mixer_any(inp.at("mixer_kind").get<std::string>());
    }

    siesta_kokkos::scf::SCFRunOptions opts;
    opts.kmesh = inp.value("kmesh", std::array<int, 3>{1, 1, 1});
    opts.e_tol_ha = inp.value("e_tol_ha", 1.0e-8);
    opts.enable_adaptive_controller = inp.value("enable_adaptive_controller", true);
    opts.use_recommended_defaults = inp.value("use_recommended_defaults", false);
    opts.compute_forces_stress = inp.value("compute_forces_stress", true);
    opts.grid_max_cache_bytes = flags.grid_cache_bytes;
    opts.force_pinned_streaming = flags.force_stream;
    opts.stream_chunk_batches = flags.stream_chunk_batches;
    opts.audit_scf_transfers = flags.audit_transfers || flags.profile_scf;

    siesta_kokkos::species::AllElectronSpeciesGenerator gen;
    std::vector<siesta_kokkos::core::SpeciesData> species;
    for (const auto& sp_j : inp.at("species")) {
        const std::string sym = sp_j.at("symbol").get<std::string>();
        const int z = sp_j.at("atomic_number").get<int>();
        siesta_kokkos::core::SpeciesData sp = gen.generate_species(sym, z, cfg);
        sp.valence_orbitals.clear();
        sp.core_orbitals.clear();
        sp.core_eigenvalues_ha.clear();
        for (const auto& sh_j : sp_j.at("shells")) {
            sp.valence_orbitals.push_back(
                build_gaussian_radial(sh_j.at("l").get<int>(), sh_j.at("r_cut").get<double>(),
                                      sh_j.at("alphas").get<std::vector<double>>(),
                                      sh_j.at("coeffs").get<std::vector<double>>()));
        }
        sp.validate();
        species.push_back(std::move(sp));
    }

    siesta_kokkos::scf::SCFDriver driver;
    const auto res = driver.run_with_species(st, species, cfg, opts);
    const auto& ec = res.observables.energy_components;
    json out = {
        {"converged", res.state.outcome == siesta_kokkos::core::SCFOutcome::Converged},
        {"iterations", res.state.iteration},
        {"dm_out_recomputed", res.observables.dm_out_recomputed},
        {"last_scf_free_e", res.observables.last_scf_free_e},
        {"final_post_scf_free_e", res.observables.final_post_scf_free_e},
        {"harris_energy", res.observables.harris_energy},
        {"dm_residual", res.state.dm_residual},
        {"h_residual", res.state.h_residual},
        {"fermi_energy", res.state.fermi_energy},
        {"energy_components",
         {
             {"e_kin", ec.e_kin},
             {"e_na", ec.e_na},
             {"e_hartree", ec.e_hartree},
             {"e_one_centre_self", ec.e_one_centre_self},
             {"e_xc", ec.e_xc},
             {"e_entropy", ec.e_entropy},
             {"e_total", ec.e_total},
             {"e_free", ec.e_free},
         }},
        {"forces", res.observables.forces},
        {"stress", res.observables.stress},
        {"forces_stress_computed", res.observables.forces_stress_computed},
        {"mulliken_charges", res.observables.mulliken_charges},
    };
    if (flags.profile_scf || flags.audit_transfers) {
        out["profile"] = profile_to_json(res.profile);
        const auto binfo = siesta_kokkos::core::query_backend_info();
        out["backend"] = {
            {"execution_space", binfo.execution_space},
            {"device_memory_space", binfo.device_memory_space},
            {"concurrency", binfo.concurrency},
        };
    }
    std::cout << out.dump(2) << '\n';
    return 0;
}

int run_check_symmetry(const std::string& json_path) {
    const json inp = json::parse(read_text_file(json_path));
    siesta_kokkos::core::Structure st;
    st.pbc = inp.value("pbc", std::array<bool, 3>{true, true, true});
    st.cell =
        inp.value("cell", std::array<double, 9>{10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0});
    st.positions = inp.at("positions_bohr").get<std::vector<std::array<double, 3>>>();
    st.species_indices = inp.at("species_indices").get<std::vector<int>>();
    st.atomic_numbers = inp.at("atomic_numbers").get<std::vector<int>>();
    st.species_labels = inp.at("species_labels").get<std::vector<std::string>>();
    if (inp.contains("initial_moments")) {
        st.initial_moments = inp.at("initial_moments").get<std::vector<std::array<double, 3>>>();
    }

    siesta_kokkos::core::SCFConfig cfg;
    cfg.nspin = inp.value("nspin", 1);
    cfg.enable_symmetry = inp.value("enable_symmetry", true);
    const auto kmesh = inp.value("kmesh", std::array<int, 3>{1, 1, 1});
    const auto kshift = inp.value("kshift", std::array<double, 3>{0.0, 0.0, 0.0});
    const bool gamma_centered = inp.value("gamma_centered_k", true);

    const auto sg = siesta_kokkos::symmetry::extract_space_group(st, cfg);
    const auto kgrid =
        siesta_kokkos::symmetry::build_ibz_kpoint_mesh(st, sg, kmesh, kshift, gamma_centered);
    json out = {
        {"n_ops", sg.n_ops},
        {"subgroup_label", sg.subgroup_label},
        {"msg_type", sg.msg_type},
        {"spacegroup_number", sg.spacegroup_number},
        {"is_magnetic", sg.is_magnetic},
        {"has_time_reversal_k", sg.has_time_reversal_k},
        {"n_atoms", sg.n_atoms},
        {"n_irred_atoms", sg.n_irred_atoms},
        {"irred_atoms", sg.irred_atoms},
        {"irred_multiplicity", sg.irred_multiplicity},
        {"n_ibz_kpoints", static_cast<int>(kgrid.k_frac.size())},
        {"ibz_kpoints", kgrid.k_frac},
        {"ibz_weights", kgrid.weights},
    };
    std::cout << out.dump(2) << '\n';
    return 0;
}

int run_optimize_basis(const std::string& case_path) {
    const std::string raw = read_text_file(case_path);
    const json root = json::parse(raw);
    auto case_in = siesta_kokkos::io::parse_case_json_string(raw);

    siesta_kokkos::scf::SCFRunOptions opts;
    siesta_kokkos::species::BasisOptConfig opt_cfg;
    if (root.contains("config")) {
        const json& jc = root.at("config");
        // Same run settings as --run-scf (k-mesh and shift, frozen core, energy shifts, ...); the
        // optimised radii replace the valence radii.
        apply_config_options(jc, opts, case_in);
        opt_cfg.base_basis_options = opts.basis_options;
        if (jc.contains("pressure_ha_per_bohr3")) {
            opt_cfg.pressure_ha_per_bohr3 = jc.at("pressure_ha_per_bohr3").get<double>();
        }
        if (jc.contains("max_opt_evals")) {
            opt_cfg.max_evals = jc.at("max_opt_evals").get<int>();
        }
    }

    const auto res = siesta_kokkos::species::optimize_basis_enthalpy(case_in.structure,
                                                                     case_in.config, opts, opt_cfg);
    json out = {
        {"initial_enthalpy_ha", res.initial_enthalpy_ha},
        {"optimal_enthalpy_ha", res.optimal_enthalpy_ha},
        {"initial_energy_ha", res.initial_energy_ha},
        {"optimal_energy_ha", res.optimal_energy_ha},
        {"initial_rcuts", res.initial_rcuts},
        {"optimal_rcuts", res.optimal_rcuts},
        {"n_evals", res.n_evals},
        {"converged", res.converged},
    };
    json by_species = json::object();
    for (std::size_t isp = 0; isp < res.species_param_ranges.size(); ++isp) {
        const auto [beg, end] = res.species_param_ranges[isp];
        by_species[case_in.structure.species_labels[isp]] =
            std::vector<double>(res.optimal_rcuts.begin() + beg, res.optimal_rcuts.begin() + end);
    }
    out["optimal_rcuts_by_species"] = by_species;
    std::cout << out.dump(2) << '\n';
    return 0;
}

} // namespace

/**
 * @brief Process entry point for the \c siesta_kokkos CLI runner.
 * @param argc Command-line argument count.
 * @param argv Command-line argument values.
 * @return Exit status (0 on success).
 */
int main(int argc, char** argv) {
    try {
        siesta_kokkos::core::KokkosGuard kokkos_guard(argc, argv);
        // Experimental W_G group width of the device Hartree path (review T-7), for benchmarks.
        if (const char* w = std::getenv("SIESTA_KOKKOS_WG_GROUP_WIDTH"); w != nullptr && *w) {
            siesta_kokkos::hartree::set_device_wg_group_width(std::stoi(w));
        }
        // Route of the generalized eigenproblems (default "both"; "base" for the plain host
        // Cholesky path), SCF and band stages.
        if (const char* r = std::getenv("SIESTA_KOKKOS_EIGEN_ROUTE"); r != nullptr && *r) {
            siesta_kokkos::scf::set_default_eigen_route(siesta_kokkos::scf::parse_eigen_route(r));
        }

        if (argc < 2) {
            std::cerr
                << "Usage: siesta_kokkos_run [--info | --validate-case <case.json> | "
                   "--eval-atom <Z> | --eval-rvv10 <json> | --eval-gaussian-two-center <json> | "
                   "--eval-grid-hartree <json> | --check-symmetry <json> | "
                   "--optimize-basis <case.json> | --pseudo-atom <json> | "
                   "--run-scf <case.json> [--profile-scf] [--audit-transfers] [--force-stream] "
                   "[--grid-cache-mb N] [--stream-chunk-batches N] | "
                   "--run-scf-gaussian <json> [...]]\n";
            return 1;
        }

        auto parse_scf_flags = [&](int start_idx) -> CLIScfFlags {
            CLIScfFlags f;
            for (int i = start_idx; i < argc; ++i) {
                const std::string opt = argv[i];
                if (opt == "--profile-scf") {
                    f.profile_scf = true;
                } else if (opt == "--audit-transfers") {
                    f.audit_transfers = true;
                } else if (opt == "--force-stream") {
                    f.force_stream = true;
                } else if (opt == "--grid-cache-mb" && i + 1 < argc) {
                    f.grid_cache_bytes =
                        static_cast<std::size_t>(std::stoull(argv[++i])) * 1024ULL * 1024ULL;
                } else if (opt == "--stream-chunk-batches" && i + 1 < argc) {
                    f.stream_chunk_batches = std::stoi(argv[++i]);
                } else {
                    throw std::invalid_argument("Unknown SCF CLI flag: " + opt);
                }
            }
            return f;
        };

        const std::string arg1 = argv[1];
        if (arg1 == "--info") {
            const auto info = siesta_kokkos::core::query_backend_info();
            std::cout << siesta_kokkos::io::to_backend_info_json(info) << '\n';
            return 0;
        }
        if (arg1 == "--validate-case" && argc >= 3) {
            const auto parsed = siesta_kokkos::io::load_case_json(argv[2]);
            std::cout << siesta_kokkos::io::to_case_json_string(parsed) << '\n';
            return 0;
        }
        if (arg1 == "--eval-atom" && argc >= 3) {
            const int z = std::stoi(argv[2]);
            const bool zora = (argc >= 4 && std::string(argv[3]) == "--zora");
            return run_eval_atom(z, zora);
        }
        if (arg1 == "--eval-atom-soc" && argc >= 3) {
            return run_eval_atom_soc(std::stoi(argv[2]));
        }
        if (arg1 == "--eval-rvv10" && argc >= 3) {
            return run_eval_rvv10(argv[2]);
        }
        if (arg1 == "--eval-gaussian-two-center" && argc >= 3) {
            return run_eval_gaussian_two_center(argv[2]);
        }
        if (arg1 == "--eval-grid-hartree" && argc >= 3) {
            return run_eval_grid_hartree(argv[2]);
        }
        if (arg1 == "--check-symmetry" && argc >= 3) {
            return run_check_symmetry(argv[2]);
        }
        if (arg1 == "--pseudo-atom" && argc >= 3) {
            return run_pseudo_atom(argv[2]);
        }
        if (arg1 == "--optimize-basis" && argc >= 3) {
            return run_optimize_basis(argv[2]);
        }
        if (arg1 == "--run-scf" && argc >= 3) {
            return run_scf_case(argv[2], parse_scf_flags(3));
        }
        if (arg1 == "--run-scf-gaussian" && argc >= 3) {
            return run_scf_gaussian(argv[2], parse_scf_flags(3));
        }

        std::cerr << "Unknown or incomplete arguments.\n";
        return 1;
    } catch (const std::exception& exc) {
        std::cerr << "Error: " << exc.what() << '\n';
        return 2;
    } catch (...) {
        std::cerr << "Unknown fatal error.\n";
        return 2;
    }
}
