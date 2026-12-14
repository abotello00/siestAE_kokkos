#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/grid/becke_grid.hpp"
#include "siesta_kokkos/grid/grid_kernels.hpp"
#include "siesta_kokkos/integrals/neighbor_list.hpp"
#include "siesta_kokkos/observables/forces_stress.hpp"
#include "siesta_kokkos/scf/driver.hpp"
#include "siesta_kokkos/scf/eigensolver.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"
#include "siesta_kokkos/species/basis_opt.hpp"
#include "siesta_kokkos/symmetry/engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace siesta_kokkos;

core::Structure make_distorted_h2o_p3(std::array<double, 3> o_mom = {0.0, 0.0, 0.0},
                                      bool with_moments = false) {
    core::Structure st;
    st.cell = {30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0};
    st.pbc = {false, false, false};
    st.positions = {
        {0.05, -0.04, 0.24},
        {0.08, 1.48, -0.82},
        {-0.06, -1.36, -0.91},
    };
    st.species_indices = {0, 1, 1};
    st.atomic_numbers = {8, 1, 1};
    st.species_labels = {"O", "H"};
    if (with_moments) {
        st.initial_moments = {o_mom,
                              {-0.25 * o_mom[0], -0.25 * o_mom[1], -0.25 * o_mom[2]},
                              {-0.25 * o_mom[0], -0.25 * o_mom[1], -0.25 * o_mom[2]}};
    }
    st.validate();
    return st;
}

core::Structure make_distorted_si2_p3() {
    core::Structure st;
    st.cell = {
        0.00, 5.15, 5.10, // a1
        5.22, 0.04, 5.16, // a2
        5.12, 5.08, -0.03 // a3
    };
    st.pbc = {true, true, true};
    st.positions = {
        {0.04, -0.03, 0.02},
        {2.65, 2.49, 2.61},
    };
    st.species_indices = {0, 0};
    st.atomic_numbers = {14, 14};
    st.species_labels = {"Si"};
    st.validate();
    return st;
}

core::Structure make_o2_molecule(std::array<double, 3> mom_dir) {
    core::Structure st;
    st.cell = {28.0, 0.0, 0.0, 0.0, 28.0, 0.0, 0.0, 0.0, 28.0};
    st.pbc = {false, false, false};
    st.positions = {{0.0, 0.0, -1.14}, {0.0, 0.0, 1.14}};
    st.species_indices = {0, 0};
    st.atomic_numbers = {8, 8};
    st.species_labels = {"O"};
    st.initial_moments = {mom_dir, mom_dir};
    st.validate();
    return st;
}

core::Structure make_co_hcp_p3(std::array<double, 3> mom_dir) {
    const double a = 4.7377;
    const double c = 7.6900;
    const double sq3_2 = 0.5 * std::sqrt(3.0);
    core::Structure st;
    st.cell = {a, 0.0, 0.0, -0.5 * a, sq3_2 * a, 0.0, 0.0, 0.0, c};
    st.pbc = {true, true, true};
    auto frac_to_cart = [&](double f1, double f2, double f3) -> std::array<double, 3> {
        return {f1 * st.cell[0] + f2 * st.cell[3] + f3 * st.cell[6],
                f1 * st.cell[1] + f2 * st.cell[4] + f3 * st.cell[7],
                f1 * st.cell[2] + f2 * st.cell[5] + f3 * st.cell[8]};
    };
    st.positions = {frac_to_cart(1.0 / 3.0, 2.0 / 3.0, 0.25),
                    frac_to_cart(2.0 / 3.0, 1.0 / 3.0, 0.75)};
    st.species_indices = {0, 0};
    st.atomic_numbers = {27, 27};
    st.species_labels = {"Co"};
    st.initial_moments = {mom_dir, mom_dir};
    st.validate();
    return st;
}

template <typename Func> double fd4_p3(Func&& f, double h) {
    return (f(-2.0 * h) - 8.0 * f(-h) + 8.0 * f(h) - f(2.0 * h)) / (12.0 * h);
}

core::Structure displace_p3(core::Structure st, int ia, int d, double delta) {
    st.positions[static_cast<std::size_t>(ia)][static_cast<std::size_t>(d)] += delta;
    return st;
}

core::Structure strain_p3(core::Structure st, int al, int be, double eps) {
    for (int col = 0; col < 3; ++col) {
        st.cell[static_cast<std::size_t>(al + 3 * col)] +=
            eps * st.cell[static_cast<std::size_t>(be + 3 * col)];
    }
    for (auto& p : st.positions) {
        p[static_cast<std::size_t>(al)] += eps * p[static_cast<std::size_t>(be)];
    }
    return st;
}

} // namespace

TEST_CASE("Meta-GGA r2SCAN SCF forces and virial stress match 4th-order finite differences",
          "[phase3][r2scan][scf][forces_stress]") {
    scf::SCFDriver driver;

    // 1. Distorted H2O under r2SCAN (ZORA)
    {
        const core::Structure st0 = make_distorted_h2o_p3();
        core::SCFConfig cfg;
        cfg.xc_functional = core::XCFunctional::MggaR2Scan;
        cfg.relativistic_mode = core::RelativisticMode::AtomicZora;
        cfg.grid_tier = core::GridTier::Tight;
        cfg.l_hartree = 8;
        cfg.electronic_temperature_k = 0.0;
        cfg.dm_tol = 1.0e-8;
        cfg.h_tol = 1.0e-8;

        scf::SCFRunOptions opts;
        opts.basis_options.tier = species::BasisTier::SZ;
        opts.e_tol_ha = 1.0e-9;

        const scf::SCFRunResult base = driver.run(st0, cfg, opts);
        REQUIRE(base.state.outcome == core::SCFOutcome::Converged);
        REQUIRE(base.observables.dm_out_recomputed);

        scf::SCFRunOptions fd_opts = opts;
        fd_opts.compute_forces_stress = false;
        const double h = 2.0e-3;
        for (int d = 0; d < 3; ++d) {
            const double d_scf = fd4_p3(
                [&](double delta) {
                    return driver.run(displace_p3(st0, 1, d, delta), cfg, fd_opts)
                        .observables.final_post_scf_free_e;
                },
                h);
            REQUIRE(std::abs(base.observables.forces[1][static_cast<std::size_t>(d)] - (-d_scf)) <=
                    2.0e-5);
        }
    }

    // 2. Distorted periodic Si under r2SCAN
    {
        const core::Structure st0 = make_distorted_si2_p3();
        core::SCFConfig cfg;
        cfg.xc_functional = core::XCFunctional::MggaR2Scan;
        cfg.relativistic_mode = core::RelativisticMode::NonRelativistic;
        cfg.grid_tier = core::GridTier::Intermediate;
        cfg.l_hartree = 8;
        cfg.ewald_lmax = 8;
        cfg.electronic_temperature_k = 300.0;
        cfg.dm_tol = 1.0e-7;
        cfg.h_tol = 1.0e-7;

        scf::SCFRunOptions opts;
        opts.kmesh = {1, 1, 1};
        opts.basis_options.tier = species::BasisTier::SZ;
        opts.e_tol_ha = 1.0e-8;

        const scf::SCFRunResult base = driver.run(st0, cfg, opts);
        REQUIRE(base.state.outcome == core::SCFOutcome::Converged);

        scf::SCFRunOptions fd_opts = opts;
        fd_opts.compute_forces_stress = false;
        const double h = 2.0e-3;
        const double df0x_scf = fd4_p3(
            [&](double delta) {
                return driver.run(displace_p3(st0, 0, 0, delta), cfg, fd_opts)
                    .observables.final_post_scf_free_e;
            },
            h);
        REQUIRE(std::abs(base.observables.forces[0][0] - (-df0x_scf)) <= 2.0e-5);

        const double omega = st0.volume();
        const double ds00_scf = fd4_p3(
            [&](double eps) {
                return driver.run(strain_p3(st0, 0, 0, eps), cfg, fd_opts)
                    .observables.final_post_scf_free_e;
            },
            h);
        REQUIRE(std::abs(base.observables.stress[0] - ds00_scf / omega) <= 2.0e-5);
    }
}

TEST_CASE("Non-collinear nspin=4 matches collinear nspin=2 and is SO(3) spin-rotation invariant",
          "[phase3][nc][scf][forces]") {
    scf::SCFDriver driver;

    core::SCFConfig cfg_col;
    cfg_col.nspin = 2;
    cfg_col.xc_functional = core::XCFunctional::GgaPbe;
    cfg_col.relativistic_mode = core::RelativisticMode::AtomicZora;
    cfg_col.grid_tier = core::GridTier::Tight;
    cfg_col.l_hartree = 6;
    cfg_col.electronic_temperature_k = 100.0;
    cfg_col.enable_symmetry = false;
    cfg_col.dm_tol = 1.0e-8;
    cfg_col.h_tol = 1.0e-8;
    cfg_col.w_base = 0.15;

    core::SCFConfig cfg_nc = cfg_col;
    cfg_nc.nspin = 4;

    scf::SCFRunOptions opts;
    opts.basis_options.tier = species::BasisTier::SZ;
    opts.e_tol_ha = 1.0e-9;

    const core::Structure st_z = make_o2_molecule({0.0, 0.0, 1.0});
    const double theta = 1.1;
    const double phi = 0.7;
    const core::Structure st_tilt = make_o2_molecule(
        {std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)});

    const auto r_col = driver.run(st_z, cfg_col, opts);
    const auto r_nc_z = driver.run(st_z, cfg_nc, opts);
    const auto r_nc_tilt = driver.run(st_tilt, cfg_nc, opts);

    REQUIRE(r_col.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(r_nc_z.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(r_nc_tilt.state.outcome == core::SCFOutcome::Converged);

    // Collinear z vs NC z
    REQUIRE(std::abs(r_nc_z.observables.final_post_scf_free_e -
                     r_col.observables.final_post_scf_free_e) <= 1.0e-9);
    REQUIRE(std::abs(r_nc_z.state.total_magnetic_moment[2] -
                     r_col.state.total_magnetic_moment[2]) <= 1.0e-7);

    // SO(3) invariance under arbitrary global spin rotation
    REQUIRE(std::abs(r_nc_tilt.observables.final_post_scf_free_e -
                     r_nc_z.observables.final_post_scf_free_e) <= 1.0e-8);
    auto vec_norm = [](const std::array<double, 3>& v) {
        return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    };
    REQUIRE(std::abs(vec_norm(r_nc_tilt.state.total_magnetic_moment) -
                     vec_norm(r_nc_z.state.total_magnetic_moment)) <= 1.0e-6);

    // Analytical NC forces vs 4th-order FD
    scf::SCFRunOptions fd_opts = opts;
    fd_opts.compute_forces_stress = false;
    const double h = 2.0e-3;
    const double df_o0_z = fd4_p3(
        [&](double delta) {
            return driver.run(displace_p3(st_tilt, 0, 2, delta), cfg_nc, fd_opts)
                .observables.final_post_scf_free_e;
        },
        h);
    REQUIRE(std::abs(r_nc_tilt.observables.forces[0][2] - (-df_o0_z)) <= 2.0e-5);
}

TEST_CASE(
    "All-electron ZORA-SOC exhibits exact Kramers pairs, p/d j-splitting, and symmetry parity",
    "[external][phase3][zora_soc][symmetry]") {
    scf::SCFDriver driver;

    // 1. Isolated Xe atom (Z=54) in molecule box: check Kramers pairs and 5p / 4d SOC splitting
    {
        core::Structure xe;
        xe.cell = {24.0, 0.0, 0.0, 0.0, 24.0, 0.0, 0.0, 0.0, 24.0};
        xe.pbc = {false, false, false};
        xe.positions = {{12.0, 12.0, 12.0}};
        xe.species_indices = {0};
        xe.atomic_numbers = {54};
        xe.species_labels = {"Xe"};

        core::SCFConfig cfg;
        cfg.nspin = 8;
        cfg.xc_functional = core::XCFunctional::GgaPbe;
        cfg.relativistic_mode = core::RelativisticMode::ZoraSoc;
        cfg.grid_tier = core::GridTier::Tight;
        cfg.l_hartree = 6;
        cfg.electronic_temperature_k = 0.0;
        cfg.enable_symmetry = false;
        cfg.dm_tol = 1.0e-7;
        cfg.h_tol = 1.0e-7;

        scf::SCFRunOptions opts;
        opts.basis_options.tier = species::BasisTier::SZ;
        opts.compute_forces_stress = false;

        const auto res = driver.run(xe, cfg, opts);
        REQUIRE(res.state.outcome == core::SCFOutcome::Converged);

        scf::LapackEigenSolver solver;
        solver.prepare(xe, res.basis, res.pattern, res.s_sparse, res.kgrid);
        const auto eig = solver.solve(res.h_out, 8, 54.0, 0.0);
        const int two_n = static_cast<int>(eig.eigenvalues.size());
        REQUIRE(two_n == 2 * res.basis.n_orb);

        // Every eigenvalue must appear in exact Kramers degenerate pairs. 1e-8 Ha: the j-resolved
        // core (contracted 2p1/2 ... 4d3/2 functions) worsens the overlap conditioning, and pairs
        // split by up to ~1e-9 Ha in the generalized eigensolve (1e-9 before them).
        for (int m = 0; m + 1 < two_n; m += 2) {
            REQUIRE(std::abs(eig.eigenvalues[static_cast<std::size_t>(m + 1)] -
                             eig.eigenvalues[static_cast<std::size_t>(m)]) <= 1.0e-8);
        }

        // Highest occupied manifold of Xe is 5p^6 (indices 48..53): p_{1/2} (2 states) < p_{3/2}
        // (4 states). Check multiplicity and physical splitting (~1.2-1.4 eV vs NIST 1.31 eV).
        const double e_5p12 = eig.eigenvalues[48];
        REQUIRE(std::abs(eig.eigenvalues[49] - e_5p12) <= 1.0e-8);
        const double e_5p32 = eig.eigenvalues[50];
        for (int k = 51; k <= 53; ++k) {
            REQUIRE(std::abs(eig.eigenvalues[static_cast<std::size_t>(k)] - e_5p32) <= 1.0e-8);
        }
        const double split_5p_ev = (e_5p32 - e_5p12) * core::kHartreeToEv;
        REQUIRE(split_5p_ev > 0.8);
        REQUIRE(split_5p_ev < 1.8);

        // Verify 4d_{3/2} (4 states, indices 36..39) < 4d_{5/2} (6 states, indices 40..45) <
        // 5s_{1/2} (2 states, indices 46..47)
        const double e_4d32 = eig.eigenvalues[36];
        for (int k = 37; k <= 39; ++k) {
            REQUIRE(std::abs(eig.eigenvalues[static_cast<std::size_t>(k)] - e_4d32) <= 1.0e-8);
        }
        const double e_4d52 = eig.eigenvalues[40];
        for (int k = 41; k <= 45; ++k) {
            REQUIRE(std::abs(eig.eigenvalues[static_cast<std::size_t>(k)] - e_4d52) <= 1.0e-8);
        }
        REQUIRE(std::abs(eig.eigenvalues[47] - eig.eigenvalues[46]) <= 1.0e-8);
        REQUIRE(e_4d52 < eig.eigenvalues[46]);
        const double split_4d_ev = (e_4d52 - e_4d32) * core::kHartreeToEv;
        REQUIRE(split_4d_ev > 1.5);
        REQUIRE(split_4d_ev < 2.8);
    }

    // 2. Symmetry-on vs symmetry-off parity for Co hcp nspin=4 and nspin=8 (ZORA-SOC)
    {
        const core::Structure st_co = make_co_hcp_p3({0.0, 0.0, 2.0});
        for (int nspin_mode : {4, 8}) {
            core::SCFConfig cfg;
            cfg.nspin = nspin_mode;
            cfg.xc_functional = core::XCFunctional::GgaPbe;
            cfg.relativistic_mode = (nspin_mode == 8) ? core::RelativisticMode::ZoraSoc
                                                      : core::RelativisticMode::AtomicZora;
            cfg.grid_tier = core::GridTier::Intermediate;
            cfg.l_hartree = 6;
            cfg.ewald_lmax = 6;
            cfg.electronic_temperature_k = 300.0;
            cfg.dm_tol = 1.0e-6;
            cfg.h_tol = 1.0e-6;
            cfg.w_base = 0.10;
            cfg.max_scf_iter = 100;

            scf::SCFRunOptions opts;
            opts.kmesh = {2, 2, 2};
            opts.basis_options.tier = species::BasisTier::SZ;
            // Symmetry parity only. With the j-resolved core this SZ/intermediate/300 K metal stalls
            // at dm ~1e-5 for some grids (OPEN_ISSUES A16); the basis itself is tested elsewhere.
            opts.basis_options.soc_core_j_half = false;
            opts.compute_forces_stress = false;
            opts.e_tol_ha = 1.0e-7;

            cfg.enable_symmetry = false;
            const auto res_full = driver.run(st_co, cfg, opts);
            cfg.enable_symmetry = true;
            const auto res_sym = driver.run(st_co, cfg, opts);

            REQUIRE(res_full.state.outcome == core::SCFOutcome::Converged);
            REQUIRE(res_sym.state.outcome == core::SCFOutcome::Converged);
            const double diff_ev = std::abs(res_sym.observables.final_post_scf_free_e -
                                            res_full.observables.final_post_scf_free_e) *
                                   core::kHartreeToEv;
            REQUIRE(diff_ev <= 2.0e-4); // <= 0.2 meV/cell scf_params contract
        }
    }
}

TEST_CASE("Frozen core: valence orthogonal to the core span, variational bound, AE-consistent "
          "energy differences (A7)",
          "[phase3][frozen_core][scf]") {
    scf::SCFDriver driver;

    core::Structure h2o_eq = make_distorted_h2o_p3();
    core::Structure h2o_str = h2o_eq;
    h2o_str.positions[1][1] += 0.25;
    h2o_str.positions[2][1] -= 0.25;

    core::SCFConfig cfg;
    cfg.xc_functional = core::XCFunctional::GgaPbe;
    cfg.relativistic_mode = core::RelativisticMode::AtomicZora;
    cfg.grid_tier = core::GridTier::Tight;
    cfg.l_hartree = 8;
    cfg.electronic_temperature_k = 0.0;
    cfg.dm_tol = 1.0e-7;
    cfg.h_tol = 1.0e-7;

    scf::SCFRunOptions opts_ae;
    opts_ae.basis_options.tier = species::BasisTier::DZP;
    opts_ae.basis_options.frozen_core = false;
    opts_ae.compute_forces_stress = false;

    scf::SCFRunOptions opts_fc = opts_ae;
    opts_fc.basis_options.frozen_core = true;

    const auto ae_eq = driver.run(h2o_eq, cfg, opts_ae);
    const auto ae_str = driver.run(h2o_str, cfg, opts_ae);
    const auto fc_eq = driver.run(h2o_eq, cfg, opts_fc);
    const auto fc_str = driver.run(h2o_str, cfg, opts_fc);

    REQUIRE(ae_eq.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(ae_str.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(fc_eq.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(fc_str.state.outcome == core::SCFOutcome::Converged);

    // Same basis as all-electron; only O 1s is frozen.
    REQUIRE(fc_eq.basis.n_orb == ae_eq.basis.n_orb);
    REQUIRE(fc_eq.n_frozen_core_orbitals == 1);
    REQUIRE(ae_eq.n_frozen_core_orbitals == 0);
    REQUIRE(fc_eq.n_electrons == Catch::Approx(10.0));

    // Variational bound: the frozen core is a constrained minimum of the same functional in the
    // same basis, so E_FC >= E_AE; the difference is the O 1s relaxation (1.2 meV measured).
    const double e_fc = fc_eq.observables.final_post_scf_free_e;
    const double e_ae = ae_eq.observables.final_post_scf_free_e;
    REQUIRE(e_fc >= e_ae);
    REQUIRE(e_fc - e_ae <= 2.0e-4);
    const double de_ae =
        ae_str.observables.final_post_scf_free_e - ae_eq.observables.final_post_scf_free_e;
    const double de_fc =
        fc_str.observables.final_post_scf_free_e - fc_eq.observables.final_post_scf_free_e;
    REQUIRE(std::abs(de_fc - de_ae) <= 2.0e-5);

    // The frozen core level is not an eigenvalue; valence states start at O 2s.
    scf::LapackEigenSolver solver_fc;
    solver_fc.prepare(h2o_eq, fc_eq.basis, fc_eq.pattern, fc_eq.s_sparse, fc_eq.kgrid);
    REQUIRE(solver_fc.n_frozen_orbitals() == 1);
    const auto eig_fc = solver_fc.solve(fc_eq.h_out, 1, 10.0, 0.0);
    REQUIRE(eig_fc.eigenvalues.size() == static_cast<std::size_t>(fc_eq.basis.n_orb - 1));
    REQUIRE(eig_fc.eigenvalues.front() > -2.0);
    REQUIRE(eig_fc.eigenvalues.front() < -0.5);
    REQUIRE(eig_fc.total_electrons == Catch::Approx(10.0).margin(1e-10));

    // Core + valence occupied space: P = D/2 is an S-projector (P S P = P) only if the valence
    // states are orthogonal to the frozen core, and Tr[P S] = 5.
    const auto n = static_cast<std::size_t>(fc_eq.basis.n_orb);
    std::vector<double> p_mat(n * n, 0.0);
    std::vector<double> s_mat(n * n, 0.0);
    for (std::size_t mu = 0; mu < n; ++mu) {
        for (auto e = fc_eq.pattern.row_ptr[mu]; e < fc_eq.pattern.row_ptr[mu + 1]; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const auto nu = static_cast<std::size_t>(fc_eq.pattern.col_idx[eu]);
            p_mat[mu + nu * n] += 0.5 * eig_fc.dm_sparse[eu];
            s_mat[mu + nu * n] += fc_eq.s_sparse[eu];
        }
    }
    double tr_ps = 0.0;
    double max_dev = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double psp = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                for (std::size_t l = 0; l < n; ++l) {
                    psp += p_mat[i + k * n] * s_mat[k + l * n] * p_mat[l + j * n];
                }
            }
            max_dev = std::max(max_dev, std::abs(psp - p_mat[i + j * n]));
        }
        for (std::size_t k = 0; k < n; ++k) {
            tr_ps += p_mat[i + k * n] * s_mat[k + i * n];
        }
    }
    REQUIRE(tr_ps == Catch::Approx(5.0).margin(1e-10));
    REQUIRE(max_dev < 1.0e-9);
}

TEST_CASE("Frozen-core forces match finite differences of the energy (A7)",
          "[phase3][frozen_core][forces]") {
    // The energy-density matrix D_c H D_c + D_c H D_v + D_v H D_c + sum f eps c c^H makes the
    // analytic forces exact derivatives: their finite-difference error (O(h^2) truncation and grid
    // noise) equals the all-electron one, measured to 6e-10 Ha/Bohr. The former radially
    // core-orthogonalised basis was 4e-7 Ha/Bohr off.
    core::SCFConfig cfg;
    cfg.xc_functional = core::XCFunctional::GgaPbe;
    cfg.relativistic_mode = core::RelativisticMode::NonRelativistic;
    cfg.grid_tier = core::GridTier::Tight;
    cfg.electronic_temperature_k = 0.0;
    cfg.dm_tol = 1.0e-9;
    cfg.h_tol = 1.0e-9;
    const scf::SCFDriver driver;
    const core::Structure st0 = make_distorted_h2o_p3();
    const double h = 4.0e-3;
    std::array<std::array<double, 2>, 2> err{};
    for (const bool frozen : {false, true}) {
        scf::SCFRunOptions opts;
        opts.basis_options.tier = species::BasisTier::DZP;
        opts.basis_options.frozen_core = frozen;
        const auto r0 = driver.run(st0, cfg, opts);
        REQUIRE(r0.n_frozen_core_orbitals == (frozen ? 1 : 0));
        opts.compute_forces_stress = false;
        for (const int axis : {0, 1}) {
            core::Structure sp = st0;
            core::Structure sm = st0;
            sp.positions[1][static_cast<std::size_t>(axis)] += h;
            sm.positions[1][static_cast<std::size_t>(axis)] -= h;
            const double ep = driver.run(sp, cfg, opts).observables.final_post_scf_free_e;
            const double em = driver.run(sm, cfg, opts).observables.final_post_scf_free_e;
            const double f_fd = -(ep - em) / (2.0 * h);
            const double f_an = r0.observables.forces[1][static_cast<std::size_t>(axis)];
            err[frozen ? 1 : 0][static_cast<std::size_t>(axis)] = f_an - f_fd;
            REQUIRE(std::abs(f_an - f_fd) < 5.0e-6);
        }
    }
    for (std::size_t axis = 0; axis < 2; ++axis) {
        INFO("axis " << axis << " FD error AE " << err[0][axis] << " FC " << err[1][axis]);
        REQUIRE(std::abs(err[1][axis] - err[0][axis]) < 3.0e-8);
    }
}

TEST_CASE("Frozen core of a given electron count freezes the innermost (n, l) shells (A7)",
          "[phase3][frozen_core]") {
    core::SCFConfig cfg;
    cfg.xc_functional = core::XCFunctional::GgaPbe;
    const species::AllElectronSpeciesGenerator gen;
    core::SpeciesData w = gen.generate_species("W", 74, cfg);
    auto frozen_orbitals = [](const core::SpeciesData& sp) {
        int n = 0;
        for (std::size_t i = 0; i < sp.core_orbitals.size(); ++i) {
            n += sp.core_shell_frozen[i] != 0 ? 2 * sp.core_orbitals[i].l + 1 : 0;
        }
        return n;
    };
    // PseudoDojo W: 5s5p5d6s valence (Z_val 14), 1s..4f frozen although 4f lies above 5s5p.
    species::select_frozen_core_electrons(w, 60);
    REQUIRE(w.frozen_core);
    REQUIRE(frozen_orbitals(w) == 30);
    for (std::size_t i = 0; i < w.core_orbitals.size(); ++i) {
        const bool semicore = w.core_orbitals[i].n_quantum == 5;
        REQUIRE((w.core_shell_frozen[i] == 0) == semicore);
    }
    species::select_frozen_core_electrons(w, 68);
    REQUIRE(frozen_orbitals(w) == 34);
    species::select_frozen_core_electrons(w, 0);
    REQUIRE_FALSE(w.frozen_core);
    REQUIRE_THROWS_AS(species::select_frozen_core_electrons(w, 61), std::invalid_argument);
    REQUIRE_THROWS_AS(species::select_frozen_core_electrons(w, 70), std::invalid_argument);
}

TEST_CASE("Periodic frozen core (complex k) stays above the all-electron energy (A7)",
          "[phase3][frozen_core][scf]") {
    core::Structure si;
    const double a = 5.43 / core::kBohrToAngstrom;
    si.cell = {0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0};
    si.pbc = {true, true, true};
    si.positions = {{0.0, 0.0, 0.0}, {0.25 * a, 0.25 * a, 0.25 * a}};
    si.species_indices = {0, 0};
    si.atomic_numbers = {14, 14};
    si.species_labels = {"Si"};
    si.validate();
    core::SCFConfig cfg;
    cfg.xc_functional = core::XCFunctional::GgaPbe;
    cfg.grid_tier = core::GridTier::Light;
    scf::SCFRunOptions opts;
    opts.basis_options.tier = species::BasisTier::DZP;
    opts.kmesh = {3, 3, 3};
    opts.kshift = {0.0, 0.0, 0.0};
    opts.compute_forces_stress = false;
    const scf::SCFDriver driver;
    const auto ae = driver.run(si, cfg, opts);
    opts.frozen_core_electrons = {{"Si", 10}};
    const auto fc = driver.run(si, cfg, opts);
    REQUIRE(ae.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(fc.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(fc.n_frozen_core_orbitals == 10);
    const double de = fc.observables.final_post_scf_free_e - ae.observables.final_post_scf_free_e;
    REQUIRE(de >= 0.0);
    REQUIRE(de < 2.0e-4); // 1.65 meV measured (DZP, intermediate grid)
}

TEST_CASE("Junquera basis-enthalpy optimizer reduces basis enthalpy monotonically with symmetry",
          "[phase3][basis_opt]") {
    const core::Structure h2o = make_distorted_h2o_p3();
    core::SCFConfig cfg;
    cfg.xc_functional = core::XCFunctional::GgaPbe;
    cfg.relativistic_mode = core::RelativisticMode::AtomicZora;
    cfg.grid_tier = core::GridTier::Intermediate;
    cfg.l_hartree = 6;
    cfg.electronic_temperature_k = 0.0;
    cfg.dm_tol = 1.0e-6;
    cfg.h_tol = 1.0e-6;

    species::BasisOptConfig opt_cfg;
    opt_cfg.pressure_ha_per_bohr3 = 0.002;
    opt_cfg.max_evals = 25;
    opt_cfg.tol_ha = 1.0e-4;
    opt_cfg.base_basis_options.tier = species::BasisTier::SZ;

    const auto opt_res = species::optimize_basis_enthalpy(h2o, cfg, {}, opt_cfg);
    REQUIRE(opt_res.n_evals >= 4);
    REQUIRE(opt_res.optimal_enthalpy_ha < opt_res.initial_enthalpy_ha);
    REQUIRE(opt_res.optimal_rcuts.size() == opt_res.initial_rcuts.size());
    for (double rc : opt_res.optimal_rcuts) {
        REQUIRE(rc >= opt_cfg.min_rcut_bohr);
        REQUIRE(rc <= opt_cfg.max_rcut_bohr);
    }
}

TEST_CASE("ZORA-SOC basis with j = 1/2 radial functions reproduces the Pb 6p and 5d splittings",
          "[external][phase3][soc][pb]") {
    // OPEN_ISSUES A2 / D-018: shared scalar radial functions gave 6p 1.19 eV vs NIST RLDA 1.49 eV.
    std::ifstream ifs(std::string(SIESTA_KOKKOS_SOURCE_DIR) + "/tests/fixtures/nist_atoms.json");
    REQUIRE(ifs.is_open());
    const nlohmann::json rlda =
        nlohmann::json::parse(ifs).at("atoms").at("Pb").at("orbital_eigenvalues_ha").at("RLDA");
    siesta_kokkos::core::Structure pb;
    pb.pbc = {false, false, false};
    pb.cell = {40.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 40.0};
    pb.positions = {{0.0, 0.0, 0.0}};
    pb.species_indices = {0};
    pb.atomic_numbers = {82};
    pb.species_labels = {"Pb"};
    siesta_kokkos::core::SCFConfig cfg;
    cfg.nspin = 8;
    cfg.relativistic_mode = siesta_kokkos::core::RelativisticMode::ZoraSoc;
    cfg.xc_functional = siesta_kokkos::core::XCFunctional::LdaVwn5;
    cfg.electronic_temperature_k = 0.0;
    cfg.max_scf_iter = 60;
    siesta_kokkos::scf::SCFRunOptions opts;
    opts.basis_options.tier = siesta_kokkos::species::BasisTier::SZ;
    opts.compute_forces_stress = false;
    const auto res = siesta_kokkos::scf::SCFDriver{}.run(pb, cfg, opts);
    REQUIRE(res.state.outcome == siesta_kokkos::core::SCFOutcome::Converged);

    // Group the (Kramers-degenerate) eigenvalues into levels with their degeneracies.
    std::vector<std::pair<double, int>> levels;
    for (double e : res.eigenvalues_ha) {
        if (!levels.empty() && std::abs(e - levels.back().first) < 1.0e-4) {
            ++levels.back().second;
        } else {
            levels.emplace_back(e, 1);
        }
    }
    // Valence window: 5d3/2 (4), 5d5/2 (6), 6s (2), 6p1/2 (2), 6p3/2 (4).
    std::vector<std::pair<double, int>> val;
    for (const auto& lv : levels) {
        if (lv.first > -1.0 && lv.first < 0.1) {
            val.push_back(lv);
        }
    }
    REQUIRE(val.size() >= 5);
    const double d_split = val[1].first - val[0].first;
    const double p_split = val[4].first - val[3].first;
    REQUIRE(val[0].second == 4);
    REQUIRE(val[1].second == 6);
    REQUIRE(val[3].second == 2);
    REQUIRE(val[4].second == 4);
    const double d_ref = rlda.at("5d")[1].get<double>() - rlda.at("5d")[0].get<double>();
    const double p_ref = rlda.at("6p")[1].get<double>() - rlda.at("6p")[0].get<double>();
    // With the j-resolved core (2p1/2 ... 5d3/2 functions) the SZ atom gives 5d 2.573 vs 2.592 eV
    // and 6p 1.393 vs 1.492 eV; the 6p deficit is the single valence zeta (tier2/tier3: 1.585).
    INFO("5d " << d_split << " vs " << d_ref << ", 6p " << p_split << " vs " << p_ref);
    REQUIRE(std::abs(d_split - d_ref) <= 0.02 * d_ref);
    REQUIRE(std::abs(p_split - p_ref) <= 0.08 * p_ref);
}

TEST_CASE("Spinor density matrix of k/-k folded meshes adds the Kramers partner (R-P1)",
          "[phase3][zora_soc][kpoints]") {
    // Zincblende GaAs (no inversion centre) with ZORA-SOC on a full 3x3x3 Gamma-centred mesh:
    // the Hamiltonian of a paramagnetic density is time-reversal invariant, so folding k and -k
    // must leave the density matrix unchanged once the partner J G(k)^* J^T is added.
    const double a = 10.68;
    core::Structure st;
    st.cell = {0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0};
    st.pbc = {true, true, true};
    st.positions = {{0.0, 0.0, 0.0}, {0.25 * a, 0.25 * a, 0.25 * a}};
    st.species_indices = {0, 1};
    st.atomic_numbers = {31, 33};
    st.species_labels = {"Ga", "As"};
    st.initial_moments = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}; // paramagnetic start

    core::SCFConfig cfg;
    cfg.nspin = 8;
    cfg.xc_functional = core::XCFunctional::GgaPbe;
    cfg.relativistic_mode = core::RelativisticMode::ZoraSoc;
    cfg.grid_tier = core::GridTier::Light;
    cfg.l_hartree = 4;
    cfg.enable_symmetry = false;
    cfg.max_scf_iter = 1;
    scf::SCFRunOptions opts;
    opts.basis_options.tier = species::BasisTier::SZ;
    opts.compute_forces_stress = false;
    opts.kmesh = {3, 3, 3};
    opts.gamma_centered_k = true;
    scf::SCFDriver driver;
    const auto res = driver.run(st, cfg, opts);
    // Without symmetry, spinor runs no longer fold k and -k.
    REQUIRE(res.kgrid.k_frac.size() == 27);
    REQUIRE_FALSE(res.kgrid.time_reversal_folded);

    // Fold the full mesh by hand: one representative of each {k, -k} pair, weights summed.
    scf::KPointGrid folded;
    std::vector<bool> used(res.kgrid.k_frac.size(), false);
    for (std::size_t i = 0; i < res.kgrid.k_frac.size(); ++i) {
        if (used[i]) {
            continue;
        }
        used[i] = true;
        double w = res.kgrid.weights[i];
        for (std::size_t j = i + 1; j < res.kgrid.k_frac.size(); ++j) {
            bool minus = true;
            for (int ax = 0; ax < 3; ++ax) {
                const double s = res.kgrid.k_frac[i][static_cast<std::size_t>(ax)] +
                                 res.kgrid.k_frac[j][static_cast<std::size_t>(ax)];
                minus = minus && std::abs(s - std::round(s)) < 1.0e-9;
            }
            if (!used[j] && minus) {
                used[j] = true;
                w += res.kgrid.weights[j];
            }
        }
        folded.k_frac.push_back(res.kgrid.k_frac[i]);
        folded.weights.push_back(w);
    }
    REQUIRE(folded.k_frac.size() == 14);

    const double n_el = 64.0;
    auto solve_with = [&](const scf::KPointGrid& kg) {
        scf::LapackEigenSolver solver;
        solver.prepare(st, res.basis, res.pattern, res.s_sparse, kg);
        return solver.solve(res.h_out, 8, n_el, 300.0);
    };
    const auto full = solve_with(res.kgrid);
    folded.time_reversal_folded = true;
    const auto with_partner = solve_with(folded);
    folded.time_reversal_folded = false;
    const auto without_partner = solve_with(folded);

    double d_partner = 0.0;
    double d_plain = 0.0;
    for (std::size_t i = 0; i < full.dm_sparse.size(); ++i) {
        d_partner = std::max(d_partner, std::abs(with_partner.dm_sparse[i] - full.dm_sparse[i]));
        d_plain = std::max(d_plain, std::abs(without_partner.dm_sparse[i] - full.dm_sparse[i]));
    }
    INFO("max |dD| with partner " << d_partner << ", without " << d_plain);
    REQUIRE(d_partner <= 1.0e-10);
    REQUIRE(d_plain > 1.0e-6);
    REQUIRE(std::abs(with_partner.band_energy_ha - full.band_energy_ha) <= 1.0e-10);
}

TEST_CASE("Non-collinear GGA forces include the transverse XC field (R-P7)",
          "[phase3][noncollinear][scf_fd]") {
    // Cr3 triangle with ~120 degree moments: the gradient of the local spin axis is large, and
    // without the transverse field B = a.grad(u) the force was off by 7.2e-4 Ha/Bohr.
    const double d = 4.6;
    const double s3 = std::sqrt(3.0);
    auto make = [&](double dx) {
        core::Structure st;
        st.pbc = {false, false, false};
        st.cell = {26.0, 0.0, 0.0, 0.0, 26.0, 0.0, 0.0, 0.0, 26.0};
        st.positions = {
            {6.0, 6.0, 6.0}, {6.0 + d + dx, 6.3, 6.0}, {6.0 + 0.5 * d, 6.0 + 0.5 * s3 * d, 6.0}};
        st.species_indices = {0, 0, 0};
        st.atomic_numbers = {24, 24, 24};
        st.species_labels = {"Cr"};
        for (int i = 0; i < 3; ++i) {
            const double t = 2.0 * core::kPi * static_cast<double>(i) / 3.0;
            st.initial_moments.push_back({3.0 * std::cos(t), 3.0 * std::sin(t), 0.0});
        }
        return st;
    };
    core::SCFConfig cfg;
    cfg.nspin = 4;
    cfg.xc_functional = core::XCFunctional::GgaPbe;
    cfg.relativistic_mode = core::RelativisticMode::NonRelativistic;
    cfg.grid_tier = core::GridTier::Light;
    cfg.electronic_temperature_k = 1000.0;
    cfg.enable_symmetry = false;
    cfg.max_scf_iter = 120;
    cfg.dm_tol = 5.0e-6;
    cfg.h_tol = 5.0e-6;
    scf::SCFRunOptions opts;
    opts.basis_options.tier = species::BasisTier::SZ;
    const scf::SCFDriver driver;
    const scf::SCFRunResult base = driver.run(make(0.0), cfg, opts);
    REQUIRE(base.state.outcome == core::SCFOutcome::Converged);
    // Non-collinear: the in-plane moments of atoms 1 and 2 are far from atom 0's axis.
    const auto& m = base.observables.magnetic_moments;
    REQUIRE(m.size() == 3);
    REQUIRE(m[0][0] * m[1][0] + m[0][1] * m[1][1] < 0.0);
    scf::SCFRunOptions fd_opts = opts;
    fd_opts.compute_forces_stress = false;
    const double h = 5.0e-3;
    auto energy = [&](double dx) {
        return driver.run(make(dx), cfg, fd_opts).observables.final_post_scf_free_e;
    };
    const double fd = -(energy(h) - energy(-h)) / (2.0 * h);
    REQUIRE(std::abs(base.observables.forces[1][0] - fd) <= 1.0e-5);
}
