#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/math_utils.hpp"
#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/grid/becke_grid.hpp"
#include "siesta_kokkos/grid/grid_kernels.hpp"
#include "siesta_kokkos/hartree/multipole_hartree.hpp"
#include "siesta_kokkos/integrals/neighbor_list.hpp"
#include "siesta_kokkos/integrals/two_center.hpp"
#include "siesta_kokkos/observables/forces_stress.hpp"
#include "siesta_kokkos/scf/driver.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"
#include "siesta_kokkos/xc/libxc_bridge.hpp"

#include <array>
#include <cmath>
#include <vector>

namespace {

using namespace siesta_kokkos;

core::Structure make_distorted_h2o(bool polarized = false) {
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
    if (polarized) {
        st.initial_moments = {{0.0, 0.0, 0.5}, {0.0, 0.0, -0.25}, {0.0, 0.0, -0.25}};
    }
    st.validate();
    return st;
}

core::Structure make_distorted_si2() {
    core::Structure st;
    // Column-major sheared diamond lattice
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

core::Structure displace_atom(core::Structure st, int ia, int dir, double delta) {
    st.positions[static_cast<std::size_t>(ia)][static_cast<std::size_t>(dir)] += delta;
    return st;
}

core::Structure strain_structure(core::Structure st, int al, int be, double eps) {
    // Apply A -> (I + eps * e_al e_be^T) A and R_I -> (I + eps * e_al e_be^T) R_I
    for (int col = 0; col < 3; ++col) {
        st.cell[static_cast<std::size_t>(al + 3 * col)] +=
            eps * st.cell[static_cast<std::size_t>(be + 3 * col)];
    }
    for (auto& pos : st.positions) {
        pos[static_cast<std::size_t>(al)] += eps * pos[static_cast<std::size_t>(be)];
    }
    return st;
}

struct FixedDMEnergies {
    double e_two_center = 0.0;
    double e_na_pair = 0.0;
    double e_na_dr = 0.0;
    double e_hartree_delta = 0.0;
    double e_xc = 0.0;
    double e_total_fixed = 0.0;
};

FixedDMEnergies
eval_fixed_dm_energies(const core::Structure& st, const std::vector<core::SpeciesData>& species,
                       const core::BasisData& basis, const core::SparsePattern& pattern,
                       const core::SCFConfig& config, const std::vector<double>& dm_sparse,
                       const std::vector<double>& edm_sparse) {
    const int nspin = config.nspin;
    const std::size_t nnz_u = static_cast<std::size_t>(pattern.nnz);

    const integrals::TwoCenterEngine tc_engine(species);
    const core::TwoCenterResult tc = tc_engine.evaluate(st, basis, pattern, config);

    double e_tc = 0.0;
    for (int s = 0; s < nspin; ++s) {
        const std::size_t off = static_cast<std::size_t>(s) * nnz_u;
        for (std::size_t i = 0; i < nnz_u; ++i) {
            e_tc += dm_sparse[off + i] * tc.kinetic[i] - edm_sparse[off + i] * tc.overlap[i];
        }
    }

    const grid::BeckeGridGenerator grid_gen;
    const grid::BeckeGrid grid = grid_gen.build_becke_grid(st, basis, config);
    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);

    const grid::GridDensityResult dens =
        grid::compute_density_on_grid(st, species, basis, pattern, grid, dm_sparse, nspin);
    std::vector<double> rho_tot(n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        rho_tot[p] = dens.rho[p] + dens.rho[n_pts + p];
    }

    const hartree::MultipoleHartreeEngine hartree_engine(species);
    const hartree::MultipoleHartreeResult hres = hartree_engine.evaluate(st, grid, rho_tot, config);

    double e_zora = 0.0;
    if (config.relativistic_mode == core::RelativisticMode::AtomicZora) {
        const std::vector<double> tau_grad =
            grid::compute_tau_grad_on_grid(st, species, basis, pattern, grid, dm_sparse, nspin);
        const double two_c2 = 2.0 * core::kSpeedOfLightAu * core::kSpeedOfLightAu;
        for (std::size_t p = 0; p < n_pts; ++p) {
            const double v_at = hres.v_zora_grid[p]; // own-atom-weighted (D-020)
            const double kw = v_at / (2.0 * std::max(1.0, two_c2 - v_at));
            e_zora += grid.weights[p] * kw * tau_grad[p];
        }
    }

    const xc::XCFunctionalDispatcher xc_disp;
    const core::XCPointwiseResult xcres =
        xc_disp.evaluate_pointwise(dens.rho, dens.sigma, {}, config);
    double e_xc = 0.0;
    for (std::size_t p = 0; p < n_pts; ++p) {
        e_xc += grid.weights[p] * xcres.exc_density[p];
    }

    FixedDMEnergies out;
    out.e_two_center = e_tc;
    out.e_na_pair = hres.e_na_pair_ha;
    out.e_na_dr = hres.e_na_delta_rho_ha;
    out.e_hartree_delta = hres.e_hartree_delta_ha;
    out.e_xc = e_xc;
    out.e_total_fixed = e_tc + e_zora + hres.e_na_pair_ha + hres.e_one_centre_ha +
                        hres.e_na_delta_rho_ha + hres.e_hartree_delta_ha + e_xc;
    return out;
}

template <typename Fn> double fd4_deriv(Fn&& fn, double h) {
    const double fm2 = fn(-2.0 * h);
    const double fm1 = fn(-h);
    const double fp1 = fn(+h);
    const double fp2 = fn(+2.0 * h);
    return (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
}

} // namespace

TEST_CASE("Analytical derivative kernels match 4th-order finite differences",
          "[observables][math]") {
    // 1. Real solid harmonic gradients and Hessians up to l = 6
    {
        constexpr int l_max = 6;
        constexpr int n_lm = (l_max + 1) * (l_max + 1);
        const double x = 0.73;
        const double y = -1.14;
        const double z = 0.58;
        std::vector<double> c(n_lm), dc(3 * n_lm), d2c(6 * n_lm);
        core::real_solid_harmonics_and_hess(x, y, z, l_max, c.data(), dc.data(), d2c.data());

        const double h = 1.0e-3;
        auto eval_grad = [&](double dx, double dy, double dz) {
            std::vector<double> cc(n_lm), g(3 * n_lm);
            core::real_solid_harmonics_and_grad(x + dx, y + dy, z + dz, l_max, cc.data(), g.data());
            return g;
        };
        const auto gx_p1 = eval_grad(h, 0, 0);
        const auto gx_m1 = eval_grad(-h, 0, 0);
        const auto gx_p2 = eval_grad(2 * h, 0, 0);
        const auto gx_m2 = eval_grad(-2 * h, 0, 0);

        const auto gy_p1 = eval_grad(0, h, 0);
        const auto gy_m1 = eval_grad(0, -h, 0);
        const auto gy_p2 = eval_grad(0, 2 * h, 0);
        const auto gy_m2 = eval_grad(0, -2 * h, 0);

        const auto gz_p1 = eval_grad(0, 0, h);
        const auto gz_m1 = eval_grad(0, 0, -h);
        const auto gz_p2 = eval_grad(0, 0, 2 * h);
        const auto gz_m2 = eval_grad(0, 0, -2 * h);

        for (int lm = 0; lm < n_lm; ++lm) {
            const double dxx_fd = (-gx_p2[3 * lm + 0] + 8 * gx_p1[3 * lm + 0] -
                                   8 * gx_m1[3 * lm + 0] + gx_m2[3 * lm + 0]) /
                                  (12.0 * h);
            const double dxy_fd = (-gy_p2[3 * lm + 0] + 8 * gy_p1[3 * lm + 0] -
                                   8 * gy_m1[3 * lm + 0] + gy_m2[3 * lm + 0]) /
                                  (12.0 * h);
            const double dxz_fd = (-gz_p2[3 * lm + 0] + 8 * gz_p1[3 * lm + 0] -
                                   8 * gz_m1[3 * lm + 0] + gz_m2[3 * lm + 0]) /
                                  (12.0 * h);
            const double dyy_fd = (-gy_p2[3 * lm + 1] + 8 * gy_p1[3 * lm + 1] -
                                   8 * gy_m1[3 * lm + 1] + gy_m2[3 * lm + 1]) /
                                  (12.0 * h);
            const double dyz_fd = (-gz_p2[3 * lm + 1] + 8 * gz_p1[3 * lm + 1] -
                                   8 * gz_m1[3 * lm + 1] + gz_m2[3 * lm + 1]) /
                                  (12.0 * h);
            const double dzz_fd = (-gz_p2[3 * lm + 2] + 8 * gz_p1[3 * lm + 2] -
                                   8 * gz_m1[3 * lm + 2] + gz_m2[3 * lm + 2]) /
                                  (12.0 * h);

            REQUIRE(std::abs(d2c[6 * lm + 0] - dxx_fd) <= 1.0e-10);
            REQUIRE(std::abs(d2c[6 * lm + 1] - dxy_fd) <= 1.0e-10);
            REQUIRE(std::abs(d2c[6 * lm + 2] - dxz_fd) <= 1.0e-10);
            REQUIRE(std::abs(d2c[6 * lm + 3] - dyy_fd) <= 1.0e-10);
            REQUIRE(std::abs(d2c[6 * lm + 4] - dyz_fd) <= 1.0e-10);
            REQUIRE(std::abs(d2c[6 * lm + 5] - dzz_fd) <= 1.0e-10);
            REQUIRE(std::abs(d2c[6 * lm + 0] + d2c[6 * lm + 3] + d2c[6 * lm + 5]) <= 1.0e-11);
        }
    }

    // 2. Gaussian multipole gamma and reduced derivative across Taylor & recurrence regimes
    {
        const int l_max = 6;
        const double eta = 0.42;
        for (double r : {0.08, 0.25, 0.31, 1.85}) {
            std::vector<double> gam(l_max + 1), dhl(l_max + 1);
            hartree::eval_gaussian_multipole_gamma_and_deriv(l_max, eta, r, gam.data(), dhl.data());
            const double h = 1.0e-3;
            for (int l = 0; l <= l_max; ++l) {
                const double fd = fd4_deriv(
                    [&](double dr) {
                        std::vector<double> gt(l_max + 1);
                        const double rr = r + dr;
                        hartree::eval_gaussian_multipole_gamma(l_max, eta, rr, gt.data());
                        return gt[static_cast<std::size_t>(l)] / std::pow(rr, l);
                    },
                    h);
                INFO("r=" << r << " l=" << l << " anal=" << dhl[static_cast<std::size_t>(l)]
                          << " fd=" << fd / r);
                REQUIRE(std::abs(dhl[static_cast<std::size_t>(l)] - fd / r) <= 1.0e-9);
            }
        }
    }

    // 3. RadialTable 2nd derivative and neutral-atom pair U_NA derivative
    {
        species::BasisGenOptions bopts;
        bopts.tier = species::BasisTier::SZ;
        const species::AllElectronSpeciesGenerator sp_gen(bopts);
        core::SCFConfig cfg;
        cfg.xc_functional = core::XCFunctional::GgaPbe;
        cfg.relativistic_mode = core::RelativisticMode::NonRelativistic;
        const auto sp_o = sp_gen.generate_species("O", 8, cfg);
        const auto sp_h = sp_gen.generate_species("H", 1, cfg);

        const auto& tbl = sp_o.valence_orbitals.front();
        const double r_test = 1.35;
        double df = 0.0, d2f = 0.0;
        (void)core::eval_radial_table(tbl, r_test, &df, &d2f);
        const double d2f_fd = fd4_deriv(
            [&](double dr) {
                double d1 = 0.0;
                (void)core::eval_radial_table(tbl, r_test + dr, &d1);
                return d1;
            },
            1.0e-4);
        REQUIRE(std::abs(d2f - d2f_fd) <= 1.0e-9);

        const hartree::MultipoleHartreeEngine he({sp_o, sp_h});
        for (double R : {1.82, 4.10}) {
            const auto [u, du] = he.eval_na_pair_and_deriv(0, 1, R);
            (void)u;
            const double du_fd = fd4_deriv(
                [&](double dR) { return he.eval_na_pair_and_deriv(0, 1, R + dR).first; }, 2.0e-4);
            REQUIRE(std::abs(du - du_fd) <= 1.0e-9);
        }
    }
}

TEST_CASE("Fixed-(D, E) forces and virial stress match 4th-order FD", "[observables][fixed_dm]") {
    // A. Distorted H2O across LDA, GGA PBE, Atomic ZORA, and nspin=2
    for (int mode_idx = 0; mode_idx < 4; ++mode_idx) {
        const bool is_zora = (mode_idx == 2);
        const bool is_spin = (mode_idx == 3);
        const core::Structure st0 = make_distorted_h2o(is_spin);

        core::SCFConfig cfg;
        cfg.xc_functional =
            (mode_idx == 0) ? core::XCFunctional::LdaPw92 : core::XCFunctional::GgaPbe;
        cfg.relativistic_mode =
            is_zora ? core::RelativisticMode::AtomicZora : core::RelativisticMode::NonRelativistic;
        cfg.nspin = is_spin ? 2 : 1;
        cfg.grid_tier = core::GridTier::Intermediate;
        cfg.l_hartree = 6;
        cfg.electronic_temperature_k = 100.0;
        cfg.dm_tol = 1.0e-7;
        cfg.h_tol = 1.0e-7;

        scf::SCFRunOptions opts;
        opts.basis_options.tier = species::BasisTier::SZ;
        opts.compute_forces_stress = false;
        const scf::SCFDriver driver;
        const scf::SCFRunResult scf_res = driver.run(st0, cfg, opts);
        REQUIRE(scf_res.state.outcome == core::SCFOutcome::Converged);
        REQUIRE_FALSE(scf_res.observables.forces_stress_computed); // S-2: zeros are placeholders

        const observables::ForceStressResult fs =
            observables::compute_variational_forces_and_stress(st0, scf_res.species, scf_res.basis,
                                                               scf_res.pattern, scf_res.grid, cfg,
                                                               scf_res.dm_out, scf_res.edm_out);

        std::array<double, 3> f_sum{0.0, 0.0, 0.0};
        for (const auto& f : fs.forces) {
            f_sum[0] += f[0];
            f_sum[1] += f[1];
            f_sum[2] += f[2];
        }
        REQUIRE(std::abs(f_sum[0]) <= 1.0e-11);
        REQUIRE(std::abs(f_sum[1]) <= 1.0e-11);
        REQUIRE(std::abs(f_sum[2]) <= 1.0e-11);

        const double h = 2.0e-4;
        for (int ia = 0; ia < st0.n_atoms(); ++ia) {
            for (int d = 0; d < 3; ++d) {
                const auto eval_at = [&](double delta) {
                    const auto stp = displace_atom(st0, ia, d, delta);
                    return eval_fixed_dm_energies(stp, scf_res.species, scf_res.basis,
                                                  scf_res.pattern, cfg, scf_res.dm_out,
                                                  scf_res.edm_out);
                };
                const auto em2 = eval_at(-2.0 * h);
                const auto em1 = eval_at(-h);
                const auto ep1 = eval_at(+h);
                const auto ep2 = eval_at(+2.0 * h);
                auto fd = [&](auto getter) {
                    return (-getter(ep2) + 8.0 * getter(ep1) - 8.0 * getter(em1) + getter(em2)) /
                           (12.0 * h);
                };
                const double d_tc = fd([](const FixedDMEnergies& e) { return e.e_two_center; });
                const double d_na = fd([](const FixedDMEnergies& e) { return e.e_na_pair; });
                const double d_nadr = fd([](const FixedDMEnergies& e) { return e.e_na_dr; });
                const double d_hd = fd([](const FixedDMEnergies& e) { return e.e_hartree_delta; });
                const double d_xc = fd([](const FixedDMEnergies& e) { return e.e_xc; });
                const double d_tot = fd([](const FixedDMEnergies& e) { return e.e_total_fixed; });
                const auto iu = static_cast<std::size_t>(ia);
                const auto du = static_cast<std::size_t>(d);

                INFO("mode=" << mode_idx << " ia=" << ia << " d=" << d
                             << " err_tc=" << (fs.f_two_center[iu][du] + d_tc)
                             << " err_na=" << (fs.f_na_pair[iu][du] + d_na) << " d_nadr=" << d_nadr
                             << " d_hd=" << d_hd << " d_xc=" << d_xc
                             << " err_tot=" << (fs.forces[iu][du] + d_tot));
                REQUIRE(std::abs(fs.f_two_center[iu][du] - (-d_tc)) <= 1.0e-8);
                REQUIRE(std::abs(fs.f_na_pair[iu][du] - (-d_na)) <= 1.0e-9);
                REQUIRE(std::abs(fs.forces[iu][du] - (-d_tot)) <= 5.0e-8);
            }
        }
    }

    // B. Distorted periodic Si 2-atom crystal (forces + all 9 stress tensor components)
    {
        const core::Structure st0 = make_distorted_si2();
        core::SCFConfig cfg;
        cfg.xc_functional = core::XCFunctional::GgaPbe;
        cfg.relativistic_mode = core::RelativisticMode::NonRelativistic;
        cfg.grid_tier = core::GridTier::Light;
        cfg.l_hartree = 4;
        cfg.ewald_lmax = 4;
        cfg.electronic_temperature_k = 300.0;
        cfg.dm_tol = 1.0e-6;
        cfg.h_tol = 1.0e-6;

        scf::SCFRunOptions opts;
        opts.kmesh = {1, 1, 1};
        opts.basis_options.tier = species::BasisTier::SZ;
        opts.compute_forces_stress = false;
        const scf::SCFDriver driver;
        const scf::SCFRunResult scf_res = driver.run(st0, cfg, opts);
        REQUIRE(scf_res.state.outcome == core::SCFOutcome::Converged);

        const observables::ForceStressResult fs =
            observables::compute_variational_forces_and_stress(st0, scf_res.species, scf_res.basis,
                                                               scf_res.pattern, scf_res.grid, cfg,
                                                               scf_res.dm_out, scf_res.edm_out);

        REQUIRE(std::abs(fs.forces[0][0] + fs.forces[1][0]) <= 1.0e-11);
        REQUIRE(std::abs(fs.forces[0][1] + fs.forces[1][1]) <= 1.0e-11);
        REQUIRE(std::abs(fs.forces[0][2] + fs.forces[1][2]) <= 1.0e-11);

        const double h_pos = 2.0e-4;
        for (int d = 0; d < 3; ++d) {
            const auto eval_at = [&](double delta) {
                const auto stp = displace_atom(st0, 0, d, delta);
                return eval_fixed_dm_energies(stp, scf_res.species, scf_res.basis, scf_res.pattern,
                                              cfg, scf_res.dm_out, scf_res.edm_out);
            };
            const auto em2 = eval_at(-2.0 * h_pos);
            const auto em1 = eval_at(-h_pos);
            const auto ep1 = eval_at(+h_pos);
            const auto ep2 = eval_at(+2.0 * h_pos);
            auto fd = [&](auto getter) {
                return (-getter(ep2) + 8.0 * getter(ep1) - 8.0 * getter(em1) + getter(em2)) /
                       (12.0 * h_pos);
            };
            const double d_tc = fd([](const FixedDMEnergies& e) { return e.e_two_center; });
            const double d_na = fd([](const FixedDMEnergies& e) { return e.e_na_pair; });
            const double d_nadr = fd([](const FixedDMEnergies& e) { return e.e_na_dr; });
            const double d_hd = fd([](const FixedDMEnergies& e) { return e.e_hartree_delta; });
            const double d_xc = fd([](const FixedDMEnergies& e) { return e.e_xc; });
            const double d_tot = fd([](const FixedDMEnergies& e) { return e.e_total_fixed; });
            const auto du = static_cast<std::size_t>(d);
            INFO("Si2 pos d=" << d << " err_tc=" << (fs.f_two_center[0][du] + d_tc) << " err_na="
                              << (fs.f_na_pair[0][du] + d_na) << " f_orb=" << fs.f_orb_grid[0][du]
                              << " f_free=" << fs.f_free_fields[0][du] << " f_hgeom="
                              << fs.f_hartree_geom[0][du] << " f_ssf=" << fs.f_ssf_weight[0][du]
                              << " d_nadr=" << d_nadr << " d_hd=" << d_hd << " d_xc=" << d_xc
                              << " f_tot=" << fs.forces[0][du] << " -d_tot=" << (-d_tot)
                              << " err_tot=" << (fs.forces[0][du] + d_tot));
            REQUIRE(std::abs(fs.f_two_center[0][du] - (-d_tc)) <= 1.0e-7);
            REQUIRE(std::abs(fs.f_na_pair[0][du] - (-d_na)) <= 1.0e-9);
            REQUIRE(std::abs(fs.forces[0][du] - (-d_tot)) <= 5.0e-8);
        }

        const double omega = st0.volume();
        const double h_eps = 2.0e-4;
        for (int al = 0; al < 3; ++al) {
            for (int be = 0; be < 3; ++be) {
                const auto eval_at = [&](double eps) {
                    const auto stp = strain_structure(st0, al, be, eps);
                    return eval_fixed_dm_energies(stp, scf_res.species, scf_res.basis,
                                                  scf_res.pattern, cfg, scf_res.dm_out,
                                                  scf_res.edm_out);
                };
                const auto em2 = eval_at(-2.0 * h_eps);
                const auto em1 = eval_at(-h_eps);
                const auto ep1 = eval_at(+h_eps);
                const auto ep2 = eval_at(+2.0 * h_eps);
                auto fd = [&](auto getter) {
                    return (-getter(ep2) + 8.0 * getter(ep1) - 8.0 * getter(em1) + getter(em2)) /
                           (12.0 * h_eps);
                };
                const double s_tc =
                    fd([](const FixedDMEnergies& e) { return e.e_two_center; }) / omega;
                const double s_na =
                    fd([](const FixedDMEnergies& e) { return e.e_na_pair; }) / omega;
                const double s_tot =
                    fd([](const FixedDMEnergies& e) { return e.e_total_fixed; }) / omega;
                const auto idx = static_cast<std::size_t>(al + 3 * be);
                INFO("Si2 strain (" << al << "," << be << ")"
                                    << " err_tc=" << (fs.raw_stress_two_center[idx] - s_tc)
                                    << " err_na=" << (fs.raw_stress_na_pair[idx] - s_na)
                                    << " err_tot=" << (fs.raw_stress[idx] - s_tot));
                REQUIRE(std::abs(fs.raw_stress_two_center[idx] - s_tc) <= 1.0e-7);
                REQUIRE(std::abs(fs.raw_stress_na_pair[idx] - s_na) <= 1.0e-9);
                REQUIRE(std::abs(fs.raw_stress[idx] - s_tot) <= 5.0e-7);
            }
        }
    }
}

TEST_CASE("Full-SCF forces and stress match SCF free-energy FD", "[observables][scf_fd]") {
    const scf::SCFDriver driver;

    // 1. Distorted H2O PBE NonRelativistic & AtomicZora + VariationalObservableEvaluator check
    for (core::RelativisticMode rmode :
         {core::RelativisticMode::NonRelativistic, core::RelativisticMode::AtomicZora}) {
        const core::Structure st0 = make_distorted_h2o();
        core::SCFConfig cfg;
        cfg.xc_functional = core::XCFunctional::GgaPbe;
        cfg.relativistic_mode = rmode;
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

        const observables::VariationalObservableEvaluator eval(base.species, base.basis,
                                                               base.pattern, base.grid, base.dm_out,
                                                               base.edm_out, base.observables);
        const core::Observables obs_eval = eval.evaluate_post_scf(st0, cfg, base.state);
        REQUIRE(obs_eval.dm_out_recomputed);
        for (int ia = 0; ia < st0.n_atoms(); ++ia) {
            for (int d = 0; d < 3; ++d) {
                REQUIRE(
                    obs_eval.forces[static_cast<std::size_t>(ia)][static_cast<std::size_t>(d)] ==
                    Catch::Approx(base.observables.forces[static_cast<std::size_t>(ia)]
                                                         [static_cast<std::size_t>(d)])
                        .margin(1.0e-13));
            }
        }

        const double h = 2.0e-3;
        scf::SCFRunOptions fd_opts = opts;
        fd_opts.compute_forces_stress = false;
        for (int d = 0; d < 3; ++d) {
            const double d_scf = fd4_deriv(
                [&](double delta) {
                    const auto stp = displace_atom(st0, 1, d, delta);
                    return driver.run(stp, cfg, fd_opts).observables.final_post_scf_free_e;
                },
                h);
            REQUIRE(std::abs(base.observables.forces[1][static_cast<std::size_t>(d)] - (-d_scf)) <=
                    2.0e-5);
        }
    }

    // 2. Distorted periodic Si 2-atom crystal (forces & symmetric strain virial)
    {
        const core::Structure st0 = make_distorted_si2();
        core::SCFConfig cfg;
        cfg.xc_functional = core::XCFunctional::GgaPbe;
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
        for (int al = 0; al < 3; ++al) {
            for (int be = al + 1; be < 3; ++be) {
                REQUIRE(std::abs(base.observables.stress[static_cast<std::size_t>(al + 3 * be)] -
                                 base.observables.stress[static_cast<std::size_t>(be + 3 * al)]) <=
                        1.0e-14);
            }
        }

        scf::SCFRunOptions fd_opts = opts;
        fd_opts.compute_forces_stress = false;
        const double h_pos = 2.0e-3;
        const double df0x_scf = fd4_deriv(
            [&](double delta) {
                return driver.run(displace_atom(st0, 0, 0, delta), cfg, fd_opts)
                    .observables.final_post_scf_free_e;
            },
            h_pos);
        REQUIRE(std::abs(base.observables.forces[0][0] - (-df0x_scf)) <= 2.0e-5);

        const double omega = st0.volume();
        const double h_eps = 2.0e-3;
        const double ds00_scf = fd4_deriv(
            [&](double eps) {
                return driver.run(strain_structure(st0, 0, 0, eps), cfg, fd_opts)
                    .observables.final_post_scf_free_e;
            },
            h_eps);
        REQUIRE(std::abs(base.observables.stress[0] - ds00_scf / omega) <= 2.0e-5);

        // Symmetric shear strain 0.5 * (eps_01 + eps_10) probes stress[0 + 3*1] + stress[1 + 3*0]
        const double ds_shear_scf = fd4_deriv(
            [&](double eps) {
                auto stp = st0;
                for (int col = 0; col < 3; ++col) {
                    const double a0 = stp.cell[static_cast<std::size_t>(0 + 3 * col)];
                    const double a1 = stp.cell[static_cast<std::size_t>(1 + 3 * col)];
                    stp.cell[static_cast<std::size_t>(0 + 3 * col)] += 0.5 * eps * a1;
                    stp.cell[static_cast<std::size_t>(1 + 3 * col)] += 0.5 * eps * a0;
                }
                for (auto& p : stp.positions) {
                    const double p0 = p[0];
                    const double p1 = p[1];
                    p[0] += 0.5 * eps * p1;
                    p[1] += 0.5 * eps * p0;
                }
                return driver.run(stp, cfg, fd_opts).observables.final_post_scf_free_e;
            },
            h_eps);
        REQUIRE(std::abs(base.observables.stress[0 + 3 * 1] - ds_shear_scf / omega) <= 2.0e-5);
    }
}

TEST_CASE("Full-SCF forces of a heavy scalar-ZORA dimer match SCF free-energy FD (R-P3)",
          "[observables][scf_fd][zora]") {
    // The exact on-site ZORA integrals (D-022) replace grid values whose only geometry dependence
    // is the quadrature error; their missing derivative is below 2e-7 Ha/Bohr here (Au2 FD minus
    // analytic: 1.9e-6 with ZORA, 1.7e-6 non-relativistic; fcc Au pressure 1.9e-7 vs 2.1e-7
    // Ha/Bohr^3).
    const scf::SCFDriver driver;
    core::Structure st0;
    st0.pbc = {false, false, false};
    st0.cell = {24.0, 0.0, 0.0, 0.0, 24.0, 0.0, 0.0, 0.0, 24.0};
    st0.positions = {{0.3, 0.2, 0.0}, {0.3, 0.2, 4.7}};
    st0.species_indices = {0, 0};
    st0.atomic_numbers = {79, 79};
    st0.species_labels = {"Au"};
    core::SCFConfig cfg;
    cfg.xc_functional = core::XCFunctional::GgaPbe;
    cfg.relativistic_mode = core::RelativisticMode::AtomicZora;
    cfg.grid_tier = core::GridTier::Light;
    cfg.electronic_temperature_k = 300.0;
    cfg.enable_symmetry = false;
    cfg.dm_tol = 1.0e-8;
    cfg.h_tol = 1.0e-8;
    scf::SCFRunOptions opts;
    opts.basis_options.tier = species::BasisTier::SZ;
    const scf::SCFRunResult base = driver.run(st0, cfg, opts);
    REQUIRE(base.state.outcome == core::SCFOutcome::Converged);
    scf::SCFRunOptions fd_opts = opts;
    fd_opts.compute_forces_stress = false;
    const double h = 5.0e-3;
    auto energy = [&](double dz) {
        return driver.run(displace_atom(st0, 1, 2, dz), cfg, fd_opts)
            .observables.final_post_scf_free_e;
    };
    const double fd = -(energy(h) - energy(-h)) / (2.0 * h);
    REQUIRE(std::abs(base.observables.forces[1][2]) > 1.0e-2);
    REQUIRE(std::abs(base.observables.forces[1][2] - fd) <= 1.0e-5);
}
