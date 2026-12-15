#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/math_utils.hpp"
#include "siesta_kokkos/grid/becke_grid.hpp"
#include "siesta_kokkos/grid/grid_kernels.hpp"
#include "siesta_kokkos/hartree/multipole_hartree.hpp"
#include "siesta_kokkos/integrals/neighbor_list.hpp"
#include "siesta_kokkos/integrals/two_center.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <vector>

using namespace siesta_kokkos::core;
using namespace siesta_kokkos::grid;
using namespace siesta_kokkos::hartree;
using namespace siesta_kokkos::integrals;
using namespace siesta_kokkos::species;

static_assert(BeckeGridOps<BeckeGridGenerator>);
static_assert(MultipoleHartree<MultipoleHartreeEngine>);

namespace {

SpeciesData make_gaussian_neutral_species(const std::string& sym, int z, double alpha_rho,
                                          double r_cut) {
    SpeciesData sp;
    sp.symbol = sym;
    sp.atomic_number = z;

    const double r0 = 1.0e-6;
    const double h = 0.002;
    const int n_pts = static_cast<int>(std::ceil(std::log(r_cut / r0) / h)) + 1;

    RadialTable rho_t;
    rho_t.r0 = r0;
    rho_t.h = h;
    rho_t.n_pts = n_pts;
    rho_t.l = 0;
    rho_t.r_cut = r_cut;
    rho_t.values.assign(static_cast<std::size_t>(n_pts), 0.0);

    RadialTable v_t = rho_t;
    const double norm_pref = static_cast<double>(z) * std::pow(alpha_rho / kPi, 1.5);
    const double sq_a = std::sqrt(alpha_rho);

    for (int i = 0; i < n_pts; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const double r = r0 * std::exp(static_cast<double>(i) * h);
        if (r >= r_cut) {
            continue;
        }
        rho_t.values[iu] = norm_pref * std::exp(-alpha_rho * r * r);
        v_t.values[iu] = -static_cast<double>(z) * std::erfc(sq_a * r) / r;
    }
    build_log_cubic_spline(rho_t);
    build_log_cubic_spline(v_t);
    sp.free_atom_density = std::move(rho_t);
    sp.free_atom_potential = std::move(v_t);

    // One simple s orbital for valid SpeciesData
    RadialTable orb = sp.free_atom_density;
    const double orb_a = 0.6;
    double n2 = 0.0;
    for (int i = 0; i < n_pts; ++i) {
        const double r = r0 * std::exp(static_cast<double>(i) * h);
        if (r >= r_cut) {
            orb.values[static_cast<std::size_t>(i)] = 0.0;
            continue;
        }
        const double val = std::exp(-orb_a * r * r);
        orb.values[static_cast<std::size_t>(i)] = val;
        const double w = (i == 0 || i + 1 == n_pts) ? 0.5 * h : h;
        n2 += w * r * r * r * val * val;
    }
    const double inv = 1.0 / std::sqrt(n2);
    for (double& v : orb.values) {
        v *= inv;
    }
    build_log_cubic_spline(orb);
    sp.valence_orbitals.push_back(std::move(orb));
    sp.one_centre_self_energy = -static_cast<double>(z * z) * sq_a / std::sqrt(2.0 * kPi);
    sp.validate();
    return sp;
}

Structure make_h2o_structure(double shift_x = 0.0) {
    Structure st;
    st.pbc = {false, false, false};
    st.cell = {40.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 40.0};
    st.positions = {
        {0.0 + shift_x, 0.0, 0.22166487},
        {0.0, 1.43090062, -0.88665950},
        {0.0, -1.43090062, -0.88665950},
    };
    st.species_indices = {0, 1, 1};
    st.atomic_numbers = {8, 1, 1};
    st.species_labels = {"O", "H"};
    return st;
}

Structure make_si_diamond_structure() {
    const double a = 10.2625;
    Structure st;
    st.pbc = {true, true, true};
    st.cell = {0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0};
    st.positions = {{0.0, 0.0, 0.0}, {0.25 * a, 0.25 * a, 0.25 * a}};
    st.species_indices = {0, 0};
    st.atomic_numbers = {14, 14};
    st.species_labels = {"Si"};
    return st;
}

} // namespace

TEST_CASE("Lebedev rules satisfy real spherical harmonic orthonormality across all orders",
          "[grid][lebedev]") {
    const std::array<int, 6> orders = {50, 110, 194, 302, 434, 590};
    const std::array<int, 6> exact_lmax = {5, 8, 10, 10, 10, 10};

    for (std::size_t idx = 0; idx < orders.size(); ++idx) {
        const LebedevRule rule = lebedev_rule(orders[idx]);
        REQUIRE(rule.order == orders[idx]);

        double sum_w = 0.0;
        for (double w : rule.weights) {
            sum_w += w;
        }
        REQUIRE(sum_w == Catch::Approx(4.0 * kPi).margin(1.0e-13));

        const int lmax = exact_lmax[idx];
        const int n_lm = (lmax + 1) * (lmax + 1);
        std::vector<double> all_y(static_cast<std::size_t>(rule.order * n_lm), 0.0);
        for (int p = 0; p < rule.order; ++p) {
            const auto pu = static_cast<std::size_t>(p);
            real_solid_harmonics_and_grad(rule.coords[pu][0], rule.coords[pu][1],
                                          rule.coords[pu][2], lmax,
                                          &all_y[pu * static_cast<std::size_t>(n_lm)], nullptr);
        }
        for (int a = 0; a < n_lm; ++a) {
            for (int b = a; b < n_lm; ++b) {
                double dot = 0.0;
                for (int p = 0; p < rule.order; ++p) {
                    const auto pu = static_cast<std::size_t>(p);
                    dot += rule.weights[pu] * all_y[pu * static_cast<std::size_t>(n_lm) + a] *
                           all_y[pu * static_cast<std::size_t>(n_lm) + b];
                }
                const double expected = (a == b) ? 1.0 : 0.0;
                REQUIRE(std::abs(dot - expected) <= 1.0e-13);
            }
        }
    }
}

TEST_CASE("SSF partition of unity and 4th-order FD position/strain derivatives",
          "[grid][ssf][fd]") {
    const Structure h2o = make_h2o_structure();
    const std::array<double, 3> pt = {0.42, 0.71, -0.35};

    double sum_w = 0.0;
    for (int ia = 0; ia < h2o.n_atoms(); ++ia) {
        sum_w += eval_ssf_weight(h2o, ia, pt);
    }
    REQUIRE(sum_w == Catch::Approx(1.0).margin(1.0e-14));

    const Structure si = make_si_diamond_structure();
    const std::array<double, 3> pt_si = {1.1, 0.9, 1.3};
    double sum_si = 0.0;
    for (int ia = 0; ia < si.n_atoms(); ++ia) {
        sum_si += eval_ssf_weight(si, ia, pt_si);
    }
    REQUIRE(sum_si == Catch::Approx(1.0).margin(1.0e-14));

    // Check analytical position & strain derivatives against 4th-order FD on H2O and Si
    for (int owner : {0, 1}) {
        const auto d_h2o = eval_ssf_weight_and_grad(h2o, owner, pt);
        const std::array<double, 3> u_off = {pt[0] - h2o.positions[owner][0],
                                             pt[1] - h2o.positions[owner][1],
                                             pt[2] - h2o.positions[owner][2]};
        const double h = 1.0e-4;
        for (int k = 0; k < h2o.n_atoms(); ++k) {
            for (int axis = 0; axis < 3; ++axis) {
                auto eval_pos = [&](double step) {
                    Structure st_p = h2o;
                    st_p.positions[static_cast<std::size_t>(k)][static_cast<std::size_t>(axis)] +=
                        step;
                    const std::array<double, 3> rp = {st_p.positions[owner][0] + u_off[0],
                                                      st_p.positions[owner][1] + u_off[1],
                                                      st_p.positions[owner][2] + u_off[2]};
                    return eval_ssf_weight(st_p, owner, rp);
                };
                const double fd = (-eval_pos(2.0 * h) + 8.0 * eval_pos(h) - 8.0 * eval_pos(-h) +
                                   eval_pos(-2.0 * h)) /
                                  (12.0 * h);
                REQUIRE(
                    std::abs(
                        d_h2o.d_pos[static_cast<std::size_t>(k)][static_cast<std::size_t>(axis)] -
                        fd) <= 1.0e-10);
            }
        }
        for (int alpha = 0; alpha < 3; ++alpha) {
            for (int beta = 0; beta < 3; ++beta) {
                auto eval_str = [&](double eps) {
                    Structure st_p = h2o;
                    for (auto& pos : st_p.positions) {
                        pos[static_cast<std::size_t>(alpha)] +=
                            eps * pos[static_cast<std::size_t>(beta)];
                    }
                    const std::array<double, 3> rp = {st_p.positions[owner][0] + u_off[0],
                                                      st_p.positions[owner][1] + u_off[1],
                                                      st_p.positions[owner][2] + u_off[2]};
                    return eval_ssf_weight(st_p, owner, rp);
                };
                const double fd = (-eval_str(2.0 * h) + 8.0 * eval_str(h) - 8.0 * eval_str(-h) +
                                   eval_str(-2.0 * h)) /
                                  (12.0 * h);
                REQUIRE(std::abs(d_h2o.d_strain[static_cast<std::size_t>(3 * alpha + beta)] - fd) <=
                        1.0e-10);
            }
        }
    }

    // Periodic SSF strain FD on Si diamond
    const auto d_si = eval_ssf_weight_and_grad(si, 0, pt_si);
    const double h_str = 1.0e-4;
    const std::array<double, 3> u_si = {pt_si[0] - si.positions[0][0],
                                        pt_si[1] - si.positions[0][1],
                                        pt_si[2] - si.positions[0][2]};
    for (int alpha = 0; alpha < 3; ++alpha) {
        for (int beta = 0; beta < 3; ++beta) {
            auto eval_pbc_str = [&](double eps) {
                Structure st_p = si;
                for (int col = 0; col < 3; ++col) {
                    st_p.cell[static_cast<std::size_t>(alpha + 3 * col)] +=
                        eps * st_p.cell[static_cast<std::size_t>(beta + 3 * col)];
                }
                for (auto& pos : st_p.positions) {
                    pos[static_cast<std::size_t>(alpha)] +=
                        eps * pos[static_cast<std::size_t>(beta)];
                }
                const std::array<double, 3> rp = {st_p.positions[0][0] + u_si[0],
                                                  st_p.positions[0][1] + u_si[1],
                                                  st_p.positions[0][2] + u_si[2]};
                return eval_ssf_weight(st_p, 0, rp);
            };
            const double fd = (-eval_pbc_str(2.0 * h_str) + 8.0 * eval_pbc_str(h_str) -
                               8.0 * eval_pbc_str(-h_str) + eval_pbc_str(-2.0 * h_str)) /
                              (12.0 * h_str);
            REQUIRE(std::abs(d_si.d_strain[static_cast<std::size_t>(3 * alpha + beta)] - fd) <=
                    1.0e-10);
        }
    }
}

TEST_CASE("Device grid density and potential matrix reproduce the host loops",
          "[grid][kernels][device]") {
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    cfg.grid_tier = GridTier::Light;

    auto check = [&](const Structure& st, const std::vector<SpeciesData>& species, int nspin) {
        const BasisData basis = gen.build_basis(st, species);
        const SparsePattern pat = build_neighbor_pattern(st, basis);
        BeckeGridGenerator grid_gen;
        const BeckeGrid grid = grid_gen.build_becke_grid(st, basis, cfg);
        const GridEvalContext ctx_host =
            build_grid_eval_context(st, species, basis, pat, grid, 1ULL << 30, false, 0, false);
        const GridEvalContext ctx_dev =
            build_grid_eval_context(st, species, basis, pat, grid, 1ULL << 30, false, 0, true);
        REQUIRE(ctx_dev.device != nullptr);
        REQUIRE(ctx_host.device == nullptr);

        const auto nnz_u = static_cast<std::size_t>(pat.nnz);
        std::vector<double> dm(static_cast<std::size_t>(nspin) * nnz_u, 0.0);
        for (int sp = 0; sp < nspin; ++sp) {
            for (int mu = 0; mu < basis.n_orb; ++mu) {
                for (std::int64_t e = pat.row_ptr[static_cast<std::size_t>(mu)];
                     e < pat.row_ptr[static_cast<std::size_t>(mu + 1)]; ++e) {
                    const auto eu = static_cast<std::size_t>(e);
                    const int nu = static_cast<int>(pat.col_idx[eu]);
                    const int n2 = pat.cell_shifts[3 * eu + 0] * pat.cell_shifts[3 * eu + 0] +
                                   pat.cell_shifts[3 * eu + 1] * pat.cell_shifts[3 * eu + 1] +
                                   pat.cell_shifts[3 * eu + 2] * pat.cell_shifts[3 * eu + 2];
                    dm[static_cast<std::size_t>(sp) * nnz_u + eu] =
                        (mu == nu && n2 == 0)
                            ? 1.0 + 0.1 * sp
                            : 0.04 * std::cos(static_cast<double>(mu + nu + 1 + sp)) *
                                  std::exp(-0.2 * static_cast<double>(n2));
                }
            }
        }
        const GridDensityResult dh =
            compute_density_on_grid(st, species, basis, pat, grid, dm, nspin, &ctx_host);
        const GridDensityResult dd =
            compute_density_on_grid(st, species, basis, pat, grid, dm, nspin, &ctx_dev);
        auto max_abs = [](const std::vector<double>& v) {
            double m = 0.0;
            for (double x : v) {
                m = std::max(m, std::abs(x));
            }
            return m;
        };
        auto max_diff = [](const std::vector<double>& a, const std::vector<double>& b) {
            REQUIRE(a.size() == b.size());
            double m = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                m = std::max(m, std::abs(a[i] - b[i]));
            }
            return m;
        };
        REQUIRE(max_diff(dh.rho, dd.rho) <= 1.0e-12 * std::max(1.0, max_abs(dh.rho)));
        REQUIRE(max_diff(dh.grad_rho, dd.grad_rho) <=
                1.0e-12 * std::max(1.0, max_abs(dh.grad_rho)));
        REQUIRE(max_diff(dh.sigma, dd.sigma) <= 1.0e-12 * std::max(1.0, max_abs(dh.sigma)));
        REQUIRE(std::abs(dh.total_electrons - dd.total_electrons) <= 1.0e-12 * dh.total_electrons);

        const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
        std::vector<double> v_loc(static_cast<std::size_t>(nspin) * n_pts, 0.0);
        std::vector<double> grad_pot(static_cast<std::size_t>(3 * nspin) * n_pts, 0.0);
        for (int sp = 0; sp < nspin; ++sp) {
            for (std::size_t p = 0; p < n_pts; ++p) {
                const auto& r = grid.coords[p];
                const std::size_t g = static_cast<std::size_t>(sp) * 3 * n_pts;
                v_loc[static_cast<std::size_t>(sp) * n_pts + p] =
                    0.7 * std::sin(0.5 * r[0] + sp) + 0.3 * std::cos(0.4 * r[1]) - 0.2;
                grad_pot[g + p] = 0.15 * std::cos(0.3 * r[0]);
                grad_pot[g + n_pts + p] = -0.12 * std::sin(0.4 * r[1]);
                grad_pot[g + 2 * n_pts + p] = 0.18 * std::cos(0.2 * r[2]);
            }
        }
        for (bool gga : {false, true}) {
            const std::vector<double> gp = gga ? grad_pot : std::vector<double>{};
            const auto vh = assemble_potential_matrix(st, species, basis, pat, grid, v_loc, gp,
                                                      nspin, &ctx_host);
            const auto vd = assemble_potential_matrix(st, species, basis, pat, grid, v_loc, gp,
                                                      nspin, &ctx_dev);
            REQUIRE(max_diff(vh, vd) <= 1.0e-12 * std::max(1.0, max_abs(vh)));
        }
    };

    const Structure h2o = make_h2o_structure(0.1);
    const SpeciesData sp_o = gen.generate_species("O", 8, cfg);
    const SpeciesData sp_h = gen.generate_species("H", 1, cfg);
    check(h2o, {sp_o, sp_h}, 1);
    check(h2o, {sp_o, sp_h}, 2);
    Structure si = make_si_diamond_structure();
    si.positions[1][0] += 0.07;
    const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
    check(si, {sp_si}, 1);
    check(si, {sp_si}, 2);
}

TEST_CASE("Wave-assembled potential and ZORA kinetic matrices reproduce the block accumulation",
          "[grid][kernels][owner]") {
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    cfg.grid_tier = GridTier::Light;

    auto check = [&](const Structure& st, BasisTier tier,
                     const std::vector<std::pair<std::string, int>>& els) {
        AllElectronSpeciesGenerator gen(BasisGenOptions{tier});
        std::vector<SpeciesData> species;
        for (const auto& [sym, z] : els) {
            species.push_back(gen.generate_species(sym, z, cfg));
        }
        const BasisData basis = gen.build_basis(st, species);
        const SparsePattern pat = build_neighbor_pattern(st, basis);
        BeckeGridGenerator grid_gen;
        const BeckeGrid grid = grid_gen.build_becke_grid(st, basis, cfg);
        const GridEvalContext ctx_cache =
            build_grid_eval_context(st, species, basis, pat, grid, 1ULL << 30, false, 0, false);
        const GridEvalContext ctx_stream =
            build_grid_eval_context(st, species, basis, pat, grid, 1ULL << 30, true, 7, false);
        REQUIRE(ctx_cache.orbitals_cached);
        REQUIRE(ctx_stream.use_pinned_streaming);

        const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
        auto max_abs = [](const std::vector<double>& v) {
            double m = 0.0;
            for (double x : v) {
                m = std::max(m, std::abs(x));
            }
            return m;
        };
        auto max_diff = [](const std::vector<double>& a, const std::vector<double>& b) {
            REQUIRE(a.size() == b.size());
            double m = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                m = std::max(m, std::abs(a[i] - b[i]));
            }
            return m;
        };
        std::vector<double> k_w(n_pts, 0.0);
        for (std::size_t p = 0; p < n_pts; ++p) {
            const auto& r = grid.coords[p];
            k_w[p] = 0.05 + 0.02 * std::sin(0.3 * r[0] + 0.2 * r[2]);
        }
        const auto dt_ref = assemble_kinetic_weighted_matrix(st, species, basis, pat, grid, k_w);
        for (const GridEvalContext* ctx : {&ctx_cache, &ctx_stream}) {
            const auto dt =
                assemble_kinetic_weighted_matrix(st, species, basis, pat, grid, k_w, ctx);
            REQUIRE(max_diff(dt, dt_ref) <= 1.0e-13 * std::max(1.0, max_abs(dt_ref)));
        }

        for (int nspin : {1, 2, 4}) {
            const int n_pot = (nspin == 4) ? 4 : nspin;
            std::vector<double> v_loc(static_cast<std::size_t>(n_pot) * n_pts, 0.0);
            std::vector<double> grad_pot(static_cast<std::size_t>(3 * n_pot) * n_pts, 0.0);
            std::vector<double> kw_spin(static_cast<std::size_t>(n_pot) * n_pts, 0.0);
            for (int sp = 0; sp < n_pot; ++sp) {
                const auto su = static_cast<std::size_t>(sp);
                for (std::size_t p = 0; p < n_pts; ++p) {
                    const auto& r = grid.coords[p];
                    v_loc[su * n_pts + p] = 0.7 * std::sin(0.5 * r[0] + sp) - 0.2;
                    grad_pot[su * 3 * n_pts + p] = 0.15 * std::cos(0.3 * r[0] + sp);
                    grad_pot[su * 3 * n_pts + n_pts + p] = -0.12 * std::sin(0.4 * r[1]);
                    grad_pot[su * 3 * n_pts + 2 * n_pts + p] = 0.18 * std::cos(0.2 * r[2]);
                    kw_spin[su * n_pts + p] = 0.03 * (1.0 + sp) * std::cos(0.25 * r[1]);
                }
            }
            for (int variant = 0; variant < 3; ++variant) {
                const std::vector<double> gp = variant >= 1 ? grad_pot : std::vector<double>{};
                const std::vector<double> kw = variant == 2 ? kw_spin : std::vector<double>{};
                const auto ref = assemble_potential_matrix(st, species, basis, pat, grid, v_loc, gp,
                                                           nspin, nullptr, kw);
                for (const GridEvalContext* ctx : {&ctx_cache, &ctx_stream}) {
                    const auto v = assemble_potential_matrix(st, species, basis, pat, grid, v_loc,
                                                             gp, nspin, ctx, kw);
                    REQUIRE(max_diff(v, ref) <= 1.0e-13 * std::max(1.0, max_abs(ref)));
                }
            }
        }
    };

    check(make_h2o_structure(0.1), BasisTier::SZ, {{"O", 8}, {"H", 1}});
    Structure si = make_si_diamond_structure();
    si.positions[1][0] += 0.07;
    check(si, BasisTier::DZP, {{"Si", 14}});
}

TEST_CASE(
    "Grid density conservation and LDA/GGA adjoint identity for molecule and periodic crystal",
    "[grid][kernels][adjoint]") {
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    cfg.grid_tier = GridTier::Tight;

    auto run_adjoint_check = [&](const Structure& st, const std::vector<SpeciesData>& species,
                                 int nspin) {
        const BasisData basis = gen.build_basis(st, species);
        const SparsePattern pat = build_neighbor_pattern(st, basis);
        TwoCenterEngine two_center(species);
        const auto st_res = two_center.evaluate(st, basis, pat, cfg);

        // Build deterministic symmetric positive sparse D matrix over existing pattern edges
        const auto nnz_u = static_cast<std::size_t>(pat.nnz);
        std::vector<double> dm(static_cast<std::size_t>(nspin) * nnz_u, 0.0);
        for (int s = 0; s < nspin; ++s) {
            for (int mu = 0; mu < basis.n_orb; ++mu) {
                for (std::int64_t e = pat.row_ptr[static_cast<std::size_t>(mu)];
                     e < pat.row_ptr[static_cast<std::size_t>(mu + 1)]; ++e) {
                    const auto eu = static_cast<std::size_t>(e);
                    const int nu = static_cast<int>(pat.col_idx[eu]);
                    const int n1 = pat.cell_shifts[3 * eu + 0];
                    const int n2 = pat.cell_shifts[3 * eu + 1];
                    const int n3 = pat.cell_shifts[3 * eu + 2];
                    const double val =
                        (mu == nu && n1 == 0 && n2 == 0 && n3 == 0)
                            ? (1.0 + 0.1 * static_cast<double>(s))
                            : (0.04 * std::cos(static_cast<double>(mu + nu + 1)) *
                               std::exp(-0.2 * static_cast<double>(n1 * n1 + n2 * n2 + n3 * n3)));
                    dm[static_cast<std::size_t>(s) * nnz_u + eu] = val;
                }
            }
        }

        BeckeGridGenerator grid_gen;
        const BeckeGrid grid = grid_gen.build_becke_grid(st, basis, cfg);
        const GridDensityResult dens =
            compute_density_on_grid(st, species, basis, pat, grid, dm, nspin);

        // 1. Electron count identity: int rho = Tr[D S]
        double tr_ds = 0.0;
        for (int s = 0; s < nspin; ++s) {
            for (std::size_t eu = 0; eu < nnz_u; ++eu) {
                tr_ds += dm[static_cast<std::size_t>(s) * nnz_u + eu] * st_res.overlap[eu];
            }
        }
        // Diamond Si's sharp tetrahedral SSF void corners give ~1.76e-4 relative angular
        // quadrature residual on Tight (90 x 434), decreasing to ~7.2e-5 on ReallyTight (590).
        const double ne_tol = st.is_periodic() ? 2.5e-4 : 1.0e-5;
        REQUIRE(std::abs(dens.total_electrons - tr_ds) <= ne_tol * std::max(1.0, tr_ds));

        // 2. Exact discrete adjoint identity: Tr[D V_grid] == sum_p w_p (V_loc rho + g . grad_rho)
        const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
        std::vector<double> v_loc(static_cast<std::size_t>(nspin) * n_pts, 0.0);
        std::vector<double> grad_pot(static_cast<std::size_t>(3 * nspin) * n_pts, 0.0);
        double grid_inner = 0.0;
        for (int s = 0; s < nspin; ++s) {
            for (std::size_t p = 0; p < n_pts; ++p) {
                const double x = grid.coords[p][0];
                const double y = grid.coords[p][1];
                const double z = grid.coords[p][2];
                const double vl = 0.7 * std::sin(0.5 * x + static_cast<double>(s)) +
                                  0.3 * std::cos(0.4 * y) - 0.2;
                const double gx = 0.15 * std::cos(0.3 * x);
                const double gy = -0.12 * std::sin(0.4 * y);
                const double gz = 0.18 * std::cos(0.2 * z);
                v_loc[static_cast<std::size_t>(s) * n_pts + p] = vl;
                grad_pot[static_cast<std::size_t>(s) * 3 * n_pts + 0 * n_pts + p] = gx;
                grad_pot[static_cast<std::size_t>(s) * 3 * n_pts + 1 * n_pts + p] = gy;
                grad_pot[static_cast<std::size_t>(s) * 3 * n_pts + 2 * n_pts + p] = gz;

                const double rho_s = (nspin == 1)
                                         ? (dens.rho[p] + dens.rho[n_pts + p])
                                         : dens.rho[static_cast<std::size_t>(s) * n_pts + p];
                const std::size_t g_off = static_cast<std::size_t>(s) * 3 * n_pts;
                const double gr_x = (nspin == 1) ? (2.0 * dens.grad_rho[0 * n_pts + p])
                                                 : dens.grad_rho[g_off + 0 * n_pts + p];
                const double gr_y = (nspin == 1) ? (2.0 * dens.grad_rho[1 * n_pts + p])
                                                 : dens.grad_rho[g_off + 1 * n_pts + p];
                const double gr_z = (nspin == 1) ? (2.0 * dens.grad_rho[2 * n_pts + p])
                                                 : dens.grad_rho[g_off + 2 * n_pts + p];
                grid_inner += grid.weights[p] * (vl * rho_s + gx * gr_x + gy * gr_y + gz * gr_z);
            }
        }
        const auto vmat =
            assemble_potential_matrix(st, species, basis, pat, grid, v_loc, grad_pot, nspin);
        double tr_dv = 0.0;
        for (std::size_t i = 0; i < dm.size(); ++i) {
            tr_dv += dm[i] * vmat[i];
        }
        REQUIRE(std::abs(tr_dv - grid_inner) <= 1.0e-13 * std::max(1.0, std::abs(grid_inner)));
    };

    const Structure h2o = make_h2o_structure();
    const SpeciesData sp_o = gen.generate_species("O", 8, cfg);
    const SpeciesData sp_h = gen.generate_species("H", 1, cfg);
    run_adjoint_check(h2o, {sp_o, sp_h}, 1);
    run_adjoint_check(h2o, {sp_o, sp_h}, 2);

    const Structure si = make_si_diamond_structure();
    const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
    run_adjoint_check(si, {sp_si}, 1);
}

TEST_CASE("Analytic 1D multipole Poisson and Gaussian neutral-atom pair overlap",
          "[hartree][poisson]") {
    const int n_rad = 180;
    const double alpha_mk = 5.0;
    std::vector<double> r(static_cast<std::size_t>(n_rad));
    for (int i = 0; i < n_rad; ++i) {
        const double x = static_cast<double>(i + 1) / static_cast<double>(n_rad + 1);
        r[static_cast<std::size_t>(i)] = -alpha_mk * std::log(1.0 - x * x * x);
    }

    // Check l = 0, 1, 2 against exact Gaussian multipole potentials:
    // rho_l(r) = r^l exp(-a r^2), exact V_l(r) = 4*pi/(2l+1) * Q_l * gamma_reg(l+1/2, a
    // r^2)/r^{l+1} where Q_l = int_0^inf r^{2l+2} exp(-a r^2) dr = Gamma(l + 3/2) / (2 * a^{l +
    // 3/2})
    const double a = 1.5;
    std::vector<double> gam_vals(3);
    for (int l : {0, 1, 2}) {
        std::vector<double> rho_lm(static_cast<std::size_t>(n_rad));
        for (int i = 0; i < n_rad; ++i) {
            const double ri = r[static_cast<std::size_t>(i)];
            rho_lm[static_cast<std::size_t>(i)] =
                ((l == 0) ? 1.0 : std::pow(ri, l)) * std::exp(-a * ri * ri);
        }
        double q_lm = 0.0;
        const auto v_num = solve_radial_multipole_poisson(r, alpha_mk, l, rho_lm, &q_lm);
        double gamma_l32 = 0.5 * std::sqrt(kPi);
        for (int k = 1; k <= l; ++k) {
            gamma_l32 *= (static_cast<double>(k) + 0.5);
        }
        const double q_exact = gamma_l32 / (2.0 * std::pow(a, static_cast<double>(l) + 1.5));
        REQUIRE(std::abs(q_lm - q_exact) <= 1.0e-9);

        const double pref = (4.0 * kPi) / static_cast<double>(2 * l + 1);
        for (int i = 5; i < n_rad - 5; ++i) {
            const double ri = r[static_cast<std::size_t>(i)];
            eval_gaussian_multipole_gamma(2, std::sqrt(a), ri, gam_vals.data());
            const double v_exact = pref * q_exact * gam_vals[static_cast<std::size_t>(l)];
            REQUIRE(std::abs(v_num[static_cast<std::size_t>(i)] - v_exact) <= 1.0e-8);
        }
    }

    // Check neutral-atom pair interaction U_{IJ}^{NA}(R) for Gaussian neutral densities
    const int z = 6;
    const double alpha_rho = 2.0;
    const SpeciesData sp_g = make_gaussian_neutral_species("Cg", z, alpha_rho, 12.0);
    MultipoleHartreeEngine hartree({sp_g});

    const double R = 2.1;
    Structure dimer;
    dimer.pbc = {false, false, false};
    dimer.cell = {40.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 40.0};
    dimer.positions = {{0.0, 0.0, 0.0}, {0.0, 0.0, R}};
    dimer.species_indices = {0, 0};
    dimer.atomic_numbers = {z, z};
    dimer.species_labels = {"Cg"};

    SCFConfig cfg;
    cfg.grid_tier = GridTier::Light;
    cfg.l_hartree = 0;
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    const BasisData basis = gen.build_basis(dimer, {sp_g});
    BeckeGridGenerator grid_gen;
    const BeckeGrid grid = grid_gen.build_becke_grid(dimer, basis, cfg);
    std::vector<double> rho_zero(static_cast<std::size_t>(grid.n_points), 0.0);

    const auto hres = hartree.evaluate(dimer, grid, rho_zero, cfg);
    const double u_exact =
        (static_cast<double>(z * z) / R) *
        (1.0 - 2.0 * std::erf(std::sqrt(alpha_rho) * R) + std::erf(std::sqrt(0.5 * alpha_rho) * R));
    REQUIRE(std::abs(hres.e_na_pair_ha - u_exact) <= 1.0e-10);
}

TEST_CASE("Periodic Ewald reproduces exact Madelung constants, eta-invariance, and FD stress",
          "[external][hartree][ewald]") {
    // 1. NaCl rocksalt (primitive 2-atom FCC): d_NN = a / 2 => M_NaCl = 1.747564594633
    {
        const double a = 10.0;
        const double d_nn = 0.5 * a;
        Structure nacl;
        nacl.pbc = {true, true, true};
        nacl.cell = {0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0};
        nacl.positions = {{0.0, 0.0, 0.0}, {0.5 * a, 0.5 * a, 0.5 * a}};
        nacl.species_indices = {0, 1};
        nacl.atomic_numbers = {11, 17};
        nacl.species_labels = {"Na", "Cl"};
        const auto e1 = eval_point_ewald(nacl, {1.0, -1.0}, 0.25);
        const auto e2 = eval_point_ewald(nacl, {1.0, -1.0}, 0.45);
        REQUIRE(std::abs(e1.energy_ha - e2.energy_ha) <= 1.0e-12);
        REQUIRE(std::abs(-d_nn * e1.energy_ha - 1.747564594633) <= 1.0e-10);
    }

    // 2. CsCl (simple cubic 2-atom): d_NN = sqrt(3)/2 * a => M_CsCl = 1.762674773071
    {
        const double a = 8.0;
        const double d_nn = 0.5 * std::sqrt(3.0) * a;
        Structure cscl;
        cscl.pbc = {true, true, true};
        cscl.cell = {a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a};
        cscl.positions = {{0.0, 0.0, 0.0}, {0.5 * a, 0.5 * a, 0.5 * a}};
        cscl.species_indices = {0, 1};
        cscl.atomic_numbers = {55, 17};
        cscl.species_labels = {"Cs", "Cl"};
        const auto e = eval_point_ewald(cscl, {1.0, -1.0}, 0.0);
        REQUIRE(std::abs(-d_nn * e.energy_ha - 1.762674773071) <= 1.0e-10);
    }

    // 3. ZnS zincblende (primitive 2-atom FCC): d_NN = sqrt(3)/4 * a => M_ZnS = 1.638055053389
    {
        const double a = 10.0;
        const double d_nn = 0.25 * std::sqrt(3.0) * a;
        Structure zns;
        zns.pbc = {true, true, true};
        zns.cell = {0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0};
        zns.positions = {{0.0, 0.0, 0.0}, {0.25 * a, 0.25 * a, 0.25 * a}};
        zns.species_indices = {0, 1};
        zns.atomic_numbers = {30, 16};
        zns.species_labels = {"Zn", "S"};
        const auto e = eval_point_ewald(zns, {1.0, -1.0}, 0.0);
        REQUIRE(std::abs(-d_nn * e.energy_ha - 1.638055053389) <= 1.0e-10);
    }

    // 4. Distorted triclinic Ewald 4th-order FD check on forces and virial stress (nonzero net
    // charge too)
    {
        Structure st;
        st.pbc = {true, true, true};
        st.cell = {8.2, 0.3, 0.1, 0.2, 7.9, -0.25, -0.15, 0.2, 8.6};
        st.positions = {{0.4, 0.2, 0.1}, {3.9, 4.1, 3.6}, {2.1, 5.7, 1.3}};
        st.species_indices = {0, 1, 0};
        st.atomic_numbers = {3, 9, 3};
        st.species_labels = {"Li", "F"};
        const std::vector<double> q = {1.2, -1.5, 0.5};

        const auto ref = eval_point_ewald(st, q, 0.35);
        const auto ref_eta2 = eval_point_ewald(st, q, 0.52);
        REQUIRE(std::abs(ref.energy_ha - ref_eta2.energy_ha) <= 1.0e-11);

        const double h = 1.0e-4;
        for (int ia = 0; ia < st.n_atoms(); ++ia) {
            for (int axis = 0; axis < 3; ++axis) {
                auto eval_p = [&](double d) {
                    Structure s2 = st;
                    s2.positions[static_cast<std::size_t>(ia)][static_cast<std::size_t>(axis)] += d;
                    return eval_point_ewald(s2, q, 0.35).energy_ha;
                };
                const double fd_force =
                    -(-eval_p(2.0 * h) + 8.0 * eval_p(h) - 8.0 * eval_p(-h) + eval_p(-2.0 * h)) /
                    (12.0 * h);
                REQUIRE(std::abs(ref.forces_ha_per_bohr[static_cast<std::size_t>(ia)]
                                                       [static_cast<std::size_t>(axis)] -
                                 fd_force) <= 1.0e-9);
            }
        }

        const double omega = st.volume();
        for (int alpha = 0; alpha < 3; ++alpha) {
            for (int beta = 0; beta < 3; ++beta) {
                auto eval_s = [&](double eps) {
                    Structure s2 = st;
                    for (int col = 0; col < 3; ++col) {
                        s2.cell[static_cast<std::size_t>(alpha + 3 * col)] +=
                            eps * s2.cell[static_cast<std::size_t>(beta + 3 * col)];
                    }
                    for (auto& pos : s2.positions) {
                        pos[static_cast<std::size_t>(alpha)] +=
                            eps * pos[static_cast<std::size_t>(beta)];
                    }
                    return eval_point_ewald(s2, q, 0.35).energy_ha;
                };
                const double fd_stress =
                    (-eval_s(2.0 * h) + 8.0 * eval_s(h) - 8.0 * eval_s(-h) + eval_s(-2.0 * h)) /
                    (12.0 * h * omega);
                REQUIRE(
                    std::abs(ref.stress_ha_per_bohr3[static_cast<std::size_t>(alpha + 3 * beta)] -
                             fd_stress) <= 1.0e-9);
            }
        }
    }

    // 5. Periodic multipole Hartree eta-invariance on Si diamond
    {
        const Structure si = make_si_diamond_structure();
        SCFConfig cfg;
        cfg.xc_functional = XCFunctional::GgaPbe;
        cfg.relativistic_mode = RelativisticMode::NonRelativistic;
        cfg.grid_tier = GridTier::Light;
        cfg.l_hartree = 4;

        AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
        const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
        const BasisData basis = gen.build_basis(si, {sp_si});
        BeckeGridGenerator grid_gen;
        const BeckeGrid grid = grid_gen.build_becke_grid(si, basis, cfg);

        // Smooth periodic anisotropic test perturbation density
        std::vector<double> rho_tot(static_cast<std::size_t>(grid.n_points), 0.0);
        for (std::int64_t p = 0; p < grid.n_points; ++p) {
            const auto pu = static_cast<std::size_t>(p);
            const auto& pt = grid.coords[pu];
            const double dx = pt[0] - 1.2;
            const double dy = pt[1] - 0.8;
            const double dz = pt[2] - 0.5;
            rho_tot[pu] = 0.02 * (1.0 + 0.3 * std::sin(0.5 * dx) * std::cos(0.4 * dy)) *
                          std::exp(-0.15 * (dx * dx + dy * dy + dz * dz));
        }
        MultipoleHartreeEngine hartree({sp_si});
        const auto h1 = hartree.evaluate(si, grid, rho_tot, cfg, 0.25);
        const auto h2 = hartree.evaluate(si, grid, rho_tot, cfg, 0.45);
        REQUIRE(std::abs(h1.e_hartree_delta_ha - h2.e_hartree_delta_ha) <= 1.0e-11);
        for (std::int64_t p = 0; p < grid.n_points; p += 17) {
            const auto pu = static_cast<std::size_t>(p);
            REQUIRE(std::abs(h1.delta_vh_grid[pu] - h2.delta_vh_grid[pu]) <= 1.0e-10);
        }
    }
}

TEST_CASE("Device Hartree point loops reproduce the host backend", "[hartree][device]") {
    // The device path (one point per thread, atomic adjoints) runs on the default execution
    // space: OpenMP on CPU builds, the GPU on CUDA/HIP/SYCL builds. Both backends share the
    // per-atom arithmetic (multipole_kernels.hpp); differences are summation order only.
    auto compare = [](const Structure& st, const std::vector<SpeciesData>& species,
                      const BasisData& basis, SCFConfig cfg) {
        BeckeGridGenerator grid_gen;
        const BeckeGrid grid = grid_gen.build_becke_grid(st, basis, cfg);
        MultipoleHartreeEngine hartree(species);
        const auto free0 = hartree.evaluate_free_atom_fields(st, grid);
        std::vector<double> rho_tot(static_cast<std::size_t>(grid.n_points), 0.0);
        for (std::int64_t p = 0; p < grid.n_points; ++p) {
            const auto pu = static_cast<std::size_t>(p);
            const auto& pt = grid.coords[pu];
            const double dx = pt[0] - 0.7;
            const double dy = pt[1] + 0.4;
            const double dz = pt[2] - 0.2;
            rho_tot[pu] = free0.rho_free_grid[pu] *
                              (1.0 + 0.05 * std::sin(0.6 * pt[0]) * std::cos(0.5 * pt[1])) +
                          0.01 * std::exp(-0.3 * (dx * dx + dy * dy + dz * dz));
        }
        cfg.hartree_backend = HartreeBackend::Host;
        const auto h = hartree.evaluate(st, grid, rho_tot, cfg, 0.0, &free0, true);
        cfg.hartree_backend = HartreeBackend::Device;
        const auto d = hartree.evaluate(st, grid, rho_tot, cfg, 0.0, &free0, true);
        // W_G partials in tiles of a few G (T-9): same values up to the atomic order.
        set_device_wg_scratch_bytes(4096);
        const auto d_tiled = hartree.evaluate(st, grid, rho_tot, cfg, 0.0, &free0, true);
        for (std::size_t p = 0; p < d.delta_vh_sym_grid.size(); ++p) {
            // Atomic order of the adjoint sums: up to ~1.2e-12 between two device runs.
            REQUIRE(std::abs(d_tiled.delta_vh_sym_grid[p] - d.delta_vh_sym_grid[p]) <=
                    1.0e-11 * std::max(1.0, std::abs(d.delta_vh_sym_grid[p])));
        }
        // Grouped W_G (T-7; phases advanced by rotation, default 6) against one G per job,
        // also with groups clipped at tiles.
        REQUIRE(device_wg_group_width() == kDefaultDeviceWgGroupWidth);
        for (const int w : {1, 2, 4}) {
            set_device_wg_group_width(w);
            const auto dg = hartree.evaluate(st, grid, rho_tot, cfg, 0.0, &free0, true);
            for (std::size_t p = 0; p < d.delta_vh_sym_grid.size(); ++p) {
                REQUIRE(std::abs(dg.delta_vh_sym_grid[p] - d.delta_vh_sym_grid[p]) <=
                        1.0e-11 * std::max(1.0, std::abs(d.delta_vh_sym_grid[p])));
            }
        }
        set_device_wg_group_width(kDefaultDeviceWgGroupWidth);
        set_device_wg_scratch_bytes(0);
        REQUIRE_THROWS_AS(set_device_wg_group_width(3), std::invalid_argument);
        const double e_scale = std::max(1.0, std::abs(h.e_hartree_delta_ha));
        REQUIRE(std::abs(h.e_hartree_delta_ha - d.e_hartree_delta_ha) <= 1.0e-12 * e_scale);
        double v_max = 0.0;
        double dv_max = 0.0;
        double dsym_max = 0.0;
        for (std::size_t p = 0; p < h.delta_vh_grid.size(); ++p) {
            v_max = std::max(v_max, std::abs(h.delta_vh_grid[p]));
            dv_max = std::max(dv_max, std::abs(h.delta_vh_grid[p] - d.delta_vh_grid[p]));
            dsym_max =
                std::max(dsym_max, std::abs(h.delta_vh_sym_grid[p] - d.delta_vh_sym_grid[p]));
        }
        // OpenMP: delta_vh identical, delta_vh_sym within 7e-13 (atomic order, direct
        // phases in W_G). A100/H100 (FMA contraction, libdevice exp/erfc): 2.8e-11 in
        // delta_vh_sym (Si), total energies within 1e-15 relative.
        REQUIRE(dv_max <= 1.0e-11 * std::max(1.0, v_max));
        REQUIRE(dsym_max <= 1.0e-10 * std::max(1.0, v_max));
    };

    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    SCFConfig cfg;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    cfg.grid_tier = GridTier::Light;
    cfg.l_hartree = 6;

    const Structure h2o = make_h2o_structure();
    const SpeciesData sp_o = gen.generate_species("O", 8, cfg);
    const SpeciesData sp_h = gen.generate_species("H", 1, cfg);
    compare(h2o, {sp_o, sp_h}, gen.build_basis(h2o, {sp_o, sp_h}), cfg);
    SCFConfig cfg4 = cfg; // runtime-l device kernel (compile-time only for l = 6 and 8)
    cfg4.l_hartree = 4;
    compare(h2o, {sp_o, sp_h}, gen.build_basis(h2o, {sp_o, sp_h}), cfg4);

    Structure si = make_si_diamond_structure();
    si.positions[1][0] += 0.15; // break the symmetry so every point and image is exercised
    si.positions[1][2] -= 0.08;
    const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
    compare(si, {sp_si}, gen.build_basis(si, {sp_si}), cfg);
}

TEST_CASE("Device Hartree force loops reproduce the host backend", "[hartree][device]") {
    // evaluate_with_forces: pair-geometry forces and virial, the adjoint potential and, for
    // periodic cells, the owner-resolved reciprocal sums (device) feeding the host G loop.
    auto compare = [](const Structure& st, const std::vector<SpeciesData>& species,
                      const BasisData& basis, SCFConfig cfg) {
        BeckeGridGenerator grid_gen;
        const BeckeGrid grid = grid_gen.build_becke_grid(st, basis, cfg);
        MultipoleHartreeEngine hartree(species);
        const auto free0 = hartree.evaluate_free_atom_fields(st, grid);
        std::vector<double> rho_tot(static_cast<std::size_t>(grid.n_points), 0.0);
        for (std::int64_t p = 0; p < grid.n_points; ++p) {
            const auto pu = static_cast<std::size_t>(p);
            const auto& pt = grid.coords[pu];
            rho_tot[pu] = free0.rho_free_grid[pu] *
                          (1.0 + 0.05 * std::sin(0.6 * pt[0]) * std::cos(0.5 * pt[1]));
        }
        cfg.hartree_backend = HartreeBackend::Host;
        const auto h = hartree.evaluate_with_forces(st, grid, rho_tot, cfg, {}, false, 0.0, &free0);
        cfg.hartree_backend = HartreeBackend::Device;
        const auto d = hartree.evaluate_with_forces(st, grid, rho_tot, cfg, {}, false, 0.0, &free0);
        // Owner-resolved W_G partials in tiles of a few G (T-9).
        set_device_wg_scratch_bytes(4096);
        const auto dt =
            hartree.evaluate_with_forces(st, grid, rho_tot, cfg, {}, false, 0.0, &free0);
        set_device_wg_scratch_bytes(0);
        for (std::size_t a = 0; a < d.f_hartree_geom.size(); ++a) {
            for (std::size_t c = 0; c < 3; ++c) {
                // Atomic accumulation order: ~1e-12 between two device runs.
                REQUIRE(std::abs(dt.f_hartree_geom[a][c] - d.f_hartree_geom[a][c]) <= 1.0e-11);
            }
        }
        for (std::size_t k = 0; k < 9; ++k) {
            REQUIRE(std::abs(dt.raw_stress_hartree_geom[k] - d.raw_stress_hartree_geom[k]) <=
                    1.0e-11 * std::max(1.0, std::abs(d.raw_stress_hartree_geom[k])));
        }
        REQUIRE(std::abs(h.eval.e_hartree_delta_ha - d.eval.e_hartree_delta_ha) <=
                1.0e-12 * std::max(1.0, std::abs(h.eval.e_hartree_delta_ha)));
        double f_max = 0.0;
        double df_max = 0.0;
        for (std::size_t a = 0; a < h.f_hartree_geom.size(); ++a) {
            for (std::size_t c = 0; c < 3; ++c) {
                f_max = std::max(f_max, std::abs(h.f_hartree_geom[a][c]));
                df_max =
                    std::max(df_max, std::abs(h.f_hartree_geom[a][c] - d.f_hartree_geom[a][c]));
                df_max = std::max(df_max, std::abs(h.f_free_fields[a][c] - d.f_free_fields[a][c]));
            }
        }
        double s_max = 0.0;
        double ds_max = 0.0;
        for (std::size_t k = 0; k < 9; ++k) {
            s_max = std::max(s_max, std::abs(h.raw_stress_hartree_geom[k]));
            ds_max = std::max(
                ds_max, std::abs(h.raw_stress_hartree_geom[k] - d.raw_stress_hartree_geom[k]));
            ds_max = std::max(ds_max,
                              std::abs(h.raw_stress_free_fields[k] - d.raw_stress_free_fields[k]));
        }
        double v_max = 0.0;
        double dv_max = 0.0;
        for (std::size_t p = 0; p < h.phi_adj_grid.size(); ++p) {
            v_max = std::max(v_max, std::abs(h.eval.delta_vh_grid[p]));
            dv_max = std::max(dv_max, std::abs(h.eval.delta_vh_grid[p] - d.eval.delta_vh_grid[p]));
            dv_max = std::max(dv_max, std::abs(h.phi_adj_grid[p] - d.phi_adj_grid[p]));
        }
        INFO("f_max " << f_max << " df " << df_max << " s_max " << s_max << " ds " << ds_max
                      << " v_max " << v_max << " dv " << dv_max);
        REQUIRE(df_max <= 1.0e-10 * std::max(1.0, f_max));
        REQUIRE(ds_max <= 1.0e-10 * std::max(1.0, s_max));
        REQUIRE(dv_max <= 1.0e-10 * std::max(1.0, v_max));
    };

    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    SCFConfig cfg;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    cfg.grid_tier = GridTier::Light;
    cfg.l_hartree = 6;

    Structure h2o = make_h2o_structure();
    h2o.positions[1][1] += 0.07;
    const SpeciesData sp_o = gen.generate_species("O", 8, cfg);
    const SpeciesData sp_h = gen.generate_species("H", 1, cfg);
    compare(h2o, {sp_o, sp_h}, gen.build_basis(h2o, {sp_o, sp_h}), cfg);

    Structure si = make_si_diamond_structure();
    si.positions[1][0] += 0.15;
    si.positions[1][2] -= 0.08;
    const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
    compare(si, {sp_si}, gen.build_basis(si, {sp_si}), cfg);
}

TEST_CASE("SSF weights and derivatives on a distorted two-species crystal", "[grid][ssf][fd]") {
    // Rocksalt cell with Na/Cl (Becke size adjustment a != 0) and displaced atoms: exercises the
    // neighbour-list gather, the core-unit exit and the pruned gradient.
    const double a = 10.6;
    Structure st;
    st.pbc = {true, true, true};
    st.cell = {a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a};
    const double fr[8][3] = {{0, 0, 0},    {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0},
                             {.5, .5, .5}, {.5, 0, 0},  {0, .5, 0},  {0, 0, .5}};
    for (int i = 0; i < 8; ++i) {
        st.positions.push_back({fr[i][0] * a + 0.05 * std::sin(1.3 * i),
                                fr[i][1] * a + 0.04 * std::cos(0.7 * i),
                                fr[i][2] * a - 0.03 * std::sin(2.1 * i)});
        st.species_indices.push_back(i < 4 ? 0 : 1);
        st.atomic_numbers.push_back(i < 4 ? 11 : 17);
    }
    st.species_labels = {"Na", "Cl"};
    const auto nat = static_cast<std::size_t>(st.n_atoms());

    // Points on Lebedev shells around Na 0 and Cl 4 with fractional weights, plus one core point
    const LebedevRule leb = lebedev_rule(50);
    std::vector<std::pair<int, std::array<double, 3>>> pts;
    for (int owner : {0, 4}) {
        for (double r : {2.4, 3.2, 4.1}) {
            for (int k = 0; k < leb.order && pts.size() < 12; k += 7) {
                const auto ku = static_cast<std::size_t>(k);
                const auto& ro = st.positions[static_cast<std::size_t>(owner)];
                const std::array<double, 3> pt = {ro[0] + r * leb.coords[ku][0],
                                                  ro[1] + r * leb.coords[ku][1],
                                                  ro[2] + r * leb.coords[ku][2]};
                const double w = eval_ssf_weight(st, owner, pt);
                if (w > 1.0e-6 && w < 1.0 - 1.0e-6) {
                    pts.emplace_back(owner, pt);
                }
            }
        }
    }
    REQUIRE(pts.size() >= 6);
    {
        const auto& r0 = st.positions[0];
        const std::array<double, 3> core_pt = {r0[0] + 0.1, r0[1] - 0.05, r0[2] + 0.07};
        REQUIRE(eval_ssf_weight(st, 0, core_pt) == 1.0);
        const auto d = eval_ssf_weight_and_grad(st, 0, core_pt);
        REQUIRE(d.weight == 1.0);
        for (const auto& v : d.d_pos) {
            REQUIRE((v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0));
        }
    }

    // h = 1e-5: some pair factors sit within ~1e-4 of the switching edge |nu| = a, where s(nu) is
    // only finitely smooth, and a wider stencil straddles it.
    const double h = 1.0e-5;
    for (std::size_t ip = 0; ip < pts.size(); ip += 2) {
        const int owner = pts[ip].first;
        const auto& pt = pts[ip].second;
        const auto ou = static_cast<std::size_t>(owner);
        // Partition of unity over all atoms and their images: w of image I + T at r equals
        // w of I at r - T.
        double sum_w = 0.0;
        for (int ia = 0; ia < st.n_atoms(); ++ia) {
            for (int n1 = -1; n1 <= 1; ++n1) {
                for (int n2 = -1; n2 <= 1; ++n2) {
                    for (int n3 = -1; n3 <= 1; ++n3) {
                        const std::array<double, 3> pr = {pt[0] - n1 * a, pt[1] - n2 * a,
                                                          pt[2] - n3 * a};
                        sum_w += eval_ssf_weight(st, ia, pr);
                    }
                }
            }
        }
        REQUIRE(sum_w == Catch::Approx(1.0).margin(1.0e-13));

        const auto d = eval_ssf_weight_and_grad(st, owner, pt);
        REQUIRE(d.weight == Catch::Approx(eval_ssf_weight(st, owner, pt)).margin(1.0e-15));
        const std::array<double, 3> u = {pt[0] - st.positions[ou][0], pt[1] - st.positions[ou][1],
                                         pt[2] - st.positions[ou][2]};
        std::array<double, 3> d_sum = {0.0, 0.0, 0.0};
        for (std::size_t k = 0; k < nat; ++k) {
            for (std::size_t x = 0; x < 3; ++x) {
                d_sum[x] += d.d_pos[k][x];
                auto eval_pos = [&](double step) {
                    Structure sp = st;
                    sp.positions[k][x] += step;
                    const std::array<double, 3> rp = {sp.positions[ou][0] + u[0],
                                                      sp.positions[ou][1] + u[1],
                                                      sp.positions[ou][2] + u[2]};
                    return eval_ssf_weight(sp, owner, rp);
                };
                const double fd = (-eval_pos(2.0 * h) + 8.0 * eval_pos(h) - 8.0 * eval_pos(-h) +
                                   eval_pos(-2.0 * h)) /
                                  (12.0 * h);
                REQUIRE(std::abs(d.d_pos[k][x] - fd) <= 1.0e-9);
            }
        }
        for (double v : d_sum) {
            REQUIRE(std::abs(v) <= 1.0e-12);
        }
        for (std::size_t al = 0; al < 3; ++al) {
            for (std::size_t be = 0; be < 3; ++be) {
                auto eval_str = [&](double eps) {
                    Structure sp = st;
                    for (std::size_t col = 0; col < 3; ++col) {
                        sp.cell[al + 3 * col] += eps * sp.cell[be + 3 * col];
                    }
                    for (auto& pos : sp.positions) {
                        pos[al] += eps * pos[be];
                    }
                    const std::array<double, 3> rp = {sp.positions[ou][0] + u[0],
                                                      sp.positions[ou][1] + u[1],
                                                      sp.positions[ou][2] + u[2]};
                    return eval_ssf_weight(sp, owner, rp);
                };
                const double hs = 1.0e-6; // strain moves atoms by up to a * hs
                const double fd = (-eval_str(2.0 * hs) + 8.0 * eval_str(hs) - 8.0 * eval_str(-hs) +
                                   eval_str(-2.0 * hs)) /
                                  (12.0 * hs);
                REQUIRE(std::abs(d.d_strain[3 * al + be] - fd) <= 1.0e-8);
            }
        }
    }
}
