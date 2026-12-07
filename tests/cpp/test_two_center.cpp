#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/math_utils.hpp"
#include "siesta_kokkos/integrals/neighbor_list.hpp"
#include "siesta_kokkos/integrals/two_center.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

using namespace siesta_kokkos::core;
using namespace siesta_kokkos::integrals;
using namespace siesta_kokkos::species;

static_assert(TwoCenterIntegrals<TwoCenterEngine>);

namespace {

// Build normalized Gaussian radial shell R(r) = sum_k c_k * norm(alpha_k, l) * r^l * exp(-alpha_k
// r^2)
RadialTable make_gaussian_shell(int l, double r_cut, const std::vector<double>& alphas,
                                const std::vector<double>& coeffs) {
    RadialTable tbl;
    tbl.r0 = 1.0e-6;
    tbl.h = 0.005;
    tbl.n_pts = static_cast<int>(std::ceil(std::log(r_cut / tbl.r0) / tbl.h)) + 1;
    tbl.l = l;
    tbl.r_cut = r_cut;
    tbl.values.resize(static_cast<std::size_t>(tbl.n_pts), 0.0);

    std::vector<double> norms(alphas.size(), 0.0);
    for (std::size_t k = 0; k < alphas.size(); ++k) {
        const double a = alphas[k];
        if (l == 0) {
            norms[k] = 2.0 * std::pow(2.0 * a / kPi, 0.75) * std::pow(kPi, 0.25) / std::sqrt(kPi);
            // Exact radial norm int_0^inf r^2 (N * exp(-a r^2))^2 dr = 1 -> N = 2*(2a/pi)^(3/4) *
            // ... wait: int_0^inf r^2 exp(-2a r^2) dr = sqrt(pi/2) / (4*(2a)^(3/2)) -> N = sqrt(2)
            // * (2a/pi)^(3/4) * sqrt(4*pi)? Better: compute norm numerically on the same radial
            // mesh!
            norms[k] = 1.0;
        } else {
            norms[k] = 1.0;
        }
    }

    // Compute exact normalized linear combination on the logarithmic grid
    for (std::size_t k = 0; k < alphas.size(); ++k) {
        double n2 = 0.0;
        for (int i = 0; i < tbl.n_pts; ++i) {
            const double r = tbl.r0 * std::exp(static_cast<double>(i) * tbl.h);
            const double val = ((l == 0) ? 1.0 : std::pow(r, l)) * std::exp(-alphas[k] * r * r);
            const double w = (i == 0 || i + 1 == tbl.n_pts) ? 0.5 * tbl.h : tbl.h;
            n2 += w * r * r * r * val * val;
        }
        norms[k] = 1.0 / std::sqrt(n2);
    }

    double total_norm2 = 0.0;
    for (int i = 0; i < tbl.n_pts; ++i) {
        const double r = tbl.r0 * std::exp(static_cast<double>(i) * tbl.h);
        if (r >= r_cut) {
            continue;
        }
        double f_red = 0.0;
        for (std::size_t k = 0; k < alphas.size(); ++k) {
            f_red += coeffs[k] * norms[k] * std::exp(-alphas[k] * r * r);
        }
        tbl.values[static_cast<std::size_t>(i)] = f_red;
        const double rr = (l == 0) ? f_red : (f_red * std::pow(r, l));
        const double w = (i == 0 || i + 1 == tbl.n_pts) ? 0.5 * tbl.h : tbl.h;
        total_norm2 += w * r * r * r * rr * rr;
    }
    const double inv_norm = 1.0 / std::sqrt(total_norm2);
    for (double& v : tbl.values) {
        v *= inv_norm;
    }
    build_log_cubic_spline(tbl);
    return tbl;
}

} // namespace

TEST_CASE("Two-center Hermiticity and 4th-order FD derivative check across s, p, d orbitals",
          "[integrals][fd]") {
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::DZP});
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    const SpeciesData si = gen.generate_species("Si", 14, cfg);

    TwoCenterEngine engine({si});
    auto eval_at_disp = [&](double dx, double dy, double dz) {
        Structure st;
        st.pbc = {false, false, false};
        st.cell = {40.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 40.0};
        st.positions = {{0.0, 0.0, 0.0}, {dx, dy, dz}};
        st.species_indices = {0, 0};
        st.atomic_numbers = {14, 14};
        st.species_labels = {"Si"};
        const BasisData basis = gen.build_basis(st, {si});
        const SparsePattern pat = build_neighbor_pattern(st, basis);
        return std::tuple{basis, pat, engine.evaluate_with_derivatives(st, basis, pat)};
    };

    const double dx0 = 2.8, dy0 = 1.4, dz0 = -0.9;
    const auto [basis, pat, res0] = eval_at_disp(dx0, dy0, dz0);

    // Hermiticity check: S_{mu, nu} == S_{nu, mu}
    for (int mu = 0; mu < basis.n_orb; ++mu) {
        for (std::int64_t e = pat.row_ptr[static_cast<std::size_t>(mu)];
             e < pat.row_ptr[static_cast<std::size_t>(mu + 1)]; ++e) {
            const int nu = static_cast<int>(pat.col_idx[static_cast<std::size_t>(e)]);
            for (std::int64_t e2 = pat.row_ptr[static_cast<std::size_t>(nu)];
                 e2 < pat.row_ptr[static_cast<std::size_t>(nu + 1)]; ++e2) {
                if (pat.col_idx[static_cast<std::size_t>(e2)] == mu) {
                    REQUIRE(
                        res0.overlap[static_cast<std::size_t>(e)] ==
                        Catch::Approx(res0.overlap[static_cast<std::size_t>(e2)]).margin(1.0e-12));
                    REQUIRE(
                        res0.kinetic[static_cast<std::size_t>(e)] ==
                        Catch::Approx(res0.kinetic[static_cast<std::size_t>(e2)]).margin(1.0e-11));
                }
            }
        }
    }

    // 4th-order FD derivative check along x, y, z for atom 0 -> atom 1 pairs
    // Precompute the 12 shifted evaluations once instead of repeating per orbital pair
    const double h = 1.0e-4;
    std::array<std::array<decltype(eval_at_disp(0.0, 0.0, 0.0)), 4>, 3> fd_evals = {{
        {eval_at_disp(dx0 - 2.0 * h, dy0, dz0), eval_at_disp(dx0 - h, dy0, dz0),
         eval_at_disp(dx0 + h, dy0, dz0), eval_at_disp(dx0 + 2.0 * h, dy0, dz0)},
        {eval_at_disp(dx0, dy0 - 2.0 * h, dz0), eval_at_disp(dx0, dy0 - h, dz0),
         eval_at_disp(dx0, dy0 + h, dz0), eval_at_disp(dx0, dy0 + 2.0 * h, dz0)},
        {eval_at_disp(dx0, dy0, dz0 - 2.0 * h), eval_at_disp(dx0, dy0, dz0 - h),
         eval_at_disp(dx0, dy0, dz0 + h), eval_at_disp(dx0, dy0, dz0 + 2.0 * h)},
    }};
    const auto get_edge = [](const auto& eval_res, int mu, int nu) {
        const auto& p = std::get<1>(eval_res);
        const auto& r = std::get<2>(eval_res);
        for (std::int64_t e = p.row_ptr[static_cast<std::size_t>(mu)];
             e < p.row_ptr[static_cast<std::size_t>(mu + 1)]; ++e) {
            if (p.col_idx[static_cast<std::size_t>(e)] == nu) {
                return std::pair{r.overlap[static_cast<std::size_t>(e)],
                                 r.kinetic[static_cast<std::size_t>(e)]};
            }
        }
        return std::pair{0.0, 0.0};
    };

    const int n_per_atom = basis.n_orb / 2;
    // Check representative s, p, d orbitals on atom 0 vs atom 1
    for (int mu = 0; mu < std::min(n_per_atom, 6); ++mu) {
        for (int nu = n_per_atom; nu < std::min(basis.n_orb, n_per_atom + 6); ++nu) {
            std::int64_t target_e = -1;
            for (std::int64_t e = pat.row_ptr[static_cast<std::size_t>(mu)];
                 e < pat.row_ptr[static_cast<std::size_t>(mu + 1)]; ++e) {
                if (pat.col_idx[static_cast<std::size_t>(e)] == nu) {
                    target_e = e;
                    break;
                }
            }
            REQUIRE(target_e >= 0);
            const auto eu = static_cast<std::size_t>(target_e);
            for (int axis = 0; axis < 3; ++axis) {
                const auto& row = fd_evals[static_cast<std::size_t>(axis)];
                const auto m2 = get_edge(row[0], mu, nu);
                const auto m1 = get_edge(row[1], mu, nu);
                const auto p1 = get_edge(row[2], mu, nu);
                const auto p2 = get_edge(row[3], mu, nu);
                const double fd_s =
                    (m2.first - 8.0 * m1.first + 8.0 * p1.first - p2.first) / (12.0 * h);
                const double fd_t =
                    (m2.second - 8.0 * m1.second + 8.0 * p1.second - p2.second) / (12.0 * h);
                REQUIRE(res0.d_overlap[eu][static_cast<std::size_t>(axis)] ==
                        Catch::Approx(fd_s).margin(1.0e-9));
                REQUIRE(res0.d_kinetic[eu][static_cast<std::size_t>(axis)] ==
                        Catch::Approx(fd_t).margin(1.0e-8));
            }
        }
    }
}

TEST_CASE("Analytic STO-3G Gaussian overlaps and kinetic integrals match exact values",
          "[integrals][gaussian]") {
    // Minimal Gaussian s-orbital test: two H 1s Gaussians exp(-alpha r^2) separated by R = 1.4 Bohr
    const double alpha = 0.5;
    SpeciesData sp_h;
    sp_h.symbol = "H_g";
    sp_h.atomic_number = 1;
    sp_h.free_atom_density = make_gaussian_shell(0, 12.0, {alpha}, {1.0});
    sp_h.free_atom_potential = make_gaussian_shell(0, 12.0, {alpha}, {1.0});
    sp_h.valence_orbitals.push_back(make_gaussian_shell(0, 12.0, {alpha}, {1.0}));

    Structure st;
    st.pbc = {false, false, false};
    st.cell = {30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0};
    const double R = 1.4;
    st.positions = {{0.0, 0.0, 0.0}, {0.0, 0.0, R}};
    st.species_indices = {0, 0};
    st.atomic_numbers = {1, 1};
    st.species_labels = {"H_g"};

    AllElectronSpeciesGenerator gen;
    const BasisData basis = gen.build_basis(st, {sp_h});
    const SparsePattern pat = build_neighbor_pattern(st, basis);
    TwoCenterEngine engine({sp_h});
    const auto res = engine.evaluate(st, basis, pat, SCFConfig{});

    // Exact analytic overlap and kinetic for normalized g(r) = (2a/pi)^(3/4) exp(-a r^2):
    // S(R) = exp(-a R^2 / 2), T(R) = a/2 * (3 - a R^2) * exp(-a R^2 / 2)
    const double s_exact_01 = std::exp(-0.5 * alpha * R * R);
    const double t_exact_01 = 0.5 * alpha * (3.0 - alpha * R * R) * s_exact_01;
    const double t_exact_00 = 1.5 * alpha;

    for (std::int64_t e = pat.row_ptr[0]; e < pat.row_ptr[1]; ++e) {
        const auto eu = static_cast<std::size_t>(e);
        if (pat.col_idx[eu] == 0) {
            REQUIRE(res.overlap[eu] == Catch::Approx(1.0).margin(1.0e-8));
            REQUIRE(res.kinetic[eu] == Catch::Approx(t_exact_00).margin(1.0e-7));
        } else if (pat.col_idx[eu] == 1) {
            REQUIRE(res.overlap[eu] == Catch::Approx(s_exact_01).margin(1.0e-8));
            REQUIRE(res.kinetic[eu] == Catch::Approx(t_exact_01).margin(1.0e-7));
        }
    }
}

TEST_CASE("On-site kinetic integrals are exact for singular ZORA s functions (Au 1s)",
          "[integrals][zora]") {
    // ZORA s functions behave as r^(gamma - 1), gamma = sqrt(1 - Z^2/c^2), near the nucleus; the
    // Fourier-Bessel R = 0 value truncated at k_max = 25 Z missed ~180 Ha of the Au 1s kinetic
    // energy (5520.8 vs 5701.0 Ha), which let large bases collapse heavy-element crystals (D-022).
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::AtomicZora;
    const SpeciesData au = gen.generate_species("Au", 79, cfg);
    REQUIRE(!au.core_orbitals.empty());
    const RadialTable& t1s = au.core_orbitals.front();
    REQUIRE(t1s.l == 0);
    REQUIRE(t1s.n_quantum == 1);

    // Reference: (1/2) int R'(r)^2 r^2 dr by Simpson in x = ln r with 20000 intervals.
    const int n = 20000;
    const double x0 = std::log(t1s.r0);
    const double dx = (std::log(t1s.r_cut) - x0) / n;
    double t_ref = 0.0;
    for (int i = 0; i <= n; ++i) {
        const double r = std::exp(x0 + i * dx);
        double d = 0.0;
        (void)eval_radial_table(t1s, r, &d);
        const double wq = (i == 0 || i == n) ? 1.0 : ((i % 2 != 0) ? 4.0 : 2.0);
        t_ref += wq * 0.5 * d * d * r * r * r;
    }
    t_ref *= dx / 3.0;
    REQUIRE(t_ref > 5600.0);

    Structure st;
    st.pbc = {false, false, false};
    st.cell = {40.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 40.0};
    st.positions = {{0.0, 0.0, 0.0}};
    st.species_indices = {0};
    st.atomic_numbers = {79};
    st.species_labels = {"Au"};
    const BasisData basis = gen.build_basis(st, {au});
    const SparsePattern pat = build_neighbor_pattern(st, basis);
    TwoCenterEngine engine({au});
    const auto res = engine.evaluate_with_derivatives(st, basis, pat);
    // Orbital 0 is the 1s core function; find its diagonal element.
    double t00 = 0.0;
    double s00 = 0.0;
    for (std::int64_t e = pat.row_ptr[0]; e < pat.row_ptr[1]; ++e) {
        if (pat.col_idx[static_cast<std::size_t>(e)] == 0) {
            t00 = res.kinetic[static_cast<std::size_t>(e)];
            s00 = res.overlap[static_cast<std::size_t>(e)];
        }
    }
    REQUIRE(s00 == Catch::Approx(1.0).margin(1.0e-6));
    REQUIRE(t00 == Catch::Approx(t_ref).epsilon(1.0e-6));
    // On-site kinetic is diagonal in (l, m).
    for (int mu = 0; mu < basis.n_orb; ++mu) {
        for (std::int64_t e = pat.row_ptr[static_cast<std::size_t>(mu)];
             e < pat.row_ptr[static_cast<std::size_t>(mu + 1)]; ++e) {
            const int nu = static_cast<int>(pat.col_idx[static_cast<std::size_t>(e)]);
            if (basis.l_of_orb[static_cast<std::size_t>(mu)] !=
                    basis.l_of_orb[static_cast<std::size_t>(nu)] ||
                basis.m_of_orb[static_cast<std::size_t>(mu)] !=
                    basis.m_of_orb[static_cast<std::size_t>(nu)]) {
                REQUIRE(res.kinetic[static_cast<std::size_t>(e)] == 0.0);
            }
        }
    }
}
