#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/integrals/neighbor_list.hpp"
#include "siesta_kokkos/integrals/two_center.hpp"
#include "siesta_kokkos/scf/driver.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"
#include "siesta_kokkos/symmetry/engine.hpp"
#include "siesta_kokkos/symmetry/projection.hpp"
#include "siesta_kokkos/symmetry/spacegroup.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace siesta_kokkos;

core::Structure make_si_diamond() {
    core::Structure st;
    const double half = 5.1306;
    st.pbc = {true, true, true};
    st.cell = {0.0, half, half, half, 0.0, half, half, half, 0.0};
    st.positions = {
        {0.0, 0.0, 0.0},
        {0.5 * half, 0.5 * half, 0.5 * half},
    };
    st.species_indices = {0, 0};
    st.atomic_numbers = {14, 14};
    st.species_labels = {"Si"};
    return st;
}

core::Structure make_mgo_rocksalt() {
    core::Structure st;
    const double half = 3.98;
    st.pbc = {true, true, true};
    st.cell = {0.0, half, half, half, 0.0, half, half, half, 0.0};
    st.positions = {
        {0.0, 0.0, 0.0},
        {half, half, half},
    };
    st.species_indices = {0, 1};
    st.atomic_numbers = {12, 8};
    st.species_labels = {"Mg", "O"};
    return st;
}

core::Structure make_co_hcp() {
    core::Structure st;
    const double a = 4.7377;
    const double c = 7.6900;
    const double sq3_2 = 0.5 * std::sqrt(3.0);
    st.pbc = {true, true, true};
    // Hexagonal lattice vectors column-major (120-degree gamma)
    st.cell = {a, 0.0, 0.0, -0.5 * a, sq3_2 * a, 0.0, 0.0, 0.0, c};
    auto frac_to_cart = [&](double f0, double f1, double f2) -> std::array<double, 3> {
        return {
            f0 * st.cell[0] + f1 * st.cell[3] + f2 * st.cell[6],
            f0 * st.cell[1] + f1 * st.cell[4] + f2 * st.cell[7],
            f0 * st.cell[2] + f1 * st.cell[5] + f2 * st.cell[8],
        };
    };
    st.positions = {
        frac_to_cart(1.0 / 3.0, 2.0 / 3.0, 0.25),
        frac_to_cart(2.0 / 3.0, 1.0 / 3.0, 0.75),
    };
    st.species_indices = {0, 0};
    st.atomic_numbers = {27, 27};
    st.species_labels = {"Co"};
    return st;
}

core::Structure make_afm_bcc() {
    core::Structure st;
    const double a = 5.42;
    st.pbc = {true, true, true};
    st.cell = {a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a};
    st.positions = {
        {0.0, 0.0, 0.0},
        {0.5 * a, 0.5 * a, 0.5 * a},
    };
    st.species_indices = {0, 0};
    st.atomic_numbers = {26, 26};
    st.species_labels = {"Fe"};
    st.initial_moments = {{0.0, 0.0, 2.2}, {0.0, 0.0, -2.2}};
    return st;
}

core::Structure make_h2o_c2v() {
    core::Structure st;
    st.pbc = {false, false, false};
    st.cell = {40.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 40.0};
    st.positions = {
        {0.0, 0.0, 0.22166487},
        {0.0, 1.43090062, -0.88665950},
        {0.0, -1.43090062, -0.88665950},
    };
    st.species_indices = {0, 1, 1};
    st.atomic_numbers = {8, 1, 1};
    st.species_labels = {"O", "H"};
    return st;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

} // namespace

TEST_CASE("Space/magnetic groups and IBZ reduction match crystallography",
          "[symmetry][spacegroup]") {
    core::SCFConfig cfg;
    cfg.nspin = 1;
    cfg.enable_symmetry = true;

    SECTION("Si diamond SG 227") {
        const auto si = make_si_diamond();
        const auto sg = symmetry::extract_space_group(si, cfg);
        REQUIRE(sg.spacegroup_number == 227);
        REQUIRE(sg.n_ops == 48);
        REQUIRE(sg.n_irred_atoms == 1);
        REQUIRE(sg.irred_multiplicity == std::vector<int>{2});
        const auto ibz2 = symmetry::build_ibz_kpoint_mesh(si, sg, {2, 2, 2}, {0.0, 0.0, 0.0}, true);
        const auto ibz4 = symmetry::build_ibz_kpoint_mesh(si, sg, {4, 4, 4}, {0.0, 0.0, 0.0}, true);
        REQUIRE(ibz2.k_frac.size() == 3);
        REQUIRE(ibz4.k_frac.size() == 8);
        const double w2 = std::accumulate(ibz2.weights.begin(), ibz2.weights.end(), 0.0);
        const double w4 = std::accumulate(ibz4.weights.begin(), ibz4.weights.end(), 0.0);
        REQUIRE(w2 == Catch::Approx(1.0).epsilon(1.0e-13));
        REQUIRE(w4 == Catch::Approx(1.0).epsilon(1.0e-13));
    }

    SECTION("MgO rocksalt SG 225") {
        const auto mgo = make_mgo_rocksalt();
        const auto sg = symmetry::extract_space_group(mgo, cfg);
        REQUIRE(sg.spacegroup_number == 225);
        REQUIRE(sg.n_ops == 48);
        REQUIRE(sg.n_irred_atoms == 2);
        REQUIRE(sg.irred_multiplicity == std::vector<int>{1, 1});
    }

    SECTION("Co hcp nonsymmorphic SG 194 and FM nspin=2") {
        auto co = make_co_hcp();
        const auto sg_nm = symmetry::extract_space_group(co, cfg);
        REQUIRE(sg_nm.spacegroup_number == 194);
        REQUIRE(sg_nm.n_ops == 24);
        REQUIRE(sg_nm.n_irred_atoms == 1);
        REQUIRE(sg_nm.irred_multiplicity == std::vector<int>{2});

        core::SCFConfig cfg_fm = cfg;
        cfg_fm.nspin = 2;
        co.initial_moments = {{0.0, 0.0, 1.7}, {0.0, 0.0, 1.7}};
        const auto sg_fm = symmetry::extract_space_group(co, cfg_fm);
        REQUIRE(sg_fm.is_magnetic);
        REQUIRE(sg_fm.n_ops >= 12);
        REQUIRE(sg_fm.n_irred_atoms == 1);
    }

    SECTION("H2O C2v molecule") {
        const auto h2o = make_h2o_c2v();
        const auto sg = symmetry::extract_space_group(h2o, cfg);
        REQUIRE(sg.n_ops == 4);
        REQUIRE(sg.n_irred_atoms == 2);
        REQUIRE(sg.irred_multiplicity == std::vector<int>{1, 2});
        const auto ibz = symmetry::build_ibz_kpoint_mesh(h2o, sg, {4, 4, 4});
        REQUIRE(ibz.k_frac.size() == 1);
        REQUIRE(ibz.weights[0] == Catch::Approx(1.0).epsilon(1.0e-13));
    }

    SECTION("AFM BCC Type-IV magnetic group and non-collinear moments") {
        auto afm = make_afm_bcc();
        core::SCFConfig cfg_sp2 = cfg;
        cfg_sp2.nspin = 2;
        const auto sg_afm = symmetry::extract_space_group(afm, cfg_sp2);
        REQUIRE(sg_afm.is_magnetic);
        REQUIRE(sg_afm.msg_type == 4);
        REQUIRE(sg_afm.n_ops == 96);
        REQUIRE(sg_afm.n_irred_atoms == 1);
        const int n_tr = static_cast<int>(
            std::count(sg_afm.time_reversals.begin(), sg_afm.time_reversals.end(), true));
        REQUIRE(n_tr == 48);

        // Non-collinear moments under nspin = 8
        core::SCFConfig cfg_nc = cfg;
        cfg_nc.nspin = 8;
        cfg_nc.relativistic_mode = core::RelativisticMode::ZoraSoc;
        afm.initial_moments = {{1.5, 0.0, 1.5}, {-1.5, 0.0, 1.5}};
        const auto sg_nc = symmetry::extract_space_group(afm, cfg_nc);
        REQUIRE(sg_nc.is_magnetic);
        REQUIRE(sg_nc.n_ops >= 4);
    }
}

TEST_CASE("Wigner-D (l<=10), Shepperd SU(2), and ELL P_sym satisfy exact identities",
          "[symmetry][projection]") {
    const auto co = make_co_hcp();
    core::SCFConfig cfg;
    cfg.nspin = 1;
    const auto sg_co = symmetry::extract_space_group(co, cfg);
    const auto wd = symmetry::compute_wigner_d_matrices(sg_co, 10, 0, 1.0e-10);

    // Check orthogonality and group homomorphism D^l(s1) D^l(s2) == D^l(s1 * s2)
    for (int l = 0; l <= 10; ++l) {
        const int dim = 2 * l + 1;
        for (int s1 = 0; s1 < sg_co.n_ops; ++s1) {
            const double* a = wd.block(l, s1);
            for (int s2 = 0; s2 < std::min(sg_co.n_ops, 8); ++s2) {
                const double* b = wd.block(l, s2);
                const auto& c1 = sg_co.rotations_cart[static_cast<std::size_t>(s1)];
                const auto& c2 = sg_co.rotations_cart[static_cast<std::size_t>(s2)];
                std::array<double, 9> c12{};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        c12[static_cast<std::size_t>(3 * r + c)] =
                            c1[static_cast<std::size_t>(3 * r + 0)] * c2[0 * 3 + c] +
                            c1[static_cast<std::size_t>(3 * r + 1)] * c2[1 * 3 + c] +
                            c1[static_cast<std::size_t>(3 * r + 2)] * c2[2 * 3 + c];
                    }
                }
                // Find s12 whose rotation matches c12 (point-group homomorphism holds on Y_lm)
                int s12 = -1;
                for (int sc = 0; sc < sg_co.n_ops; ++sc) {
                    const auto& cc = sg_co.rotations_cart[static_cast<std::size_t>(sc)];
                    double merr = 0.0;
                    for (int k = 0; k < 9; ++k) {
                        merr = std::max(merr, std::abs(cc[static_cast<std::size_t>(k)] -
                                                       c12[static_cast<std::size_t>(k)]));
                    }
                    if (merr < 1.0e-6) {
                        s12 = sc;
                        break;
                    }
                }
                REQUIRE(s12 >= 0);
                const double* d12 = wd.block(l, s12);
                double max_h_err = 0.0;
                for (int i = 0; i < dim; ++i) {
                    for (int j = 0; j < dim; ++j) {
                        double prod = 0.0;
                        for (int k = 0; k < dim; ++k) {
                            prod += a[static_cast<std::size_t>(i * dim + k)] *
                                    b[static_cast<std::size_t>(k * dim + j)];
                        }
                        max_h_err = std::max(
                            max_h_err, std::abs(prod - d12[static_cast<std::size_t>(i * dim + j)]));
                    }
                }
                REQUIRE(max_h_err < 1.0e-9);
            }
        }
    }

    // Check Shepperd SU(2) unitarity & axial magnetization covariance
    const std::array<double, 3> m_test{0.41, -0.73, 1.29};
    const std::complex<double> i_unit(0.0, 1.0);
    const std::array<std::complex<double>, 4> mdot = {
        std::complex<double>(m_test[2], 0.0),
        std::complex<double>(m_test[0], -m_test[1]),
        std::complex<double>(m_test[0], m_test[1]),
        std::complex<double>(-m_test[2], 0.0),
    };
    for (int s = 0; s < sg_co.n_ops; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const auto& c = sg_co.rotations_cart[su];
        const double det = sg_co.det_cart[su];
        for (bool tr : {false, true}) {
            const auto u = symmetry::su2_spinor_matrix(c, tr);
            // U U^dagger == I
            const std::complex<double> uu00 = u[0] * std::conj(u[0]) + u[1] * std::conj(u[1]);
            const std::complex<double> uu01 = u[0] * std::conj(u[2]) + u[1] * std::conj(u[3]);
            const std::complex<double> uu11 = u[2] * std::conj(u[2]) + u[3] * std::conj(u[3]);
            REQUIRE(std::abs(uu00 - 1.0) < 1.0e-13);
            REQUIRE(std::abs(uu01) < 1.0e-13);
            REQUIRE(std::abs(uu11 - 1.0) < 1.0e-13);

            // U (m.sigma) U^dagger (or conjugated m when time-reversed) == ((-1)^tr * det * C *
            // m).sigma
            std::array<std::complex<double>, 4> src_m = mdot;
            if (tr) {
                for (auto& z : src_m) {
                    z = std::conj(z);
                }
            }
            // M' = U * src_m * U^dagger
            std::array<std::complex<double>, 4> um{};
            for (int r = 0; r < 2; ++r) {
                for (int k = 0; k < 2; ++k) {
                    um[2 * r + k] =
                        u[2 * r + 0] * src_m[0 * 2 + k] + u[2 * r + 1] * src_m[1 * 2 + k];
                }
            }
            std::array<std::complex<double>, 4> mp{};
            for (int r = 0; r < 2; ++r) {
                for (int k = 0; k < 2; ++k) {
                    mp[2 * r + k] = um[2 * r + 0] * std::conj(u[2 * k + 0]) +
                                    um[2 * r + 1] * std::conj(u[2 * k + 1]);
                }
            }
            const double ax_s = (tr ? -1.0 : 1.0) * det;
            const std::array<double, 3> rm{
                ax_s * (c[0] * m_test[0] + c[1] * m_test[1] + c[2] * m_test[2]),
                ax_s * (c[3] * m_test[0] + c[4] * m_test[1] + c[5] * m_test[2]),
                ax_s * (c[6] * m_test[0] + c[7] * m_test[1] + c[8] * m_test[2]),
            };
            const std::array<std::complex<double>, 4> ref_m{
                rm[2],
                std::complex<double>(rm[0], -rm[1]),
                std::complex<double>(rm[0], rm[1]),
                -rm[2],
            };
            (void)i_unit;
            for (int k = 0; k < 4; ++k) {
                REQUIRE(std::abs(mp[static_cast<std::size_t>(k)] -
                                 ref_m[static_cast<std::size_t>(k)]) < 1.0e-12);
            }
        }
    }

    // Check P_sym^2 == P_sym and Tr[P_sym(D) S] == Tr[D S] for nspin = 1, 2, 4, 8 on AFM BCC
    const auto afm = make_afm_bcc();
    species::BasisGenOptions bopt;
    bopt.tier = species::BasisTier::SZ;
    species::AllElectronSpeciesGenerator sp_gen(bopt);
    core::SCFConfig cfg_afm;
    cfg_afm.nspin = 2;
    cfg_afm.enable_symmetry = true;
    const auto sp_fe = sp_gen.generate_species("Fe", 26, cfg_afm);
    const std::vector<core::SpeciesData> species{sp_fe};
    const auto basis = sp_gen.build_basis(afm, species);
    const auto sg_afm = symmetry::extract_space_group(afm, cfg_afm);
    const auto pattern = symmetry::build_symmetry_closed_pattern(afm, basis, sg_afm);
    REQUIRE(pattern.is_symmetry_closed);

    const integrals::TwoCenterEngine tc(species);
    const auto tc_res = tc.evaluate(afm, basis, pattern, cfg_afm);
    const auto wd_afm = symmetry::compute_wigner_d_matrices(sg_afm, 4);
    const auto trans_map = symmetry::build_transpose_edge_map(pattern);

    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    const auto nnz_u = static_cast<std::size_t>(pattern.nnz);

    for (int nspin : {1, 2, 4, 8}) {
        const auto tbl = symmetry::compile_projection_table(basis, pattern, sg_afm, wd_afm, nspin);
        std::vector<double> rand_m(static_cast<std::size_t>(tbl.n_channels) * nnz_u, 0.0);
        for (std::size_t ch = 0; ch < static_cast<std::size_t>(tbl.n_channels); ++ch) {
            for (std::size_t e = 0; e < nnz_u; ++e) {
                rand_m[ch * nnz_u + e] = dist(rng);
            }
        }
        // Enforce Hermitian matrix structure across transpose edges e <-> e^T
        for (int ch = 0; ch < ((nspin <= 2) ? nspin : 2); ++ch) {
            const std::size_t off = static_cast<std::size_t>(ch) * nnz_u;
            for (std::size_t e = 0; e < nnz_u; ++e) {
                const auto et = static_cast<std::size_t>(trans_map[e]);
                if (e < et) {
                    const double avg = 0.5 * (rand_m[off + e] + rand_m[off + et]);
                    rand_m[off + e] = avg;
                    rand_m[off + et] = avg;
                }
            }
        }
        if (nspin >= 4) {
            for (int ch : {4, 5}) {
                const std::size_t off = static_cast<std::size_t>(ch) * nnz_u;
                for (std::size_t e = 0; e < nnz_u; ++e) {
                    const auto et = static_cast<std::size_t>(trans_map[e]);
                    if (e == et) {
                        rand_m[off + e] = 0.0;
                    } else if (e < et) {
                        const double anti = 0.5 * (rand_m[off + e] - rand_m[off + et]);
                        rand_m[off + e] = anti;
                        rand_m[off + et] = -anti;
                    }
                }
            }
        }

        const auto p1 = symmetry::apply_projection_table(rand_m, tbl);
        const auto p2 = symmetry::apply_projection_table(p1, tbl);
        REQUIRE(max_abs_diff(p1, p2) < 1.0e-12);

        if (nspin == 1 || nspin == 2) {
            double tr_orig = 0.0;
            double tr_proj = 0.0;
            for (int ch = 0; ch < nspin; ++ch) {
                const std::size_t off = static_cast<std::size_t>(ch) * nnz_u;
                for (std::size_t e = 0; e < nnz_u; ++e) {
                    tr_orig += rand_m[off + e] * tc_res.overlap[e];
                    tr_proj += p1[off + e] * tc_res.overlap[e];
                }
            }
            REQUIRE(tr_proj == Catch::Approx(tr_orig).margin(1.0e-12));
        } else {
            // 6-channel trace: Tr[(uu + dd) S]
            double tr_orig = 0.0;
            double tr_proj = 0.0;
            for (std::size_t e = 0; e < nnz_u; ++e) {
                tr_orig += (rand_m[e] + rand_m[nnz_u + e]) * tc_res.overlap[e];
                tr_proj += (p1[e] + p1[nnz_u + e]) * tc_res.overlap[e];
            }
            REQUIRE(tr_proj == Catch::Approx(tr_orig).margin(1.0e-12));
        }
    }
}

TEST_CASE("Translation-factorized P_sym matches the unfactorized full-group projector",
          "[symmetry][projection][supercell]") {
    // Si conventional cubic cell (|T| = 4, |G| = 192) and a 2x1x1 AFM BCC supercell whose
    // magnetic group mixes pure translations (in T) with time-reversed translations (cosets).
    core::Structure si_conv;
    {
        const double a = 10.2612;
        si_conv.pbc = {true, true, true};
        si_conv.cell = {a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a};
        const std::array<std::array<double, 3>, 4> fcc{
            {{0.0, 0.0, 0.0}, {0.0, 0.5, 0.5}, {0.5, 0.0, 0.5}, {0.5, 0.5, 0.0}}};
        for (const auto& f : fcc) {
            si_conv.positions.push_back({f[0] * a, f[1] * a, f[2] * a});
            si_conv.positions.push_back({(f[0] + 0.25) * a, (f[1] + 0.25) * a, (f[2] + 0.25) * a});
        }
        si_conv.species_indices.assign(8, 0);
        si_conv.atomic_numbers.assign(8, 14);
        si_conv.species_labels = {"Si"};
    }
    core::Structure afm2 = make_afm_bcc();
    {
        const auto base = afm2;
        const double a = base.cell[0];
        afm2.cell[0] = 2.0 * a;
        afm2.positions.clear();
        afm2.initial_moments.clear();
        for (int ix = 0; ix < 2; ++ix) {
            for (std::size_t i = 0; i < base.positions.size(); ++i) {
                const auto& p = base.positions[i];
                afm2.positions.push_back({p[0] + ix * a, p[1], p[2]});
                afm2.initial_moments.push_back(base.initial_moments[i]);
            }
        }
        afm2.species_indices.assign(4, 0);
        afm2.atomic_numbers.assign(4, 26);
    }

    species::BasisGenOptions bopt;
    bopt.tier = species::BasisTier::SZ;
    species::AllElectronSpeciesGenerator sp_gen(bopt);

    struct Case {
        const core::Structure* st;
        const char* label;
        const char* symbol;
        int z;
        int cfg_nspin;
        std::vector<int> nspins;
    };
    const std::array<Case, 2> cases{{
        {&si_conv, "Si conventional", "Si", 14, 1, {1}},
        {&afm2, "AFM BCC 2x1x1", "Fe", 26, 2, {1, 2, 4, 8}},
    }};

    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (const auto& c : cases) {
        INFO(c.label);
        core::SCFConfig cfg;
        cfg.nspin = c.cfg_nspin;
        cfg.enable_symmetry = true;
        const auto sp = sp_gen.generate_species(c.symbol, c.z, cfg);
        const std::vector<core::SpeciesData> species{sp};
        const auto basis = sp_gen.build_basis(*c.st, species);
        const auto sg = symmetry::extract_space_group(*c.st, cfg);
        const auto pattern = symmetry::build_symmetry_closed_pattern(*c.st, basis, sg);
        const auto wd = symmetry::compute_wigner_d_matrices(sg, 4);
        const auto nnz_u = static_cast<std::size_t>(pattern.nnz);
        const auto trans_map = symmetry::build_transpose_edge_map(pattern);

        for (int nspin : c.nspins) {
            INFO("nspin = " << nspin);
            const auto fact = symmetry::compile_projection_table(basis, pattern, sg, wd, nspin);
            const auto full =
                symmetry::compile_projection_table(basis, pattern, sg, wd, nspin, false);
            REQUIRE(fact.n_translations > 1);
            REQUIRE(full.n_translations == 1);
            REQUIRE(fact.n_translations * fact.n_coset_ops == sg.n_ops);
            REQUIRE(fact.n_rep_edges * fact.n_translations == pattern.nnz);
            REQUIRE(fact.row_width <= full.row_width);

            std::vector<double> m(static_cast<std::size_t>(fact.n_channels) * nnz_u);
            for (double& v : m) {
                v = dist(rng);
            }
            // Hermitian spin-matrix structure: real channels symmetric, imaginary (4, 5)
            // antisymmetric across e <-> e^T.
            for (int ch = 0; ch < fact.n_channels; ++ch) {
                if (ch == 2 || ch == 3) {
                    continue;
                }
                const bool anti = (ch >= 4);
                const std::size_t off = static_cast<std::size_t>(ch) * nnz_u;
                for (std::size_t e = 0; e < nnz_u; ++e) {
                    const auto et = static_cast<std::size_t>(trans_map[e]);
                    if (anti && e == et) {
                        m[off + e] = 0.0;
                    } else if (e < et) {
                        const double v = 0.5 * (m[off + e] + (anti ? -m[off + et] : m[off + et]));
                        m[off + e] = v;
                        m[off + et] = anti ? -v : v;
                    }
                }
            }
            const auto p_fact = symmetry::apply_projection_table(m, fact);
            const auto p_full = symmetry::apply_projection_table(m, full);
            REQUIRE(max_abs_diff(p_fact, p_full) < 1.0e-13);
            const auto p_fact2 = symmetry::apply_projection_table(p_fact, fact);
            REQUIRE(max_abs_diff(p_fact, p_fact2) < 1.0e-13);
        }
    }
}

TEST_CASE("Irreducible two-center and end-to-end IBZ SCF match full BZ/full grid",
          "[symmetry][end_to_end]") {
    scf::SCFDriver driver;

    SECTION("Irreducible two-center vs direct on Si diamond and Co hcp") {
        for (const auto& st : {make_si_diamond(), make_co_hcp()}) {
            core::SCFConfig cfg;
            cfg.enable_symmetry = true;
            species::BasisGenOptions bopt;
            bopt.tier = species::BasisTier::SZ;
            species::AllElectronSpeciesGenerator sp_gen(bopt);
            const int z = st.atomic_numbers[0];
            const auto sp = sp_gen.generate_species(st.species_labels[0], z, cfg);
            const std::vector<core::SpeciesData> species{sp};
            const auto basis = sp_gen.build_basis(st, species);
            const auto sg = symmetry::extract_space_group(st, cfg);
            const auto pat = symmetry::build_symmetry_closed_pattern(st, basis, sg);
            const symmetry::NativeSymmetryEngine eng(st, basis, pat, sg, cfg);
            const integrals::TwoCenterEngine tc(species);

            std::size_t n_irred = 0, n_tot = 0;
            const auto tc_ir =
                eng.evaluate_irreducible_two_center(tc, st, basis, pat, &n_irred, &n_tot);
            const auto tc_ref = tc.evaluate_with_derivatives(st, basis, pat);
            REQUIRE(n_irred < n_tot);
            REQUIRE(max_abs_diff(tc_ir.overlap, tc_ref.overlap) < 1.0e-12);
            REQUIRE(max_abs_diff(tc_ir.kinetic, tc_ref.kinetic) < 1.0e-12);
            double max_ds = 0.0, max_dt = 0.0;
            for (std::size_t e = 0; e < static_cast<std::size_t>(pat.nnz); ++e) {
                for (int d = 0; d < 3; ++d) {
                    max_ds =
                        std::max(max_ds, std::abs(tc_ir.d_overlap[e][d] - tc_ref.d_overlap[e][d]));
                    max_dt =
                        std::max(max_dt, std::abs(tc_ir.d_kinetic[e][d] - tc_ref.d_kinetic[e][d]));
                }
            }
            REQUIRE(max_ds < 1.0e-11);
            REQUIRE(max_dt < 1.0e-11);

            // S-6: the values-only passes give the same S and T, without derivative arrays.
            const auto ir_vals =
                eng.evaluate_irreducible_two_center(tc, st, basis, pat, nullptr, nullptr, false);
            const auto ref_vals = tc.evaluate_matrices(st, basis, pat, false);
            REQUIRE(ir_vals.d_overlap.empty());
            REQUIRE(ref_vals.d_kinetic.empty());
            REQUIRE(ir_vals.overlap == tc_ir.overlap);
            REQUIRE(ir_vals.kinetic == tc_ir.kinetic);
            REQUIRE(ref_vals.overlap == tc_ref.overlap);
            REQUIRE(ref_vals.kinetic == tc_ref.kinetic);
        }
    }

    SECTION("Full-BZ vs IBZ SCF on H2O C2v, Si diamond 2x2x2, and MgO 2x2x2") {
        auto check_full_vs_sym = [&](const core::Structure& st, std::array<int, 3> kmesh) {
            core::SCFConfig cfg_full;
            cfg_full.xc_functional = core::XCFunctional::GgaPbe;
            cfg_full.grid_tier = core::GridTier::Intermediate;
            cfg_full.l_hartree = 6;
            cfg_full.ewald_lmax = 6;
            cfg_full.dm_tol = 1.0e-7;
            cfg_full.h_tol = 1.0e-7;
            cfg_full.enable_symmetry = false;

            core::SCFConfig cfg_sym = cfg_full;
            cfg_sym.enable_symmetry = true;

            scf::SCFRunOptions opts;
            opts.kmesh = kmesh;
            opts.e_tol_ha = 1.0e-8;
            opts.basis_options.tier = species::BasisTier::SZ;
            opts.compute_forces_stress = true;

            const auto res_full = driver.run(st, cfg_full, opts);
            const auto res_sym = driver.run(st, cfg_sym, opts);
            REQUIRE(res_full.state.outcome == core::SCFOutcome::Converged);
            REQUIRE(res_sym.state.outcome == core::SCFOutcome::Converged);
            REQUIRE(res_sym.kgrid.k_frac.size() <= res_full.kgrid.k_frac.size());

            REQUIRE(res_sym.observables.final_post_scf_free_e ==
                    Catch::Approx(res_full.observables.final_post_scf_free_e).margin(1.0e-8));
            for (int ia = 0; ia < st.n_atoms(); ++ia) {
                for (int d = 0; d < 3; ++d) {
                    REQUIRE(
                        res_sym.observables.forces[static_cast<std::size_t>(ia)][d] ==
                        Catch::Approx(res_full.observables.forces[static_cast<std::size_t>(ia)][d])
                            .margin(1.0e-7));
                }
            }
            for (std::size_t k = 0; k < 9; ++k) {
                REQUIRE(res_sym.observables.stress[k] ==
                        Catch::Approx(res_full.observables.stress[k]).margin(1.0e-7));
            }

            // Verify [H, U_S] == 0 via P_sym(H) == H
            const auto sg = symmetry::extract_space_group(st, cfg_sym);
            const symmetry::NativeSymmetryEngine eng(st, res_sym.basis, res_sym.pattern, sg,
                                                     cfg_sym);
            const auto h_proj = eng.project_matrix(res_sym.h_out, cfg_sym.nspin);
            REQUIRE(max_abs_diff(res_sym.h_out, h_proj) < 1.0e-12);
        };

        check_full_vs_sym(make_h2o_c2v(), {1, 1, 1});
        check_full_vs_sym(make_si_diamond(), {2, 2, 2});
        check_full_vs_sym(make_mgo_rocksalt(), {2, 2, 2});
    }

    SECTION("AFM BCC nspin=2 Type-IV and Co hcp FM nspin=2 full-BZ vs IBZ") {
        // AFM BCC Fe
        {
            const auto afm = make_afm_bcc();
            core::SCFConfig cfg_full;
            cfg_full.nspin = 2;
            cfg_full.xc_functional = core::XCFunctional::GgaPbe;
            cfg_full.grid_tier = core::GridTier::Intermediate;
            cfg_full.l_hartree = 6;
            cfg_full.dm_tol = 1.0e-6;
            cfg_full.h_tol = 1.0e-6;
            cfg_full.enable_symmetry = false;
            core::SCFConfig cfg_sym = cfg_full;
            cfg_sym.enable_symmetry = true;

            scf::SCFRunOptions opts;
            opts.kmesh = {2, 2, 2};
            opts.e_tol_ha = 1.0e-7;
            opts.basis_options.tier = species::BasisTier::SZ;
            opts.compute_forces_stress = true;

            const auto res_full = driver.run(afm, cfg_full, opts);
            const auto res_sym = driver.run(afm, cfg_sym, opts);
            REQUIRE(res_full.state.outcome == core::SCFOutcome::Converged);
            REQUIRE(res_sym.state.outcome == core::SCFOutcome::Converged);
            REQUIRE(res_sym.observables.final_post_scf_free_e ==
                    Catch::Approx(res_full.observables.final_post_scf_free_e).margin(1.0e-7));
            REQUIRE(res_sym.observables.magnetic_moments[0][2] ==
                    Catch::Approx(-res_sym.observables.magnetic_moments[1][2]).margin(1.0e-9));
        }

        // Co hcp FM (hexagonal rotation rotates Oh Lebedev points -> quadrature-tier tolerance)
        {
            auto co = make_co_hcp();
            co.initial_moments = {{0.0, 0.0, 1.7}, {0.0, 0.0, 1.7}};
            core::SCFConfig cfg_full;
            cfg_full.nspin = 2;
            cfg_full.xc_functional = core::XCFunctional::GgaPbe;
            cfg_full.grid_tier = core::GridTier::Tight;
            cfg_full.l_hartree = 6;
            cfg_full.dm_tol = 1.0e-6;
            cfg_full.h_tol = 1.0e-6;
            cfg_full.enable_symmetry = false;
            core::SCFConfig cfg_sym = cfg_full;
            cfg_sym.enable_symmetry = true;

            scf::SCFRunOptions opts;
            opts.kmesh = {2, 2, 2};
            opts.e_tol_ha = 1.0e-7;
            opts.basis_options.tier = species::BasisTier::SZ;
            opts.compute_forces_stress = true;

            const auto res_full = driver.run(co, cfg_full, opts);
            const auto res_sym = driver.run(co, cfg_sym, opts);
            REQUIRE(res_full.state.outcome == core::SCFOutcome::Converged);
            REQUIRE(res_sym.state.outcome == core::SCFOutcome::Converged);
            REQUIRE(res_sym.observables.final_post_scf_free_e ==
                    Catch::Approx(res_full.observables.final_post_scf_free_e).margin(2.0e-5));
            REQUIRE(res_sym.observables.forces[0][2] == Catch::Approx(0.0).margin(1.0e-7));
            REQUIRE(res_sym.observables.forces[1][2] == Catch::Approx(0.0).margin(1.0e-7));
        }
    }

    SECTION("Rigid SO(3) rotation and atom permutation invariance on H2O") {
        const auto h2o = make_h2o_c2v();
        // Arbitrary orthogonal rotation matrix R in SO(3)
        const double th = 0.37;
        const double ph = 0.51;
        const double c1 = std::cos(th), s1 = std::sin(th);
        const double c2 = std::cos(ph), s2 = std::sin(ph);
        // R = R_z(ph) * R_x(th), row-major
        const std::array<double, 9> rmat = {
            c2, -s2 * c1, s2 * s1, s2, c2 * c1, -c2 * s1, 0.0, s1, c1,
        };
        auto rot_vec = [&](const std::array<double, 3>& v) -> std::array<double, 3> {
            return {
                rmat[0] * v[0] + rmat[1] * v[1] + rmat[2] * v[2],
                rmat[3] * v[0] + rmat[4] * v[1] + rmat[5] * v[2],
                rmat[6] * v[0] + rmat[7] * v[1] + rmat[8] * v[2],
            };
        };

        core::Structure h2o_rot = h2o;
        // Permute H1 and H2 (indices 1 <-> 2) and rotate positions
        h2o_rot.positions = {
            rot_vec(h2o.positions[2]),
            rot_vec(h2o.positions[0]),
            rot_vec(h2o.positions[1]),
        };
        h2o_rot.species_indices = {1, 0, 1};
        h2o_rot.atomic_numbers = {1, 8, 1};

        core::SCFConfig cfg;
        cfg.xc_functional = core::XCFunctional::GgaPbe;
        cfg.grid_tier = core::GridTier::Tight;
        cfg.l_hartree = 6;
        cfg.dm_tol = 1.0e-7;
        cfg.h_tol = 1.0e-7;
        cfg.enable_symmetry = true;

        scf::SCFRunOptions opts;
        opts.e_tol_ha = 1.0e-8;
        opts.basis_options.tier = species::BasisTier::SZ;
        opts.compute_forces_stress = true;

        const auto res0 = driver.run(h2o, cfg, opts);
        const auto res1 = driver.run(h2o_rot, cfg, opts);
        REQUIRE(res0.state.outcome == core::SCFOutcome::Converged);
        REQUIRE(res1.state.outcome == core::SCFOutcome::Converged);
        REQUIRE(res0.observables.forces_stress_computed); // S-2
        REQUIRE(res1.observables.final_post_scf_free_e ==
                Catch::Approx(res0.observables.final_post_scf_free_e).margin(5.0e-6));

        const std::array<int, 3> perm{2, 0, 1};
        for (int ia = 0; ia < 3; ++ia) {
            const auto f_rot = rot_vec(res0.observables.forces[static_cast<std::size_t>(perm[ia])]);
            for (int d = 0; d < 3; ++d) {
                REQUIRE(res1.observables.forces[static_cast<std::size_t>(ia)][d] ==
                        Catch::Approx(f_rot[d]).margin(5.0e-5));
            }
        }
    }
}

TEST_CASE("Moment symmetrization uses C_S^T for atoms permuted by 3-fold axes (R-P2)",
          "[symmetry][spacegroup]") {
    // C3 about z permuting a triangle of atoms 0 -> 1 -> 2 -> 0 (op s maps I to atom_map[s, I]).
    symmetry::SpaceGroupData sg;
    sg.n_ops = 3;
    sg.time_reversals = {false, false, false};
    const double c = std::cos(2.0 * core::kPi / 3.0);
    const double sn = std::sin(2.0 * core::kPi / 3.0);
    const std::array<double, 9> c3 = {c, -sn, 0.0, sn, c, 0.0, 0.0, 0.0, 1.0}; // row-major
    std::array<double, 9> c3sq{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                c3sq[i * 3 + j] += c3[i * 3 + k] * c3[k * 3 + j];
            }
        }
    }
    sg.rotations_cart = {{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, c3, c3sq};
    sg.atom_map = {0, 1, 2, 1, 2, 0, 2, 0, 1};
    auto rot = [](const std::array<double, 9>& r, const std::array<double, 3>& v) {
        return std::array<double, 3>{r[0] * v[0] + r[1] * v[1] + r[2] * v[2],
                                     r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
                                     r[6] * v[0] + r[7] * v[1] + r[8] * v[2]};
    };
    // A C3-invariant non-collinear (120 degree) configuration is left unchanged; the old C_S
    // product cancelled the in-plane components.
    const std::array<double, 3> m0 = {1.0, 0.2, 0.5};
    const std::vector<std::array<double, 3>> m_ref = {m0, rot(c3, m0), rot(c3sq, m0)};
    auto m = m_ref;
    symmetry::symmetrize_atomic_moments(sg, 8, m);
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t a = 0; a < 3; ++a) {
            REQUIRE(m[i][a] == Catch::Approx(m_ref[i][a]).margin(1.0e-14));
        }
    }
    // Collinear: m_z averaged over the orbit.
    std::vector<std::array<double, 3>> mz = {{0.0, 0.0, 1.0}, {0.0, 0.0, 2.0}, {0.0, 0.0, 3.0}};
    symmetry::symmetrize_atomic_moments(sg, 2, mz);
    for (const auto& v : mz) {
        REQUIRE(v[2] == Catch::Approx(2.0).margin(1.0e-14));
    }
}
