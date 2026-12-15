#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/integrals/neighbor_list.hpp"
#include "siesta_kokkos/integrals/two_center.hpp"
#include "siesta_kokkos/scf/controller.hpp"
#include "siesta_kokkos/scf/descriptors.hpp"
#include "siesta_kokkos/scf/driver.hpp"
#include "siesta_kokkos/scf/eigensolver.hpp"
#include "siesta_kokkos/scf/mixer.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace siesta_kokkos::core;
using namespace siesta_kokkos::integrals;
using namespace siesta_kokkos::scf;
using namespace siesta_kokkos::species;

static_assert(EigenSolver<LapackEigenSolver>);
static_assert(SCFMixer<KrylovSCFMixer>);

namespace {

Structure make_h2o_mol() {
    Structure st;
    st.pbc = {false, false, false};
    st.cell = {35.0, 0.0, 0.0, 0.0, 35.0, 0.0, 0.0, 0.0, 35.0};
    st.positions = {
        {0.0, 0.0, 0.2216648744},
        {0.0, 1.4309006215, -0.8866594976},
        {0.0, -1.4309006215, -0.8866594976},
    };
    st.species_indices = {0, 1, 1};
    st.atomic_numbers = {8, 1, 1};
    st.species_labels = {"O", "H"};
    return st;
}

Structure make_si_crystal() {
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

TEST_CASE("SCF descriptors, deterministic 1x1 SVD, and adaptive controller guards",
          "[scf][descriptors][mixer][controller]") {
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;

    const Structure si = make_si_crystal();
    const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
    const BasisData b_si = gen.build_basis(si, {sp_si});
    const double vac_si = estimate_vacuum_fraction(si);
    REQUIRE(vac_si == Catch::Approx(0.0).margin(1.0e-12));

    const auto rec_si = recommend_scf_defaults(si, b_si, cfg);
    REQUIRE(rec_si.w_base >= 0.020);
    REQUIRE(rec_si.w_base <= 0.250);
    REQUIRE(rec_si.n_hist >= 4);
    REQUIRE(rec_si.n_hist <= 12);
    REQUIRE_FALSE(rec_si.descriptors.is_slab_or_molecule);

    const Structure h2o = make_h2o_mol();
    const SpeciesData sp_o = gen.generate_species("O", 8, cfg);
    const SpeciesData sp_h = gen.generate_species("H", 1, cfg);
    const BasisData b_h2o = gen.build_basis(h2o, {sp_o, sp_h});
    REQUIRE(estimate_vacuum_fraction(h2o) > 0.5);
    const auto rec_h2o = recommend_scf_defaults(h2o, b_h2o, cfg);
    REQUIRE(rec_h2o.descriptors.is_slab_or_molecule);
    REQUIRE(rec_h2o.tikhonov_reg == Catch::Approx(1.5e-3));

    // Deterministic 1x1 SVD contract
    const auto svd_zero = deterministic_svd_pinv(1, {0.0});
    REQUIRE(svd_zero.info == 0);
    REQUIRE(svd_zero.rank == 0);
    REQUIRE(svd_zero.inv[0] == 0.0);

    const auto svd_val = deterministic_svd_pinv(1, {4.0});
    REQUIRE(svd_val.info == 0);
    REQUIRE(svd_val.rank == 1);
    REQUIRE(svd_val.inv[0] == Catch::Approx(0.25).margin(1.0e-14));

    const auto svd_2 = deterministic_svd_pinv(2, {2.0, 0.0, 0.0, 5.0});
    REQUIRE(svd_2.info == 0);
    REQUIRE(svd_2.rank == 2);
    REQUIRE(svd_2.inv[0] == Catch::Approx(0.5).margin(1.0e-13));
    REQUIRE(svd_2.inv[3] == Catch::Approx(0.2).margin(1.0e-13));

    // Adaptive controller: iteration-1 guard, annealing temperature guard, 3-spike quarantine, NaN
    cfg.dm_tol = 1.0e-5;
    cfg.h_tol = 1.0e-5;
    cfg.electronic_temperature_k = 300.0;
    AdaptiveControllerState st0;
    st0.iteration = 0;
    st0.w_base = 0.2;
    st0.w_cur = 0.2;
    st0.active_temperature_k = 300.0;
    const auto dec1 = update_adaptive_state(st0, cfg, 1.0e-9, 1.0e-9, 1.0e-12);
    REQUIRE_FALSE(dec1.converged); // Iteration-1 guard!

    AdaptiveControllerState st_ann = dec1.next_state;
    st_ann.active_temperature_k = 1000.0;
    const auto dec_ann = update_adaptive_state(st_ann, cfg, 1.0e-9, 1.0e-9, 1.0e-12);
    REQUIRE_FALSE(dec_ann.converged); // Mismatched temperature guard!

    AdaptiveControllerState st_spike;
    st_spike.iteration = 5;
    st_spike.w_base = 0.2;
    st_spike.w_cur = 0.2;
    st_spike.prev_d_max = 0.01;
    st_spike.prev_h_max = 0.01;
    st_spike.streak_bad = 2;
    const auto dec_sp = update_adaptive_state(st_spike, cfg, 0.05, 0.05, 1.0e-3);
    REQUIRE(dec_sp.quarantine_history);
    REQUIRE(dec_sp.next_state.w_cur < 0.2);

    const auto dec_nan =
        update_adaptive_state(st0, cfg, std::numeric_limits<double>::quiet_NaN(), 1.0e-3, 1.0e-3);
    REQUIRE(dec_nan.outcome == SCFOutcome::NumericalBreakdown);
}

TEST_CASE("LapackEigenSolver trace identities and complex vs real Bloch solve",
          "[scf][eigensolver]") {
    const Structure si = make_si_crystal();
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
    const BasisData basis = gen.build_basis(si, {sp_si});
    const SparsePattern pat = build_neighbor_pattern(si, basis);
    TwoCenterEngine tc({sp_si});
    const auto st_res = tc.evaluate(si, basis, pat, cfg);

    KPointGrid kg;
    kg.k_frac = {{0.0, 0.0, 0.0}, {0.17, 0.29, 0.41}};
    kg.weights = {0.5, 0.5};

    LapackEigenSolver eig;
    eig.prepare(si, basis, pat, st_res.overlap, kg);
    REQUIRE(eig.prepared_overlaps()[0].is_real_k);
    REQUIRE_FALSE(eig.prepared_overlaps()[1].is_real_k);

    const auto sol = eig.solve(st_res.kinetic, 1, 28.0, 300.0);
    double tr_ds = 0.0;
    double tr_dh = 0.0;
    double tr_es = 0.0;
    for (std::int64_t i = 0; i < pat.nnz; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        tr_ds += sol.dm_sparse[iu] * st_res.overlap[iu];
        tr_dh += sol.dm_sparse[iu] * st_res.kinetic[iu];
        tr_es += sol.edm_sparse[iu] * st_res.overlap[iu];
    }
    REQUIRE(tr_ds == Catch::Approx(28.0).margin(1.0e-11));
    REQUIRE(tr_dh == Catch::Approx(sol.band_energy_ha).margin(1.0e-11));
    REQUIRE(tr_es == Catch::Approx(sol.band_energy_ha).margin(1.0e-11));
}

TEST_CASE("Eigenvalues-only solve equals solve() eigenvalues (S-5)", "[scf][eigensolver][device]") {
    // Real (Gamma, zone boundary) and complex k; nspin 1, 2, 4 (non-collinear); frozen core. The
    // full solve() is the oracle; the eigenvalues-only drivers (jobz = 'N') agree to rounding.
    const Structure si = make_si_crystal();
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
    BasisData basis = gen.build_basis(si, {sp_si});
    const SparsePattern pat = build_neighbor_pattern(si, basis);
    TwoCenterEngine tc({sp_si});
    const auto st_res = tc.evaluate(si, basis, pat, cfg);
    const auto nnz = static_cast<std::size_t>(pat.nnz);

    KPointGrid kg;
    kg.k_frac = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.5}, {0.17, 0.29, 0.41}, {0.25, -0.1, 0.33}};
    kg.weights.assign(kg.k_frac.size(), 0.25);

    // H = T + 0.3 S per collinear channel (spin down shifted); non-collinear: uu = dd, a real
    // up-down coupling 0.05 S, zero imaginary parts.
    std::vector<double> h1 = st_res.kinetic;
    for (std::size_t i = 0; i < nnz; ++i) {
        h1[i] += 0.3 * st_res.overlap[i];
    }
    std::vector<double> h2 = h1;
    for (std::size_t i = 0; i < nnz; ++i) {
        h2.push_back(h1[i] + 0.02 * st_res.overlap[i]);
    }
    std::vector<double> h4(6 * nnz, 0.0);
    for (std::size_t i = 0; i < nnz; ++i) {
        h4[i] = h1[i];
        h4[nnz + i] = h1[i] + 0.01 * st_res.overlap[i];
        h4[2 * nnz + i] = 0.05 * st_res.overlap[i];
    }

    const auto check = [&](const BasisData& b, const std::vector<double>& h, int nspin,
                           double n_el) {
        LapackEigenSolver eig;
        eig.prepare(si, b, pat, st_res.overlap, kg);
        const auto full = eig.solve(h, nspin, n_el, 300.0).eigenvalues;
        const auto vals = eig.eigenvalues(h, nspin);
        REQUIRE(vals.size() == full.size());
        double max_diff = 0.0;
        for (std::size_t i = 0; i < vals.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(vals[i] - full[i]));
        }
        REQUIRE(max_diff <= 1.0e-10);

        // CUDA builds: the cuSOLVER eigenvalues-only path (CUSOLVER_EIG_MODE_NOVECTOR) and the
        // device solve() against the host oracle. Without cuSOLVER the device request runs LAPACK.
        LapackEigenSolver dev;
        dev.set_backend(EigenBackend::Device);
        dev.prepare(si, b, pat, st_res.overlap, kg);
        REQUIRE(dev.uses_device_eigen(1) == query_backend_info().has_cusolver);
        const auto dev_vals = dev.eigenvalues(h, nspin);
        const auto dev_full = dev.solve(h, nspin, n_el, 300.0).eigenvalues;
        REQUIRE(dev_vals.size() == full.size());
        REQUIRE(dev_full.size() == full.size());
        double max_dev = 0.0;
        for (std::size_t i = 0; i < full.size(); ++i) {
            max_dev = std::max(
                {max_dev, std::abs(dev_vals[i] - full[i]), std::abs(dev_full[i] - full[i])});
        }
        REQUIRE(max_dev <= 1.0e-10);
    };
    check(basis, h1, 1, 28.0);
    check(basis, h2, 2, 28.0);
    check(basis, h4, 4, 28.0);

    basis.is_frozen_orb = basis.is_core_orb;
    REQUIRE(std::count(basis.is_frozen_orb.begin(), basis.is_frozen_orb.end(), 1) > 0);
    check(basis, h1, 1, 28.0);
    check(basis, h2, 2, 28.0);
    check(basis, h4, 4, 28.0);
}

TEST_CASE("Lowdin overlap fallback equals the Cholesky path (S-5)", "[scf][eigensolver][device]") {
    // The Lowdin S^{-1/2} factor runs only when Cholesky fails, which no realistic overlap
    // reaches; forced here. Both are exact reductions of H C = S C e: eigenvalues, density and
    // energy-density matrices and the band energy agree with the Cholesky oracle, for solve() and
    // the eigenvalues-only path, real and complex k, nspin 1, 2, 4, host and device backends.
    const Structure si = make_si_crystal();
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
    const BasisData basis = gen.build_basis(si, {sp_si});
    const SparsePattern pat = build_neighbor_pattern(si, basis);
    TwoCenterEngine tc({sp_si});
    const auto st_res = tc.evaluate(si, basis, pat, cfg);
    const auto nnz = static_cast<std::size_t>(pat.nnz);

    KPointGrid kg;
    kg.k_frac = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.5}, {0.17, 0.29, 0.41}, {0.25, -0.1, 0.33}};
    kg.weights.assign(kg.k_frac.size(), 0.25);

    std::vector<double> h1 = st_res.kinetic;
    for (std::size_t i = 0; i < nnz; ++i) {
        h1[i] += 0.3 * st_res.overlap[i];
    }
    std::vector<double> h2 = h1;
    for (std::size_t i = 0; i < nnz; ++i) {
        h2.push_back(h1[i] + 0.02 * st_res.overlap[i]);
    }
    std::vector<double> h4(6 * nnz, 0.0);
    for (std::size_t i = 0; i < nnz; ++i) {
        h4[i] = h1[i];
        h4[nnz + i] = h1[i] + 0.01 * st_res.overlap[i];
        h4[2 * nnz + i] = 0.05 * st_res.overlap[i];
    }

    const auto max_abs_diff = [](const std::vector<double>& a, const std::vector<double>& b) {
        REQUIRE(a.size() == b.size());
        double d = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            d = std::max(d, std::abs(a[i] - b[i]));
        }
        return d;
    };

    LapackEigenSolver chol;
    chol.set_backend(EigenBackend::Host);
    chol.prepare(si, basis, pat, st_res.overlap, kg);
    REQUIRE(chol.n_lowdin_fallbacks() == 0);

    for (const auto backend : {EigenBackend::Host, EigenBackend::Device}) {
        LapackEigenSolver low;
        low.set_backend(backend);
        low.set_force_lowdin(true);
        low.prepare(si, basis, pat, st_res.overlap, kg);
        REQUIRE(low.n_lowdin_fallbacks() == static_cast<int>(kg.k_frac.size()));
        REQUIRE_FALSE(low.prepared_overlaps()[2].use_cholesky);
        // lambda_min / lambda_max of S(k), against the Cholesky rcond estimate (same order).
        REQUIRE(low.min_overlap_rcond() > 0.0);
        REQUIRE(low.min_overlap_rcond() < 1.0);

        for (const auto& [h, nspin] : {std::pair{h1, 1}, std::pair{h2, 2}, std::pair{h4, 4}}) {
            const auto ref = chol.solve(h, nspin, 28.0, 300.0);
            const auto sol = low.solve(h, nspin, 28.0, 300.0);
            REQUIRE(max_abs_diff(sol.eigenvalues, ref.eigenvalues) <= 1.0e-10);
            REQUIRE(max_abs_diff(low.eigenvalues(h, nspin), ref.eigenvalues) <= 1.0e-10);
            REQUIRE(max_abs_diff(sol.dm_sparse, ref.dm_sparse) <= 1.0e-9);
            REQUIRE(max_abs_diff(sol.edm_sparse, ref.edm_sparse) <= 1.0e-9);
            REQUIRE(sol.band_energy_ha == Catch::Approx(ref.band_energy_ha).margin(1.0e-10));
            REQUIRE(sol.fermi_energy_ha == Catch::Approx(ref.fermi_energy_ha).margin(1.0e-9));
            REQUIRE(max_abs_diff(sol.mulliken_charges, ref.mulliken_charges) <= 1.0e-9);
        }
    }
}

TEST_CASE("Parallel overlap preparation and per-chunk prepare_kpoints are bitwise equal (T-3, "
          "T-4, T-5)",
          "[scf][eigensolver]") {
    // prepare() over four k-points factors them in parallel (single-threaded LAPACK at this size);
    // prepare_kpoints() with one k-point at a time runs sequentially on the stored system. Both
    // must give the same factors bit for bit: Cholesky, Lowdin and frozen core.
    const Structure si = make_si_crystal();
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::SZ});
    const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
    BasisData basis = gen.build_basis(si, {sp_si});
    const SparsePattern pat = build_neighbor_pattern(si, basis);
    TwoCenterEngine tc({sp_si});
    const auto st_res = tc.evaluate(si, basis, pat, cfg);

    KPointGrid kg;
    kg.k_frac = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.5}, {0.17, 0.29, 0.41}, {0.25, -0.1, 0.33}};
    kg.weights.assign(kg.k_frac.size(), 0.25);

    LapackEigenSolver unprepared;
    REQUIRE_THROWS_AS(unprepared.prepare_kpoints(kg), std::logic_error);

    const auto same = [](const PreparedKOverlap& a, const PreparedKOverlap& b) {
        return a.k_frac == b.k_frac && a.weight == b.weight && a.is_real_k == b.is_real_k &&
               a.use_cholesky == b.use_cholesky && a.s_rcond == b.s_rcond &&
               a.chol_real == b.chol_real && a.lowdin_real == b.lowdin_real &&
               a.chol_cplx == b.chol_cplx && a.lowdin_cplx == b.lowdin_cplx &&
               a.fc_sinv_real == b.fc_sinv_real && a.fc_z_real == b.fc_z_real &&
               a.fc_sinv_cplx == b.fc_sinv_cplx && a.fc_z_cplx == b.fc_z_cplx;
    };
    const auto check = [&](const BasisData& b, bool lowdin) {
        LapackEigenSolver all;
        all.set_force_lowdin(lowdin);
        all.prepare(si, b, pat, st_res.overlap, kg);
        LapackEigenSolver one;
        one.set_force_lowdin(lowdin);
        KPointGrid k0;
        k0.k_frac = {kg.k_frac[0]};
        k0.weights = {kg.weights[0]};
        one.prepare(si, b, pat, st_res.overlap, k0);
        for (std::size_t ik = 0; ik < kg.k_frac.size(); ++ik) {
            KPointGrid k1;
            k1.k_frac = {kg.k_frac[ik]};
            k1.weights = {kg.weights[ik]};
            one.prepare_kpoints(k1);
            REQUIRE(one.prepared_overlaps().size() == 1);
            REQUIRE(same(one.prepared_overlaps()[0], all.prepared_overlaps()[ik]));
        }
        return all.solve_dimension(1);
    };
    REQUIRE(check(basis, false) == basis.n_orb);
    REQUIRE(check(basis, true) == basis.n_orb);

    // Frozen core: factors equal, and the solves are dispatched on the valence dimension (T-5).
    basis.is_frozen_orb = basis.is_core_orb;
    const auto n_core = std::count(basis.is_frozen_orb.begin(), basis.is_frozen_orb.end(), 1);
    REQUIRE(n_core > 0);
    REQUIRE(check(basis, false) == basis.n_orb - static_cast<int>(n_core));
    LapackEigenSolver nc;
    nc.prepare(si, basis, pat, st_res.overlap, kg);
    REQUIRE(nc.solve_dimension(4) == 2 * (basis.n_orb - static_cast<int>(n_core)));
}

TEST_CASE("Band-stage routes: k-parallel host factor and device generalized solve equal the base",
          "[scf][eigensolver][device]") {
    // Si-16 DZP (288 orbitals: threaded LAPACK, so set_parallel_k changes the schedule) at real
    // and complex k. set_parallel_k factors and reduces the k-points concurrently (one LAPACK
    // thread each; with device solves in host worker threads); set_device_factor keeps S(k) dense
    // and solves with cuSOLVER sygvd/hegvd (CUDA builds; ignored elsewhere).
    const double a = 10.2625;
    Structure si;
    si.pbc = {true, true, true};
    si.cell = {2.0 * a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a};
    const double frac[8][3] = {{0, 0, 0},       {0, .5, .5},     {.5, 0, .5},     {.5, .5, 0},
                               {.25, .25, .25}, {.25, .75, .75}, {.75, .25, .75}, {.75, .75, .25}};
    for (int c = 0; c < 2; ++c) {
        for (const auto& f : frac) {
            si.positions.push_back({(f[0] + c) * a, f[1] * a, f[2] * a});
            si.species_indices.push_back(0);
            si.atomic_numbers.push_back(14);
        }
    }
    si.species_labels = {"Si"};
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    AllElectronSpeciesGenerator gen(BasisGenOptions{BasisTier::DZP});
    const SpeciesData sp_si = gen.generate_species("Si", 14, cfg);
    const BasisData basis = gen.build_basis(si, {sp_si});
    REQUIRE(basis.n_orb >= 256);
    const SparsePattern pat = build_neighbor_pattern(si, basis);
    TwoCenterEngine tc({sp_si});
    const auto st_res = tc.evaluate(si, basis, pat, cfg);
    const auto nnz = static_cast<std::size_t>(pat.nnz);
    std::vector<double> h1 = st_res.kinetic;
    for (std::size_t i = 0; i < nnz; ++i) {
        h1[i] += 0.3 * st_res.overlap[i];
    }
    std::vector<double> h2 = h1;
    for (std::size_t i = 0; i < nnz; ++i) {
        h2.push_back(h1[i] + 0.02 * st_res.overlap[i]);
    }
    KPointGrid kg;
    kg.k_frac = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.17, 0.29, 0.41}, {0.25, -0.1, 0.33}};
    kg.weights.assign(kg.k_frac.size(), 0.25);
    const double n_el = 16.0 * 14.0;

    // Process-wide default route: "both" (k-parallel host work, device generalized solve where
    // the dense problems go to the GPU); "base" restores the plain host Cholesky path.
    REQUIRE(default_eigen_route() == EigenRoute::Both);
    {
        const LapackEigenSolver def;
        REQUIRE((def.parallel_k() && def.device_factor()));
    }
    REQUIRE(parse_eigen_route("cpu") == EigenRoute::Cpu);
    REQUIRE(std::string(eigen_route_name(parse_eigen_route("gpu"))) == "gpu");
    REQUIRE_THROWS_AS(parse_eigen_route("fast"), std::invalid_argument);
    set_default_eigen_route(EigenRoute::Base);
    {
        const LapackEigenSolver plain;
        REQUIRE((!plain.parallel_k() && !plain.device_factor()));
    }
    set_default_eigen_route(EigenRoute::Cpu);
    {
        const LapackEigenSolver cpu;
        REQUIRE((cpu.parallel_k() && !cpu.device_factor()));
    }
    set_default_eigen_route(EigenRoute::Both);

    const auto max_diff = [](const std::vector<double>& x, const std::vector<double>& y) {
        REQUIRE(x.size() == y.size());
        double d = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            d = std::max(d, std::abs(x[i] - y[i]));
        }
        return d;
    };
    std::vector<double> h4(6 * nnz, 0.0); // non-collinear: uu, dd, real up-down coupling
    for (std::size_t i = 0; i < nnz; ++i) {
        h4[i] = h1[i];
        h4[nnz + i] = h1[i] + 0.01 * st_res.overlap[i];
        h4[2 * nnz + i] = 0.05 * st_res.overlap[i];
    }
    for (const auto* h : {&h1, &h2, &h4}) {
        const int nspin = h == &h1 ? 1 : (h == &h2 ? 2 : 4);
        LapackEigenSolver base;
        base.set_backend(EigenBackend::Host);
        base.set_parallel_k(false);
        base.set_device_factor(false);
        base.prepare(si, basis, pat, st_res.overlap, kg);
        const auto ev0 = base.eigenvalues(*h, nspin);
        const auto sol0 = base.solve(*h, nspin, n_el, 300.0);
        const std::vector<std::pair<bool, bool>> variants = {
            {true, false}, {false, true}, {true, true}};
        for (const auto& [par, dev] : variants) {
            LapackEigenSolver v;
            v.set_backend(dev ? EigenBackend::Device : EigenBackend::Host);
            v.set_parallel_k(par);
            v.set_device_factor(dev);
            v.prepare(si, basis, pat, st_res.overlap, kg);
            REQUIRE(v.prepared_overlaps()[2].device_factor ==
                    (dev && query_backend_info().has_cusolver));
            // The device-factor preparation still estimates the conditioning on the host.
            REQUIRE(v.min_overlap_rcond() == Catch::Approx(base.min_overlap_rcond()).epsilon(1e-6));
            REQUIRE(max_diff(v.eigenvalues(*h, nspin), ev0) <= 1.0e-9);
            const auto sol = v.solve(*h, nspin, n_el, 300.0);
            REQUIRE(max_diff(sol.eigenvalues, sol0.eigenvalues) <= 1.0e-9);
            REQUIRE(max_diff(sol.dm_sparse, sol0.dm_sparse) <= 1.0e-8);
            REQUIRE(max_diff(sol.edm_sparse, sol0.edm_sparse) <= 1.0e-8);
            REQUIRE(std::abs(sol.fermi_energy_ha - sol0.fermi_energy_ha) <= 1.0e-9);
        }
    }
}

TEST_CASE("Energy-only SCF without derivatives or E is unchanged (S-6)", "[scf][driver]") {
    // Without forces the driver skips the two-centre derivatives and, with keep_edm off, the
    // energy-density matrix; the SCF trajectory must not change.
    const Structure si = make_si_crystal();
    SCFDriver driver;
    SCFRunOptions opts;
    opts.basis_options.tier = BasisTier::SZ;
    opts.kmesh = {2, 2, 2};
    opts.compute_forces_stress = false;
    SCFConfig cfg;
    cfg.grid_tier = GridTier::Light;
    cfg.max_scf_iter = 40;
    // Bitwise comparison: host backends. Device runs reproduce only to ~1e-11 Ha (reduction
    // order); the device path is compared within that in the GPU validation runs.
    cfg.hartree_backend = HartreeBackend::Host;
    cfg.grid_backend = GridBackend::Host;
    cfg.eigen_backend = EigenBackend::Host;
    for (const bool sym : {false, true}) {
        cfg.enable_symmetry = sym;
        opts.keep_edm = true;
        const auto ref = driver.run(si, cfg, opts);
        opts.keep_edm = false;
        const auto lean = driver.run(si, cfg, opts);
        REQUIRE(ref.state.outcome == SCFOutcome::Converged);
        REQUIRE(lean.state.outcome == SCFOutcome::Converged);
        REQUIRE(lean.state.iteration == ref.state.iteration);
        REQUIRE(lean.observables.final_post_scf_free_e == ref.observables.final_post_scf_free_e);
        REQUIRE(lean.eigenvalues_ha == ref.eigenvalues_ha);
        REQUIRE(lean.dm_out == ref.dm_out);
        REQUIRE(lean.observables.mulliken_charges == ref.observables.mulliken_charges);
        REQUIRE(ref.edm_out.size() == ref.dm_out.size());
        REQUIRE(lean.edm_out.empty());
        REQUIRE_FALSE(lean.observables.forces_stress_computed);
    }
}

TEST_CASE("End-to-end SCF convergence across mixers, spin polarization, and Atomic ZORA",
          "[scf][driver]") {
    const Structure h2o = make_h2o_mol();
    SCFDriver driver;
    SCFRunOptions opts;
    opts.basis_options.tier = BasisTier::SZ;
    opts.e_tol_ha = 1.0e-8;

    SCFConfig cfg;
    cfg.nspin = 1;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::NonRelativistic;
    cfg.grid_tier = GridTier::Intermediate;
    cfg.l_hartree = 6;
    cfg.electronic_temperature_k = 0.0;
    cfg.dm_tol = 1.0e-7;
    cfg.h_tol = 1.0e-7;
    cfg.w_base = 0.25;
    cfg.n_hist = 8;
    cfg.max_scf_iter = 60;

    std::vector<double> energies;
    for (MixerKind mk : {MixerKind::TikhonovPulay, MixerKind::Broyden, MixerKind::AdiisToPulay}) {
        cfg.mixer_kind = mk;
        cfg.mixing_mode = MixingMode::Hamiltonian;
        const auto res = driver.run(h2o, cfg, opts);
        REQUIRE(res.state.outcome == SCFOutcome::Converged);
        REQUIRE(res.observables.dm_out_recomputed);
        REQUIRE(std::abs(res.observables.harris_energy - res.observables.final_post_scf_free_e) <=
                1.0e-6);
        energies.push_back(res.observables.final_post_scf_free_e);
    }

    // Density-matrix mixing agreement
    cfg.mixer_kind = MixerKind::TikhonovPulay;
    cfg.mixing_mode = MixingMode::DensityMatrix;
    const auto res_dm = driver.run(h2o, cfg, opts);
    REQUIRE(res_dm.state.outcome == SCFOutcome::Converged);
    REQUIRE(res_dm.observables.dm_out_recomputed);
    energies.push_back(res_dm.observables.final_post_scf_free_e);

    for (double e : energies) {
        REQUIRE(std::abs(e - energies.front()) <= 1.0e-6);
    }

    // Atomic ZORA converges and stays lower in total energy than non-relativistic on H2O
    cfg.mixing_mode = MixingMode::Hamiltonian;
    cfg.relativistic_mode = RelativisticMode::AtomicZora;
    const auto res_zora = driver.run(h2o, cfg, opts);
    REQUIRE(res_zora.state.outcome == SCFOutcome::Converged);
    REQUIRE(res_zora.observables.final_post_scf_free_e < energies.front());

    // Collinear spin-polarized H atom with decoupled spin mixing
    Structure h_atom;
    h_atom.pbc = {false, false, false};
    h_atom.cell = {30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0};
    h_atom.positions = {{0.0, 0.0, 0.0}};
    h_atom.species_indices = {0};
    h_atom.atomic_numbers = {1};
    h_atom.species_labels = {"H"};
    h_atom.initial_moments = {{0.0, 0.0, 1.0}};

    SCFConfig cfg_spin = cfg;
    cfg_spin.nspin = 2;
    cfg_spin.relativistic_mode = RelativisticMode::NonRelativistic;
    cfg_spin.spin_mixing_mode = SpinMixingMode::Decoupled;
    cfg_spin.w_base = 0.20;
    const auto res_h = driver.run(h_atom, cfg_spin, opts);
    REQUIRE(res_h.state.outcome == SCFOutcome::Converged);
    REQUIRE(res_h.observables.dm_out_recomputed);
    REQUIRE(std::abs(res_h.state.total_magnetic_moment[2]) == Catch::Approx(1.0).margin(1.0e-4));
}

TEST_CASE("Empty spin channel switches to density-matrix mixing; d/f-block energy shift",
          "[scf][driver][defaults]") {
    // DZP H atom, fully spin-polarised: Hamiltonian mixing used to diverge (D-016). The driver must
    // switch to density-matrix mixing and reach the same energy as an explicit density-matrix run.
    Structure h_atom;
    h_atom.pbc = {false, false, false};
    h_atom.cell = {30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0};
    h_atom.positions = {{0.0, 0.0, 0.0}};
    h_atom.species_indices = {0};
    h_atom.atomic_numbers = {1};
    h_atom.species_labels = {"H"};
    h_atom.initial_moments = {{0.0, 0.0, 1.0}};

    SCFRunOptions opts;
    opts.basis_options.tier = BasisTier::DZP;
    opts.compute_forces_stress = false;
    SCFConfig cfg;
    cfg.nspin = 2;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.electronic_temperature_k = 0.0;
    cfg.max_scf_iter = 60;
    cfg.mixing_mode = MixingMode::Hamiltonian;

    SCFDriver driver;
    const auto res_auto = driver.run(h_atom, cfg, opts);
    REQUIRE(res_auto.state.outcome == SCFOutcome::Converged);
    REQUIRE(res_auto.mixing_mode_used == MixingMode::DensityMatrix);
    REQUIRE(res_auto.state.total_magnetic_moment[2] == Catch::Approx(1.0).margin(1.0e-6));
    REQUIRE(res_auto.observables.final_post_scf_free_e < -0.48);

    cfg.mixing_mode = MixingMode::DensityMatrix;
    const auto res_dm = driver.run(h_atom, cfg, opts);
    REQUIRE(res_dm.state.outcome == SCFOutcome::Converged);
    REQUIRE(std::abs(res_dm.observables.final_post_scf_free_e -
                     res_auto.observables.final_post_scf_free_e) <= 1.0e-8);
    // R-A6: iteration 0 is not pushed into the Pulay history with a zero residual (14 iterations
    // before the fix, 10 after).
    INFO("density-matrix iterations " << res_dm.state.iteration);
    REQUIRE(res_dm.state.iteration <= 12);

    // A closed-shell-in-both-channels atom keeps Hamiltonian mixing.
    Structure o_atom = h_atom;
    o_atom.atomic_numbers = {8};
    o_atom.species_labels = {"O"};
    o_atom.initial_moments = {{0.0, 0.0, 2.0}};
    cfg.mixing_mode = MixingMode::Hamiltonian;
    opts.basis_options.tier = BasisTier::SZ;
    const auto res_o = driver.run(o_atom, cfg, opts);
    REQUIRE(res_o.state.outcome == SCFOutcome::Converged);
    REQUIRE(res_o.mixing_mode_used == MixingMode::Hamiltonian);
    // A11 diagnostic: the overlap of a small basis is well conditioned and factorised by Cholesky.
    REQUIRE(res_o.overlap_rcond_min > 1.0e-6);
    REQUIRE(res_o.overlap_rcond_min <= 1.0);
    REQUIRE(res_o.overlap_lowdin_kpoints == 0);

    // Element classes of the default energy shift.
    const BasisGenOptions bopts;
    for (int z : {1, 6, 8, 14, 20, 31, 32, 49, 54, 81, 82}) {
        REQUIRE(energy_shift_for_species(z, bopts) == bopts.energy_shift_ha);
    }
    for (int z : {21, 26, 28, 30, 39, 46, 48, 72, 74, 78, 79, 80}) {
        REQUIRE(energy_shift_for_species(z, bopts) == bopts.energy_shift_tm_ha);
    }
    for (int z : {57, 64, 71, 89, 92, 103}) {
        REQUIRE(energy_shift_for_species(z, bopts) == bopts.energy_shift_heavy_ha);
    }
    // D-023 class defaults: 0.02 eV main group, 0.136 eV d block (3d/4d/5d), 0.05 eV 4f/5f.
    REQUIRE(bopts.energy_shift_ha < bopts.energy_shift_heavy_ha);
    REQUIRE(bopts.energy_shift_heavy_ha < bopts.energy_shift_tm_ha);
}

TEST_CASE("Decoupled spin mixing weight is capped at a full step (R-A6)", "[scf][mixer]") {
    // nspin 2, one edge: input (0, 0), output (1, -1): zero charge residual, spin residual 2.
    KrylovSCFMixer mixer(MixerKind::TikhonovPulay, 2, 1, SpinMixingMode::Decoupled, 4);
    const auto next = mixer.step({0.0, 0.0}, {1.0, -1.0}, 0.9);
    // Spin weight min(1, 1.6 * 0.9) = 1 lands on the output; 1.44 overshot it.
    REQUIRE(next[0] == Catch::Approx(1.0).margin(1.0e-14));
    REQUIRE(next[1] == Catch::Approx(-1.0).margin(1.0e-14));
}

TEST_CASE("Device grid cache only for runs the device kernels cover (R-U3)", "[scf][driver]") {
    Structure h_atom;
    h_atom.pbc = {false, false, false};
    h_atom.cell = {20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0};
    h_atom.positions = {{0.0, 0.0, 0.0}};
    h_atom.species_indices = {0};
    h_atom.atomic_numbers = {1};
    h_atom.species_labels = {"H"};
    h_atom.initial_moments = {{0.0, 0.0, 1.0}};

    SCFDriver driver;
    SCFRunOptions opts;
    opts.basis_options.tier = BasisTier::SZ;
    SCFConfig cfg;
    cfg.nspin = 2;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.grid_tier = GridTier::Light;
    cfg.grid_backend = GridBackend::Device;
    cfg.max_scf_iter = 2;

    // The device kernels (and their orbital cache) are used on every build when forced; only an
    // accelerator build reports them as on the device (T-1).
    const auto gga = driver.run(h_atom, cfg, opts);
    REQUIRE(gga.profile.grid_device_kernels);
    REQUIRE(gga.profile.grid_on_device == siesta_kokkos::core::kHasDeviceExecution);

    cfg.xc_functional = XCFunctional::MggaR2Scan;
    const auto mgga = driver.run(h_atom, cfg, opts);
    REQUIRE_FALSE(mgga.profile.grid_device_kernels);
    REQUIRE_FALSE(mgga.profile.grid_on_device);
    REQUIRE(std::isfinite(mgga.observables.final_post_scf_free_e));
}

TEST_CASE("Device eigensolver (cuSOLVER) reproduces LAPACK", "[scf][driver][device][eigen]") {
    // Periodic Si-2 with a 2x2x2 mesh: real and complex k-points. On builds without cuSOLVER the
    // device request falls back to LAPACK and the runs are identical.
    Structure si;
    si.pbc = {true, true, true};
    const double a = 10.26;
    si.cell = {0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0};
    si.positions = {{0.0, 0.0, 0.0}, {0.25 * a, 0.25 * a, 0.25 * a}};
    si.species_indices = {0, 0};
    si.atomic_numbers = {14, 14};
    si.species_labels = {"Si"};

    SCFDriver driver;
    SCFRunOptions opts;
    opts.basis_options.tier = BasisTier::SZ;
    opts.kmesh = {2, 2, 2};
    opts.compute_forces_stress = true;
    SCFConfig cfg;
    cfg.grid_tier = GridTier::Light;
    cfg.enable_symmetry = false;
    cfg.max_scf_iter = 40;

    cfg.eigen_backend = EigenBackend::Host;
    const auto host = driver.run(si, cfg, opts);
    cfg.eigen_backend = EigenBackend::Device;
    const auto dev = driver.run(si, cfg, opts);
    REQUIRE(host.state.outcome == SCFOutcome::Converged);
    REQUIRE(dev.state.outcome == SCFOutcome::Converged);
    REQUIRE_FALSE(host.profile.eigen_on_device);
    REQUIRE(dev.profile.eigen_on_device == query_backend_info().has_cusolver);
    REQUIRE(std::abs(dev.observables.final_post_scf_free_e -
                     host.observables.final_post_scf_free_e) <= 1.0e-9);
    for (std::size_t ia = 0; ia < 2; ++ia) {
        for (std::size_t c = 0; c < 3; ++c) {
            REQUIRE(std::abs(dev.observables.forces[ia][c] - host.observables.forces[ia][c]) <=
                    1.0e-7);
        }
    }
}
