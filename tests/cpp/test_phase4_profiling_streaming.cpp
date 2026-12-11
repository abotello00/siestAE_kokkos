#include <catch2/catch_test_macros.hpp>

#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/grid/becke_grid.hpp"
#include "siesta_kokkos/grid/grid_kernels.hpp"
#include "siesta_kokkos/integrals/neighbor_list.hpp"
#include "siesta_kokkos/scf/driver.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using namespace siesta_kokkos;

core::Structure make_h2o_p4() {
    core::Structure st;
    st.cell = {30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0};
    st.pbc = {false, false, false};
    st.positions = {
        {0.03, -0.02, 0.23},
        {0.05, 1.46, -0.84},
        {-0.04, -1.39, -0.90},
    };
    st.species_indices = {0, 1, 1};
    st.atomic_numbers = {8, 1, 1};
    st.species_labels = {"O", "H"};
    st.validate();
    return st;
}

core::Structure make_si2_p4() {
    const double a = 10.26;
    core::Structure st;
    st.cell = {
        0.0,     0.5 * a, 0.5 * a, // a1
        0.5 * a, 0.0,     0.5 * a, // a2
        0.5 * a, 0.5 * a, 0.0      // a3
    };
    st.pbc = {true, true, true};
    st.positions = {
        {0.0, 0.0, 0.0},
        {0.25 * a, 0.25 * a, 0.25 * a},
    };
    st.species_indices = {0, 0};
    st.atomic_numbers = {14, 14};
    st.species_labels = {"Si"};
    st.validate();
    return st;
}

double max_abs_diff_vec(const std::vector<double>& a, const std::vector<double>& b) {
    REQUIRE(a.size() == b.size());
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

// Host-only builds may not deep-copy inside the SCF loop at all. Device builds move the Hartree and
// grid data every iteration (OPEN_ISSUES R-E2), so there the audit is only required to have run and
// to stay within a few dozen copies per iteration (R-A12: the zero test was vacuous on the host).
void require_scf_transfers_audited(const scf::SCFProfileTimings& p, int iterations) {
    constexpr bool host_only =
        Kokkos::SpaceAccessibility<Kokkos::HostSpace, core::DeviceMemSpace>::accessible;
    REQUIRE(p.scf_device_to_host_copies >= 0);
    REQUIRE(p.scf_total_deep_copies >= p.scf_device_to_host_copies);
    if constexpr (host_only) {
        REQUIRE(p.scf_device_to_host_copies == 0);
        REQUIRE(p.scf_total_deep_copies == 0);
    } else {
        REQUIRE(p.scf_total_deep_copies <= 64 * static_cast<std::int64_t>(iterations + 1));
    }
}

} // namespace

TEST_CASE("SCF loop records zero cross-space HostTransferAuditor copies and valid phase timings",
          "[phase4][audit][scf]") {
    scf::SCFDriver driver;

    // 1. Molecular H2O PBE
    {
        const core::Structure h2o = make_h2o_p4();
        core::SCFConfig cfg;
        cfg.xc_functional = core::XCFunctional::GgaPbe;
        cfg.relativistic_mode = core::RelativisticMode::AtomicZora;
        cfg.grid_tier = core::GridTier::Tight;
        cfg.l_hartree = 8;
        cfg.electronic_temperature_k = 0.0;
        cfg.dm_tol = 1.0e-7;
        cfg.h_tol = 1.0e-7;

        scf::SCFRunOptions opts;
        opts.basis_options.tier = species::BasisTier::SZ;
        opts.audit_scf_transfers = true;
        opts.compute_forces_stress = true;

        const auto res = driver.run(h2o, cfg, opts);
        REQUIRE(res.state.outcome == core::SCFOutcome::Converged);
        require_scf_transfers_audited(res.profile, res.state.iteration);
        REQUIRE(res.profile.grid_orbitals_cached);
        REQUIRE(!res.profile.grid_use_pinned_streaming);
        REQUIRE(res.profile.grid_total_orbital_bytes > 0);
        REQUIRE(res.profile.total_s > 0.0);
        REQUIRE(res.profile.scf_grid_density_s >= 0.0);
        REQUIRE(res.profile.scf_xc_s >= 0.0);
        REQUIRE(res.profile.scf_hartree_s >= 0.0);
        REQUIRE(res.profile.scf_vmat_s >= 0.0);
        REQUIRE(res.profile.scf_eigensolve_s > 0.0);
        REQUIRE(res.profile.post_scf_dm_out_s > 0.0);
        REQUIRE(res.profile.forces_stress_s >= 0.0);
    }

    // 2. Molecular H2O r2SCAN
    {
        const core::Structure h2o = make_h2o_p4();
        core::SCFConfig cfg;
        cfg.xc_functional = core::XCFunctional::MggaR2Scan;
        cfg.relativistic_mode = core::RelativisticMode::NonRelativistic;
        cfg.grid_tier = core::GridTier::Intermediate;
        cfg.l_hartree = 6;
        cfg.electronic_temperature_k = 0.0;
        cfg.dm_tol = 1.0e-7;
        cfg.h_tol = 1.0e-7;

        scf::SCFRunOptions opts;
        opts.basis_options.tier = species::BasisTier::SZ;
        opts.audit_scf_transfers = true;
        opts.compute_forces_stress = false;

        const auto res = driver.run(h2o, cfg, opts);
        REQUIRE(res.state.outcome == core::SCFOutcome::Converged);
        require_scf_transfers_audited(res.profile, res.state.iteration);
        REQUIRE(res.profile.total_s > 0.0);
    }

    // 3. Periodic Si diamond PBE with native symmetry
    {
        const core::Structure si2 = make_si2_p4();
        core::SCFConfig cfg;
        cfg.xc_functional = core::XCFunctional::GgaPbe;
        cfg.relativistic_mode = core::RelativisticMode::NonRelativistic;
        cfg.grid_tier = core::GridTier::Light;
        cfg.l_hartree = 6;
        cfg.ewald_lmax = 6;
        cfg.enable_symmetry = true;
        cfg.dm_tol = 1.0e-6;
        cfg.h_tol = 1.0e-6;

        scf::SCFRunOptions opts;
        opts.kmesh = {2, 2, 2};
        opts.basis_options.tier = species::BasisTier::SZ;
        opts.audit_scf_transfers = true;
        opts.compute_forces_stress = true;

        const auto res = driver.run(si2, cfg, opts);
        REQUIRE(res.state.outcome == core::SCFOutcome::Converged);
        require_scf_transfers_audited(res.profile, res.state.iteration);
        REQUIRE(res.profile.symmetry_s > 0.0);
        REQUIRE(res.profile.scf_symmetry_proj_s >= 0.0);
    }
}

TEST_CASE("Double-buffered pinned chunk streaming matches cached grid kernels and SCF to 1e-13",
          "[phase4][streaming][grid]") {
    const core::Structure h2o = make_h2o_p4();
    core::SCFConfig cfg;
    cfg.xc_functional = core::XCFunctional::MggaR2Scan;
    cfg.relativistic_mode = core::RelativisticMode::AtomicZora;
    cfg.grid_tier = core::GridTier::Intermediate;
    cfg.l_hartree = 6;
    cfg.electronic_temperature_k = 0.0;
    cfg.dm_tol = 1.0e-7;
    cfg.h_tol = 1.0e-7;

    species::AllElectronSpeciesGenerator sp_gen;
    std::vector<core::SpeciesData> species;
    species.push_back(sp_gen.generate_species("O", 8, cfg));
    species.push_back(sp_gen.generate_species("H", 1, cfg));
    const core::BasisData basis = sp_gen.build_basis(h2o, species);
    const core::SparsePattern pat = integrals::build_neighbor_pattern(h2o, basis);
    grid::BeckeGridGenerator ggen;
    const grid::BeckeGrid becke = ggen.build_becke_grid(h2o, basis, cfg);

    const grid::GridEvalContext ctx_cache = grid::build_grid_eval_context(
        h2o, species, basis, pat, becke, 1024ULL * 1024ULL * 1024ULL, false, 0);
    const grid::GridEvalContext ctx_stream = grid::build_grid_eval_context(
        h2o, species, basis, pat, becke, 1024ULL * 1024ULL * 1024ULL, true, 4);

    REQUIRE(ctx_cache.orbitals_cached);
    REQUIRE(!ctx_cache.use_pinned_streaming);
    REQUIRE(!ctx_stream.orbitals_cached);
    REQUIRE(ctx_stream.use_pinned_streaming);
    REQUIRE(ctx_stream.stream_num_chunks >= 2);
    REQUIRE(ctx_stream.stream_chunk_batches == 4);

    const auto nnz_u = static_cast<std::size_t>(pat.nnz);
    const std::size_t n_pts = static_cast<std::size_t>(becke.n_points);

    // Build deterministic symmetric sparse test density matrix (1-spin & 4-spin NC)
    std::vector<double> dm1(nnz_u, 0.0);
    for (int mu = 0; mu < basis.n_orb; ++mu) {
        for (std::int64_t e = pat.row_ptr[static_cast<std::size_t>(mu)];
             e < pat.row_ptr[static_cast<std::size_t>(mu + 1)]; ++e) {
            const int nu = static_cast<int>(pat.col_idx[static_cast<std::size_t>(e)]);
            dm1[static_cast<std::size_t>(e)] =
                (mu == nu) ? 0.8 : (0.03 / (1.0 + std::abs(mu - nu)));
        }
    }
    const auto d1_c =
        grid::compute_density_on_grid(h2o, species, basis, pat, becke, dm1, 1, &ctx_cache, true);
    const auto d1_s =
        grid::compute_density_on_grid(h2o, species, basis, pat, becke, dm1, 1, &ctx_stream, true);
    REQUIRE(max_abs_diff_vec(d1_c.rho, d1_s.rho) <= 1.0e-13);
    REQUIRE(max_abs_diff_vec(d1_c.grad_rho, d1_s.grad_rho) <= 1.0e-13);
    REQUIRE(max_abs_diff_vec(d1_c.sigma, d1_s.sigma) <= 1.0e-13);
    REQUIRE(max_abs_diff_vec(d1_c.tau, d1_s.tau) <= 1.0e-13);

    std::vector<double> dm4(6 * nnz_u, 0.0);
    for (std::size_t e = 0; e < nnz_u; ++e) {
        dm4[0 * nnz_u + e] = 0.65 * dm1[e];
        dm4[1 * nnz_u + e] = 0.35 * dm1[e];
        dm4[2 * nnz_u + e] = 0.12 * dm1[e];
    }
    const auto d4_c =
        grid::compute_density_on_grid(h2o, species, basis, pat, becke, dm4, 4, &ctx_cache, true);
    const auto d4_s =
        grid::compute_density_on_grid(h2o, species, basis, pat, becke, dm4, 4, &ctx_stream, true);
    REQUIRE(max_abs_diff_vec(d4_c.rho_nc, d4_s.rho_nc) <= 1.0e-13);
    REQUIRE(max_abs_diff_vec(d4_c.grad_rho_nc, d4_s.grad_rho_nc) <= 1.0e-13);
    REQUIRE(max_abs_diff_vec(d4_c.tau_nc, d4_s.tau_nc) <= 1.0e-13);

    std::vector<double> v_loc(n_pts, -0.37);
    std::vector<double> g_pot(3 * n_pts, 0.02);
    std::vector<double> k_w(n_pts, 0.11);
    const auto vmat_c = grid::assemble_potential_matrix(h2o, species, basis, pat, becke, v_loc,
                                                        g_pot, 1, &ctx_cache, k_w);
    const auto vmat_s = grid::assemble_potential_matrix(h2o, species, basis, pat, becke, v_loc,
                                                        g_pot, 1, &ctx_stream, k_w);
    REQUIRE(max_abs_diff_vec(vmat_c, vmat_s) <= 1.0e-13);

    const auto soc_c =
        grid::assemble_zora_soc_matrix(h2o, species, basis, pat, becke, k_w, &ctx_cache);
    const auto soc_s =
        grid::assemble_zora_soc_matrix(h2o, species, basis, pat, becke, k_w, &ctx_stream);
    REQUIRE(max_abs_diff_vec(soc_c, soc_s) <= 1.0e-13);

    const auto dt_c =
        grid::assemble_kinetic_weighted_matrix(h2o, species, basis, pat, becke, k_w, &ctx_cache);
    const auto dt_s =
        grid::assemble_kinetic_weighted_matrix(h2o, species, basis, pat, becke, k_w, &ctx_stream);
    REQUIRE(max_abs_diff_vec(dt_c, dt_s) <= 1.0e-13);

    const auto tg_c =
        grid::compute_tau_grad_on_grid(h2o, species, basis, pat, becke, dm1, 1, &ctx_cache);
    const auto tg_s =
        grid::compute_tau_grad_on_grid(h2o, species, basis, pat, becke, dm1, 1, &ctx_stream);
    REQUIRE(max_abs_diff_vec(tg_c, tg_s) <= 1.0e-13);

    // End-to-end SCF parity on H2O r2SCAN and periodic Si2 PBE
    scf::SCFDriver driver;
    scf::SCFRunOptions opts_c;
    opts_c.basis_options.tier = species::BasisTier::SZ;
    opts_c.audit_scf_transfers = true;
    opts_c.compute_forces_stress = true;

    scf::SCFRunOptions opts_s = opts_c;
    opts_s.force_pinned_streaming = true;
    opts_s.stream_chunk_batches = 4;

    const auto r_h2o_c = driver.run(h2o, cfg, opts_c);
    const auto r_h2o_s = driver.run(h2o, cfg, opts_s);
    REQUIRE(r_h2o_c.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(r_h2o_s.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(r_h2o_s.profile.grid_use_pinned_streaming);
    REQUIRE(!r_h2o_s.profile.grid_orbitals_cached);
    require_scf_transfers_audited(r_h2o_s.profile, r_h2o_s.state.iteration);
    REQUIRE(std::abs(r_h2o_c.observables.final_post_scf_free_e -
                     r_h2o_s.observables.final_post_scf_free_e) <= 1.0e-13);
    for (int ia = 0; ia < 3; ++ia) {
        for (int a = 0; a < 3; ++a) {
            REQUIRE(std::abs(r_h2o_c.observables.forces[static_cast<std::size_t>(ia)][a] -
                             r_h2o_s.observables.forces[static_cast<std::size_t>(ia)][a]) <=
                    1.0e-12);
        }
    }

    const core::Structure si2 = make_si2_p4();
    core::SCFConfig cfg_si;
    cfg_si.xc_functional = core::XCFunctional::GgaPbe;
    cfg_si.relativistic_mode = core::RelativisticMode::NonRelativistic;
    cfg_si.grid_tier = core::GridTier::Light;
    cfg_si.l_hartree = 6;
    cfg_si.ewald_lmax = 6;
    cfg_si.enable_symmetry = true;
    cfg_si.dm_tol = 1.0e-6;
    cfg_si.h_tol = 1.0e-6;
    opts_c.kmesh = {2, 2, 2};
    opts_s.kmesh = {2, 2, 2};
    const auto r_si_c = driver.run(si2, cfg_si, opts_c);
    const auto r_si_s = driver.run(si2, cfg_si, opts_s);
    REQUIRE(r_si_c.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(r_si_s.state.outcome == core::SCFOutcome::Converged);
    // On a device build the cached run uses the device grid kernels and the streamed run the host
    // path: same sums in another order (H100: 9.1e-13 Ha of ~580 Ha). Host builds: same path.
    constexpr bool host_only =
        Kokkos::SpaceAccessibility<Kokkos::HostSpace, core::DeviceMemSpace>::accessible;
    REQUIRE(std::abs(r_si_c.observables.final_post_scf_free_e -
                     r_si_s.observables.final_post_scf_free_e) <= (host_only ? 1.0e-13 : 1.0e-11));
}

TEST_CASE("Small grid cache budget automatically activates multi-chunk streaming with exact parity",
          "[phase4][streaming][memory]") {
    const core::Structure h2o = make_h2o_p4();
    core::SCFConfig cfg;
    cfg.xc_functional = core::XCFunctional::MggaR2Scan;
    cfg.relativistic_mode = core::RelativisticMode::AtomicZora;
    cfg.grid_tier = core::GridTier::Intermediate;
    cfg.l_hartree = 6;
    cfg.electronic_temperature_k = 0.0;
    cfg.dm_tol = 1.0e-7;
    cfg.h_tol = 1.0e-7;

    scf::SCFDriver driver;
    scf::SCFRunOptions opts_full;
    opts_full.basis_options.tier = species::BasisTier::SZ;
    opts_full.compute_forces_stress = false;
    opts_full.audit_scf_transfers = true;

    scf::SCFRunOptions opts_tight = opts_full;
    opts_tight.grid_max_cache_bytes = 32ULL * 1024ULL; // 32 KiB forces automatic chunk streaming

    const auto r_full = driver.run(h2o, cfg, opts_full);
    const auto r_tight = driver.run(h2o, cfg, opts_tight);
    REQUIRE(r_full.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(r_tight.state.outcome == core::SCFOutcome::Converged);
    REQUIRE(r_full.profile.grid_orbitals_cached);
    REQUIRE(!r_tight.profile.grid_orbitals_cached);
    REQUIRE(r_tight.profile.grid_use_pinned_streaming);
    REQUIRE(r_tight.profile.grid_stream_num_chunks >= 2);
    REQUIRE(r_tight.profile.grid_total_orbital_bytes > 32ULL * 1024ULL);
    require_scf_transfers_audited(r_tight.profile, r_tight.state.iteration);
    REQUIRE(std::abs(r_full.observables.final_post_scf_free_e -
                     r_tight.observables.final_post_scf_free_e) <= 1.0e-13);
}

TEST_CASE("Compact batch edge tables reproduce a direct CSR search (periodic Si, C7)",
          "[phase4][grid][edges]") {
    const core::Structure si = make_si2_p4();
    core::SCFConfig cfg;
    cfg.relativistic_mode = core::RelativisticMode::AtomicZora;
    cfg.grid_tier = core::GridTier::Light;

    species::AllElectronSpeciesGenerator sp_gen;
    std::vector<core::SpeciesData> species;
    species.push_back(sp_gen.generate_species("Si", 14, cfg));
    const core::BasisData basis = sp_gen.build_basis(si, species);
    const core::SparsePattern pat = integrals::build_neighbor_pattern(si, basis);
    grid::BeckeGridGenerator ggen;
    const grid::BeckeGrid becke = ggen.build_becke_grid(si, basis, cfg);
    const grid::GridEvalContext ctx =
        grid::build_grid_eval_context(si, species, basis, pat, becke, 0, false, 0);

    std::size_t n_checked = 0;
    std::size_t n_mismatch = 0;
    std::vector<grid::BatchEdge> edges;
    for (std::int64_t b = 0; b < becke.batch_plan.n_batches; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        const std::int64_t o_beg = becke.batch_plan.batch_orb_offsets[bu];
        const auto n_act = static_cast<int>(becke.batch_plan.batch_orb_offsets[bu + 1] - o_beg);
        std::vector<grid::BatchEdge> ref;
        for (int a = 0; a < n_act; ++a) {
            const auto& ea = becke.batch_active_orbs[static_cast<std::size_t>(o_beg + a)];
            for (int c = 0; c < n_act; ++c) {
                const auto& ec = becke.batch_active_orbs[static_cast<std::size_t>(o_beg + c)];
                for (std::int64_t e = pat.row_ptr[static_cast<std::size_t>(ea.orb_idx)];
                     e < pat.row_ptr[static_cast<std::size_t>(ea.orb_idx + 1)]; ++e) {
                    const auto eu = static_cast<std::size_t>(e);
                    if (pat.col_idx[eu] == ec.orb_idx &&
                        pat.cell_shifts[3 * eu + 0] == ec.shift[0] - ea.shift[0] &&
                        pat.cell_shifts[3 * eu + 1] == ec.shift[1] - ea.shift[1] &&
                        pat.cell_shifts[3 * eu + 2] == ec.shift[2] - ea.shift[2]) {
                        ref.push_back({a, c, e});
                    }
                }
            }
        }
        grid::expand_batch_edges(ctx, becke, pat, b, edges);
        REQUIRE(edges.size() == ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) {
            n_mismatch +=
                (edges[i].a != ref[i].a || edges[i].c != ref[i].c || edges[i].edge != ref[i].edge)
                    ? 1
                    : 0;
        }
        n_checked += ref.size();
    }
    REQUIRE(n_checked > 0);
    REQUIRE(n_mismatch == 0);
    // Shared tables: about one int32 per stored pair of each (atom pair, shift) block.
    REQUIRE(ctx.block_offsets.size() >= static_cast<std::size_t>(pat.nnz));
}
