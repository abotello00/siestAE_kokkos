/**
 * @file driver.cpp
 * @brief Self-consistent field Kohn-Sham driver with mandatory post-SCF DM_out recomputation.
 */

#include "siesta_kokkos/scf/driver.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/math_utils.hpp"
#include "siesta_kokkos/grid/grid_kernels.hpp"
#include "siesta_kokkos/hartree/multipole_hartree.hpp"
#include "siesta_kokkos/integrals/neighbor_list.hpp"
#include "siesta_kokkos/integrals/two_center.hpp"
#include "siesta_kokkos/observables/forces_stress.hpp"
#include "siesta_kokkos/scf/controller.hpp"
#include "siesta_kokkos/scf/descriptors.hpp"
#include "siesta_kokkos/scf/mixer.hpp"
#include "siesta_kokkos/symmetry/engine.hpp"
#include "siesta_kokkos/xc/dftd3.hpp"
#include "siesta_kokkos/xc/libxc_bridge.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace siesta_kokkos::scf {

namespace {

/// Device memory the Hartree and eigensolver stages may hold while the grid orbital copy is
/// resident (review T-9): the W_G scratch budget when the device Hartree kernels run, and the
/// cuSOLVER buffers of one complex n x n problem (matrix, workspace ~ 3 x 16 n^2 bytes) when the
/// dense solves may run on the device.
std::size_t device_reserve_bytes(const core::SCFConfig& cfg, int n_orb) {
    if constexpr (!core::kHasDeviceExecution) {
        return 0;
    }
    std::size_t bytes = 0;
    if (hartree::hartree_uses_device_kernels(cfg)) {
        bytes += hartree::device_wg_scratch_bytes();
    }
    if (cfg.eigen_backend != core::EigenBackend::Host) {
        const auto n = static_cast<std::size_t>(n_orb);
        bytes += 48 * n * n;
    }
    return bytes;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

double sparse_trace_product(int nspin, std::size_t nnz, const std::vector<double>& dm,
                            const std::vector<double>& op_per_spin_or_full) {
    const bool is_nc = (nspin == 4 || nspin == 8);
    double tr = 0.0;
    if (op_per_spin_or_full.size() == nnz) {
        const int n_diag = (nspin == 1) ? 1 : 2;
        for (int s = 0; s < n_diag; ++s) {
            const std::size_t off = static_cast<std::size_t>(s) * nnz;
            for (std::size_t i = 0; i < nnz; ++i) {
                tr += dm[off + i] * op_per_spin_or_full[i];
            }
        }
    } else if (is_nc) {
        for (std::size_t i = 0; i < nnz; ++i) {
            tr += dm[0 * nnz + i] * op_per_spin_or_full[0 * nnz + i] +
                  dm[1 * nnz + i] * op_per_spin_or_full[1 * nnz + i] +
                  2.0 * (dm[2 * nnz + i] * op_per_spin_or_full[2 * nnz + i] +
                         dm[3 * nnz + i] * op_per_spin_or_full[3 * nnz + i]) +
                  dm[4 * nnz + i] * op_per_spin_or_full[4 * nnz + i] +
                  dm[5 * nnz + i] * op_per_spin_or_full[5 * nnz + i];
        }
    } else {
        for (std::size_t i = 0; i < dm.size(); ++i) {
            tr += dm[i] * op_per_spin_or_full[i];
        }
    }
    return tr;
}

struct KSBuildOutput {
    std::vector<double> h_sparse;
    std::vector<double> v_sparse;
    core::EnergyComponents energy;
};

void build_xc_potentials(int nspin, std::size_t n_pts, const grid::GridDensityResult& dens,
                         const core::XCPointwiseResult& xc_res, const std::vector<double>& weights,
                         std::vector<double>& v_xc_loc, std::vector<double>& grad_xc_pot,
                         double& out_exc) {
    const bool is_nc = (nspin == 4 || nspin == 8);
    const int n_pot = is_nc ? 4 : nspin;
    out_exc = 0.0;
    v_xc_loc.assign(static_cast<std::size_t>(n_pot) * n_pts, 0.0);
    grad_xc_pot.assign(static_cast<std::size_t>(3 * n_pot) * n_pts, 0.0);

    for (std::size_t p = 0; p < n_pts; ++p) {
        out_exc += weights[p] * xc_res.exc_density[p];
        if (nspin == 1) {
            v_xc_loc[p] = xc_res.v_rho[p];
            const double w_eff = xc_res.v_sigma[p];
            // dens.grad_rho stores grad(rho_up) = 0.5 * grad(rho_tot) when nspin == 1
            const double gx_tot = 2.0 * dens.grad_rho[0 * n_pts + p];
            const double gy_tot = 2.0 * dens.grad_rho[1 * n_pts + p];
            const double gz_tot = 2.0 * dens.grad_rho[2 * n_pts + p];
            grad_xc_pot[0 * n_pts + p] = 2.0 * w_eff * gx_tot;
            grad_xc_pot[1 * n_pts + p] = 2.0 * w_eff * gy_tot;
            grad_xc_pot[2 * n_pts + p] = 2.0 * w_eff * gz_tot;
        } else if (!is_nc) {
            v_xc_loc[0 * n_pts + p] = xc_res.v_rho[p];
            v_xc_loc[1 * n_pts + p] = xc_res.v_rho[n_pts + p];
            const double v_uu = xc_res.v_sigma[0 * n_pts + p];
            const double v_ud = xc_res.v_sigma[1 * n_pts + p];
            const double v_dd = xc_res.v_sigma[2 * n_pts + p];
            const double gxu = dens.grad_rho[0 * n_pts + p];
            const double gyu = dens.grad_rho[1 * n_pts + p];
            const double gzu = dens.grad_rho[2 * n_pts + p];
            const double gxd = dens.grad_rho[3 * n_pts + p];
            const double gyd = dens.grad_rho[4 * n_pts + p];
            const double gzd = dens.grad_rho[5 * n_pts + p];
            grad_xc_pot[0 * n_pts + p] = 2.0 * v_uu * gxu + v_ud * gxd;
            grad_xc_pot[1 * n_pts + p] = 2.0 * v_uu * gyu + v_ud * gyd;
            grad_xc_pot[2 * n_pts + p] = 2.0 * v_uu * gzu + v_ud * gzd;
            grad_xc_pot[3 * n_pts + p] = 2.0 * v_dd * gxd + v_ud * gxu;
            grad_xc_pot[4 * n_pts + p] = 2.0 * v_dd * gyd + v_ud * gyu;
            grad_xc_pot[5 * n_pts + p] = 2.0 * v_dd * gzd + v_ud * gzu;
        } else {
            const double ux = dens.spin_axis[0 * n_pts + p];
            const double uy = dens.spin_axis[1 * n_pts + p];
            const double uz = dens.spin_axis[2 * n_pts + p];
            const double vp = xc_res.v_rho[p];
            const double vm = xc_res.v_rho[n_pts + p];
            const double v0 = 0.5 * (vp + vm);
            const double vb = 0.5 * (vp - vm);
            v_xc_loc[0 * n_pts + p] = v0 + vb * uz;
            v_xc_loc[1 * n_pts + p] = v0 - vb * uz;
            v_xc_loc[2 * n_pts + p] = vb * ux;
            v_xc_loc[3 * n_pts + p] = -vb * uy;
            // Transverse field from the rotation of the local frame (OPEN_ISSUES R-P7).
            const auto bt =
                grid::noncollinear_transverse_xc_field(dens, xc_res.v_sigma, xc_res.v_tau, p);
            v_xc_loc[0 * n_pts + p] += bt[2];
            v_xc_loc[1 * n_pts + p] -= bt[2];
            v_xc_loc[2 * n_pts + p] += bt[0];
            v_xc_loc[3 * n_pts + p] -= bt[1];

            const double v_uu = xc_res.v_sigma[0 * n_pts + p];
            const double v_ud = xc_res.v_sigma[1 * n_pts + p];
            const double v_dd = xc_res.v_sigma[2 * n_pts + p];
            for (int d = 0; d < 3; ++d) {
                const auto du = static_cast<std::size_t>(d);
                const double gp_d = dens.grad_rho[(0 * 3 + du) * n_pts + p];
                const double gm_d = dens.grad_rho[(1 * 3 + du) * n_pts + p];
                const double gg_p = 2.0 * v_uu * gp_d + v_ud * gm_d;
                const double gg_m = 2.0 * v_dd * gm_d + v_ud * gp_d;
                const double g0 = 0.5 * (gg_p + gg_m);
                const double gb = 0.5 * (gg_p - gg_m);
                grad_xc_pot[(0 * 3 + du) * n_pts + p] = g0 + gb * uz;
                grad_xc_pot[(1 * 3 + du) * n_pts + p] = g0 - gb * uz;
                grad_xc_pot[(2 * 3 + du) * n_pts + p] = gb * ux;
                grad_xc_pot[(3 * 3 + du) * n_pts + p] = -gb * uy;
            }
        }
    }
}

} // namespace

SCFRunResult SCFDriver::run(const core::Structure& structure, const core::SCFConfig& config,
                            const SCFRunOptions& options) const {
    structure.validate();
    config.validate();

    const int n_sp = static_cast<int>(structure.species_labels.size());
    std::vector<int> sp_z(static_cast<std::size_t>(n_sp), -1);
    for (int ia = 0; ia < structure.n_atoms(); ++ia) {
        const auto isp =
            static_cast<std::size_t>(structure.species_indices[static_cast<std::size_t>(ia)]);
        const int z = structure.atomic_numbers[static_cast<std::size_t>(ia)];
        if (sp_z[isp] < 0) {
            sp_z[isp] = z;
        } else if (sp_z[isp] != z) {
            throw std::invalid_argument(
                "Inconsistent atomic numbers for atoms sharing species index.");
        }
    }

    // Species generation (radial solves, basis tables) runs before the driver clock; timed
    // separately as profile.species_s (review T-2).
    const auto t_species = std::chrono::steady_clock::now();
    species::AllElectronSpeciesGenerator sp_gen(options.basis_options);
    std::vector<core::SpeciesData> species(static_cast<std::size_t>(n_sp));
    for (int isp = 0; isp < n_sp; ++isp) {
        const auto iu = static_cast<std::size_t>(isp);
        if (sp_z[iu] < 1) {
            throw std::invalid_argument("Every species index must correspond to an atom.");
        }
        const auto rc_it = options.valence_rcuts_bohr.find(structure.species_labels[iu]);
        species[iu] = (rc_it != options.valence_rcuts_bohr.end())
                          ? sp_gen.generate_species_with_rcuts(structure.species_labels[iu],
                                                               sp_z[iu], config, rc_it->second)
                          : sp_gen.generate_species(structure.species_labels[iu], sp_z[iu], config);
    }
    for (const auto& [label, rc] : options.valence_rcuts_bohr) {
        if (std::find(structure.species_labels.begin(), structure.species_labels.end(), label) ==
            structure.species_labels.end()) {
            throw std::invalid_argument("valence_rcuts_bohr names unknown species '" + label +
                                        "'.");
        }
    }
    for (const auto& [label, n_core] : options.frozen_core_electrons) {
        const auto it =
            std::find(structure.species_labels.begin(), structure.species_labels.end(), label);
        if (it == structure.species_labels.end()) {
            throw std::invalid_argument("frozen_core_electrons names unknown species '" + label +
                                        "'.");
        }
        species::select_frozen_core_electrons(
            species[static_cast<std::size_t>(it - structure.species_labels.begin())], n_core);
    }
    const double species_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_species).count();

    SCFRunResult res = run_with_species(structure, species, config, options);
    res.profile.species_s = species_s;
    return res;
}

SCFRunResult SCFDriver::run_with_species(const core::Structure& structure,
                                         const std::vector<core::SpeciesData>& species,
                                         const core::SCFConfig& config,
                                         const SCFRunOptions& options) const {
    using Clock = std::chrono::steady_clock;
    const auto t_total_start = Clock::now();
    auto elapsed_s = [](Clock::time_point t0) -> double {
        return std::chrono::duration<double>(Clock::now() - t0).count();
    };
    SCFProfileTimings prof;

    structure.validate();
    config.validate();
    if (options.e_tol_ha <= 0.0) {
        throw std::invalid_argument("SCFRunOptions::e_tol_ha must be > 0.");
    }
    for (const auto& sp : species) {
        sp.validate();
    }
    if (config.nspin != 1 && config.nspin != 2 && config.nspin != 4 && config.nspin != 8) {
        throw std::invalid_argument("SCFDriver supports nspin in {1, 2, 4, 8}.");
    }

    // Determine electron count
    double n_electrons = 0.0;
    for (int ia = 0; ia < structure.n_atoms(); ++ia) {
        const auto iu = static_cast<std::size_t>(ia);
        const int z = structure.atomic_numbers[iu];
        n_electrons += static_cast<double>(z); // frozen cores included (kept occupied, A7)
    }
    n_electrons -= options.net_charge;
    if (n_electrons <= 0.0) {
        throw std::invalid_argument("Effective SCF electron count must be strictly positive.");
    }

    species::AllElectronSpeciesGenerator basis_builder;
    core::BasisData basis = basis_builder.build_basis(structure, species); // moved out at the end
    auto t0 = Clock::now();
    const core::SparsePattern base_pattern = integrals::build_neighbor_pattern(structure, basis);
    prof.neighbor_two_center_s += elapsed_s(t0);
    prof.neighbor_pattern_s += elapsed_s(t0);

    core::SCFConfig eff_cfg = config;
    double tikhonov_reg = 1.0e-3;
    if (options.use_recommended_defaults) {
        const auto rec = recommend_scf_defaults(structure, basis, config, options.net_charge);
        eff_cfg.w_base = rec.w_base;
        eff_cfg.n_hist = rec.n_hist;
        eff_cfg.mixing_mode = rec.mixing_mode;
        eff_cfg.spin_mixing_mode = rec.spin_mixing_mode;
        tikhonov_reg = rec.tikhonov_reg;
    }

    t0 = Clock::now();
    const symmetry::SpaceGroupData sg = symmetry::extract_space_group(structure, eff_cfg);
    core::SparsePattern pattern = // moved into the result at the end
        (sg.n_ops > 1)
            ? symmetry::build_symmetry_closed_pattern(structure, basis, sg, &base_pattern)
            : base_pattern;

    prof.symmetry_group_s += elapsed_s(t0);
    std::unique_ptr<symmetry::NativeSymmetryEngine> sym_engine;
    {
        const auto t_eng = Clock::now();
        if (sg.n_ops > 1) {
            sym_engine = std::make_unique<symmetry::NativeSymmetryEngine>(structure, basis, pattern,
                                                                          sg, eff_cfg);
        }
        prof.symmetry_engine_s += elapsed_s(t_eng);
    }

    const KPointGrid kgrid = symmetry::build_ibz_kpoint_mesh(
        structure, sg, options.kmesh, options.kshift, options.gamma_centered_k);
    prof.symmetry_s += elapsed_s(t0);

    t0 = Clock::now();
    integrals::TwoCenterEngine tc_engine(species);
    // Two-centre derivatives only feed the forces and stress (review S-6).
    const bool tc_derivs = options.compute_forces_stress;
    integrals::TwoCenterDerivativeResult tc_der = // overlap moved into the result at the end
        sym_engine ? sym_engine->evaluate_irreducible_two_center(
                         tc_engine, structure, basis, pattern, nullptr, nullptr, tc_derivs)
                   : tc_engine.evaluate_matrices(structure, basis, pattern, tc_derivs);
    prof.neighbor_two_center_s += elapsed_s(t0);
    prof.two_center_setup_s = tc_engine.last_setup_seconds();

    t0 = Clock::now();
    grid::BeckeGridGenerator grid_gen(options.n_rad_override, options.n_ang_override);
    const bool use_irred_grid =
        (sym_engine != nullptr && sg.n_irred_atoms > 0 && sg.n_irred_atoms < structure.n_atoms());
    grid::BeckeGrid grid =
        use_irred_grid ? grid_gen.build_irreducible_becke_grid(
                             structure, basis, eff_cfg, sg.irred_atoms, sg.irred_multiplicity)
                       : grid_gen.build_becke_grid(structure, basis, eff_cfg);
    prof.becke_grid_s += elapsed_s(t0);

    t0 = Clock::now();
    // The device grid kernels cover nspin 1 and 2 without the meta-GGA tau terms; other runs keep
    // the grid on the host, so the device orbital copy is not built for them (R-U3).
    const bool device_grid_capable =
        (eff_cfg.nspin == 1 || eff_cfg.nspin == 2) && !xc::is_mgga_functional(eff_cfg);
    // Auto selects the device kernels only on builds with an accelerator; Device selects them on
    // every build (on CPU builds they run on host threads, which the parity tests use; T-1).
    const bool grid_device_requested =
        eff_cfg.grid_backend == core::GridBackend::Device ||
        (eff_cfg.grid_backend == core::GridBackend::Auto && core::kHasDeviceExecution);
    const bool grid_on_device = grid_device_requested && device_grid_capable;
    const grid::GridEvalContext grid_ctx = grid::build_grid_eval_context(
        structure, species, basis, pattern, grid,
        options.grid_max_cache_bytes > 0 ? options.grid_max_cache_bytes
                                         : grid::default_grid_cache_bytes(),
        options.force_pinned_streaming, options.stream_chunk_batches, grid_on_device,
        device_reserve_bytes(eff_cfg, basis.n_orb));
    grid.batch_plan.use_pinned_streaming = grid_ctx.use_pinned_streaming;
    prof.grid_context_s += elapsed_s(t0);
    prof.grid_orbitals_cached = grid_ctx.orbitals_cached;
    prof.grid_use_pinned_streaming = grid_ctx.use_pinned_streaming;
    prof.grid_stream_num_chunks = grid_ctx.stream_num_chunks;
    prof.grid_total_orbital_bytes = grid_ctx.total_orbital_bytes;
    prof.grid_device_kernels = grid_ctx.device != nullptr;
    prof.grid_on_device = prof.grid_device_kernels && core::kHasDeviceExecution;
    if (eff_cfg.grid_backend == core::GridBackend::Device && !core::kHasDeviceExecution) {
        std::cerr << "siesta_kokkos: warning: grid_backend \"device\" requested, but this build "
                     "has no device execution space; the grid "
                  << (prof.grid_device_kernels ? "device kernels run on host threads"
                                               : "density and potential matrix run on the host")
                  << "\n";
    } else if (eff_cfg.grid_backend == core::GridBackend::Device && !prof.grid_on_device) {
        std::cerr << "siesta_kokkos: warning: grid_backend \"device\" requested, but the grid "
                     "density and potential matrix run on the host ("
                  << (!device_grid_capable
                          ? "the device kernels cover nspin 1 or 2 without meta-GGA"
                      : !grid_ctx.orbitals_cached
                          ? "the orbitals do not fit the cache and are streamed"
                          : "the orbital cache does not fit in device memory")
                  << ")\n";
    }

    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    const std::size_t nnz_u = static_cast<std::size_t>(pattern.nnz);
    const int nspin = eff_cfg.nspin;
    const bool is_nc = (nspin == 4 || nspin == 8);
    const int n_ch = is_nc ? 6 : nspin;
    const int n_pot = is_nc ? 4 : nspin;
    const bool is_zora = (eff_cfg.relativistic_mode == core::RelativisticMode::AtomicZora ||
                          eff_cfg.relativistic_mode == core::RelativisticMode::ZoraSoc);
    const bool is_soc = (eff_cfg.relativistic_mode == core::RelativisticMode::ZoraSoc);

    t0 = Clock::now();
    std::unique_ptr<hartree::MultipoleSymmetryMap> multipole_sym;
    if (use_irred_grid) {
        multipole_sym = std::make_unique<hartree::MultipoleSymmetryMap>(
            sym_engine->make_multipole_symmetry_map(eff_cfg.l_hartree));
    }
    prof.symmetry_s += elapsed_s(t0);

    hartree::MultipoleHartreeEngine hartree_engine(species);
    xc::XCFunctionalDispatcher xc_disp;

    // DFT-D3(BJ): energy, forces and stress depend on the nuclei only (OPEN_ISSUES B4).
    const xc::Dftd3BjModel dftd3_model;
    const core::IDispersionModel* dispersion_model = nullptr;
    double e_disp_ha = 0.0;
    if (eff_cfg.dispersion == core::DispersionKind::DftD3Bj) {
        e_disp_ha = dftd3_model.evaluate(structure, eff_cfg).energy;
        dispersion_model = &dftd3_model;
    } else if (eff_cfg.dispersion != core::DispersionKind::None) {
        throw std::invalid_argument("Only dispersion 'dft_d3_bj' is available in the SCF driver "
                                    "(rVV10 is not wired into SCF).");
    }

    // One-time atomic ZORA kinetic & optional ZORA-SOC matrices using fixed V_free
    t0 = Clock::now();
    std::vector<double> t_eff_sparse = tc_der.kinetic;
    std::vector<double> h_soc_sparse;
    const hartree::MultipoleHartreeResult h_free0 =
        hartree_engine.evaluate_free_atom_fields(structure, grid);
    prof.free_atom_fields_s += elapsed_s(t0);
    if (is_zora) {
        const auto t_zg = Clock::now();
        const double two_c2 = 2.0 * core::kSpeedOfLightAu * core::kSpeedOfLightAu;
        std::vector<double> k_weight(n_pts, 0.0);
        for (std::size_t p = 0; p < n_pts; ++p) {
            const double v_at = h_free0.v_zora_grid[p]; // own-atom-weighted potential (D-020)
            const double denom = std::max(1.0, two_c2 - v_at);
            k_weight[p] = v_at / (2.0 * denom);
        }
        std::vector<double> dt_zora = grid::assemble_kinetic_weighted_matrix(
            structure, species, basis, pattern, grid, k_weight, &grid_ctx);
        prof.zora_grid_matrices_s += elapsed_s(t_zg);
        // On-site blocks: free-atom part of the ZORA integrals exactly on the radial grid (D-022).
        const auto t_on = Clock::now();
        const grid::OnsiteZoraCorrection onsite_zora =
            grid::onsite_zora_correction(structure, species, basis, pattern, grid, is_soc);
        prof.zora_onsite_s += elapsed_s(t_on);
        for (std::size_t i = 0; i < nnz_u; ++i) {
            dt_zora[i] += onsite_zora.kinetic[i];
        }
        if (sym_engine) {
            dt_zora = sym_engine->project_matrix(dt_zora, 1);
        }
        for (std::size_t i = 0; i < nnz_u; ++i) {
            t_eff_sparse[i] += dt_zora[i];
        }
        if (is_soc) {
            h_soc_sparse = grid::assemble_zora_soc_matrix(structure, species, basis, pattern, grid,
                                                          k_weight, &grid_ctx);
            // Channels {0, 0, +L_y, +L_x, +L_z, -L_z} as in assemble_zora_soc_matrix.
            for (std::size_t i = 0; i < nnz_u; ++i) {
                const double lx = onsite_zora.soc_l[i];
                const double ly = onsite_zora.soc_l[nnz_u + i];
                const double lz = onsite_zora.soc_l[2 * nnz_u + i];
                h_soc_sparse[2 * nnz_u + i] += ly;
                h_soc_sparse[3 * nnz_u + i] += lx;
                h_soc_sparse[4 * nnz_u + i] += lz;
                h_soc_sparse[5 * nnz_u + i] -= lz;
            }
            if (sym_engine) {
                h_soc_sparse = sym_engine->project_matrix(h_soc_sparse, 8);
            }
        }
    }

    // Frozen core (OPEN_ISSUES A7): nothing to add here. The core orbitals stay in the basis and
    // the eigensolver keeps their span occupied and solves the valence states in its orthogonal
    // complement (BasisData::is_frozen_orb), so the density, Hamiltonian and energy are those of
    // the all-electron functional evaluated at the frozen-core density matrix.

    prof.free_atom_zora_s += elapsed_s(t0);

    // Hartree point loops: the device implementation for "device", and for "auto" on builds with an
    // accelerator; on CPU builds it runs on host threads (S-4, T-1: report and warn, as for the
    // grid and eigensolver backends).
    prof.hartree_device_kernels = hartree::hartree_uses_device_kernels(eff_cfg);
    prof.hartree_on_device = prof.hartree_device_kernels && core::kHasDeviceExecution;
    if (eff_cfg.hartree_backend == core::HartreeBackend::Device && !core::kHasDeviceExecution) {
        std::cerr << "siesta_kokkos: warning: hartree_backend \"device\" requested, but this build "
                     "has no device execution space; the device Hartree kernels run on host "
                     "threads\n";
    }

    t0 = Clock::now();
    LapackEigenSolver eigensolver;
    eigensolver.set_backend(eff_cfg.eigen_backend);
    eigensolver.set_compute_edm(options.compute_forces_stress || options.keep_edm);
    if (eff_cfg.nspin == 4 || eff_cfg.nspin == 8) {
        eigensolver.set_device_factor(false); // the device generalized solve is collinear only
    }
    eigensolver.prepare(structure, basis, pattern, tc_der.overlap, kgrid);
    const auto device_factor_used = [&eigensolver] {
        const auto& pks = eigensolver.prepared_overlaps();
        return !pks.empty() && pks.front().device_factor;
    };
    prof.eigen_device_factor = device_factor_used();
    prof.eigen_parallel_k = eigensolver.parallel_k();
    const EigenStageTimes eig_t0 = eigen_stage_times(); // dense eigen stages of this run (T-6)
    // On the solved dimension: the valence one with a frozen core (T-5).
    prof.eigen_on_device =
        eigensolver.uses_device_eigen(eigensolver.solve_dimension(eff_cfg.nspin));
    if (eff_cfg.eigen_backend == core::EigenBackend::Device && !prof.eigen_on_device) {
        std::cerr << "siesta_kokkos: warning: eigen_backend \"device\" requested, but this build "
                     "has no device eigensolver (CUDA with cuSOLVER); using LAPACK\n";
    }
    prof.eigensolver_prepare_s += elapsed_s(t0);

    auto symmetrize_populations = [&](EigenSolveResult& sres) {
        if (!sym_engine || sg.n_ops <= 1) {
            return;
        }
        const int n_at = structure.n_atoms();
        const auto nat_u = static_cast<std::size_t>(n_at);
        const double inv_g = 1.0 / static_cast<double>(sg.n_ops);
        if (sres.mulliken_charges.size() == nat_u) {
            std::vector<double> q_sym(nat_u, 0.0);
            for (int s = 0; s < sg.n_ops; ++s) {
                const auto su = static_cast<std::size_t>(s);
                for (int ia = 0; ia < n_at; ++ia) {
                    const auto iu = static_cast<std::size_t>(ia);
                    const auto ja = static_cast<std::size_t>(sg.atom_map[su * nat_u + iu]);
                    q_sym[iu] += inv_g * sres.mulliken_charges[ja];
                }
            }
            sres.mulliken_charges = std::move(q_sym);
        }
        if (nspin >= 2 && sres.magnetic_moments.size() == nat_u) {
            symmetry::symmetrize_atomic_moments(sg, nspin, sres.magnetic_moments);
        }
    };

    // Helper: evaluate full KS Hamiltonian and total energy directly from a sparse DM
    const bool is_mgga = xc::is_mgga_functional(eff_cfg);
    auto evaluate_ks_from_dm = [&](const std::vector<double>& dm, double band_e, double entropy_ha,
                                   bool record_scf_timings = true) -> KSBuildOutput {
        auto tk = Clock::now();
        grid::GridDensityResult dens = grid::compute_density_on_grid(
            structure, species, basis, pattern, grid, dm, nspin, &grid_ctx, is_mgga);
        std::vector<double> rho_tot(n_pts, 0.0);
        for (std::size_t p = 0; p < n_pts; ++p) {
            rho_tot[p] = dens.rho[p] + dens.rho[n_pts + p];
        }
        if (record_scf_timings) {
            prof.scf_grid_density_s += elapsed_s(tk);
        }

        tk = Clock::now();
        const hartree::MultipoleHartreeResult hres =
            hartree_engine.evaluate(structure, grid, rho_tot, eff_cfg, eff_cfg.ewald_eta, &h_free0,
                                    true, multipole_sym.get());
        if (record_scf_timings) {
            prof.scf_hartree_s += elapsed_s(tk);
            prof.scf_hartree_project_s += hres.stage_s[0];
            prof.scf_hartree_points_s += hres.stage_s[1];
            prof.scf_hartree_adjoint_s += hres.stage_s[2];
            prof.scf_hartree_dev_upload_s += hres.device_s[0];
            prof.scf_hartree_dev_kernel_s += hres.device_s[1];
            prof.scf_hartree_dev_wg_s += hres.device_s[2];
            prof.scf_hartree_dev_download_s += hres.device_s[3];
        }

        tk = Clock::now();
        const core::XCPointwiseResult xcres =
            xc_disp.evaluate_pointwise(dens.rho, dens.sigma, dens.tau, eff_cfg);

        double e_xc = 0.0;
        std::vector<double> v_xc_loc;
        std::vector<double> grad_xc_pot;
        build_xc_potentials(nspin, n_pts, dens, xcres, grid.weights, v_xc_loc, grad_xc_pot, e_xc);

        std::vector<double> v_eff_loc(static_cast<std::size_t>(n_pot) * n_pts, 0.0);
        std::vector<double> v_tau_half;
        if (is_mgga) {
            v_tau_half.assign(static_cast<std::size_t>(n_pot) * n_pts, 0.0);
        }
        for (std::size_t p = 0; p < n_pts; ++p) {
            const double v_es = hres.v_free_grid[p] + hres.delta_vh_sym_grid[p];
            if (!is_nc) {
                for (int s = 0; s < nspin; ++s) {
                    const std::size_t off = static_cast<std::size_t>(s) * n_pts;
                    v_eff_loc[off + p] = v_es + v_xc_loc[off + p];
                    if (is_mgga) {
                        v_tau_half[off + p] = 0.5 * xcres.v_tau[off + p];
                    }
                }
            } else {
                v_eff_loc[0 * n_pts + p] = v_es + v_xc_loc[0 * n_pts + p];
                v_eff_loc[1 * n_pts + p] = v_es + v_xc_loc[1 * n_pts + p];
                v_eff_loc[2 * n_pts + p] = v_xc_loc[2 * n_pts + p];
                v_eff_loc[3 * n_pts + p] = v_xc_loc[3 * n_pts + p];
                if (is_mgga) {
                    const double ux = dens.spin_axis[0 * n_pts + p];
                    const double uy = dens.spin_axis[1 * n_pts + p];
                    const double uz = dens.spin_axis[2 * n_pts + p];
                    const double vtp = 0.5 * xcres.v_tau[p];
                    const double vtm = 0.5 * xcres.v_tau[n_pts + p];
                    const double vt0 = 0.5 * (vtp + vtm);
                    const double vtb = 0.5 * (vtp - vtm);
                    v_tau_half[0 * n_pts + p] = vt0 + vtb * uz;
                    v_tau_half[1 * n_pts + p] = vt0 - vtb * uz;
                    v_tau_half[2 * n_pts + p] = vtb * ux;
                    v_tau_half[3 * n_pts + p] = -vtb * uy;
                }
            }
        }
        if (record_scf_timings) {
            prof.scf_xc_s += elapsed_s(tk);
        }

        KSBuildOutput ks;
        tk = Clock::now();
        ks.v_sparse =
            grid::assemble_potential_matrix(structure, species, basis, pattern, grid, v_eff_loc,
                                            grad_xc_pot, nspin, &grid_ctx, v_tau_half);
        if (record_scf_timings) {
            prof.scf_vmat_s += elapsed_s(tk);
        }
        if (sym_engine) {
            tk = Clock::now();
            ks.v_sparse = sym_engine->project_matrix(ks.v_sparse, nspin);
            if (record_scf_timings) {
                prof.scf_symmetry_proj_s += elapsed_s(tk);
            }
        }
        ks.h_sparse.assign(static_cast<std::size_t>(n_ch) * nnz_u, 0.0);
        if (!is_nc) {
            for (int s = 0; s < nspin; ++s) {
                const std::size_t off = static_cast<std::size_t>(s) * nnz_u;
                for (std::size_t i = 0; i < nnz_u; ++i) {
                    ks.h_sparse[off + i] = t_eff_sparse[i] + ks.v_sparse[off + i];
                }
            }
        } else {
            for (std::size_t i = 0; i < nnz_u; ++i) {
                ks.h_sparse[0 * nnz_u + i] = t_eff_sparse[i] + ks.v_sparse[0 * nnz_u + i];
                ks.h_sparse[1 * nnz_u + i] = t_eff_sparse[i] + ks.v_sparse[1 * nnz_u + i];
            }
            for (int c = 2; c < 6; ++c) {
                const std::size_t off = static_cast<std::size_t>(c) * nnz_u;
                for (std::size_t i = 0; i < nnz_u; ++i) {
                    ks.h_sparse[off + i] = ks.v_sparse[off + i];
                }
            }
            if (is_soc && h_soc_sparse.size() == 6 * nnz_u) {
                for (std::size_t k = 0; k < 6 * nnz_u; ++k) {
                    ks.h_sparse[k] += h_soc_sparse[k];
                }
            }
        }

        (void)band_e;
        ks.energy.e_kin = sparse_trace_product(nspin, nnz_u, dm, t_eff_sparse);
        if (is_soc && h_soc_sparse.size() == 6 * nnz_u) {
            ks.energy.e_kin += sparse_trace_product(nspin, nnz_u, dm, h_soc_sparse);
        }
        ks.energy.e_na = hres.e_na_pair_ha + hres.e_na_delta_rho_ha;
        ks.energy.e_hartree = hres.e_hartree_delta_ha;
        ks.energy.e_ewald = 0.0;
        ks.energy.e_one_centre_self = hres.e_one_centre_ha;
        ks.energy.e_xc = e_xc;
        ks.energy.e_disp = e_disp_ha;
        ks.energy.e_entropy = entropy_ha;
        ks.energy.e_total = ks.energy.e_kin + ks.energy.e_na + ks.energy.e_hartree +
                            ks.energy.e_ewald + ks.energy.e_one_centre_self + ks.energy.e_xc +
                            ks.energy.e_disp;
        ks.energy.e_free = ks.energy.e_total + ks.energy.e_entropy;
        return ks;
    };

    // Initial Hamiltonian H_0 from neutral free-atom density + atomic spin seed
    std::vector<double> rho_seed(2 * n_pts, 0.0);
    std::vector<double> sig_seed(3 * n_pts, 0.0);
    std::vector<std::array<double, 3>> seed_dir(n_pts, {0.0, 0.0, 1.0});
    for (std::size_t p = 0; p < n_pts; ++p) {
        const double rf = h_free0.rho_free_grid[p];
        if (nspin == 1) {
            rho_seed[p] = 0.5 * rf;
            rho_seed[n_pts + p] = 0.5 * rf;
        } else {
            const auto ia = static_cast<std::size_t>(grid.atom_of_point[p]);
            // A folded spinor mesh means a grey group (time reversal is a symmetry): the density
            // stays paramagnetic, so no spin seed (OPEN_ISSUES R-P1).
            double pol = (is_nc && kgrid.time_reversal_folded) ? 0.0 : 0.05;
            if (!structure.initial_moments.empty()) {
                const auto& m = structure.initial_moments[ia];
                const double z = static_cast<double>(structure.atomic_numbers[ia]);
                if (!is_nc) {
                    pol = std::clamp(m[2] / std::max(z, 1.0), -0.45, 0.45);
                } else {
                    const double m_norm = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
                    if (m_norm > 1.0e-12) {
                        seed_dir[p] = {m[0] / m_norm, m[1] / m_norm, m[2] / m_norm};
                        pol = std::clamp(m_norm / std::max(z, 1.0), 0.0, 0.45);
                    } else {
                        pol = 0.0;
                    }
                }
            }
            rho_seed[p] = 0.5 * (1.0 + pol) * rf;
            rho_seed[n_pts + p] = 0.5 * (1.0 - pol) * rf;
        }
    }
    core::SCFConfig seed_cfg = eff_cfg;
    if (is_mgga) {
        seed_cfg.xc_functional = core::XCFunctional::GgaPbe;
    }
    const core::XCPointwiseResult xc_seed =
        xc_disp.evaluate_pointwise(rho_seed, sig_seed, {}, seed_cfg);
    std::vector<double> v_seed(static_cast<std::size_t>(n_pot) * n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        if (!is_nc) {
            for (int s = 0; s < nspin; ++s) {
                const std::size_t off = static_cast<std::size_t>(s) * n_pts;
                v_seed[off + p] = h_free0.v_free_grid[p] + xc_seed.v_rho[off + p];
            }
        } else {
            const double v0 = 0.5 * (xc_seed.v_rho[p] + xc_seed.v_rho[n_pts + p]);
            const double vb = 0.5 * (xc_seed.v_rho[p] - xc_seed.v_rho[n_pts + p]);
            v_seed[0 * n_pts + p] = h_free0.v_free_grid[p] + v0 + vb * seed_dir[p][2];
            v_seed[1 * n_pts + p] = h_free0.v_free_grid[p] + v0 - vb * seed_dir[p][2];
            v_seed[2 * n_pts + p] = vb * seed_dir[p][0];
            v_seed[3 * n_pts + p] = -vb * seed_dir[p][1];
        }
    }
    std::vector<double> v0_sparse = grid::assemble_potential_matrix(
        structure, species, basis, pattern, grid, v_seed, {}, nspin, &grid_ctx);
    if (sym_engine) {
        v0_sparse = sym_engine->project_matrix(v0_sparse, nspin);
    }
    std::vector<double> h_in(static_cast<std::size_t>(n_ch) * nnz_u, 0.0);
    if (!is_nc) {
        for (int s = 0; s < nspin; ++s) {
            const std::size_t off = static_cast<std::size_t>(s) * nnz_u;
            for (std::size_t i = 0; i < nnz_u; ++i) {
                h_in[off + i] = t_eff_sparse[i] + v0_sparse[off + i];
            }
        }
    } else {
        for (std::size_t i = 0; i < nnz_u; ++i) {
            h_in[0 * nnz_u + i] = t_eff_sparse[i] + v0_sparse[0 * nnz_u + i];
            h_in[1 * nnz_u + i] = t_eff_sparse[i] + v0_sparse[1 * nnz_u + i];
        }
        for (int c = 2; c < 6; ++c) {
            const std::size_t off = static_cast<std::size_t>(c) * nnz_u;
            for (std::size_t i = 0; i < nnz_u; ++i) {
                h_in[off + i] = v0_sparse[off + i];
            }
        }
        if (is_soc && h_soc_sparse.size() == 6 * nnz_u) {
            for (std::size_t k = 0; k < 6 * nnz_u; ++k) {
                h_in[k] += h_soc_sparse[k];
            }
        }
    }

    KrylovSCFMixer mixer(eff_cfg.mixer_kind, nspin, static_cast<int>(pattern.nnz),
                         eff_cfg.spin_mixing_mode, eff_cfg.n_hist, tikhonov_reg);

    AdaptiveControllerState ctrl;
    ctrl.w_base = eff_cfg.w_base;
    ctrl.w_cur = eff_cfg.w_base;
    ctrl.active_temperature_k = eff_cfg.electronic_temperature_k;
    if (eff_cfg.enable_annealing) {
        constexpr double kAnnealFloorHa = 0.01;
        ctrl.active_temperature_k =
            std::max(eff_cfg.electronic_temperature_k, kAnnealFloorHa / core::kKbHartreePerKelvin);
    }

    auto solve_sym_dm = [&](const std::vector<double>& h_cur, double temp_k,
                            bool record_timings = true) -> EigenSolveResult {
        auto tk = Clock::now();
        EigenSolveResult res;
        try {
            res = eigensolver.solve(h_cur, nspin, n_electrons, temp_k);
        } catch (const OverlapFactorError& e) {
            // S(k) not positive definite on the device: host factor (Cholesky, Lowdin fallback)
            // from here on.
            std::cerr << "siesta_kokkos: warning: " << e.what()
                      << "; the overlap is factored on the host\n";
            eigensolver.set_device_factor(false);
            eigensolver.prepare_kpoints(kgrid);
            prof.eigen_device_factor = false;
            res = eigensolver.solve(h_cur, nspin, n_electrons, temp_k);
        }
        if (record_timings) {
            prof.scf_eigensolve_s += elapsed_s(tk);
        }
        if (sym_engine) {
            tk = Clock::now();
            res.dm_sparse = sym_engine->project_matrix(res.dm_sparse, nspin);
            if (!res.edm_sparse.empty()) {
                res.edm_sparse = sym_engine->project_matrix(res.edm_sparse, nspin);
            }
            symmetrize_populations(res);
            if (record_timings) {
                prof.scf_symmetry_proj_s += elapsed_s(tk);
            }
        }
        return res;
    };

    EigenSolveResult sol = solve_sym_dm(h_in, ctrl.active_temperature_k, true);

    // A collinear spin channel without electrons (e.g. an isolated H atom) carries a huge GGA
    // potential (vanishing spin density); Pulay extrapolation of such Hamiltonians oscillates and
    // does not converge (D-016). Mix the density matrix instead, which converges to the same
    // solution.
    if (nspin == 2 && eff_cfg.mixing_mode == core::MixingMode::Hamiltonian) {
        double q_min = 0.0;
        for (int s = 0; s < 2; ++s) {
            double q = 0.0;
            for (std::size_t i = 0; i < nnz_u; ++i) {
                q += sol.dm_sparse[static_cast<std::size_t>(s) * nnz_u + i] * tc_der.overlap[i];
            }
            q_min = (s == 0) ? q : std::min(q_min, q);
        }
        if (q_min < 0.5) {
            eff_cfg.mixing_mode = core::MixingMode::DensityMatrix;
        }
    }
    std::vector<double> dm_in = sol.dm_sparse;
    std::vector<double> dm_prev = sol.dm_sparse;
    double prev_free_e = 0.0;
    double last_scf_free_e = 0.0;
    double harris_energy = 0.0;

    std::optional<core::HostTransferAuditor> transfer_auditor;
    if (options.audit_scf_transfers) {
        transfer_auditor.emplace();
    }

    std::vector<SCFIterationRecord> history;
    history.reserve(static_cast<std::size_t>(std::max(0, eff_cfg.max_scf_iter)));
    // H[D_out] of the last iteration. Nothing changes sol after it is built (the mixer updates
    // h_in or dm_in), so it is the post-SCF evaluation of D-007 and is not rebuilt (R-E6).
    KSBuildOutput last_ks_out;
    bool have_ks_out = false;
    for (int iter = 0; iter < eff_cfg.max_scf_iter; ++iter) {
        if (eff_cfg.mixing_mode == core::MixingMode::DensityMatrix && iter > 0) {
            const KSBuildOutput ks_in = evaluate_ks_from_dm(dm_in, 0.0, sol.entropy_ha, true);
            h_in = ks_in.h_sparse;
            sol = solve_sym_dm(h_in, ctrl.active_temperature_k, true);
        } else if (iter > 0) {
            sol = solve_sym_dm(h_in, ctrl.active_temperature_k, true);
        }

        last_ks_out = evaluate_ks_from_dm(sol.dm_sparse, sol.band_energy_ha, sol.entropy_ha, true);
        have_ks_out = true;
        const KSBuildOutput& ks_out = last_ks_out;

        const double d_max = (iter == 0) ? 1.0
                                         : ((eff_cfg.mixing_mode == core::MixingMode::DensityMatrix)
                                                ? max_abs_diff(sol.dm_sparse, dm_in)
                                                : max_abs_diff(sol.dm_sparse, dm_prev));
        const double h_max = max_abs_diff(ks_out.h_sparse, h_in);
        last_scf_free_e = ks_out.energy.e_free;
        // Harris expansion: E_KS[D_out] + Tr[D_out (H_in - H_out)]
        const double tr_dh_diff =
            sparse_trace_product(nspin, nnz_u, sol.dm_sparse, h_in) -
            sparse_trace_product(nspin, nnz_u, sol.dm_sparse, ks_out.h_sparse);
        harris_energy = last_scf_free_e + tr_dh_diff;

        const double e_diff = (iter == 0) ? 1.0 : std::abs(last_scf_free_e - prev_free_e);
        prev_free_e = last_scf_free_e;

        const AdaptiveStepDecision dec =
            update_adaptive_state(ctrl, eff_cfg, d_max, h_max, e_diff, options.e_tol_ha,
                                  options.enable_adaptive_controller);
        ctrl = dec.next_state;
        history.push_back({iter + 1, last_scf_free_e, harris_energy, d_max, h_max, ctrl.w_cur,
                           ctrl.active_temperature_k});

        if (dec.outcome == core::SCFOutcome::NumericalBreakdown) {
            break;
        }
        if (dec.converged) {
            break;
        }
        if (dec.quarantine_history) {
            mixer.quarantine_to_recent(2);
        }

        t0 = Clock::now();
        if (eff_cfg.mixing_mode == core::MixingMode::Hamiltonian) {
            h_in = mixer.step(h_in, ks_out.h_sparse, ctrl.w_cur, &sol.dm_sparse, last_scf_free_e);
        } else if (iter > 0) {
            dm_in = mixer.step(dm_in, sol.dm_sparse, ctrl.w_cur);
        } else {
            // Iteration 0 has no density-matrix input (dm_in is its own output): a zero residual
            // in the history would make the Pulay matrix singular (OPEN_ISSUES R-A6). Its output is
            // the next input.
            dm_in = sol.dm_sparse;
        }
        prof.scf_mixer_s += elapsed_s(t0);
        dm_prev = sol.dm_sparse;
    }

    if (transfer_auditor.has_value()) {
        prof.scf_device_to_host_copies = transfer_auditor->device_to_host_copies();
        prof.scf_total_deep_copies = transfer_auditor->total_deep_copies();
        transfer_auditor.reset();
    }

    if (!ctrl.converged && ctrl.outcome != core::SCFOutcome::NumericalBreakdown) {
        ctrl.outcome = core::SCFOutcome::IterationCapExhausted;
    }

    // Mandatory non-mixed post-SCF evaluation directly from the final DM_out (D-007): the last
    // iteration's H[D_out] (R-E6), built here only without iterations.
    t0 = Clock::now();
    KSBuildOutput post_scf = // H moved into the result at the end
        have_ks_out ? std::move(last_ks_out)
                    : evaluate_ks_from_dm(sol.dm_sparse, sol.band_energy_ha, sol.entropy_ha, false);
    prof.post_scf_dm_out_s += elapsed_s(t0);
    const double post_free_e = post_scf.energy.e_free;
    const double post_harris = post_free_e +
                               sparse_trace_product(nspin, nnz_u, sol.dm_sparse, h_in) -
                               sparse_trace_product(nspin, nnz_u, sol.dm_sparse, post_scf.h_sparse);

    SCFRunResult result;
    result.state.iteration = ctrl.iteration;
    result.state.fermi_energy = sol.fermi_energy_ha;
    result.state.current_temperature_k = ctrl.active_temperature_k;
    result.state.dm_residual = ctrl.prev_d_max;
    result.state.h_residual = ctrl.prev_h_max;
    result.state.last_scf_free_e = last_scf_free_e;
    result.state.harris_energy =
        (ctrl.outcome == core::SCFOutcome::Converged) ? post_harris : harris_energy;
    result.state.outcome = ctrl.outcome;
    if (nspin >= 2) {
        std::array<double, 3> m_tot = {0.0, 0.0, 0.0};
        for (const auto& mm : sol.magnetic_moments) {
            m_tot[0] += mm[0];
            m_tot[1] += mm[1];
            m_tot[2] += mm[2];
        }
        result.state.total_magnetic_moment = m_tot;
    }

    result.observables.last_scf_free_e = last_scf_free_e;
    result.observables.final_post_scf_free_e = post_free_e;
    result.observables.dm_out_recomputed = true;
    result.observables.harris_energy = result.state.harris_energy;
    result.observables.energy_components = post_scf.energy;
    // Placeholders: forces_stress_computed stays false unless the evaluation below runs (S-2).
    result.observables.forces.assign(static_cast<std::size_t>(structure.n_atoms()),
                                     {0.0, 0.0, 0.0});
    result.observables.forces_stress_computed = false;
    result.observables.mulliken_charges = sol.mulliken_charges;
    result.observables.magnetic_moments = sol.magnetic_moments;
    result.observables.outcome = ctrl.outcome;
    if (options.compute_forces_stress && ctrl.outcome != core::SCFOutcome::NumericalBreakdown &&
        ctrl.outcome != core::SCFOutcome::InvalidInput) {
        t0 = Clock::now();
        const observables::ForceStressReuseCache fs_reuse{&tc_der, &hartree_engine, &h_free0,
                                                          &grid_ctx, multipole_sym.get()};
        const auto fs = observables::compute_variational_forces_and_stress(
            structure, species, basis, pattern, grid, eff_cfg, sol.dm_sparse, sol.edm_sparse,
            dispersion_model, &fs_reuse);
        result.observables.forces = sym_engine ? sym_engine->project_forces(fs.forces) : fs.forces;
        result.observables.stress = sym_engine ? sym_engine->project_stress(fs.stress) : fs.stress;
        result.observables.forces_stress_computed = true;
        prof.forces_stress_s += elapsed_s(t0);
        prof.forces_two_center_s += fs.stage_s[0];
        prof.forces_density_xc_s += fs.stage_s[1];
        prof.forces_hartree_s += fs.stage_s[2];
        prof.forces_hartree_points_s += fs.hartree_stage_s[0];
        prof.forces_hartree_free_field_s += fs.hartree_stage_s[1];
        prof.forces_orbital_grid_s += fs.stage_s[3];
        prof.forces_weights_s += fs.stage_s[4];
    }
    result.observables.validate(structure.n_atoms());

    // Hand over by move what is not used past this point (review S-7): the grid, pattern, basis,
    // H and S were copied before, which raised the peak by their size while the grid context and
    // its orbital cache are still alive. species is the caller's and stays a copy.
    result.dm_out = std::move(sol.dm_sparse);
    result.edm_out = std::move(sol.edm_sparse);
    result.h_out = std::move(post_scf.h_sparse);
    result.s_sparse = std::move(tc_der.overlap);
    result.t_eff_sparse = std::move(t_eff_sparse);
    result.basis = std::move(basis);
    result.pattern = std::move(pattern);
    result.grid = std::move(grid);
    result.species = species;
    result.kgrid = kgrid;
    result.eigenvalues_ha = sol.eigenvalues;
    result.mixing_mode_used = eff_cfg.mixing_mode;
    result.history = std::move(history);
    result.n_electrons = n_electrons;
    result.overlap_rcond_min = eigensolver.min_overlap_rcond();
    result.n_frozen_core_orbitals = eigensolver.n_frozen_orbitals();
    result.overlap_lowdin_kpoints = eigensolver.n_lowdin_fallbacks();
    {
        const EigenStageTimes eig_t1 = eigen_stage_times();
        prof.eigen_dense_s = eig_t1.dense_s - eig_t0.dense_s;
        prof.eigen_device_alloc_s = eig_t1.device_alloc_s - eig_t0.device_alloc_s;
        prof.eigen_device_h2d_s = eig_t1.device_h2d_s - eig_t0.device_h2d_s;
        prof.eigen_device_solve_s = eig_t1.device_solve_s - eig_t0.device_solve_s;
        prof.eigen_device_d2h_s = eig_t1.device_d2h_s - eig_t0.device_d2h_s;
    }
    prof.total_s = elapsed_s(t_total_start);
    result.profile = prof;
    return result;
}

} // namespace siesta_kokkos::scf
