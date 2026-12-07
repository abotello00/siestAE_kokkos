/**
 * @file forces_stress.cpp
 * @brief Implementation of variational analytical forces and virial stress tensor.
 */

#include "siesta_kokkos/observables/forces_stress.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/grid/grid_kernels.hpp"
#include "siesta_kokkos/hartree/multipole_hartree.hpp"
#include "siesta_kokkos/integrals/two_center.hpp"
#include "siesta_kokkos/xc/libxc_bridge.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace siesta_kokkos::observables {

namespace {

void add_forces(std::vector<std::array<double, 3>>& dst,
                const std::vector<std::array<double, 3>>& src) {
    for (std::size_t i = 0; i < dst.size(); ++i) {
        dst[i][0] += src[i][0];
        dst[i][1] += src[i][1];
        dst[i][2] += src[i][2];
    }
}

void add_stress(std::array<double, 9>& dst, const std::array<double, 9>& src) {
    for (std::size_t k = 0; k < 9; ++k) {
        dst[k] += src[k];
    }
}

} // namespace

ForceStressResult compute_variational_forces_and_stress(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const grid::BeckeGrid& grid,
    const core::SCFConfig& config, const std::vector<double>& dm_sparse,
    const std::vector<double>& edm_sparse, const core::IDispersionModel* dispersion,
    const ForceStressReuseCache* reuse) {
    structure.validate();
    config.validate();
    basis.validate();
    pattern.validate();
    for (const auto& sp : species) {
        sp.validate();
    }
    if (config.nspin != 1 && config.nspin != 2 && config.nspin != 4 && config.nspin != 8) {
        throw std::invalid_argument(
            "compute_variational_forces_and_stress supports nspin in {1, 2, 4, 8}.");
    }
    const std::size_t nnz_u = static_cast<std::size_t>(pattern.nnz);
    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    const int nspin = config.nspin;
    const bool is_nc = (nspin == 4 || nspin == 8);
    const int n_ch = is_nc ? 6 : nspin;
    const int n_pot = is_nc ? 4 : nspin;
    if (dm_sparse.size() != static_cast<std::size_t>(n_ch) * nnz_u ||
        edm_sparse.size() != static_cast<std::size_t>(n_ch) * nnz_u) {
        throw std::invalid_argument(
            "dm_sparse and edm_sparse sizes must equal n_ch * pattern.nnz.");
    }
    if (config.dispersion != core::DispersionKind::None && dispersion == nullptr) {
        throw std::invalid_argument(
            "Dispersion model must be provided when SCFConfig::dispersion != None.");
    }

    const int n_atoms = structure.n_atoms();
    const auto nat_u = static_cast<std::size_t>(n_atoms);
    const double omega = structure.volume();
    const auto& A_cell = structure.cell;

    ForceStressResult out;
    using Clock = std::chrono::steady_clock;
    auto t_stage = Clock::now();
    auto lap = [&t_stage]() {
        const auto now = Clock::now();
        const double s = std::chrono::duration<double>(now - t_stage).count();
        t_stage = now;
        return s;
    };
    out.forces.assign(nat_u, {0.0, 0.0, 0.0});
    out.f_two_center.assign(nat_u, {0.0, 0.0, 0.0});
    out.f_orb_grid.assign(nat_u, {0.0, 0.0, 0.0});
    out.f_na_pair.assign(nat_u, {0.0, 0.0, 0.0});
    out.f_free_fields.assign(nat_u, {0.0, 0.0, 0.0});
    out.f_hartree_geom.assign(nat_u, {0.0, 0.0, 0.0});
    out.f_ssf_weight.assign(nat_u, {0.0, 0.0, 0.0});
    out.f_disp.assign(nat_u, {0.0, 0.0, 0.0});

    // 1. Two-center overlap & kinetic Pulay term: -Tr[E dS/dR] + Tr[D dT/dR]
    integrals::TwoCenterDerivativeResult local_tc_der;
    const integrals::TwoCenterDerivativeResult* tc_der_ptr =
        (reuse != nullptr) ? reuse->tc_der : nullptr;
    if (tc_der_ptr == nullptr) {
        const integrals::TwoCenterEngine tc_engine(species);
        local_tc_der = tc_engine.evaluate_with_derivatives(structure, basis, pattern);
        tc_der_ptr = &local_tc_der;
    }
    const integrals::TwoCenterDerivativeResult& tc_der = *tc_der_ptr;
    for (int mu = 0; mu < basis.n_orb; ++mu) {
        const auto muu = static_cast<std::size_t>(mu);
        const int ia_a = basis.atom_of_orb[muu];
        const auto ia_au = static_cast<std::size_t>(ia_a);
        const auto& ra = structure.positions[ia_au];
        for (std::int64_t e = pattern.row_ptr[muu]; e < pattern.row_ptr[muu + 1]; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const int nu = static_cast<int>(pattern.col_idx[eu]);
            const int ia_b = basis.atom_of_orb[static_cast<std::size_t>(nu)];
            const auto ia_bu = static_cast<std::size_t>(ia_b);
            const auto& rb = structure.positions[ia_bu];

            const int s1 = pattern.cell_shifts[3 * eu + 0];
            const int s2 = pattern.cell_shifts[3 * eu + 1];
            const int s3 = pattern.cell_shifts[3 * eu + 2];
            const double rx = rb[0] + s1 * A_cell[0] + s2 * A_cell[3] + s3 * A_cell[6] - ra[0];
            const double ry = rb[1] + s1 * A_cell[1] + s2 * A_cell[4] + s3 * A_cell[7] - ra[1];
            const double rz = rb[2] + s1 * A_cell[2] + s2 * A_cell[5] + s3 * A_cell[8] - ra[2];

            double d_tot = dm_sparse[eu];
            double e_tot = edm_sparse[eu];
            if (nspin >= 2) {
                d_tot += dm_sparse[nnz_u + eu];
                e_tot += edm_sparse[nnz_u + eu];
            }
            const double wx = d_tot * tc_der.d_kinetic[eu][0] - e_tot * tc_der.d_overlap[eu][0];
            const double wy = d_tot * tc_der.d_kinetic[eu][1] - e_tot * tc_der.d_overlap[eu][1];
            const double wz = d_tot * tc_der.d_kinetic[eu][2] - e_tot * tc_der.d_overlap[eu][2];

            out.f_two_center[ia_bu][0] -= wx;
            out.f_two_center[ia_bu][1] -= wy;
            out.f_two_center[ia_bu][2] -= wz;
            out.f_two_center[ia_au][0] += wx;
            out.f_two_center[ia_au][1] += wy;
            out.f_two_center[ia_au][2] += wz;

            const double wvec[3] = {wx, wy, wz};
            const double rvec[3] = {rx, ry, rz};
            for (int al = 0; al < 3; ++al) {
                for (int be = 0; be < 3; ++be) {
                    out.raw_stress_two_center[static_cast<std::size_t>(al + 3 * be)] +=
                        (wvec[al] * rvec[be]) / omega;
                }
            }
        }
    }

    const grid::GridEvalContext* grid_ctx = (reuse != nullptr) ? reuse->grid_ctx : nullptr;

    out.stage_s[0] += lap();
    // 2. Grid electron density, XC pointwise derivatives, and optional ZORA tau_grad
    const bool is_mgga = xc::is_mgga_functional(config);
    const grid::GridDensityResult dens = grid::compute_density_on_grid(
        structure, species, basis, pattern, grid, dm_sparse, nspin, grid_ctx, is_mgga);
    std::vector<double> rho_tot(n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        rho_tot[p] = dens.rho[p] + dens.rho[n_pts + p];
    }

    const xc::XCFunctionalDispatcher xc_disp;
    const core::XCPointwiseResult xcres =
        xc_disp.evaluate_pointwise(dens.rho, dens.sigma, dens.tau, config);
    std::vector<double> v_xc_loc(static_cast<std::size_t>(n_pot) * n_pts, 0.0);
    std::vector<double> grad_xc_pot(static_cast<std::size_t>(3 * n_pot) * n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        if (nspin == 1) {
            v_xc_loc[p] = xcres.v_rho[p];
            const double w_eff = xcres.v_sigma[p];
            const double gx_tot = 2.0 * dens.grad_rho[0 * n_pts + p];
            const double gy_tot = 2.0 * dens.grad_rho[1 * n_pts + p];
            const double gz_tot = 2.0 * dens.grad_rho[2 * n_pts + p];
            grad_xc_pot[0 * n_pts + p] = 2.0 * w_eff * gx_tot;
            grad_xc_pot[1 * n_pts + p] = 2.0 * w_eff * gy_tot;
            grad_xc_pot[2 * n_pts + p] = 2.0 * w_eff * gz_tot;
        } else if (!is_nc) {
            v_xc_loc[0 * n_pts + p] = xcres.v_rho[p];
            v_xc_loc[1 * n_pts + p] = xcres.v_rho[n_pts + p];
            const double v_uu = xcres.v_sigma[0 * n_pts + p];
            const double v_ud = xcres.v_sigma[1 * n_pts + p];
            const double v_dd = xcres.v_sigma[2 * n_pts + p];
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
            const double v0 = 0.5 * (xcres.v_rho[p] + xcres.v_rho[n_pts + p]);
            const double vb = 0.5 * (xcres.v_rho[p] - xcres.v_rho[n_pts + p]);
            v_xc_loc[0 * n_pts + p] = v0 + vb * uz;
            v_xc_loc[1 * n_pts + p] = v0 - vb * uz;
            v_xc_loc[2 * n_pts + p] = vb * ux;
            v_xc_loc[3 * n_pts + p] = -vb * uy;
            const double v_uu = xcres.v_sigma[0 * n_pts + p];
            const double v_ud = xcres.v_sigma[1 * n_pts + p];
            const double v_dd = xcres.v_sigma[2 * n_pts + p];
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

    std::unique_ptr<hartree::MultipoleHartreeEngine> local_hartree_engine;
    const hartree::MultipoleHartreeEngine* hartree_ptr =
        (reuse != nullptr) ? reuse->hartree_engine : nullptr;
    if (hartree_ptr == nullptr) {
        local_hartree_engine = std::make_unique<hartree::MultipoleHartreeEngine>(species);
        hartree_ptr = local_hartree_engine.get();
    }
    const hartree::MultipoleHartreeResult* free_cache_ptr =
        (reuse != nullptr) ? reuse->free_atom_cache : nullptr;
    const hartree::MultipoleSymmetryMap* sym_map_ptr =
        (reuse != nullptr) ? reuse->multipole_sym : nullptr;

    const bool is_zora = (config.relativistic_mode == core::RelativisticMode::AtomicZora ||
                          config.relativistic_mode == core::RelativisticMode::ZoraSoc);
    const bool is_soc = (config.relativistic_mode == core::RelativisticMode::ZoraSoc);
    std::vector<double> k_zora;
    hartree::MultipoleHartreeResult local_free_eval;
    if (is_zora) {
        if (free_cache_ptr == nullptr) {
            local_free_eval = hartree_ptr->evaluate_free_atom_fields(structure, grid);
            free_cache_ptr = &local_free_eval;
        }
        k_zora.assign(n_pts, 0.0);
        const double two_c2 = 2.0 * core::kSpeedOfLightAu * core::kSpeedOfLightAu;
        for (std::size_t p = 0; p < n_pts; ++p) {
            const double v_at = free_cache_ptr->v_zora_grid[p];
            k_zora[p] = v_at / (2.0 * std::max(1.0, two_c2 - v_at));
        }
    }

    // Need orbital-grid result first when is_soc so tau_grad includes tau_soc for hf
    // Wait: hf needs tau_grad BEFORE we have orb_fs, unless we compute tau_grad_scal and
    // for is_soc also include tau_soc! Let's check v_h_sym dependence:
    // Actually v_eff_loc uses hf.eval.v_free_grid + v_h_sym, neither depends on tau_grad!
    // Only f_free_fields / raw_stress_free_fields in hf depend on tau_grad!
    std::vector<double> tau_grad;
    if (is_zora && !is_soc) {
        tau_grad = grid::compute_tau_grad_on_grid(structure, species, basis, pattern, grid,
                                                  dm_sparse, nspin, grid_ctx);
    }

    // Note: if is_soc, we evaluate orb_fs with k_weight_orb AFTER building v_eff_loc via
    // hf(tau_grad={}) OR we evaluate hf first for scalar fields? Better: compute tau_grad (scalar
    // + soc) cleanly once by running orb_fs ONLY AFTER v_eff_loc! Wait: for is_soc, v_eff_loc only
    // needs hres (not evaluate_with_forces(tau_grad)), so we can evaluate h_free + hres, or call
    // evaluate_with_forces with complete tau_grad by passing temporary v_eff_loc? Wait: evaluate
    // orb_fs using hres first! Look: hartree_ptr->evaluate gives exact delta_vh_grid, and
    // evaluate_with_forces uses hf.eval.v_free_grid + 0.5*(delta_vh + phi_adj) where phi_adj ONLY
    // comes from delta_rho (not tau_grad)! Look at multipole_hartree.cpp! Let's keep is_zora &&
    // !is_soc unchanged and for is_soc compute full tau_grad via a quick helper or orb_fs!
    out.stage_s[1] += lap();
    const hartree::MultipoleHartreeForceData hf_prelim =
        hartree_ptr->evaluate_with_forces(structure, grid, rho_tot, config, tau_grad,
                                          is_zora && !is_soc, 0.0, free_cache_ptr, sym_map_ptr);
    out.stage_s[2] += lap();

    std::vector<double> v_h_sym(n_pts, 0.0);
    std::vector<double> delta_rho(n_pts, 0.0);
    std::vector<double> k_weight_orb;
    if (is_zora || is_mgga) {
        k_weight_orb.assign(static_cast<std::size_t>(n_pot) * n_pts, 0.0);
    }
    std::vector<double> v_eff_loc(static_cast<std::size_t>(n_pot) * n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        v_h_sym[p] = 0.5 * (hf_prelim.eval.delta_vh_grid[p] + hf_prelim.phi_adj_grid[p]);
        delta_rho[p] = rho_tot[p] - hf_prelim.eval.rho_free_grid[p];
        const double kz_p = is_zora ? k_zora[p] : 0.0;
        const double v_es = hf_prelim.eval.v_free_grid[p] + v_h_sym[p];
        if (!is_nc) {
            for (int s = 0; s < nspin; ++s) {
                const std::size_t off = static_cast<std::size_t>(s) * n_pts;
                v_eff_loc[off + p] = v_es + v_xc_loc[off + p];
                if (is_zora || is_mgga) {
                    const double vt_p = is_mgga ? (0.5 * xcres.v_tau[off + p]) : 0.0;
                    k_weight_orb[off + p] = kz_p + vt_p;
                }
            }
        } else {
            v_eff_loc[0 * n_pts + p] = v_es + v_xc_loc[0 * n_pts + p];
            v_eff_loc[1 * n_pts + p] = v_es + v_xc_loc[1 * n_pts + p];
            v_eff_loc[2 * n_pts + p] = v_xc_loc[2 * n_pts + p];
            v_eff_loc[3 * n_pts + p] = v_xc_loc[3 * n_pts + p];
            if (is_zora || is_mgga) {
                double vt0 = 0.0, vtb = 0.0, ux = 0.0, uy = 0.0, uz = 0.0;
                if (is_mgga) {
                    ux = dens.spin_axis[0 * n_pts + p];
                    uy = dens.spin_axis[1 * n_pts + p];
                    uz = dens.spin_axis[2 * n_pts + p];
                    const double vtp = 0.5 * xcres.v_tau[p];
                    const double vtm = 0.5 * xcres.v_tau[n_pts + p];
                    vt0 = 0.5 * (vtp + vtm);
                    vtb = 0.5 * (vtp - vtm);
                }
                k_weight_orb[0 * n_pts + p] = kz_p + vt0 + vtb * uz;
                k_weight_orb[1 * n_pts + p] = kz_p + vt0 - vtb * uz;
                k_weight_orb[2 * n_pts + p] = vtb * ux;
                k_weight_orb[3 * n_pts + p] = -vtb * uy;
            }
        }
    }

    // 4. Orbital-on-grid gradient/Hessian Pulay forces and strain virial
    const grid::OrbitalGridForceStress orb_fs = grid::compute_orbital_grid_forces_stress(
        structure, species, basis, pattern, grid, dm_sparse, v_eff_loc, grad_xc_pot, k_weight_orb,
        nspin, grid_ctx, is_soc, k_zora);
    out.f_orb_grid = orb_fs.forces;
    out.raw_stress_orb_grid = orb_fs.raw_stress;
    out.stage_s[3] += lap();

    const hartree::MultipoleHartreeForceData hf =
        is_soc
            ? hartree_ptr->evaluate_with_forces(structure, grid, rho_tot, config, orb_fs.tau_grad,
                                                true, 0.0, free_cache_ptr, sym_map_ptr)
            : hf_prelim;
    out.stage_s[2] += lap();
    out.hartree_stage_s[0] = hf.eval.stage_s[1];
    out.hartree_stage_s[1] = hf.free_field_s;
    out.f_na_pair = hf.f_na_pair;
    out.raw_stress_na_pair = hf.raw_stress_na_pair;
    out.f_free_fields = hf.f_free_fields;
    out.raw_stress_free_fields = hf.raw_stress_free_fields;
    out.f_hartree_geom = hf.f_hartree_geom;
    out.raw_stress_hartree_geom = hf.raw_stress_hartree_geom;

    const std::vector<double>& tau_eff_ref = is_soc ? orb_fs.tau_grad : tau_grad;

    // 5. Exact Becke/SSF partition-weight derivatives
    std::vector<grid::LebedevRule> atom_leb(nat_u);
    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto iu = static_cast<std::size_t>(ia);
        atom_leb[iu] = grid::lebedev_rule(grid.atom_n_ang[iu]);
    }
    std::vector<double> e_wt(n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        const double e_zora_p = is_zora ? (k_zora[p] * tau_eff_ref[p]) : 0.0;
        e_wt[p] =
            e_zora_p + (hf.eval.v_free_grid[p] + v_h_sym[p]) * delta_rho[p] + xcres.exc_density[p];
    }

    const std::int64_t n_chunks =
        std::min<std::int64_t>(std::max<std::int64_t>(1, grid.n_points), 64);
    struct ChunkSSF {
        std::vector<std::array<double, 3>> f;
        std::array<double, 9> raw_stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    };
    std::vector<ChunkSSF> schunks(static_cast<std::size_t>(n_chunks));
    for (auto& ch : schunks) {
        ch.f.assign(nat_u, {0.0, 0.0, 0.0});
    }

    Kokkos::parallel_for(
        "siesta_kokkos_ssf_forces",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_chunks),
        [&](const std::int64_t cid) {
            auto& ch = schunks[static_cast<std::size_t>(cid)];
            const std::int64_t p_beg = (cid * grid.n_points) / n_chunks;
            const std::int64_t p_end = ((cid + 1) * grid.n_points) / n_chunks;

            for (std::int64_t p = p_beg; p < p_end; ++p) {
                const auto pu = static_cast<std::size_t>(p);
                const int ia_owner = grid.atom_of_point[pu];
                const auto ia_ownu = static_cast<std::size_t>(ia_owner);
                const auto iru = static_cast<std::size_t>(grid.rad_idx_of_point[pu]);
                const auto iau = static_cast<std::size_t>(grid.ang_idx_of_point[pu]);
                const double atom_scale = (ia_ownu < grid.atom_weight_scale.size() &&
                                           grid.atom_weight_scale[ia_ownu] > 0.0)
                                              ? grid.atom_weight_scale[ia_ownu]
                                              : 1.0;
                const double w_no_ssf =
                    atom_scale * grid.atom_w_rad[ia_ownu][iru] * atom_leb[ia_ownu].weights[iau];
                const double coeff = w_no_ssf * e_wt[pu];
                if (std::abs(coeff) < 1.0e-18) {
                    continue;
                }
                const grid::SSFDerivativeResult ssf =
                    grid::eval_ssf_weight_and_grad(structure, ia_owner, grid.coords[pu]);
                for (std::size_t k = 0; k < nat_u; ++k) {
                    ch.f[k][0] -= coeff * ssf.d_pos[k][0];
                    ch.f[k][1] -= coeff * ssf.d_pos[k][1];
                    ch.f[k][2] -= coeff * ssf.d_pos[k][2];
                }
                const double coeff_v = coeff / omega;
                for (int al = 0; al < 3; ++al) {
                    for (int be = 0; be < 3; ++be) {
                        // SSFDerivativeResult::d_strain is row-major [3*al + be]; stress is
                        // column-major [al + 3*be].
                        ch.raw_stress[static_cast<std::size_t>(al + 3 * be)] +=
                            coeff_v * ssf.d_strain[static_cast<std::size_t>(3 * al + be)];
                    }
                }
            }
        });
    Kokkos::fence();

    for (const auto& ch : schunks) {
        add_forces(out.f_ssf_weight, ch.f);
        add_stress(out.raw_stress_ssf_weight, ch.raw_stress);
    }

    // 6. Optional dispersion contribution
    if (dispersion != nullptr && config.dispersion != core::DispersionKind::None) {
        const core::DispersionResult dres = dispersion->evaluate(structure, config);
        if (dres.forces.size() == nat_u) {
            out.f_disp = dres.forces;
        }
        out.raw_stress_disp = dres.stress;
    }

    out.stage_s[4] += lap();
    // 7. Combine total forces, raw strain tensor, and symmetrized virial stress
    add_forces(out.forces, out.f_two_center);
    add_forces(out.forces, out.f_orb_grid);
    add_forces(out.forces, out.f_na_pair);
    add_forces(out.forces, out.f_free_fields);
    add_forces(out.forces, out.f_hartree_geom);
    add_forces(out.forces, out.f_ssf_weight);
    add_forces(out.forces, out.f_disp);

    add_stress(out.raw_stress, out.raw_stress_two_center);
    add_stress(out.raw_stress, out.raw_stress_orb_grid);
    add_stress(out.raw_stress, out.raw_stress_na_pair);
    add_stress(out.raw_stress, out.raw_stress_free_fields);
    add_stress(out.raw_stress, out.raw_stress_hartree_geom);
    add_stress(out.raw_stress, out.raw_stress_ssf_weight);
    add_stress(out.raw_stress, out.raw_stress_disp);

    for (int al = 0; al < 3; ++al) {
        for (int be = 0; be < 3; ++be) {
            const auto i_ab = static_cast<std::size_t>(al + 3 * be);
            const auto i_ba = static_cast<std::size_t>(be + 3 * al);
            out.stress[i_ab] = 0.5 * (out.raw_stress[i_ab] + out.raw_stress[i_ba]);
        }
    }
    return out;
}

VariationalObservableEvaluator::VariationalObservableEvaluator(
    std::vector<core::SpeciesData> species, core::BasisData basis, core::SparsePattern pattern,
    grid::BeckeGrid grid, std::vector<double> dm_sparse, std::vector<double> edm_sparse,
    core::Observables base_observables, const core::IDispersionModel* dispersion)
    : species_(std::move(species)), basis_(std::move(basis)), pattern_(std::move(pattern)),
      grid_(std::move(grid)), dm_sparse_(std::move(dm_sparse)), edm_sparse_(std::move(edm_sparse)),
      base_observables_(std::move(base_observables)), dispersion_(dispersion) {}

core::Observables
VariationalObservableEvaluator::evaluate_post_scf(const core::Structure& structure,
                                                  const core::SCFConfig& config,
                                                  const core::SCFState& state) const {
    structure.validate();
    config.validate();

    core::Observables obs = base_observables_;
    obs.outcome = state.outcome;
    obs.last_scf_free_e = state.last_scf_free_e;
    obs.harris_energy = state.harris_energy;

    if (obs.outcome != core::SCFOutcome::NumericalBreakdown &&
        obs.outcome != core::SCFOutcome::InvalidInput) {
        const ForceStressResult fs =
            compute_variational_forces_and_stress(structure, species_, basis_, pattern_, grid_,
                                                  config, dm_sparse_, edm_sparse_, dispersion_);
        obs.forces = fs.forces;
        obs.stress = fs.stress;
    } else {
        obs.forces.assign(static_cast<std::size_t>(structure.n_atoms()), {0.0, 0.0, 0.0});
        obs.stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    }

    obs.validate(structure.n_atoms());
    return obs;
}

} // namespace siesta_kokkos::observables
