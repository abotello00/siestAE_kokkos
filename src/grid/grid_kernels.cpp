/**
 * @file grid_kernels.cpp
 * @brief Batched BLAS-3 GEMM Becke-grid density and potential matrix assembly kernels.
 */

#include "siesta_kokkos/grid/grid_kernels.hpp"
#include "grid_device.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/math_utils.hpp"

#include <Kokkos_Core.hpp>

#include "../core/cblas_header.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <unistd.h>

namespace siesta_kokkos::grid {

namespace {

std::vector<const core::RadialTable*>
build_orb_radial_ptrs(const core::Structure& structure,
                      const std::vector<core::SpeciesData>& species, const core::BasisData& basis) {
    const int n_atoms = structure.n_atoms();
    std::vector<std::vector<const core::RadialTable*>> sp_ptrs(species.size());
    for (std::size_t isp = 0; isp < species.size(); ++isp) {
        const auto& sp = species[isp];
        for (const auto& tbl : sp.core_orbitals) {
            for (int m = -tbl.l; m <= tbl.l; ++m) {
                sp_ptrs[isp].push_back(&tbl);
            }
        }
        for (const auto& tbl : sp.valence_orbitals) {
            for (int m = -tbl.l; m <= tbl.l; ++m) {
                sp_ptrs[isp].push_back(&tbl);
            }
        }
    }

    std::vector<int> atom_cursor(static_cast<std::size_t>(n_atoms), 0);
    std::vector<const core::RadialTable*> out(static_cast<std::size_t>(basis.n_orb), nullptr);
    for (int mu = 0; mu < basis.n_orb; ++mu) {
        const auto muu = static_cast<std::size_t>(mu);
        const int ia = basis.atom_of_orb[muu];
        const int isp = basis.species_of_orb[muu];
        const int local = atom_cursor[static_cast<std::size_t>(ia)]++;
        out[muu] = sp_ptrs[static_cast<std::size_t>(isp)][static_cast<std::size_t>(local)];
    }
    return out;
}

std::int64_t find_csr_edge(const core::SparsePattern& pattern, int mu, int nu, int dn1, int dn2,
                           int dn3) {
    const std::int64_t beg = pattern.row_ptr[static_cast<std::size_t>(mu)];
    const std::int64_t end = pattern.row_ptr[static_cast<std::size_t>(mu + 1)];
    const auto target = std::tie(nu, dn1, dn2, dn3);
    std::int64_t lo = beg;
    std::int64_t hi = end;
    while (lo < hi) {
        const std::int64_t mid = lo + (hi - lo) / 2;
        const auto mu_idx = static_cast<std::size_t>(mid);
        const int col = static_cast<int>(pattern.col_idx[mu_idx]);
        const int s1 = pattern.cell_shifts[3 * mu_idx + 0];
        const int s2 = pattern.cell_shifts[3 * mu_idx + 1];
        const int s3 = pattern.cell_shifts[3 * mu_idx + 2];
        const auto cur = std::tie(col, s1, s2, s3);
        if (cur < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < end) {
        const auto lu = static_cast<std::size_t>(lo);
        if (pattern.col_idx[lu] == nu && pattern.cell_shifts[3 * lu + 0] == dn1 &&
            pattern.cell_shifts[3 * lu + 1] == dn2 && pattern.cell_shifts[3 * lu + 2] == dn3) {
            return lo;
        }
    }
    return -1;
}

void gemm_nn(int M, int N, int K, const double* A, int lda, const double* B, int ldb, double* C,
             int ldc) {
#if SIESTA_KOKKOS_HAS_BLAS
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0, A, lda, B, ldb, 0.0, C,
                ldc);
#else
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                s += A[i * lda + k] * B[k * ldb + j];
            }
            C[i * ldc + j] = s;
        }
    }
#endif
}

void gemm_nt(int M, int N, int K, const double* A, int lda, const double* B, int ldb, double* C,
             int ldc) {
#if SIESTA_KOKKOS_HAS_BLAS
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0, A, lda, B, ldb, 0.0, C, ldc);
#else
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                s += A[i * lda + k] * B[j * ldb + k];
            }
            C[i * ldc + j] = s;
        }
    }
#endif
}

void eval_batch_orbitals_into(const core::Structure& structure,
                              const std::vector<const core::RadialTable*>& orb_ptrs,
                              const core::BasisData& basis, const BeckeGrid& grid,
                              std::int64_t batch_idx, double* phi_dst, double* grad_phi_dst,
                              double* hess_phi_dst = nullptr) {
    const auto bu = static_cast<std::size_t>(batch_idx);
    const std::int64_t p_beg = grid.batch_plan.batch_point_offsets[bu];
    const std::int64_t p_end = grid.batch_plan.batch_point_offsets[bu + 1];
    const std::int64_t o_beg = grid.batch_plan.batch_orb_offsets[bu];
    const std::int64_t o_end = grid.batch_plan.batch_orb_offsets[bu + 1];
    const std::size_t n_pts = static_cast<std::size_t>(p_end - p_beg);
    const std::size_t n_act = static_cast<std::size_t>(o_end - o_beg);

    const bool need_hess = (hess_phi_dst != nullptr);
    const bool need_grad = (grad_phi_dst != nullptr) || need_hess;
    if (phi_dst != nullptr) {
        std::fill_n(phi_dst, n_act * n_pts, 0.0);
    }
    if (grad_phi_dst != nullptr) {
        std::fill_n(grad_phi_dst, 3 * n_act * n_pts, 0.0);
    }
    if (need_hess) {
        std::fill_n(hess_phi_dst, 6 * n_act * n_pts, 0.0);
    }
    if (n_pts == 0 || n_act == 0) {
        return;
    }

    const auto& A = structure.cell;
    constexpr int kNShMax = (core::kMaxHarmonicL + 1) * (core::kMaxHarmonicL + 1);
    double c_lm[kNShMax];
    double dc_lm[3 * kNShMax];
    double d2c_lm[6 * kNShMax];
    double* dc_ptr = need_grad ? dc_lm : nullptr;
    double* d2c_ptr = need_hess ? d2c_lm : nullptr;

    std::size_t a = 0;
    while (a < n_act) {
        const auto& e0 = grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a];
        const int ia0 = basis.atom_of_orb[static_cast<std::size_t>(e0.orb_idx)];
        const auto sh0 = e0.shift;

        std::size_t grp_end = a + 1;
        int l_max_grp = basis.l_of_orb[static_cast<std::size_t>(e0.orb_idx)];
        double rc2_max = orb_ptrs[static_cast<std::size_t>(e0.orb_idx)]->r_cut *
                         orb_ptrs[static_cast<std::size_t>(e0.orb_idx)]->r_cut;
        while (grp_end < n_act) {
            const auto& eg = grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + grp_end];
            const auto mug = static_cast<std::size_t>(eg.orb_idx);
            if (basis.atom_of_orb[mug] != ia0 || eg.shift != sh0) {
                break;
            }
            l_max_grp = std::max(l_max_grp, basis.l_of_orb[mug]);
            const double rc = orb_ptrs[mug]->r_cut;
            rc2_max = std::max(rc2_max, rc * rc);
            ++grp_end;
        }

        const auto& ra = structure.positions[static_cast<std::size_t>(ia0)];
        const double ox = ra[0] + sh0[0] * A[0] + sh0[1] * A[3] + sh0[2] * A[6];
        const double oy = ra[1] + sh0[0] * A[1] + sh0[1] * A[4] + sh0[2] * A[7];
        const double oz = ra[2] + sh0[0] * A[2] + sh0[1] * A[5] + sh0[2] * A[8];

        for (std::size_t p = 0; p < n_pts; ++p) {
            const auto& pt = grid.coords[static_cast<std::size_t>(p_beg) + p];
            const double rx = pt[0] - ox;
            const double ry = pt[1] - oy;
            const double rz = pt[2] - oz;
            const double r2 = rx * rx + ry * ry + rz * rz;
            if (r2 >= rc2_max) {
                continue;
            }
            const double r = std::sqrt(r2);
            if (need_hess) {
                core::real_solid_harmonics_and_hess(rx, ry, rz, l_max_grp, c_lm, dc_ptr, d2c_ptr);
            } else {
                core::real_solid_harmonics_and_grad(rx, ry, rz, l_max_grp, c_lm, dc_ptr);
            }

            const core::RadialTable* cached_tbl = nullptr;
            double f_rad = 0.0;
            double dfdr = 0.0;
            double d2fdr2 = 0.0;
            const double c1_pref = (need_grad && r > 1.0e-12) ? (1.0 / r) : 0.0;
            const double inv_r2 = (need_hess && r > 1.0e-12) ? (1.0 / r2) : 0.0;
            const double rvec[3] = {rx, ry, rz};
            constexpr int kPairA[6] = {0, 0, 0, 1, 1, 2};
            constexpr int kPairB[6] = {0, 1, 2, 1, 2, 2};

            for (std::size_t k = a; k < grp_end; ++k) {
                const int mu = grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + k].orb_idx;
                const auto muu = static_cast<std::size_t>(mu);
                const core::RadialTable* tbl = orb_ptrs[muu];
                if (r2 >= tbl->r_cut * tbl->r_cut) {
                    continue;
                }
                if (tbl != cached_tbl) {
                    f_rad = core::eval_radial_table(*tbl, r, need_grad ? &dfdr : nullptr,
                                                    need_hess ? &d2fdr2 : nullptr);
                    cached_tbl = tbl;
                }
                const int l = basis.l_of_orb[muu];
                const int m = basis.m_of_orb[muu];
                const int cidx = l * l + (m + l);
                const double clm = c_lm[cidx];
                if (phi_dst != nullptr) {
                    phi_dst[k * n_pts + p] = f_rad * clm;
                }

                if (grad_phi_dst != nullptr) {
                    double gx = f_rad * dc_lm[3 * cidx + 0];
                    double gy = f_rad * dc_lm[3 * cidx + 1];
                    double gz = f_rad * dc_lm[3 * cidx + 2];
                    if (r > 1.0e-12) {
                        const double rad_fac = (dfdr * c1_pref) * clm;
                        gx += rad_fac * rx;
                        gy += rad_fac * ry;
                        gz += rad_fac * rz;
                    }
                    grad_phi_dst[0 * n_act * n_pts + k * n_pts + p] = gx;
                    grad_phi_dst[1 * n_act * n_pts + k * n_pts + p] = gy;
                    grad_phi_dst[2 * n_act * n_pts + k * n_pts + p] = gz;
                }

                if (need_hess) {
                    const double c1 = (r > 1.0e-12) ? (dfdr * c1_pref) : 0.0;
                    const double c2 = (r > 1.0e-12) ? ((d2fdr2 - c1) * inv_r2) : 0.0;
                    const double* dc = &dc_lm[3 * cidx];
                    const double* d2c = &d2c_lm[6 * cidx];
                    for (int h = 0; h < 6; ++h) {
                        const int al = kPairA[h];
                        const int be = kPairB[h];
                        double hab = f_rad * d2c[h];
                        if (r > 1.0e-12) {
                            const double delta_ab = (al == be) ? clm : 0.0;
                            hab += c1 * (rvec[al] * dc[be] + rvec[be] * dc[al] + delta_ab) +
                                   c2 * rvec[al] * rvec[be] * clm;
                        }
                        hess_phi_dst[static_cast<std::size_t>(h) * n_act * n_pts + k * n_pts + p] =
                            hab;
                    }
                }
            }
        }
        a = grp_end;
    }
}

void eval_batch_orbitals_with_ptrs(const core::Structure& structure,
                                   const std::vector<const core::RadialTable*>& orb_ptrs,
                                   const core::BasisData& basis, const BeckeGrid& grid,
                                   std::int64_t batch_idx, std::vector<double>& phi_out,
                                   std::vector<double>* grad_phi_out,
                                   std::vector<double>* hess_phi_out = nullptr) {
    const auto bu = static_cast<std::size_t>(batch_idx);
    const std::size_t n_pts = static_cast<std::size_t>(grid.batch_plan.batch_point_offsets[bu + 1] -
                                                       grid.batch_plan.batch_point_offsets[bu]);
    const std::size_t n_act = static_cast<std::size_t>(grid.batch_plan.batch_orb_offsets[bu + 1] -
                                                       grid.batch_plan.batch_orb_offsets[bu]);

    phi_out.resize(n_act * n_pts);
    double* grad_dst = nullptr;
    if (grad_phi_out != nullptr) {
        grad_phi_out->resize(3 * n_act * n_pts);
        grad_dst = grad_phi_out->data();
    }
    double* hess_dst = nullptr;
    if (hess_phi_out != nullptr) {
        hess_phi_out->resize(6 * n_act * n_pts);
        hess_dst = hess_phi_out->data();
    }
    eval_batch_orbitals_into(structure, orb_ptrs, basis, grid, batch_idx, phi_out.data(), grad_dst,
                             hess_dst);
}

/// One staged streaming chunk. `phi` / `grad` point into the pinned host ping-pong slot and are
/// read by the `HostExecSpace` grid consumers (density, vmat, kinetic, ZORA-SOC, tau).
struct StreamChunkBuffers {
    std::int64_t b_beg = 0;
    std::int64_t b_end = 0;
    std::vector<std::int64_t> local_phi_offsets;
    const double* phi = nullptr;
    const double* grad = nullptr;
};

StreamChunkBuffers stage_stream_chunk(const core::Structure& structure,
                                      const std::vector<const core::RadialTable*>& orb_ptrs,
                                      const core::BasisData& basis, const BeckeGrid& grid,
                                      const GridEvalContext& ctx, int chunk_idx, bool need_grad) {
    StreamChunkBuffers sb;
    const std::int64_t n_batches = grid.batch_plan.n_batches;
    const auto chunk_b = static_cast<std::int64_t>(ctx.stream_chunk_batches);
    sb.b_beg = static_cast<std::int64_t>(chunk_idx) * chunk_b;
    sb.b_end = std::min(n_batches, sb.b_beg + chunk_b);
    const std::int64_t chunk_n = sb.b_end - sb.b_beg;
    sb.local_phi_offsets.assign(static_cast<std::size_t>(chunk_n), 0);

    std::int64_t elem_cursor = 0;
    for (std::int64_t b = sb.b_beg; b < sb.b_end; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        sb.local_phi_offsets[static_cast<std::size_t>(b - sb.b_beg)] = elem_cursor;
        const std::int64_t n_pts_b =
            grid.batch_plan.batch_point_offsets[bu + 1] - grid.batch_plan.batch_point_offsets[bu];
        const std::int64_t n_act =
            grid.batch_plan.batch_orb_offsets[bu + 1] - grid.batch_plan.batch_orb_offsets[bu];
        elem_cursor += n_pts_b * n_act;
    }

    const auto slot = static_cast<std::size_t>(chunk_idx & 1);
    if (elem_cursor == 0) {
        sb.phi = ctx.pinned_phi[slot].data();
        sb.grad = ctx.pinned_grad[slot].data();
        return sb;
    }

    const auto& h_phi = ctx.pinned_phi[slot];
    const auto& h_grad = ctx.pinned_grad[slot];
    double* h_phi_ptr = h_phi.data();
    double* h_grad_ptr = need_grad ? h_grad.data() : nullptr;

    Kokkos::parallel_for(
        "siesta_kokkos_stage_orb_chunk",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(sb.b_beg,
                                                                                    sb.b_end),
        [&](const std::int64_t b) {
            const std::int64_t off = sb.local_phi_offsets[static_cast<std::size_t>(b - sb.b_beg)];
            double* g_dst = need_grad ? (h_grad_ptr + 3 * off) : nullptr;
            eval_batch_orbitals_into(structure, orb_ptrs, basis, grid, b, h_phi_ptr + off, g_dst);
        });
    Kokkos::fence();

    // All consumers of a streamed chunk run on HostExecSpace, so they read the pinned host slot
    // directly. (Handing them a DeviceMemSpace copy segfaulted on discrete GPUs, where device
    // memory is not host-addressable; the H2D copy was dead work on every backend.)
    sb.phi = h_phi_ptr;
    sb.grad = need_grad ? h_grad_ptr : nullptr;
    return sb;
}

// Number of batch blocks with private sparse-matrix accumulators: up to 64 (enough for dynamic
// load balance), fewer when the copies would exceed 256 MB; depends on the system only, so the
// summation order does not depend on the number of threads.
std::int64_t vmat_block_count(std::int64_t n_batches, std::size_t acc_len) {
    constexpr std::size_t kBudgetBytes = 256ULL * 1024ULL * 1024ULL;
    constexpr std::int64_t kMaxBlocks = 64;
    const std::size_t bytes = std::max<std::size_t>(acc_len, 1) * sizeof(double);
    const auto fit = static_cast<std::int64_t>(kBudgetBytes / bytes);
    return std::max<std::int64_t>(1, std::min({kMaxBlocks, n_batches, fit}));
}

// out[i] += sum over blocks (in block order) of acc[blk][i] for i < acc length, parallel over i
// (the non-collinear potential matrix has 6 channels, of which the first 4 are accumulated).
void sum_block_accumulators(const std::vector<std::vector<double>>& acc, std::vector<double>& out) {
    if (acc.empty()) {
        return;
    }
    if (acc.front().size() > out.size()) {
        throw std::logic_error("sum_block_accumulators: accumulator longer than output.");
    }
    const auto n = static_cast<std::int64_t>(acc.front().size());
    Kokkos::parallel_for("siesta_kokkos_sum_blocks", Kokkos::RangePolicy<core::HostExecSpace>(0, n),
                         [&](const std::int64_t i) {
                             const auto iu = static_cast<std::size_t>(i);
                             double s = out[iu];
                             for (const auto& a : acc) {
                                 s += a[iu];
                             }
                             out[iu] = s;
                         });
    Kokkos::fence();
}

} // namespace

namespace {

/// Packs (atom I, atom J, relative shift) into one key; atoms < 2^20, |shift| < 128.
std::uint64_t edge_block_key(int ia, int ja, int d1, int d2, int d3) {
    if (ia >= (1 << 20) || ja >= (1 << 20) || std::abs(d1) > 127 || std::abs(d2) > 127 ||
        std::abs(d3) > 127) {
        throw std::out_of_range("edge_block_key: atom index or lattice shift out of range");
    }
    return (static_cast<std::uint64_t>(ia) << 44) | (static_cast<std::uint64_t>(ja) << 24) |
           (static_cast<std::uint64_t>(d1 + 128) << 16) |
           (static_cast<std::uint64_t>(d2 + 128) << 8) | static_cast<std::uint64_t>(d3 + 128);
}

/// Compact CSR edge tables of a GridEvalContext (OPEN_ISSUES C7): one dense block of row offsets
/// per (atom pair, relative shift) of the pattern, and per batch its (shift, atom) groups with the
/// block id of every group pair.
void build_edge_tables(const core::Structure& structure, const core::BasisData& basis,
                       const core::SparsePattern& pattern, const BeckeGrid& grid,
                       GridEvalContext& ctx) {
    const auto n_orb_u = static_cast<std::size_t>(basis.n_orb);
    std::vector<std::int32_t> atom_norb(static_cast<std::size_t>(structure.n_atoms()), 0);
    ctx.orb_local.assign(n_orb_u, 0);
    for (std::size_t mu = 0; mu < n_orb_u; ++mu) {
        ctx.orb_local[mu] = atom_norb[static_cast<std::size_t>(basis.atom_of_orb[mu])]++;
    }
    std::unordered_map<std::uint64_t, std::int32_t> block_id;
    ctx.block_start.clear();
    ctx.block_ncols.clear();
    ctx.block_offsets.clear();
    for (std::size_t mu = 0; mu < n_orb_u; ++mu) {
        const int ia = basis.atom_of_orb[mu];
        const std::int64_t r0 = pattern.row_ptr[mu];
        const std::int64_t r1 = pattern.row_ptr[mu + 1];
        for (std::int64_t e = r0; e < r1; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const auto nu = static_cast<std::size_t>(pattern.col_idx[eu]);
            const int ja = basis.atom_of_orb[nu];
            const std::uint64_t key =
                edge_block_key(ia, ja, pattern.cell_shifts[3 * eu + 0],
                               pattern.cell_shifts[3 * eu + 1], pattern.cell_shifts[3 * eu + 2]);
            auto it = block_id.find(key);
            if (it == block_id.end()) {
                const auto id = static_cast<std::int32_t>(ctx.block_start.size());
                const std::int32_t ni = atom_norb[static_cast<std::size_t>(ia)];
                const std::int32_t nj = atom_norb[static_cast<std::size_t>(ja)];
                ctx.block_start.push_back(static_cast<std::int64_t>(ctx.block_offsets.size()));
                ctx.block_ncols.push_back(nj);
                ctx.block_offsets.resize(ctx.block_offsets.size() +
                                             static_cast<std::size_t>(ni) *
                                                 static_cast<std::size_t>(nj),
                                         -1);
                it = block_id.emplace(key, id).first;
            }
            const auto id = static_cast<std::size_t>(it->second);
            const auto idx = static_cast<std::size_t>(ctx.block_start[id]) +
                             static_cast<std::size_t>(ctx.orb_local[mu]) *
                                 static_cast<std::size_t>(ctx.block_ncols[id]) +
                             static_cast<std::size_t>(ctx.orb_local[nu]);
            ctx.block_offsets[idx] = static_cast<std::int32_t>(e - r0);
        }
    }

    const auto nb_u = static_cast<std::size_t>(grid.batch_plan.n_batches);
    ctx.batch_group_first.assign(nb_u, {});
    ctx.batch_pair_block.assign(nb_u, {});
    Kokkos::parallel_for(
        "siesta_kokkos_build_edge_groups",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
            0, grid.batch_plan.n_batches),
        [&](const std::int64_t b) {
            const auto bu = static_cast<std::size_t>(b);
            const std::int64_t o_beg = grid.batch_plan.batch_orb_offsets[bu];
            const auto n_act =
                static_cast<std::int32_t>(grid.batch_plan.batch_orb_offsets[bu + 1] - o_beg);
            auto& gf = ctx.batch_group_first[bu];
            std::vector<int> g_atom;
            std::vector<std::array<int, 3>> g_shift;
            for (std::int32_t a = 0; a < n_act; ++a) {
                const auto& e = grid.batch_active_orbs[static_cast<std::size_t>(o_beg + a)];
                const int ia = basis.atom_of_orb[static_cast<std::size_t>(e.orb_idx)];
                if (gf.empty() || ia != g_atom.back() || e.shift != g_shift.back()) {
                    gf.push_back(a);
                    g_atom.push_back(ia);
                    g_shift.push_back(e.shift);
                }
            }
            gf.push_back(n_act);
            const std::size_t ng = g_atom.size();
            auto& pb = ctx.batch_pair_block[bu];
            pb.assign(ng * ng, -1);
            for (std::size_t g1 = 0; g1 < ng; ++g1) {
                for (std::size_t g2 = 0; g2 < ng; ++g2) {
                    const auto it = block_id.find(edge_block_key(
                        g_atom[g1], g_atom[g2], g_shift[g2][0] - g_shift[g1][0],
                        g_shift[g2][1] - g_shift[g1][1], g_shift[g2][2] - g_shift[g1][2]));
                    if (it != block_id.end()) {
                        pb[g1 * ng + g2] = it->second;
                    }
                }
            }
        });
    Kokkos::fence();
}

} // namespace

void expand_batch_edges(const GridEvalContext& ctx, const BeckeGrid& grid,
                        const core::SparsePattern& pattern, std::int64_t b,
                        std::vector<BatchEdge>& out) {
    out.clear();
    for_each_batch_edge(ctx, grid, pattern, b,
                        [&](int a, int c, std::int64_t edge) { out.push_back({a, c, edge}); });
}

GridEvalContext build_grid_eval_context(const core::Structure& structure,
                                        const std::vector<core::SpeciesData>& species,
                                        const core::BasisData& basis,
                                        const core::SparsePattern& pattern, const BeckeGrid& grid,
                                        std::size_t max_cache_bytes, bool force_pinned_streaming,
                                        int stream_chunk_batches, bool device_kernels,
                                        std::size_t device_reserve_bytes) {
    structure.validate();
    basis.validate();
    pattern.validate();
    for (const auto& sp : species) {
        sp.validate();
    }

    GridEvalContext ctx;
    const std::int64_t n_batches = grid.batch_plan.n_batches;
    ctx.n_batches = n_batches;
    if (grid.n_points == 0 || n_batches == 0) {
        return ctx;
    }

    const auto nb_u = static_cast<std::size_t>(n_batches);
    build_edge_tables(structure, basis, pattern, grid, ctx);

    std::size_t total_orb_doubles = 0;
    for (std::int64_t b = 0; b < n_batches; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        const std::size_t n_pts_b = static_cast<std::size_t>(
            grid.batch_plan.batch_point_offsets[bu + 1] - grid.batch_plan.batch_point_offsets[bu]);
        const std::size_t n_act = static_cast<std::size_t>(
            grid.batch_plan.batch_orb_offsets[bu + 1] - grid.batch_plan.batch_orb_offsets[bu]);
        total_orb_doubles += 4ULL * n_act * n_pts_b;
    }

    ctx.total_orbital_bytes = total_orb_doubles * sizeof(double);
    const bool cache_orbs = !force_pinned_streaming && (ctx.total_orbital_bytes <= max_cache_bytes);
    ctx.orbitals_cached = cache_orbs;
    if (cache_orbs) {
        ctx.phi_batches.resize(nb_u);
        ctx.grad_phi_batches.resize(nb_u);
    } else {
        ctx.use_pinned_streaming = true;
        int chunk_b = stream_chunk_batches;
        if (chunk_b <= 0) {
            if (force_pinned_streaming) {
                chunk_b = std::max(1, std::min<int>(32, static_cast<int>((n_batches + 1) / 2)));
            } else {
                const std::size_t avg_bytes =
                    std::max<std::size_t>(1, ctx.total_orbital_bytes / nb_u);
                const std::size_t budget_per_chunk =
                    std::max<std::size_t>(avg_bytes, max_cache_bytes / 2);
                chunk_b = static_cast<int>(
                    std::clamp<std::size_t>(budget_per_chunk / avg_bytes, 1, nb_u));
                if (n_batches >= 2 && static_cast<std::int64_t>(chunk_b) >= n_batches) {
                    chunk_b = static_cast<int>((n_batches + 1) / 2);
                }
            }
        }
        chunk_b = std::clamp<int>(chunk_b, 1, static_cast<int>(n_batches));
        ctx.stream_chunk_batches = chunk_b;
        ctx.stream_num_chunks = static_cast<int>((n_batches + chunk_b - 1) / chunk_b);
        std::int64_t max_elems = 0;
        for (int c = 0; c < ctx.stream_num_chunks; ++c) {
            const std::int64_t cb_beg = static_cast<std::int64_t>(c) * chunk_b;
            const std::int64_t cb_end = std::min<std::int64_t>(n_batches, cb_beg + chunk_b);
            std::int64_t chunk_elems = 0;
            for (std::int64_t b = cb_beg; b < cb_end; ++b) {
                const auto bu = static_cast<std::size_t>(b);
                const std::int64_t n_pts_b = grid.batch_plan.batch_point_offsets[bu + 1] -
                                             grid.batch_plan.batch_point_offsets[bu];
                const std::int64_t n_act = grid.batch_plan.batch_orb_offsets[bu + 1] -
                                           grid.batch_plan.batch_orb_offsets[bu];
                chunk_elems += n_pts_b * n_act;
            }
            max_elems = std::max(max_elems, chunk_elems);
        }
        ctx.max_chunk_phi_elems = max_elems;
        if (max_elems > 0) {
            for (std::size_t s = 0; s < 2; ++s) {
                ctx.pinned_phi[s] = Kokkos::View<double*, core::PinnedHostMemSpace>(
                    "siesta_kokkos_pinned_phi", static_cast<std::size_t>(max_elems));
                ctx.pinned_grad[s] = Kokkos::View<double*, core::PinnedHostMemSpace>(
                    "siesta_kokkos_pinned_grad", static_cast<std::size_t>(3 * max_elems));
            }
        }
    }

    if (cache_orbs) {
        const auto orb_ptrs = build_orb_radial_ptrs(structure, species, basis);
        Kokkos::parallel_for(
            "siesta_kokkos_build_grid_ctx",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0,
                                                                                        n_batches),
            [&](const std::int64_t b) {
                const auto bu = static_cast<std::size_t>(b);
                eval_batch_orbitals_with_ptrs(structure, orb_ptrs, basis, grid, b,
                                              ctx.phi_batches[bu], &ctx.grad_phi_batches[bu]);
            });
    }
    Kokkos::fence();
    // The device copy holds the orbitals (total_orbital_bytes) plus small edge tables, next to the
    // other stages' device buffers (device_reserve_bytes, T-9); without room the density and
    // potential matrix stay on the host.
    if (device_kernels && cache_orbs &&
        detail::device_memory_fits(ctx.total_orbital_bytes + ctx.total_orbital_bytes / 8 +
                                   device_reserve_bytes)) {
        ctx.device = detail::build_device_grid_cache(grid, ctx, pattern);
    }
    return ctx;
}

void eval_batch_orbitals(const core::Structure& structure,
                         const std::vector<core::SpeciesData>& species,
                         const core::BasisData& basis, const BeckeGrid& grid,
                         std::int64_t batch_idx, std::vector<double>& phi_out,
                         std::vector<double>* grad_phi_out, std::vector<double>* hess_phi_out) {
    structure.validate();
    basis.validate();
    for (const auto& sp : species) {
        sp.validate();
    }
    const auto orb_ptrs = build_orb_radial_ptrs(structure, species, basis);
    eval_batch_orbitals_with_ptrs(structure, orb_ptrs, basis, grid, batch_idx, phi_out,
                                  grad_phi_out, hess_phi_out);
}

GridDensityResult compute_density_on_grid(const core::Structure& structure,
                                          const std::vector<core::SpeciesData>& species,
                                          const core::BasisData& basis,
                                          const core::SparsePattern& pattern, const BeckeGrid& grid,
                                          const std::vector<double>& dm_sparse, int nspin,
                                          const GridEvalContext* ctx, bool compute_tau) {
    structure.validate();
    basis.validate();
    pattern.validate();
    if (nspin != 1 && nspin != 2 && nspin != 4 && nspin != 8) {
        throw std::invalid_argument("compute_density_on_grid supports nspin in {1, 2, 4, 8}.");
    }
    const bool is_nc = (nspin == 4 || nspin == 8);
    const int n_ch = is_nc ? 6 : nspin;
    const int n_pot = is_nc ? 4 : nspin;
    if (dm_sparse.size() !=
        static_cast<std::size_t>(n_ch) * static_cast<std::size_t>(pattern.nnz)) {
        throw std::invalid_argument("dm_sparse size must equal n_ch * pattern.nnz.");
    }

    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    GridDensityResult out;
    out.rho.assign(2 * n_pts, 0.0);
    out.grad_rho.assign(6 * n_pts, 0.0);
    out.sigma.assign(3 * n_pts, 0.0);
    if (compute_tau) {
        out.tau.assign(2 * n_pts, 0.0);
    }
    if (is_nc) {
        out.rho_nc.assign(4 * n_pts, 0.0);
        out.grad_rho_nc.assign(12 * n_pts, 0.0);
        out.spin_axis.assign(3 * n_pts, 0.0);
        if (compute_tau) {
            out.tau_nc.assign(4 * n_pts, 0.0);
        }
    }
    if (grid.n_points == 0 || grid.batch_plan.n_batches == 0) {
        return out;
    }
    if (detail::device_grid_supported(ctx, nspin, compute_tau, false)) {
        detail::compute_density_device(*ctx->device, dm_sparse, nspin, out);
        double ne = 0.0;
        for (std::size_t p = 0; p < n_pts; ++p) {
            ne += grid.weights[p] * (out.rho[p] + out.rho[n_pts + p]);
        }
        out.total_electrons = ne;
        return out;
    }

    const std::int64_t n_batches = grid.batch_plan.n_batches;
    const bool use_edges = (ctx != nullptr && ctx->n_batches == n_batches);
    const bool use_cached_orbs = (use_edges && ctx->orbitals_cached);
    const bool use_streamed_orbs = (use_edges && !ctx->orbitals_cached &&
                                    ctx->use_pinned_streaming && ctx->stream_num_chunks > 0);
    std::vector<const core::RadialTable*> orb_ptrs;
    if (!use_cached_orbs) {
        orb_ptrs = build_orb_radial_ptrs(structure, species, basis);
    }
    const auto nnz_u = static_cast<std::size_t>(pattern.nnz);
    const int n_chunks = use_streamed_orbs ? ctx->stream_num_chunks : 1;

    for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
        std::int64_t b_beg = 0;
        std::int64_t b_end = n_batches;
        StreamChunkBuffers sb;
        if (use_streamed_orbs) {
            sb = stage_stream_chunk(structure, orb_ptrs, basis, grid, *ctx, chunk_idx, true);
            b_beg = sb.b_beg;
            b_end = sb.b_end;
        }

        Kokkos::parallel_for(
            "siesta_kokkos_rhoofd",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(b_beg,
                                                                                        b_end),
            [&](const std::int64_t b) {
                const auto bu = static_cast<std::size_t>(b);
                const std::int64_t p_beg = grid.batch_plan.batch_point_offsets[bu];
                const std::int64_t p_end = grid.batch_plan.batch_point_offsets[bu + 1];
                const std::int64_t o_beg = grid.batch_plan.batch_orb_offsets[bu];
                const std::int64_t o_end = grid.batch_plan.batch_orb_offsets[bu + 1];
                const int n_pts_b = static_cast<int>(p_end - p_beg);
                const int n_act = static_cast<int>(o_end - o_beg);
                if (n_pts_b == 0 || n_act == 0) {
                    return;
                }

                std::vector<double> phi_tmp;
                std::vector<double> grad_phi_tmp;
                const double* phi_ptr = nullptr;
                const double* grad_phi_ptr = nullptr;
                if (use_cached_orbs) {
                    phi_ptr = ctx->phi_batches[bu].data();
                    grad_phi_ptr = ctx->grad_phi_batches[bu].data();
                } else if (use_streamed_orbs) {
                    const std::int64_t off =
                        sb.local_phi_offsets[static_cast<std::size_t>(b - sb.b_beg)];
                    phi_ptr = sb.phi + off;
                    grad_phi_ptr = sb.grad + 3 * off;
                } else {
                    eval_batch_orbitals_with_ptrs(structure, orb_ptrs, basis, grid, b, phi_tmp,
                                                  &grad_phi_tmp);
                    phi_ptr = phi_tmp.data();
                    grad_phi_ptr = grad_phi_tmp.data();
                }

                const std::size_t na_u = static_cast<std::size_t>(n_act);
                const std::size_t np_u = static_cast<std::size_t>(n_pts_b);
                std::vector<BatchEdge> local_edges;
                if (!use_edges) {
                    local_edges.reserve(na_u * na_u);
                    for (std::size_t a = 0; a < na_u; ++a) {
                        const auto& ea =
                            grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a];
                        for (std::size_t c = 0; c < na_u; ++c) {
                            const auto& ec =
                                grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + c];
                            const std::int64_t edge = find_csr_edge(
                                pattern, ea.orb_idx, ec.orb_idx, ec.shift[0] - ea.shift[0],
                                ec.shift[1] - ea.shift[1], ec.shift[2] - ea.shift[2]);
                            if (edge >= 0) {
                                local_edges.push_back(
                                    {static_cast<int>(a), static_cast<int>(c), edge});
                            }
                        }
                    }
                }
                const auto visit_edges = [&](auto&& f) {
                    if (use_edges) {
                        for_each_batch_edge(*ctx, grid, pattern, b, f);
                    } else {
                        for (const auto& be : local_edges) {
                            f(be.a, be.c, be.edge);
                        }
                    }
                };

                std::vector<double> d_loc(na_u * na_u, 0.0);
                std::vector<double> x_b(na_u * np_u, 0.0);
                std::vector<double> xg_b;
                if (compute_tau) {
                    xg_b.assign(3 * na_u * np_u, 0.0);
                }

                for (int s = 0; s < n_pot; ++s) {
                    if (s > 0) {
                        std::fill(d_loc.begin(), d_loc.end(), 0.0);
                    }
                    const std::size_t spin_off = static_cast<std::size_t>(s) * nnz_u;
                    visit_edges([&](const int be_a, const int be_c, const std::int64_t be_edge) {
                        d_loc[static_cast<std::size_t>(be_a) * na_u +
                              static_cast<std::size_t>(be_c)] =
                            dm_sparse[spin_off + static_cast<std::size_t>(be_edge)];
                    });
                    if (is_nc && s >= 2) {
                        for (std::size_t a = 0; a < na_u; ++a) {
                            for (std::size_t c = a + 1; c < na_u; ++c) {
                                const double avg =
                                    0.5 * (d_loc[a * na_u + c] + d_loc[c * na_u + a]);
                                d_loc[a * na_u + c] = avg;
                                d_loc[c * na_u + a] = avg;
                            }
                        }
                    }
                    gemm_nn(n_act, n_pts_b, n_act, d_loc.data(), n_act, phi_ptr, n_pts_b,
                            x_b.data(), n_pts_b);
                    if (compute_tau) {
                        for (int d = 0; d < 3; ++d) {
                            const std::size_t du = static_cast<std::size_t>(d);
                            gemm_nn(n_act, n_pts_b, n_act, d_loc.data(), n_act,
                                    &grad_phi_ptr[du * na_u * np_u], n_pts_b,
                                    &xg_b[du * na_u * np_u], n_pts_b);
                        }
                    }

                    const std::size_t g_off = static_cast<std::size_t>(s) * 3 * n_pts;
                    const std::size_t r_off = static_cast<std::size_t>(s) * n_pts;
                    for (std::size_t p = 0; p < np_u; ++p) {
                        double rval = 0.0;
                        double gx = 0.0, gy = 0.0, gz = 0.0;
                        for (std::size_t a = 0; a < na_u; ++a) {
                            const double xap = x_b[a * np_u + p];
                            rval += phi_ptr[a * np_u + p] * xap;
                            gx += grad_phi_ptr[0 * na_u * np_u + a * np_u + p] * xap;
                            gy += grad_phi_ptr[1 * na_u * np_u + a * np_u + p] * xap;
                            gz += grad_phi_ptr[2 * na_u * np_u + a * np_u + p] * xap;
                        }
                        double tval = 0.0;
                        if (compute_tau) {
                            for (int d = 0; d < 3; ++d) {
                                const std::size_t d_off = static_cast<std::size_t>(d) * na_u * np_u;
                                for (std::size_t a = 0; a < na_u; ++a) {
                                    tval += grad_phi_ptr[d_off + a * np_u + p] *
                                            xg_b[d_off + a * np_u + p];
                                }
                            }
                            tval *= 0.5;
                        }
                        gx *= 2.0;
                        gy *= 2.0;
                        gz *= 2.0;
                        const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                        if (nspin == 1) {
                            const double half_r = 0.5 * rval;
                            const double hgx = 0.5 * gx;
                            const double hgy = 0.5 * gy;
                            const double hgz = 0.5 * gz;
                            out.rho[gp] = half_r;
                            out.rho[n_pts + gp] = half_r;
                            out.grad_rho[0 * n_pts + gp] = hgx;
                            out.grad_rho[1 * n_pts + gp] = hgy;
                            out.grad_rho[2 * n_pts + gp] = hgz;
                            out.grad_rho[3 * n_pts + gp] = hgx;
                            out.grad_rho[4 * n_pts + gp] = hgy;
                            out.grad_rho[5 * n_pts + gp] = hgz;
                            const double suu = hgx * hgx + hgy * hgy + hgz * hgz;
                            out.sigma[0 * n_pts + gp] = suu;
                            out.sigma[1 * n_pts + gp] = suu;
                            out.sigma[2 * n_pts + gp] = suu;
                            if (compute_tau) {
                                out.tau[gp] = 0.5 * tval;
                                out.tau[n_pts + gp] = 0.5 * tval;
                            }
                        } else if (!is_nc) {
                            out.rho[r_off + gp] = rval;
                            out.grad_rho[g_off + 0 * n_pts + gp] = gx;
                            out.grad_rho[g_off + 1 * n_pts + gp] = gy;
                            out.grad_rho[g_off + 2 * n_pts + gp] = gz;
                            if (compute_tau) {
                                out.tau[r_off + gp] = tval;
                            }
                        } else {
                            out.rho_nc[r_off + gp] = rval;
                            out.grad_rho_nc[g_off + 0 * n_pts + gp] = gx;
                            out.grad_rho_nc[g_off + 1 * n_pts + gp] = gy;
                            out.grad_rho_nc[g_off + 2 * n_pts + gp] = gz;
                            if (compute_tau) {
                                out.tau_nc[r_off + gp] = tval;
                            }
                        }
                    }
                }

                if (nspin == 2) {
                    for (std::size_t p = 0; p < np_u; ++p) {
                        const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                        const double gxu = out.grad_rho[0 * n_pts + gp];
                        const double gyu = out.grad_rho[1 * n_pts + gp];
                        const double gzu = out.grad_rho[2 * n_pts + gp];
                        const double gxd = out.grad_rho[3 * n_pts + gp];
                        const double gyd = out.grad_rho[4 * n_pts + gp];
                        const double gzd = out.grad_rho[5 * n_pts + gp];
                        out.sigma[0 * n_pts + gp] = gxu * gxu + gyu * gyu + gzu * gzu;
                        out.sigma[1 * n_pts + gp] = gxu * gxd + gyu * gyd + gzu * gzd;
                        out.sigma[2 * n_pts + gp] = gxd * gxd + gyd * gyd + gzd * gzd;
                    }
                } else if (is_nc) {
                    // D-011 local spin frame with vacuum masking; the potential adds the transverse
                    // field of the rotating axis (noncollinear_transverse_xc_field, R-P7)
                    for (std::size_t p = 0; p < np_u; ++p) {
                        const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                        const double ruu = out.rho_nc[0 * n_pts + gp];
                        const double rdd = out.rho_nc[1 * n_pts + gp];
                        const double rud_r = out.rho_nc[2 * n_pts + gp];
                        const double rud_i = out.rho_nc[3 * n_pts + gp];
                        const double n_tot = ruu + rdd;
                        const double mz = ruu - rdd;
                        const double mx = 2.0 * rud_r;
                        const double my = -2.0 * rud_i;
                        const double m_norm = std::sqrt(mx * mx + my * my + mz * mz);

                        double ux = 0.0, uy = 0.0, uz = 0.0;
                        if (n_tot > 1.0e-10 && m_norm > 1.0e-12) {
                            const double inv_m = 1.0 / m_norm;
                            ux = mx * inv_m;
                            uy = my * inv_m;
                            uz = mz * inv_m;
                        }
                        out.spin_axis[0 * n_pts + gp] = ux;
                        out.spin_axis[1 * n_pts + gp] = uy;
                        out.spin_axis[2 * n_pts + gp] = uz;

                        const double m_proj = ux * mx + uy * my + uz * mz;
                        out.rho[0 * n_pts + gp] = 0.5 * (n_tot + m_proj);
                        out.rho[1 * n_pts + gp] = 0.5 * (n_tot - m_proj);

                        double gu[3]{}, gd[3]{};
                        for (int d = 0; d < 3; ++d) {
                            const auto du = static_cast<std::size_t>(d);
                            const double g0 = out.grad_rho_nc[(0 * 3 + du) * n_pts + gp];
                            const double g1 = out.grad_rho_nc[(1 * 3 + du) * n_pts + gp];
                            const double g2 = out.grad_rho_nc[(2 * 3 + du) * n_pts + gp];
                            const double g3 = out.grad_rho_nc[(3 * 3 + du) * n_pts + gp];
                            const double g_tot_d = g0 + g1;
                            const double g_pol_d =
                                ux * (2.0 * g2) + uy * (-2.0 * g3) + uz * (g0 - g1);
                            gu[d] = 0.5 * (g_tot_d + g_pol_d);
                            gd[d] = 0.5 * (g_tot_d - g_pol_d);
                            out.grad_rho[(0 * 3 + du) * n_pts + gp] = gu[d];
                            out.grad_rho[(1 * 3 + du) * n_pts + gp] = gd[d];
                        }
                        out.sigma[0 * n_pts + gp] = gu[0] * gu[0] + gu[1] * gu[1] + gu[2] * gu[2];
                        out.sigma[1 * n_pts + gp] = gu[0] * gd[0] + gu[1] * gd[1] + gu[2] * gd[2];
                        out.sigma[2 * n_pts + gp] = gd[0] * gd[0] + gd[1] * gd[1] + gd[2] * gd[2];
                        if (compute_tau) {
                            const double t0 = out.tau_nc[0 * n_pts + gp];
                            const double t1 = out.tau_nc[1 * n_pts + gp];
                            const double t2 = out.tau_nc[2 * n_pts + gp];
                            const double t3 = out.tau_nc[3 * n_pts + gp];
                            const double t_tot = t0 + t1;
                            const double t_pol =
                                ux * (2.0 * t2) + uy * (-2.0 * t3) + uz * (t0 - t1);
                            out.tau[0 * n_pts + gp] = 0.5 * (t_tot + t_pol);
                            out.tau[1 * n_pts + gp] = 0.5 * (t_tot - t_pol);
                        }
                    }
                }
            });
        Kokkos::fence();
    }

    double ne_tot = 0.0;
    for (std::size_t p = 0; p < n_pts; ++p) {
        ne_tot += grid.weights[p] * (out.rho[p] + out.rho[n_pts + p]);
    }
    out.total_electrons = ne_tot;
    return out;
}

std::array<double, 3> noncollinear_transverse_xc_field(const GridDensityResult& dens,
                                                       const std::vector<double>& v_sigma,
                                                       const std::vector<double>& v_tau,
                                                       std::size_t p) {
    std::array<double, 3> b{0.0, 0.0, 0.0};
    const std::size_t n_pts = dens.rho.size() / 2;
    const double u[3] = {dens.spin_axis[0 * n_pts + p], dens.spin_axis[1 * n_pts + p],
                         dens.spin_axis[2 * n_pts + p]};
    if (u[0] == 0.0 && u[1] == 0.0 && u[2] == 0.0) {
        return b; // vacuum or zero magnetisation: no local frame (mask of the density routine)
    }
    const double ruu = dens.rho_nc[0 * n_pts + p];
    const double rdd = dens.rho_nc[1 * n_pts + p];
    const double mx = 2.0 * dens.rho_nc[2 * n_pts + p];
    const double my = -2.0 * dens.rho_nc[3 * n_pts + p];
    const double mz = ruu - rdd;
    // 1/|m| regularised to |m| / (|m|^2 + (eps n)^2) (OPEN_ISSUES A16): unchanged where the
    // magnetisation is more than a few per cent of the density, bounded where it passes through
    // zero, where the exact field made H_out rough in the DM and stalled the SCF.
    const double m2 = mx * mx + my * my + mz * mz;
    const double eps_n = kTransverseFieldEps * (ruu + rdd);
    const double inv_m = std::sqrt(m2) / (m2 + eps_n * eps_n);
    const double v_uu = v_sigma[0 * n_pts + p];
    const double v_ud = v_sigma[1 * n_pts + p];
    const double v_dd = v_sigma[2 * n_pts + p];
    for (std::size_t d = 0; d < 3; ++d) {
        const double g0 = dens.grad_rho_nc[(0 * 3 + d) * n_pts + p];
        const double g1 = dens.grad_rho_nc[(1 * 3 + d) * n_pts + p];
        const double g2 = dens.grad_rho_nc[(2 * 3 + d) * n_pts + p];
        const double g3 = dens.grad_rho_nc[(3 * 3 + d) * n_pts + p];
        const double dm[3] = {2.0 * g2, -2.0 * g3, g0 - g1};
        const double g_pol = u[0] * dm[0] + u[1] * dm[1] + u[2] * dm[2];
        const double gp = dens.grad_rho[(0 * 3 + d) * n_pts + p];
        const double gm = dens.grad_rho[(1 * 3 + d) * n_pts + p];
        // a_d = de/dg_d with g_{+-} = (grad n +- g_d) / 2
        const double a_d = 0.5 * ((2.0 * v_uu * gp + v_ud * gm) - (2.0 * v_dd * gm + v_ud * gp));
        for (int k = 0; k < 3; ++k) {
            b[static_cast<std::size_t>(k)] += a_d * (dm[k] - u[k] * g_pol) * inv_m;
        }
    }
    if (!v_tau.empty() && !dens.tau_nc.empty()) {
        const double t0 = dens.tau_nc[0 * n_pts + p];
        const double t1 = dens.tau_nc[1 * n_pts + p];
        const double tm[3] = {2.0 * dens.tau_nc[2 * n_pts + p], -2.0 * dens.tau_nc[3 * n_pts + p],
                              t0 - t1};
        const double t_pol = u[0] * tm[0] + u[1] * tm[1] + u[2] * tm[2];
        const double b_t =
            0.5 * (v_tau[p] - v_tau[n_pts + p]); // de/dtau_m, tau_{+-} = (t +- tau_m)/2
        for (int k = 0; k < 3; ++k) {
            b[static_cast<std::size_t>(k)] += b_t * (tm[k] - u[k] * t_pol) * inv_m;
        }
    }
    return b;
}

namespace {

/// Scatter tasks of the wave assembly (D-030): one task per (atom, chunk of at most
/// \c kRowChunk of its orbitals), and per atom the batches in which it has active orbitals, in
/// batch order.
struct OwnerPlan {
    static constexpr int kRowChunk = 16;
    std::vector<std::int64_t> atom_ptr;
    std::vector<std::int64_t> batches;
    std::vector<std::int32_t> chunk_rows;
    std::vector<std::array<std::int32_t, 2>> tasks;
};

OwnerPlan build_owner_plan(const GridEvalContext& ctx, const BeckeGrid& grid,
                           const core::BasisData& basis, int n_atoms) {
    const auto na = static_cast<std::size_t>(n_atoms);
    OwnerPlan plan;
    std::vector<std::int32_t> norb(na, 0);
    for (const int ia : basis.atom_of_orb) {
        ++norb[static_cast<std::size_t>(ia)];
    }
    std::vector<std::int64_t> last(na, -1);
    std::vector<std::int64_t> count(na, 0);
    const auto visit = [&](auto&& f) {
        for (std::int64_t b = 0; b < grid.batch_plan.n_batches; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            const auto o_beg = static_cast<std::size_t>(grid.batch_plan.batch_orb_offsets[bu]);
            const auto& gf = ctx.batch_group_first[bu];
            for (std::size_t g = 0; g + 1 < gf.size(); ++g) {
                const auto mu = static_cast<std::size_t>(
                    grid.batch_active_orbs[o_beg + static_cast<std::size_t>(gf[g])].orb_idx);
                const auto ia = static_cast<std::size_t>(basis.atom_of_orb[mu]);
                if (last[ia] != b) {
                    last[ia] = b;
                    f(ia, b);
                }
            }
        }
    };
    visit([&](std::size_t ia, std::int64_t) { ++count[ia]; });
    plan.atom_ptr.assign(na + 1, 0);
    for (std::size_t ia = 0; ia < na; ++ia) {
        plan.atom_ptr[ia + 1] = plan.atom_ptr[ia] + count[ia];
    }
    plan.batches.resize(static_cast<std::size_t>(plan.atom_ptr[na]));
    std::vector<std::int64_t> pos(plan.atom_ptr.begin(), plan.atom_ptr.end() - 1);
    std::fill(last.begin(), last.end(), -1);
    visit([&](std::size_t ia, std::int64_t b) {
        plan.batches[static_cast<std::size_t>(pos[ia]++)] = b;
    });
    plan.chunk_rows.assign(na, 1);
    for (std::size_t ia = 0; ia < na; ++ia) {
        if (count[ia] == 0 || norb[ia] == 0) {
            continue;
        }
        const std::int32_t n_chunks = (norb[ia] + OwnerPlan::kRowChunk - 1) / OwnerPlan::kRowChunk;
        plan.chunk_rows[ia] = (norb[ia] + n_chunks - 1) / n_chunks;
        for (std::int32_t k = 0; k < n_chunks; ++k) {
            plan.tasks.push_back({static_cast<std::int32_t>(ia), k});
        }
    }
    return plan;
}

/**
 * Wave assembly of per-batch dense matrices into CSR edges (D-030).
 *
 * Batches are taken in waves that fit a scratch budget. Inside a wave, \p compute(b, s) fills
 * s[ch * n_act^2 + a * n_act + c] for every batch in parallel (one large GEMM per batch); then
 * the edges are added by owner: the task of (atom I, orbital chunk) adds rows a of that chunk,
 * all columns, batches in increasing order. Every edge has one writer and sees the batches in
 * order, so the sum is deterministic and independent of the thread count and of the wave size.
 */
template <class Compute>
void wave_assemble(const GridEvalContext& ctx, const BeckeGrid& grid, const core::BasisData& basis,
                   const core::SparsePattern& pattern, const OwnerPlan& plan, int n_out,
                   std::int64_t b_beg, std::int64_t b_end, std::vector<double>& out,
                   Compute&& compute) {
    const auto nnz_u = static_cast<std::size_t>(pattern.nnz);
    const auto n_thr = static_cast<std::size_t>(std::max(1, core::HostExecSpace::concurrency()));
    const std::size_t budget = std::max<std::size_t>(512ULL << 20, n_thr * (24ULL << 20));
    const std::size_t max_wave = 8 * n_thr;
    const auto n_act_of = [&](std::int64_t b) {
        const auto bu = static_cast<std::size_t>(b);
        return static_cast<std::size_t>(grid.batch_plan.batch_orb_offsets[bu + 1] -
                                        grid.batch_plan.batch_orb_offsets[bu]);
    };
    std::vector<std::size_t> buf_off;
    std::vector<double> buf;
    std::int64_t ws = b_beg;
    while (ws < b_end) {
        buf_off.assign(1, 0);
        std::int64_t we = ws;
        while (we < b_end && buf_off.size() <= max_wave) {
            const std::size_t na = n_act_of(we);
            const std::size_t len = static_cast<std::size_t>(n_out) * na * na;
            if (we > ws && (buf_off.back() + len) * sizeof(double) > budget) {
                break;
            }
            buf_off.push_back(buf_off.back() + len);
            ++we;
        }
        if (buf.size() < buf_off.back()) {
            buf.resize(buf_off.back());
        }
        Kokkos::parallel_for(
            "siesta_kokkos_wave_compute",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(ws, we),
            [&](const std::int64_t b) {
                if (n_act_of(b) > 0) {
                    compute(b, buf.data() + buf_off[static_cast<std::size_t>(b - ws)]);
                }
            });
        Kokkos::fence();
        Kokkos::parallel_for(
            "siesta_kokkos_wave_scatter",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
                0, static_cast<std::int64_t>(plan.tasks.size())),
            [&](const std::int64_t t) {
                const auto task = plan.tasks[static_cast<std::size_t>(t)];
                const int ia = task[0];
                const auto iau = static_cast<std::size_t>(ia);
                const std::int32_t l_lo = task[1] * plan.chunk_rows[iau];
                const std::int32_t l_hi = l_lo + plan.chunk_rows[iau];
                const std::int64_t* first = plan.batches.data() + plan.atom_ptr[iau];
                const std::int64_t* last = plan.batches.data() + plan.atom_ptr[iau + 1];
                for (const std::int64_t* it = std::lower_bound(first, last, ws);
                     it != last && *it < we; ++it) {
                    const std::int64_t b = *it;
                    const auto bu = static_cast<std::size_t>(b);
                    const auto o_beg =
                        static_cast<std::size_t>(grid.batch_plan.batch_orb_offsets[bu]);
                    const std::size_t na = n_act_of(b);
                    const double* s = buf.data() + buf_off[static_cast<std::size_t>(b - ws)];
                    const auto& gf = ctx.batch_group_first[bu];
                    const auto& pb = ctx.batch_pair_block[bu];
                    const std::size_t ng = gf.size() - 1;
                    for (std::size_t g1 = 0; g1 < ng; ++g1) {
                        const auto mu0 = static_cast<std::size_t>(
                            grid.batch_active_orbs[o_beg + static_cast<std::size_t>(gf[g1])]
                                .orb_idx);
                        if (basis.atom_of_orb[mu0] != ia) {
                            continue;
                        }
                        for (std::int32_t a = gf[g1]; a < gf[g1 + 1]; ++a) {
                            const auto mu = static_cast<std::size_t>(
                                grid.batch_active_orbs[o_beg + static_cast<std::size_t>(a)]
                                    .orb_idx);
                            const std::int32_t li = ctx.orb_local[mu];
                            if (li < l_lo || li >= l_hi) {
                                continue;
                            }
                            const std::int64_t base = pattern.row_ptr[mu];
                            const auto au = static_cast<std::size_t>(a);
                            for (std::size_t g2 = 0; g2 < ng; ++g2) {
                                const std::int32_t blk = pb[g1 * ng + g2];
                                if (blk < 0) {
                                    continue;
                                }
                                const auto bk = static_cast<std::size_t>(blk);
                                const std::int32_t* row =
                                    ctx.block_offsets.data() + ctx.block_start[bk] +
                                    static_cast<std::size_t>(li) *
                                        static_cast<std::size_t>(ctx.block_ncols[bk]);
                                for (std::int32_t c = gf[g2]; c < gf[g2 + 1]; ++c) {
                                    const auto nu = static_cast<std::size_t>(
                                        grid.batch_active_orbs[o_beg + static_cast<std::size_t>(c)]
                                            .orb_idx);
                                    const std::int32_t off = row[ctx.orb_local[nu]];
                                    if (off < 0) {
                                        continue;
                                    }
                                    const auto e = static_cast<std::size_t>(base + off);
                                    const std::size_t ac = au * na + static_cast<std::size_t>(c);
                                    for (int ch = 0; ch < n_out; ++ch) {
                                        out[static_cast<std::size_t>(ch) * nnz_u + e] +=
                                            s[static_cast<std::size_t>(ch) * na * na + ac];
                                    }
                                }
                            }
                        }
                    }
                }
            });
        Kokkos::fence();
        ws = we;
    }
}

} // namespace

namespace {

/// Smallest numeric memory limit along the cgroup path of this process (0 when none).
std::size_t cgroup_memory_limit() {
    std::ifstream in("/proc/self/cgroup");
    if (!in) {
        return 0;
    }
    std::size_t best = 0;
    const auto consider = [&](const std::string& file) {
        std::ifstream f(file);
        std::string v;
        if (f >> v && !v.empty() && v != "max" && std::isdigit(static_cast<unsigned char>(v[0]))) {
            const std::size_t x = std::stoull(v);
            // cgroup v1 reports "unlimited" as a huge page-rounded number.
            if (x > 0 && x < (1ULL << 60) && (best == 0 || x < best)) {
                best = x;
            }
        }
    };
    std::string line;
    while (std::getline(in, line)) {
        const auto c1 = line.find(':');
        const auto c2 = line.find(':', c1 + 1);
        if (c1 == std::string::npos || c2 == std::string::npos) {
            continue;
        }
        const std::string ctrl = line.substr(c1 + 1, c2 - c1 - 1);
        std::string path = line.substr(c2 + 1);
        std::string root;
        std::string file;
        if (ctrl.empty()) {
            root = "/sys/fs/cgroup";
            file = "memory.max";
        } else if (ctrl.find("memory") != std::string::npos) {
            root = "/sys/fs/cgroup/memory";
            file = "memory.limit_in_bytes";
        } else {
            continue;
        }
        while (true) {
            consider(root + path + "/" + file);
            if (path.empty() || path == "/") {
                break;
            }
            const auto slash = path.find_last_of('/');
            path =
                (slash == 0 || slash == std::string::npos) ? std::string{} : path.substr(0, slash);
        }
    }
    return best;
}

} // namespace

std::size_t default_grid_cache_bytes() {
    constexpr std::size_t kMin = 1ULL << 30;
    std::size_t mem = 0;
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        mem = static_cast<std::size_t>(pages) * static_cast<std::size_t>(page_size);
    }
    const std::size_t cg = cgroup_memory_limit();
    if (cg > 0 && (mem == 0 || cg < mem)) {
        mem = cg;
    }
    return std::max(kMin, mem / 4);
}

std::vector<double> assemble_potential_matrix(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const BeckeGrid& grid,
    const std::vector<double>& v_loc, const std::vector<double>& grad_pot, int nspin,
    const GridEvalContext* ctx, const std::vector<double>& k_weight_spin) {
    structure.validate();
    basis.validate();
    pattern.validate();
    if (nspin != 1 && nspin != 2 && nspin != 4 && nspin != 8) {
        throw std::invalid_argument("assemble_potential_matrix supports nspin in {1, 2, 4, 8}.");
    }
    const bool is_nc = (nspin == 4 || nspin == 8);
    const int n_ch = is_nc ? 6 : nspin;
    const int n_pot = is_nc ? 4 : nspin;
    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    if (v_loc.size() != static_cast<std::size_t>(n_pot) * n_pts) {
        throw std::invalid_argument("v_loc size must equal n_pot * grid.n_points.");
    }
    const bool has_grad = !grad_pot.empty();
    if (has_grad && grad_pot.size() != static_cast<std::size_t>(3 * n_pot) * n_pts) {
        throw std::invalid_argument("grad_pot size must be empty or 3 * n_pot * grid.n_points.");
    }
    const bool has_kw = !k_weight_spin.empty();
    if (has_kw && k_weight_spin.size() != static_cast<std::size_t>(n_pot) * n_pts) {
        throw std::invalid_argument("k_weight_spin size must be empty or n_pot * grid.n_points.");
    }

    const std::size_t nnz_u = static_cast<std::size_t>(pattern.nnz);
    std::vector<double> vmat(static_cast<std::size_t>(n_ch) * nnz_u, 0.0);
    if (grid.n_points == 0 || grid.batch_plan.n_batches == 0) {
        return vmat;
    }
    if (detail::device_grid_supported(ctx, nspin, false, has_kw)) {
        return detail::assemble_potential_matrix_device(*ctx->device, v_loc, grad_pot, nspin);
    }

    const std::int64_t n_batches = grid.batch_plan.n_batches;
    const bool use_edges = (ctx != nullptr && ctx->n_batches == n_batches);
    const bool use_cached_orbs = (use_edges && ctx->orbitals_cached);
    const bool use_streamed_orbs = (use_edges && !ctx->orbitals_cached &&
                                    ctx->use_pinned_streaming && ctx->stream_num_chunks > 0);
    std::vector<const core::RadialTable*> orb_ptrs;
    if (!use_cached_orbs) {
        orb_ptrs = build_orb_radial_ptrs(structure, species, basis);
    }

    if (use_cached_orbs || use_streamed_orbs) {
        // Wave assembly (D-030): per batch M = Phi Y^T (+ K = grad Phi (w k grad Phi)^T) as one
        // GEMM, S(a, c) = M(a, c) + M(c, a) (+ K(a, c)), added to the edges by owner.
        const OwnerPlan plan = build_owner_plan(*ctx, grid, basis, structure.n_atoms());
        const int n_chunks = use_streamed_orbs ? ctx->stream_num_chunks : 1;
        for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
            StreamChunkBuffers sb;
            std::int64_t b_beg = 0;
            std::int64_t b_end = n_batches;
            if (use_streamed_orbs) {
                sb = stage_stream_chunk(structure, orb_ptrs, basis, grid, *ctx, chunk_idx,
                                        has_grad || has_kw);
                b_beg = sb.b_beg;
                b_end = sb.b_end;
            }
            const auto compute = [&](std::int64_t b, double* s_out) {
                const auto bu = static_cast<std::size_t>(b);
                const std::int64_t p_beg = grid.batch_plan.batch_point_offsets[bu];
                const auto np_u =
                    static_cast<std::size_t>(grid.batch_plan.batch_point_offsets[bu + 1] - p_beg);
                const auto na_u =
                    static_cast<std::size_t>(grid.batch_plan.batch_orb_offsets[bu + 1] -
                                             grid.batch_plan.batch_orb_offsets[bu]);
                const auto n_act = static_cast<int>(na_u);
                const auto n_p = static_cast<int>(np_u);
                const double* phi_ptr = nullptr;
                const double* grad_ptr = nullptr;
                if (use_cached_orbs) {
                    phi_ptr = ctx->phi_batches[bu].data();
                    grad_ptr = ctx->grad_phi_batches[bu].data();
                } else {
                    const std::int64_t off =
                        sb.local_phi_offsets[static_cast<std::size_t>(b - sb.b_beg)];
                    phi_ptr = sb.phi + off;
                    grad_ptr = sb.grad + 3 * off;
                }
                std::vector<double> y_b(na_u * np_u);
                std::vector<double> m_b(na_u * na_u);
                const std::size_t kd = 3 * np_u;
                std::vector<double> g_mat;
                std::vector<double> wg_mat;
                std::vector<double> kt_b;
                if (has_kw) {
                    g_mat.resize(na_u * kd);
                    wg_mat.resize(na_u * kd);
                    kt_b.resize(na_u * na_u);
                    for (std::size_t a = 0; a < na_u; ++a) {
                        for (std::size_t d = 0; d < 3; ++d) {
                            for (std::size_t p = 0; p < np_u; ++p) {
                                g_mat[a * kd + d * np_u + p] =
                                    grad_ptr[d * na_u * np_u + a * np_u + p];
                            }
                        }
                    }
                }
                for (int s = 0; s < n_pot; ++s) {
                    const std::size_t v_off = static_cast<std::size_t>(s) * n_pts;
                    const std::size_t g_off = static_cast<std::size_t>(s) * 3 * n_pts;
                    for (std::size_t a = 0; a < na_u; ++a) {
                        for (std::size_t p = 0; p < np_u; ++p) {
                            const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                            double yval = 0.5 * v_loc[v_off + gp] * phi_ptr[a * np_u + p];
                            if (has_grad) {
                                yval += grad_pot[g_off + 0 * n_pts + gp] *
                                            grad_ptr[0 * na_u * np_u + a * np_u + p] +
                                        grad_pot[g_off + 1 * n_pts + gp] *
                                            grad_ptr[1 * na_u * np_u + a * np_u + p] +
                                        grad_pot[g_off + 2 * n_pts + gp] *
                                            grad_ptr[2 * na_u * np_u + a * np_u + p];
                            }
                            y_b[a * np_u + p] = grid.weights[gp] * yval;
                        }
                    }
                    gemm_nt(n_act, n_act, n_p, phi_ptr, n_p, y_b.data(), n_p, m_b.data(), n_act);
                    if (has_kw) {
                        for (std::size_t a = 0; a < na_u; ++a) {
                            for (std::size_t d = 0; d < 3; ++d) {
                                for (std::size_t p = 0; p < np_u; ++p) {
                                    const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                                    wg_mat[a * kd + d * np_u + p] = grid.weights[gp] *
                                                                    k_weight_spin[v_off + gp] *
                                                                    g_mat[a * kd + d * np_u + p];
                                }
                            }
                        }
                        gemm_nt(n_act, n_act, static_cast<int>(kd), g_mat.data(),
                                static_cast<int>(kd), wg_mat.data(), static_cast<int>(kd),
                                kt_b.data(), n_act);
                    }
                    double* so = s_out + static_cast<std::size_t>(s) * na_u * na_u;
                    for (std::size_t a = 0; a < na_u; ++a) {
                        for (std::size_t c = 0; c < na_u; ++c) {
                            double v = m_b[a * na_u + c] + m_b[c * na_u + a];
                            if (has_kw) {
                                v += kt_b[a * na_u + c];
                            }
                            so[a * na_u + c] = v;
                        }
                    }
                }
            };
            wave_assemble(*ctx, grid, basis, pattern, plan, n_pot, b_beg, b_end, vmat, compute);
        }
        return vmat;
    }

    // Without cached or streamed orbitals: batches are split into a fixed number of contiguous
    // blocks; each block accumulates its batches in order into a private copy of the sparse matrix,
    // and the copies are summed in block order (deterministic and independent of the thread count).
    const std::size_t acc_len = static_cast<std::size_t>(n_pot) * nnz_u;
    const std::int64_t n_blocks = vmat_block_count(n_batches, acc_len);
    std::vector<std::vector<double>> block_acc(static_cast<std::size_t>(n_blocks),
                                               std::vector<double>(acc_len, 0.0));
    const int n_chunks = use_streamed_orbs ? ctx->stream_num_chunks : 1;

    for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
        std::int64_t b_beg = 0;
        std::int64_t b_end = n_batches;
        StreamChunkBuffers sb;
        if (use_streamed_orbs) {
            sb = stage_stream_chunk(structure, orb_ptrs, basis, grid, *ctx, chunk_idx,
                                    has_grad || has_kw);
            b_beg = sb.b_beg;
            b_end = sb.b_end;
        }

        auto process_batch = [&](const std::int64_t b, std::vector<double>& acc) {
            const auto bu = static_cast<std::size_t>(b);
            const std::int64_t p_beg = grid.batch_plan.batch_point_offsets[bu];
            const std::int64_t p_end = grid.batch_plan.batch_point_offsets[bu + 1];
            const std::int64_t o_beg = grid.batch_plan.batch_orb_offsets[bu];
            const std::int64_t o_end = grid.batch_plan.batch_orb_offsets[bu + 1];
            const int n_pts_b = static_cast<int>(p_end - p_beg);
            const int n_act = static_cast<int>(o_end - o_beg);
            if (n_pts_b == 0 || n_act == 0) {
                return;
            }

            std::vector<double> phi_tmp;
            std::vector<double> grad_phi_tmp;
            const double* phi_ptr = nullptr;
            const double* grad_phi_ptr = nullptr;
            if (use_cached_orbs) {
                phi_ptr = ctx->phi_batches[bu].data();
                grad_phi_ptr = ctx->grad_phi_batches[bu].data();
            } else if (use_streamed_orbs) {
                const std::int64_t off =
                    sb.local_phi_offsets[static_cast<std::size_t>(b - sb.b_beg)];
                phi_ptr = sb.phi + off;
                grad_phi_ptr = sb.grad + 3 * off;
            } else {
                eval_batch_orbitals_with_ptrs(structure, orb_ptrs, basis, grid, b, phi_tmp,
                                              (has_grad || has_kw) ? &grad_phi_tmp : nullptr);
                phi_ptr = phi_tmp.data();
                grad_phi_ptr = grad_phi_tmp.data();
            }

            const std::size_t na_u = static_cast<std::size_t>(n_act);
            const std::size_t np_u = static_cast<std::size_t>(n_pts_b);

            std::vector<BatchEdge> local_edges;
            if (!use_edges) {
                local_edges.reserve(na_u * na_u);
                for (std::size_t a = 0; a < na_u; ++a) {
                    const auto& ea = grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a];
                    for (std::size_t c = 0; c < na_u; ++c) {
                        const auto& ec =
                            grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + c];
                        const std::int64_t edge = find_csr_edge(
                            pattern, ea.orb_idx, ec.orb_idx, ec.shift[0] - ea.shift[0],
                            ec.shift[1] - ea.shift[1], ec.shift[2] - ea.shift[2]);
                        if (edge >= 0) {
                            local_edges.push_back({static_cast<int>(a), static_cast<int>(c), edge});
                        }
                    }
                }
            }
            const auto visit_edges = [&](auto&& f) {
                if (use_edges) {
                    for_each_batch_edge(*ctx, grid, pattern, b, f);
                } else {
                    for (const auto& be : local_edges) {
                        f(be.a, be.c, be.edge);
                    }
                }
            };
            if (!use_edges && local_edges.empty()) {
                return;
            }

            std::vector<double> y_b(na_u * np_u, 0.0);
            std::vector<double> m_b(na_u * na_u, 0.0);
            const int k_dim = 3 * n_pts_b;
            const std::size_t kd_u = static_cast<std::size_t>(k_dim);
            std::vector<double> g_mat;
            std::vector<double> wg_mat;
            std::vector<double> kt_b;
            if (has_kw) {
                g_mat.resize(na_u * kd_u);
                wg_mat.resize(na_u * kd_u);
                kt_b.resize(na_u * na_u);
                for (std::size_t a = 0; a < na_u; ++a) {
                    for (int d = 0; d < 3; ++d) {
                        const std::size_t du = static_cast<std::size_t>(d);
                        for (std::size_t p = 0; p < np_u; ++p) {
                            g_mat[a * kd_u + du * np_u + p] =
                                grad_phi_ptr[du * na_u * np_u + a * np_u + p];
                        }
                    }
                }
            }

            for (int s = 0; s < n_pot; ++s) {
                const std::size_t su = static_cast<std::size_t>(s);
                const std::size_t v_off = su * n_pts;
                const std::size_t g_off = su * 3 * n_pts;
                for (std::size_t a = 0; a < na_u; ++a) {
                    for (std::size_t p = 0; p < np_u; ++p) {
                        const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                        const double wp = grid.weights[gp];
                        double yval = 0.5 * v_loc[v_off + gp] * phi_ptr[a * np_u + p];
                        if (has_grad) {
                            const double gx = grad_pot[g_off + 0 * n_pts + gp];
                            const double gy = grad_pot[g_off + 1 * n_pts + gp];
                            const double gz = grad_pot[g_off + 2 * n_pts + gp];
                            yval += gx * grad_phi_ptr[0 * na_u * np_u + a * np_u + p] +
                                    gy * grad_phi_ptr[1 * na_u * np_u + a * np_u + p] +
                                    gz * grad_phi_ptr[2 * na_u * np_u + a * np_u + p];
                        }
                        y_b[a * np_u + p] = wp * yval;
                    }
                }
                gemm_nt(n_act, n_act, n_pts_b, phi_ptr, n_pts_b, y_b.data(), n_pts_b, m_b.data(),
                        n_act);

                if (has_kw) {
                    for (std::size_t a = 0; a < na_u; ++a) {
                        for (int d = 0; d < 3; ++d) {
                            const std::size_t du = static_cast<std::size_t>(d);
                            for (std::size_t p = 0; p < np_u; ++p) {
                                const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                                const std::size_t col = du * np_u + p;
                                wg_mat[a * kd_u + col] = grid.weights[gp] *
                                                         k_weight_spin[v_off + gp] *
                                                         g_mat[a * kd_u + col];
                            }
                        }
                    }
                    gemm_nt(n_act, n_act, k_dim, g_mat.data(), k_dim, wg_mat.data(), k_dim,
                            kt_b.data(), n_act);
                }

                const std::size_t spin_off = su * nnz_u;
                visit_edges([&](const int be_a, const int be_c, const std::int64_t be_edge) {
                    const auto a = static_cast<std::size_t>(be_a);
                    const auto c = static_cast<std::size_t>(be_c);
                    double val = m_b[a * na_u + c] + m_b[c * na_u + a];
                    if (has_kw) {
                        val += kt_b[a * na_u + c];
                    }
                    acc[spin_off + static_cast<std::size_t>(be_edge)] += val;
                });
            }
        };

        Kokkos::parallel_for(
            "siesta_kokkos_vmat",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0,
                                                                                        n_blocks),
            [&](const std::int64_t blk) {
                const std::int64_t lo = std::max(b_beg, blk * n_batches / n_blocks);
                const std::int64_t hi = std::min(b_end, (blk + 1) * n_batches / n_blocks);
                for (std::int64_t b = lo; b < hi; ++b) {
                    process_batch(b, block_acc[static_cast<std::size_t>(blk)]);
                }
            });
        Kokkos::fence();
    }

    sum_block_accumulators(block_acc, vmat);
    return vmat;
}

std::vector<double> assemble_zora_soc_matrix(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const BeckeGrid& grid,
    const std::vector<double>& k_weight, const GridEvalContext* ctx) {
    structure.validate();
    basis.validate();
    pattern.validate();
    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    if (k_weight.size() != n_pts) {
        throw std::invalid_argument("k_weight size must equal grid.n_points.");
    }

    const std::size_t nnz_u = static_cast<std::size_t>(pattern.nnz);
    std::vector<double> h_soc(6 * nnz_u, 0.0);
    if (grid.n_points == 0 || grid.batch_plan.n_batches == 0) {
        return h_soc;
    }

    const std::int64_t n_batches = grid.batch_plan.n_batches;
    const bool use_edges = (ctx != nullptr && ctx->n_batches == n_batches);
    const bool use_cached_orbs = (use_edges && ctx->orbitals_cached);
    const bool use_streamed_orbs = (use_edges && !ctx->orbitals_cached &&
                                    ctx->use_pinned_streaming && ctx->stream_num_chunks > 0);
    std::vector<const core::RadialTable*> orb_ptrs;
    if (!use_cached_orbs) {
        orb_ptrs = build_orb_radial_ptrs(structure, species, basis);
    }

    // (Lx, Ly, Lz) per CSR edge, accumulated per block of batches as in assemble_potential_matrix.
    const std::size_t acc_len = 3 * nnz_u;
    const std::int64_t n_blocks = vmat_block_count(n_batches, acc_len);
    std::vector<std::vector<double>> block_acc(static_cast<std::size_t>(n_blocks),
                                               std::vector<double>(acc_len, 0.0));
    const int n_chunks = use_streamed_orbs ? ctx->stream_num_chunks : 1;

    for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
        std::int64_t b_beg = 0;
        std::int64_t b_end = n_batches;
        StreamChunkBuffers sb;
        if (use_streamed_orbs) {
            sb = stage_stream_chunk(structure, orb_ptrs, basis, grid, *ctx, chunk_idx, true);
            b_beg = sb.b_beg;
            b_end = sb.b_end;
        }

        auto process_batch = [&](const std::int64_t b, std::vector<double>& acc) {
            const auto bu = static_cast<std::size_t>(b);
            const std::int64_t p_beg = grid.batch_plan.batch_point_offsets[bu];
            const std::int64_t p_end = grid.batch_plan.batch_point_offsets[bu + 1];
            const std::int64_t o_beg = grid.batch_plan.batch_orb_offsets[bu];
            const std::int64_t o_end = grid.batch_plan.batch_orb_offsets[bu + 1];
            const int n_pts_b = static_cast<int>(p_beg < p_end ? (p_end - p_beg) : 0);
            const int n_act = static_cast<int>(o_beg < o_end ? (o_end - o_beg) : 0);
            if (n_pts_b == 0 || n_act == 0) {
                return;
            }

            std::vector<double> phi_tmp;
            std::vector<double> grad_phi_tmp;
            const double* grad_phi_ptr = nullptr;
            if (use_cached_orbs) {
                grad_phi_ptr = ctx->grad_phi_batches[bu].data();
            } else if (use_streamed_orbs) {
                const std::int64_t off =
                    sb.local_phi_offsets[static_cast<std::size_t>(b - sb.b_beg)];
                grad_phi_ptr = sb.grad + 3 * off;
            } else {
                eval_batch_orbitals_with_ptrs(structure, orb_ptrs, basis, grid, b, phi_tmp,
                                              &grad_phi_tmp);
                grad_phi_ptr = grad_phi_tmp.data();
            }

            const std::size_t na_u = static_cast<std::size_t>(n_act);
            const std::size_t np_u = static_cast<std::size_t>(n_pts_b);
            std::vector<BatchEdge> local_edges;
            if (!use_edges) {
                local_edges.reserve(na_u * na_u);
                for (std::size_t a = 0; a < na_u; ++a) {
                    const auto& ea = grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a];
                    for (std::size_t c = 0; c < na_u; ++c) {
                        const auto& ec =
                            grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + c];
                        const std::int64_t edge = find_csr_edge(
                            pattern, ea.orb_idx, ec.orb_idx, ec.shift[0] - ea.shift[0],
                            ec.shift[1] - ea.shift[1], ec.shift[2] - ea.shift[2]);
                        if (edge >= 0) {
                            local_edges.push_back({static_cast<int>(a), static_cast<int>(c), edge});
                        }
                    }
                }
            }
            const auto visit_edges = [&](auto&& f) {
                if (use_edges) {
                    for_each_batch_edge(*ctx, grid, pattern, b, f);
                } else {
                    for (const auto& be : local_edges) {
                        f(be.a, be.c, be.edge);
                    }
                }
            };
            if (!use_edges && local_edges.empty()) {
                return;
            }

            std::vector<double> w_grad(3 * na_u * np_u, 0.0);
            for (int d = 0; d < 3; ++d) {
                const std::size_t d_off = static_cast<std::size_t>(d) * na_u * np_u;
                for (std::size_t a = 0; a < na_u; ++a) {
                    for (std::size_t p = 0; p < np_u; ++p) {
                        const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                        w_grad[d_off + a * np_u + p] =
                            grid.weights[gp] * k_weight[gp] * grad_phi_ptr[d_off + a * np_u + p];
                    }
                }
            }

            std::vector<double> l_mat(na_u * na_u, 0.0);
            constexpr int kBeta[3] = {1, 2, 0};
            constexpr int kGamma[3] = {2, 0, 1};
            for (int al = 0; al < 3; ++al) {
                const std::size_t b_off = static_cast<std::size_t>(kBeta[al]) * na_u * np_u;
                const std::size_t g_off = static_cast<std::size_t>(kGamma[al]) * na_u * np_u;
                // L_al(a, c) = G_beta(a, p) * wG_gamma(c, p)^T - sym transpose
                gemm_nt(n_act, n_act, n_pts_b, &grad_phi_ptr[b_off], n_pts_b, &w_grad[g_off],
                        n_pts_b, l_mat.data(), n_act);
                const std::size_t dst_off = static_cast<std::size_t>(al) * nnz_u;
                visit_edges([&](const int be_a, const int be_c, const std::int64_t be_edge) {
                    const auto a = static_cast<std::size_t>(be_a);
                    const auto c = static_cast<std::size_t>(be_c);
                    acc[dst_off + static_cast<std::size_t>(be_edge)] +=
                        l_mat[a * na_u + c] - l_mat[c * na_u + a];
                });
            }
        };

        Kokkos::parallel_for(
            "siesta_kokkos_zora_soc",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0,
                                                                                        n_blocks),
            [&](const std::int64_t blk) {
                const std::int64_t lo = std::max(b_beg, blk * n_batches / n_blocks);
                const std::int64_t hi = std::min(b_end, (blk + 1) * n_batches / n_blocks);
                for (std::int64_t b = lo; b < hi; ++b) {
                    process_batch(b, block_acc[static_cast<std::size_t>(blk)]);
                }
            });
        Kokkos::fence();
    }

    std::vector<double> l_sum(acc_len, 0.0);
    sum_block_accumulators(block_acc, l_sum);
    for (std::size_t eu = 0; eu < nnz_u; ++eu) {
        const double lx = l_sum[0 * nnz_u + eu];
        const double ly = l_sum[1 * nnz_u + eu];
        const double lz = l_sum[2 * nnz_u + eu];
        h_soc[2 * nnz_u + eu] += ly;
        h_soc[3 * nnz_u + eu] += lx;
        h_soc[4 * nnz_u + eu] += lz;
        h_soc[5 * nnz_u + eu] -= lz;
    }
    return h_soc;
}

std::vector<double> assemble_kinetic_weighted_matrix(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const BeckeGrid& grid,
    const std::vector<double>& k_weight, const GridEvalContext* ctx) {
    structure.validate();
    basis.validate();
    pattern.validate();
    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    if (k_weight.size() != n_pts) {
        throw std::invalid_argument("k_weight size must equal grid.n_points.");
    }

    const std::size_t nnz_u = static_cast<std::size_t>(pattern.nnz);
    std::vector<double> dt_mat(nnz_u, 0.0);
    if (grid.n_points == 0 || grid.batch_plan.n_batches == 0) {
        return dt_mat;
    }

    const std::int64_t n_batches = grid.batch_plan.n_batches;
    const bool use_edges = (ctx != nullptr && ctx->n_batches == n_batches);
    const bool use_cached_orbs = (use_edges && ctx->orbitals_cached);
    const bool use_streamed_orbs = (use_edges && !ctx->orbitals_cached &&
                                    ctx->use_pinned_streaming && ctx->stream_num_chunks > 0);
    std::vector<const core::RadialTable*> orb_ptrs;
    if (!use_cached_orbs) {
        orb_ptrs = build_orb_radial_ptrs(structure, species, basis);
    }

    if (use_cached_orbs || use_streamed_orbs) {
        // Wave assembly (D-030): per batch K = grad Phi (w k grad Phi)^T as one GEMM.
        const OwnerPlan plan = build_owner_plan(*ctx, grid, basis, structure.n_atoms());
        const int n_chunks = use_streamed_orbs ? ctx->stream_num_chunks : 1;
        for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
            StreamChunkBuffers sb;
            std::int64_t b_beg = 0;
            std::int64_t b_end = n_batches;
            if (use_streamed_orbs) {
                sb = stage_stream_chunk(structure, orb_ptrs, basis, grid, *ctx, chunk_idx, true);
                b_beg = sb.b_beg;
                b_end = sb.b_end;
            }
            const auto compute = [&](std::int64_t b, double* s_out) {
                const auto bu = static_cast<std::size_t>(b);
                const std::int64_t p_beg = grid.batch_plan.batch_point_offsets[bu];
                const auto np_u =
                    static_cast<std::size_t>(grid.batch_plan.batch_point_offsets[bu + 1] - p_beg);
                const auto na_u =
                    static_cast<std::size_t>(grid.batch_plan.batch_orb_offsets[bu + 1] -
                                             grid.batch_plan.batch_orb_offsets[bu]);
                const double* grad_ptr =
                    use_cached_orbs
                        ? ctx->grad_phi_batches[bu].data()
                        : sb.grad +
                              3 * sb.local_phi_offsets[static_cast<std::size_t>(b - sb.b_beg)];
                const std::size_t kd = 3 * np_u;
                std::vector<double> g_mat(na_u * kd);
                std::vector<double> wg_mat(na_u * kd);
                for (std::size_t a = 0; a < na_u; ++a) {
                    for (std::size_t d = 0; d < 3; ++d) {
                        for (std::size_t p = 0; p < np_u; ++p) {
                            const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                            const double gv = grad_ptr[d * na_u * np_u + a * np_u + p];
                            g_mat[a * kd + d * np_u + p] = gv;
                            wg_mat[a * kd + d * np_u + p] = grid.weights[gp] * k_weight[gp] * gv;
                        }
                    }
                }
                gemm_nt(static_cast<int>(na_u), static_cast<int>(na_u), static_cast<int>(kd),
                        g_mat.data(), static_cast<int>(kd), wg_mat.data(), static_cast<int>(kd),
                        s_out, static_cast<int>(na_u));
            };
            wave_assemble(*ctx, grid, basis, pattern, plan, 1, b_beg, b_end, dt_mat, compute);
        }
        return dt_mat;
    }

    // Without cached or streamed orbitals: per-block accumulators as in assemble_potential_matrix.
    const std::size_t acc_len = dt_mat.size();
    const std::int64_t n_blocks = vmat_block_count(n_batches, acc_len);
    std::vector<std::vector<double>> block_acc(static_cast<std::size_t>(n_blocks),
                                               std::vector<double>(acc_len, 0.0));
    const int n_chunks = use_streamed_orbs ? ctx->stream_num_chunks : 1;

    for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
        std::int64_t b_beg = 0;
        std::int64_t b_end = n_batches;
        StreamChunkBuffers sb;
        if (use_streamed_orbs) {
            sb = stage_stream_chunk(structure, orb_ptrs, basis, grid, *ctx, chunk_idx, true);
            b_beg = sb.b_beg;
            b_end = sb.b_end;
        }

        auto process_batch = [&](const std::int64_t b, std::vector<double>& acc) {
            const auto bu = static_cast<std::size_t>(b);
            const std::int64_t p_beg = grid.batch_plan.batch_point_offsets[bu];
            const std::int64_t p_end = grid.batch_plan.batch_point_offsets[bu + 1];
            const std::int64_t o_beg = grid.batch_plan.batch_orb_offsets[bu];
            const std::int64_t o_end = grid.batch_plan.batch_orb_offsets[bu + 1];
            const int n_pts_b = static_cast<int>(p_end - p_beg);
            const int n_act = static_cast<int>(o_end - o_beg);
            if (n_pts_b == 0 || n_act == 0) {
                return;
            }

            std::vector<double> phi_tmp;
            std::vector<double> grad_phi_tmp;
            const double* grad_phi_ptr = nullptr;
            if (use_cached_orbs) {
                grad_phi_ptr = ctx->grad_phi_batches[bu].data();
            } else if (use_streamed_orbs) {
                const std::int64_t off =
                    sb.local_phi_offsets[static_cast<std::size_t>(b - sb.b_beg)];
                grad_phi_ptr = sb.grad + 3 * off;
            } else {
                eval_batch_orbitals_with_ptrs(structure, orb_ptrs, basis, grid, b, phi_tmp,
                                              &grad_phi_tmp);
                grad_phi_ptr = grad_phi_tmp.data();
            }

            const std::size_t na_u = static_cast<std::size_t>(n_act);
            const std::size_t np_u = static_cast<std::size_t>(n_pts_b);
            const int k_dim = 3 * n_pts_b;
            const std::size_t kd_u = static_cast<std::size_t>(k_dim);

            std::vector<BatchEdge> local_edges;
            if (!use_edges) {
                local_edges.reserve(na_u * na_u);
                for (std::size_t a = 0; a < na_u; ++a) {
                    const auto& ea = grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a];
                    for (std::size_t c = 0; c < na_u; ++c) {
                        const auto& ec =
                            grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + c];
                        const std::int64_t edge = find_csr_edge(
                            pattern, ea.orb_idx, ec.orb_idx, ec.shift[0] - ea.shift[0],
                            ec.shift[1] - ea.shift[1], ec.shift[2] - ea.shift[2]);
                        if (edge >= 0) {
                            local_edges.push_back({static_cast<int>(a), static_cast<int>(c), edge});
                        }
                    }
                }
            }
            const auto visit_edges = [&](auto&& f) {
                if (use_edges) {
                    for_each_batch_edge(*ctx, grid, pattern, b, f);
                } else {
                    for (const auto& be : local_edges) {
                        f(be.a, be.c, be.edge);
                    }
                }
            };
            if (!use_edges && local_edges.empty()) {
                return;
            }

            // Stack G(a, d*np_u + p) = d_d phi_a(p) and WG(a, d*np_u + p) = w_p k_w(p) d_d
            // phi_a(p)
            std::vector<double> g_mat(na_u * kd_u, 0.0);
            std::vector<double> wg_mat(na_u * kd_u, 0.0);
            for (std::size_t a = 0; a < na_u; ++a) {
                for (int d = 0; d < 3; ++d) {
                    const std::size_t du = static_cast<std::size_t>(d);
                    for (std::size_t p = 0; p < np_u; ++p) {
                        const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                        const double gv = grad_phi_ptr[du * na_u * np_u + a * np_u + p];
                        const std::size_t col = du * np_u + p;
                        g_mat[a * kd_u + col] = gv;
                        wg_mat[a * kd_u + col] = grid.weights[gp] * k_weight[gp] * gv;
                    }
                }
            }

            std::vector<double> m_b(na_u * na_u, 0.0);
            gemm_nt(n_act, n_act, k_dim, g_mat.data(), k_dim, wg_mat.data(), k_dim, m_b.data(),
                    n_act);
            visit_edges([&](const int be_a, const int be_c, const std::int64_t be_edge) {
                const auto a = static_cast<std::size_t>(be_a);
                const auto c = static_cast<std::size_t>(be_c);
                acc[static_cast<std::size_t>(be_edge)] += m_b[a * na_u + c];
            });
        };

        Kokkos::parallel_for(
            "siesta_kokkos_t_weighted",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0,
                                                                                        n_blocks),
            [&](const std::int64_t blk) {
                const std::int64_t lo = std::max(b_beg, blk * n_batches / n_blocks);
                const std::int64_t hi = std::min(b_end, (blk + 1) * n_batches / n_blocks);
                for (std::int64_t b = lo; b < hi; ++b) {
                    process_batch(b, block_acc[static_cast<std::size_t>(blk)]);
                }
            });
        Kokkos::fence();
    }

    sum_block_accumulators(block_acc, dt_mat);
    return dt_mat;
}

std::vector<double> compute_tau_grad_on_grid(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const BeckeGrid& grid,
    const std::vector<double>& dm_sparse, int nspin, const GridEvalContext* ctx) {
    structure.validate();
    basis.validate();
    pattern.validate();
    if (nspin != 1 && nspin != 2 && nspin != 4 && nspin != 8) {
        throw std::invalid_argument("compute_tau_grad_on_grid supports nspin in {1, 2, 4, 8}.");
    }
    const bool is_nc = (nspin == 4 || nspin == 8);
    const int n_ch = is_nc ? 6 : nspin;
    const int n_scal = is_nc ? 2 : nspin;
    if (dm_sparse.size() !=
        static_cast<std::size_t>(n_ch) * static_cast<std::size_t>(pattern.nnz)) {
        throw std::invalid_argument("dm_sparse size must equal n_ch * pattern.nnz.");
    }

    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    std::vector<double> tau_grad(n_pts, 0.0);
    if (grid.n_points == 0 || grid.batch_plan.n_batches == 0) {
        return tau_grad;
    }

    const std::int64_t n_batches = grid.batch_plan.n_batches;
    const bool use_edges = (ctx != nullptr && ctx->n_batches == n_batches);
    const bool use_cached_orbs = (use_edges && ctx->orbitals_cached);
    const bool use_streamed_orbs = (use_edges && !ctx->orbitals_cached &&
                                    ctx->use_pinned_streaming && ctx->stream_num_chunks > 0);
    std::vector<const core::RadialTable*> orb_ptrs;
    if (!use_cached_orbs) {
        orb_ptrs = build_orb_radial_ptrs(structure, species, basis);
    }
    const std::size_t nnz_u = static_cast<std::size_t>(pattern.nnz);
    const int n_chunks = use_streamed_orbs ? ctx->stream_num_chunks : 1;

    for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
        std::int64_t b_beg = 0;
        std::int64_t b_end = n_batches;
        StreamChunkBuffers sb;
        if (use_streamed_orbs) {
            sb = stage_stream_chunk(structure, orb_ptrs, basis, grid, *ctx, chunk_idx, true);
            b_beg = sb.b_beg;
            b_end = sb.b_end;
        }

        Kokkos::parallel_for(
            "siesta_kokkos_tau_grad",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(b_beg,
                                                                                        b_end),
            [&](const std::int64_t b) {
                const auto bu = static_cast<std::size_t>(b);
                const std::int64_t p_beg = grid.batch_plan.batch_point_offsets[bu];
                const std::int64_t p_end = grid.batch_plan.batch_point_offsets[bu + 1];
                const std::int64_t o_beg = grid.batch_plan.batch_orb_offsets[bu];
                const std::int64_t o_end = grid.batch_plan.batch_orb_offsets[bu + 1];
                const int n_pts_b = static_cast<int>(p_end - p_beg);
                const int n_act = static_cast<int>(o_end - o_beg);
                if (n_pts_b == 0 || n_act == 0) {
                    return;
                }

                std::vector<double> phi_tmp;
                std::vector<double> grad_phi_tmp;
                const double* grad_phi_ptr = nullptr;
                if (use_cached_orbs) {
                    grad_phi_ptr = ctx->grad_phi_batches[bu].data();
                } else if (use_streamed_orbs) {
                    const std::int64_t off =
                        sb.local_phi_offsets[static_cast<std::size_t>(b - sb.b_beg)];
                    grad_phi_ptr = sb.grad + 3 * off;
                } else {
                    eval_batch_orbitals_with_ptrs(structure, orb_ptrs, basis, grid, b, phi_tmp,
                                                  &grad_phi_tmp);
                    grad_phi_ptr = grad_phi_tmp.data();
                }

                const std::size_t na_u = static_cast<std::size_t>(n_act);
                const std::size_t np_u = static_cast<std::size_t>(n_pts_b);
                std::vector<BatchEdge> local_edges;
                if (!use_edges) {
                    local_edges.reserve(na_u * na_u);
                    for (std::size_t a = 0; a < na_u; ++a) {
                        const auto& ea =
                            grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a];
                        for (std::size_t c = 0; c < na_u; ++c) {
                            const auto& ec =
                                grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + c];
                            const std::int64_t edge = find_csr_edge(
                                pattern, ea.orb_idx, ec.orb_idx, ec.shift[0] - ea.shift[0],
                                ec.shift[1] - ea.shift[1], ec.shift[2] - ea.shift[2]);
                            if (edge >= 0) {
                                local_edges.push_back(
                                    {static_cast<int>(a), static_cast<int>(c), edge});
                            }
                        }
                    }
                }
                const auto visit_edges = [&](auto&& f) {
                    if (use_edges) {
                        for_each_batch_edge(*ctx, grid, pattern, b, f);
                    } else {
                        for (const auto& be : local_edges) {
                            f(be.a, be.c, be.edge);
                        }
                    }
                };

                std::vector<double> d_loc(na_u * na_u, 0.0);
                visit_edges([&](const int be_a, const int be_c, const std::int64_t be_edge) {
                    const auto eu = static_cast<std::size_t>(be_edge);
                    double dsum = dm_sparse[eu];
                    if (n_scal == 2) {
                        dsum += dm_sparse[nnz_u + eu];
                    }
                    d_loc[static_cast<std::size_t>(be_a) * na_u + static_cast<std::size_t>(be_c)] =
                        dsum;
                });

                std::vector<double> xg_b(3 * na_u * np_u, 0.0);
                for (int d = 0; d < 3; ++d) {
                    const std::size_t du = static_cast<std::size_t>(d);
                    gemm_nn(n_act, n_pts_b, n_act, d_loc.data(), n_act,
                            &grad_phi_ptr[du * na_u * np_u], n_pts_b, &xg_b[du * na_u * np_u],
                            n_pts_b);
                }

                for (std::size_t p = 0; p < np_u; ++p) {
                    double t_val = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        const std::size_t d_off = static_cast<std::size_t>(d) * na_u * np_u;
                        for (std::size_t a = 0; a < na_u; ++a) {
                            t_val +=
                                grad_phi_ptr[d_off + a * np_u + p] * xg_b[d_off + a * np_u + p];
                        }
                    }
                    tau_grad[static_cast<std::size_t>(p_beg) + p] = t_val;
                }
            });
        Kokkos::fence();
    }
    return tau_grad;
}

OrbitalGridForceStress compute_orbital_grid_forces_stress(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const BeckeGrid& grid,
    const std::vector<double>& dm_sparse, const std::vector<double>& v_eff_loc,
    const std::vector<double>& grad_pot, const std::vector<double>& k_weight, int nspin,
    const GridEvalContext* ctx, bool include_soc_pulay, const std::vector<double>& soc_k_weight) {
    structure.validate();
    basis.validate();
    pattern.validate();
    if (nspin != 1 && nspin != 2 && nspin != 4 && nspin != 8) {
        throw std::invalid_argument(
            "compute_orbital_grid_forces_stress supports nspin in {1, 2, 4, 8}.");
    }
    const bool is_nc = (nspin == 4 || nspin == 8);
    const int n_ch = is_nc ? 6 : nspin;
    const int n_pot = is_nc ? 4 : nspin;
    const std::size_t nnz_u = static_cast<std::size_t>(pattern.nnz);
    const std::size_t n_pts = static_cast<std::size_t>(grid.n_points);
    if (dm_sparse.size() != static_cast<std::size_t>(n_ch) * nnz_u) {
        throw std::invalid_argument("dm_sparse size must equal n_ch * pattern.nnz.");
    }
    if (v_eff_loc.size() != static_cast<std::size_t>(n_pot) * n_pts) {
        throw std::invalid_argument("v_eff_loc size must equal n_pot * grid.n_points.");
    }
    const bool has_grad = !grad_pot.empty();
    if (has_grad && grad_pot.size() != static_cast<std::size_t>(3 * n_pot) * n_pts) {
        throw std::invalid_argument("grad_pot size must be empty or 3 * n_pot * grid.n_points.");
    }
    const bool has_kweight = !k_weight.empty();
    const bool kw_per_spin = (k_weight.size() == static_cast<std::size_t>(n_pot) * n_pts);
    if (has_kweight && k_weight.size() != n_pts && !kw_per_spin) {
        throw std::invalid_argument(
            "k_weight size must be empty, grid.n_points, or n_pot * grid.n_points.");
    }
    const bool use_soc = include_soc_pulay && (nspin == 8) && !soc_k_weight.empty();
    if (use_soc && soc_k_weight.size() != n_pts) {
        throw std::invalid_argument("soc_k_weight size must equal grid.n_points.");
    }

    const int n_atoms = structure.n_atoms();
    OrbitalGridForceStress result;
    result.forces.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});
    result.tau_grad.assign(n_pts, 0.0);
    if (grid.n_points == 0 || grid.batch_plan.n_batches == 0) {
        return result;
    }

    const std::int64_t n_batches = grid.batch_plan.n_batches;
    const bool need_hess = has_grad || has_kweight || use_soc;
    const bool use_edges = (ctx != nullptr && ctx->n_batches == n_batches);
    const bool use_cached_orbs = (use_edges && ctx->orbitals_cached && !need_hess);
    std::vector<const core::RadialTable*> orb_ptrs;
    if (!use_cached_orbs) {
        orb_ptrs = build_orb_radial_ptrs(structure, species, basis);
    }
    const double omega = structure.volume();
    const auto& A_cell = structure.cell;

    struct BatchForceStress {
        std::vector<std::array<double, 3>> f;
        std::array<double, 9> raw_stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    };
    std::vector<BatchForceStress> batch_fs(static_cast<std::size_t>(n_batches));

    Kokkos::parallel_for(
        "siesta_kokkos_orb_grid_fs",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_batches),
        [&](const std::int64_t b) {
            const auto bu = static_cast<std::size_t>(b);
            auto& bfs = batch_fs[bu];
            bfs.f.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});

            const std::int64_t p_beg = grid.batch_plan.batch_point_offsets[bu];
            const std::int64_t p_end = grid.batch_plan.batch_point_offsets[bu + 1];
            const std::int64_t o_beg = grid.batch_plan.batch_orb_offsets[bu];
            const std::int64_t o_end = grid.batch_plan.batch_orb_offsets[bu + 1];
            const int n_pts_b = static_cast<int>(p_end - p_beg);
            const int n_act = static_cast<int>(o_end - o_beg);
            if (n_pts_b == 0 || n_act == 0) {
                return;
            }

            std::vector<double> phi_tmp;
            std::vector<double> grad_phi_tmp;
            std::vector<double> hess_phi_b;
            const double* phi_ptr = nullptr;
            const double* grad_phi_ptr = nullptr;
            if (use_cached_orbs) {
                phi_ptr = ctx->phi_batches[bu].data();
                grad_phi_ptr = ctx->grad_phi_batches[bu].data();
            } else {
                eval_batch_orbitals_with_ptrs(structure, orb_ptrs, basis, grid, b, phi_tmp,
                                              &grad_phi_tmp, need_hess ? &hess_phi_b : nullptr);
                phi_ptr = phi_tmp.data();
                grad_phi_ptr = grad_phi_tmp.data();
            }

            const std::size_t na_u = static_cast<std::size_t>(n_act);
            const std::size_t np_u = static_cast<std::size_t>(n_pts_b);
            std::vector<BatchEdge> local_edges;
            if (!use_edges) {
                local_edges.reserve(na_u * na_u);
                for (std::size_t a = 0; a < na_u; ++a) {
                    const auto& ea = grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a];
                    for (std::size_t c = 0; c < na_u; ++c) {
                        const auto& ec =
                            grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + c];
                        const std::int64_t edge = find_csr_edge(
                            pattern, ea.orb_idx, ec.orb_idx, ec.shift[0] - ea.shift[0],
                            ec.shift[1] - ea.shift[1], ec.shift[2] - ea.shift[2]);
                        if (edge >= 0) {
                            local_edges.push_back({static_cast<int>(a), static_cast<int>(c), edge});
                        }
                    }
                }
            }
            const auto visit_edges = [&](auto&& f) {
                if (use_edges) {
                    for_each_batch_edge(*ctx, grid, pattern, b, f);
                } else {
                    for (const auto& be : local_edges) {
                        f(be.a, be.c, be.edge);
                    }
                }
            };

            std::vector<double> d_loc(na_u * na_u, 0.0);
            std::vector<double> x_all(static_cast<std::size_t>(n_pot) * na_u * np_u, 0.0);
            std::vector<double> xg_all;
            if (need_hess) {
                xg_all.assign(static_cast<std::size_t>(n_pot) * 3 * na_u * np_u, 0.0);
            }

            for (int s = 0; s < n_pot; ++s) {
                if (s > 0) {
                    std::fill(d_loc.begin(), d_loc.end(), 0.0);
                }
                const std::size_t spin_off = static_cast<std::size_t>(s) * nnz_u;
                visit_edges([&](const int be_a, const int be_c, const std::int64_t be_edge) {
                    d_loc[static_cast<std::size_t>(be_a) * na_u + static_cast<std::size_t>(be_c)] =
                        dm_sparse[spin_off + static_cast<std::size_t>(be_edge)];
                });
                if (is_nc && s >= 2) {
                    for (std::size_t a = 0; a < na_u; ++a) {
                        for (std::size_t c = a + 1; c < na_u; ++c) {
                            const double avg = 0.5 * (d_loc[a * na_u + c] + d_loc[c * na_u + a]);
                            d_loc[a * na_u + c] = avg;
                            d_loc[c * na_u + a] = avg;
                        }
                    }
                }
                const std::size_t su = static_cast<std::size_t>(s);
                gemm_nn(n_act, n_pts_b, n_act, d_loc.data(), n_act, phi_ptr, n_pts_b,
                        &x_all[su * na_u * np_u], n_pts_b);
                if (need_hess) {
                    for (int d = 0; d < 3; ++d) {
                        const std::size_t du = static_cast<std::size_t>(d);
                        gemm_nn(n_act, n_pts_b, n_act, d_loc.data(), n_act,
                                &grad_phi_ptr[du * na_u * np_u], n_pts_b,
                                &xg_all[(su * 3 + du) * na_u * np_u], n_pts_b);
                    }
                }
            }

            std::vector<double> xsoc;
            if (use_soc) {
                xsoc.assign(3 * na_u * np_u, 0.0);
                std::array<std::vector<double>, 3> j_loc{
                    std::vector<double>(na_u * na_u, 0.0),
                    std::vector<double>(na_u * na_u, 0.0),
                    std::vector<double>(na_u * na_u, 0.0),
                };
                visit_edges([&](const int be_a, const int be_c, const std::int64_t be_edge) {
                    const auto idx =
                        static_cast<std::size_t>(be_a) * na_u + static_cast<std::size_t>(be_c);
                    const auto eu = static_cast<std::size_t>(be_edge);
                    j_loc[0][idx] = 2.0 * dm_sparse[3 * nnz_u + eu];
                    j_loc[1][idx] = 2.0 * dm_sparse[2 * nnz_u + eu];
                    j_loc[2][idx] = dm_sparse[4 * nnz_u + eu] - dm_sparse[5 * nnz_u + eu];
                });
                for (int comp = 0; comp < 3; ++comp) {
                    auto& jc = j_loc[static_cast<std::size_t>(comp)];
                    for (std::size_t a = 0; a < na_u; ++a) {
                        jc[a * na_u + a] = 0.0;
                        for (std::size_t c = a + 1; c < na_u; ++c) {
                            const double anti = 0.5 * (jc[a * na_u + c] - jc[c * na_u + a]);
                            jc[a * na_u + c] = anti;
                            jc[c * na_u + a] = -anti;
                        }
                    }
                }
                // xsoc[b, a, p] = sum_c (J_{kBeta[b], a, c} * grad_phi_{kGamma[b], c, p}
                //                      - J_{kGamma[b], a, c} * grad_phi_{kBeta[b], c, p})
                // e.g. b = 0 (x): J_y-term with grad_z minus J_z-term with grad_y.
                constexpr int kBeta[3] = {1, 2, 0};
                constexpr int kGamma[3] = {2, 0, 1};
                std::vector<double> tmp_soc(na_u * np_u, 0.0);
                for (int b_ax = 0; b_ax < 3; ++b_ax) {
                    const int ax1 = kBeta[b_ax];  // y for x
                    const int ax2 = kGamma[b_ax]; // z for x
                    double* xdest = &xsoc[static_cast<std::size_t>(b_ax) * na_u * np_u];
                    gemm_nn(n_act, n_pts_b, n_act, j_loc[static_cast<std::size_t>(ax2)].data(),
                            n_act, &grad_phi_ptr[static_cast<std::size_t>(ax1) * na_u * np_u],
                            n_pts_b, xdest, n_pts_b);
                    gemm_nn(n_act, n_pts_b, n_act, j_loc[static_cast<std::size_t>(ax1)].data(),
                            n_act, &grad_phi_ptr[static_cast<std::size_t>(ax2) * na_u * np_u],
                            n_pts_b, tmp_soc.data(), n_pts_b);
                    for (std::size_t k = 0; k < na_u * np_u; ++k) {
                        xdest[k] -= tmp_soc[k];
                    }
                }
            }

            if (need_hess) {
                const int n_scal = is_nc ? 2 : nspin;
                for (std::size_t p = 0; p < np_u; ++p) {
                    double t_val = 0.0;
                    for (int s = 0; s < n_scal; ++s) {
                        const std::size_t su = static_cast<std::size_t>(s);
                        for (int d = 0; d < 3; ++d) {
                            const std::size_t du = static_cast<std::size_t>(d);
                            const double* gp_ptr = &grad_phi_ptr[du * na_u * np_u];
                            const double* xg_ptr = &xg_all[(su * 3 + du) * na_u * np_u];
                            for (std::size_t a = 0; a < na_u; ++a) {
                                t_val += gp_ptr[a * np_u + p] * xg_ptr[a * np_u + p];
                            }
                        }
                    }
                    if (use_soc) {
                        for (int d = 0; d < 3; ++d) {
                            const std::size_t du = static_cast<std::size_t>(d);
                            const double* gp_ptr = &grad_phi_ptr[du * na_u * np_u];
                            const double* xs_ptr = &xsoc[du * na_u * np_u];
                            for (std::size_t a = 0; a < na_u; ++a) {
                                t_val += gp_ptr[a * np_u + p] * xs_ptr[a * np_u + p];
                            }
                        }
                    }
                    result.tau_grad[static_cast<std::size_t>(p_beg) + p] = t_val;
                }
            }

            // Map (gamma, alpha) -> symmetric Hessian component in (xx, xy, xz, yy, yz, zz)
            constexpr int kHessIdx[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};

            for (std::size_t a = 0; a < na_u; ++a) {
                const auto& entry = grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a];
                const int ia_orb = basis.atom_of_orb[static_cast<std::size_t>(entry.orb_idx)];
                const auto ia_orbu = static_cast<std::size_t>(ia_orb);
                const auto& ra = structure.positions[ia_orbu];
                const double ox = ra[0] + entry.shift[0] * A_cell[0] + entry.shift[1] * A_cell[3] +
                                  entry.shift[2] * A_cell[6];
                const double oy = ra[1] + entry.shift[0] * A_cell[1] + entry.shift[1] * A_cell[4] +
                                  entry.shift[2] * A_cell[7];
                const double oz = ra[2] + entry.shift[0] * A_cell[2] + entry.shift[1] * A_cell[5] +
                                  entry.shift[2] * A_cell[8];

                for (std::size_t p = 0; p < np_u; ++p) {
                    const std::size_t gp = static_cast<std::size_t>(p_beg) + p;
                    const double wp = grid.weights[gp];
                    const int ia_owner = grid.atom_of_point[gp];
                    const auto ia_ownu = static_cast<std::size_t>(ia_owner);

                    double c0_sum = 0.0;
                    double c1[3] = {0.0, 0.0, 0.0};

                    for (int s = 0; s < n_pot; ++s) {
                        const std::size_t su = static_cast<std::size_t>(s);
                        const double w_ch = (is_nc && s >= 2) ? 2.0 : 1.0;
                        const double x_ap = x_all[su * na_u * np_u + a * np_u + p];
                        c0_sum += w_ch * v_eff_loc[su * n_pts + gp] * x_ap;
                        if (has_grad) {
                            const double gx = grad_pot[(su * 3 + 0) * n_pts + gp];
                            const double gy = grad_pot[(su * 3 + 1) * n_pts + gp];
                            const double gz = grad_pot[(su * 3 + 2) * n_pts + gp];
                            const double xg0 = xg_all[(su * 3 + 0) * na_u * np_u + a * np_u + p];
                            const double xg1 = xg_all[(su * 3 + 1) * na_u * np_u + a * np_u + p];
                            const double xg2 = xg_all[(su * 3 + 2) * na_u * np_u + a * np_u + p];
                            c0_sum += w_ch * (gx * xg0 + gy * xg1 + gz * xg2);
                            c1[0] += w_ch * gx * x_ap;
                            c1[1] += w_ch * gy * x_ap;
                            c1[2] += w_ch * gz * x_ap;
                        }
                        if (has_kweight) {
                            const double kw =
                                kw_per_spin ? k_weight[su * n_pts + gp] : k_weight[gp];
                            const double w_kw = (kw_per_spin && is_nc && s >= 2)    ? (2.0 * kw)
                                                : (!kw_per_spin && is_nc && s >= 2) ? 0.0
                                                                                    : kw;
                            c1[0] += w_kw * xg_all[(su * 3 + 0) * na_u * np_u + a * np_u + p];
                            c1[1] += w_kw * xg_all[(su * 3 + 1) * na_u * np_u + a * np_u + p];
                            c1[2] += w_kw * xg_all[(su * 3 + 2) * na_u * np_u + a * np_u + p];
                        }
                    }
                    if (use_soc) {
                        const double k_soc = soc_k_weight[gp];
                        c1[0] += k_soc * xsoc[0 * na_u * np_u + a * np_u + p];
                        c1[1] += k_soc * xsoc[1 * na_u * np_u + a * np_u + p];
                        c1[2] += k_soc * xsoc[2 * na_u * np_u + a * np_u + p];
                    }

                    const double c0 = 2.0 * wp * c0_sum;
                    c1[0] *= 2.0 * wp;
                    c1[1] *= 2.0 * wp;
                    c1[2] *= 2.0 * wp;

                    double q[3] = {
                        c0 * grad_phi_ptr[0 * na_u * np_u + a * np_u + p],
                        c0 * grad_phi_ptr[1 * na_u * np_u + a * np_u + p],
                        c0 * grad_phi_ptr[2 * na_u * np_u + a * np_u + p],
                    };
                    if (need_hess) {
                        for (int al = 0; al < 3; ++al) {
                            for (int ga = 0; ga < 3; ++ga) {
                                const int h = kHessIdx[ga][al];
                                q[al] +=
                                    c1[ga] * hess_phi_b[static_cast<std::size_t>(h) * na_u * np_u +
                                                        a * np_u + p];
                            }
                        }
                    }

                    bfs.f[ia_ownu][0] -= q[0];
                    bfs.f[ia_ownu][1] -= q[1];
                    bfs.f[ia_ownu][2] -= q[2];
                    bfs.f[ia_orbu][0] += q[0];
                    bfs.f[ia_orbu][1] += q[1];
                    bfs.f[ia_orbu][2] += q[2];

                    const double vx = structure.positions[ia_ownu][0] - ox;
                    const double vy = structure.positions[ia_ownu][1] - oy;
                    const double vz = structure.positions[ia_ownu][2] - oz;
                    const double vvec[3] = {vx, vy, vz};
                    for (int al = 0; al < 3; ++al) {
                        for (int be = 0; be < 3; ++be) {
                            bfs.raw_stress[static_cast<std::size_t>(al + 3 * be)] +=
                                (q[al] * vvec[be]) / omega;
                        }
                    }
                }
            }
        });
    Kokkos::fence();

    for (std::int64_t b = 0; b < n_batches; ++b) {
        const auto& bfs = batch_fs[static_cast<std::size_t>(b)];
        for (int ia = 0; ia < n_atoms; ++ia) {
            const auto iu = static_cast<std::size_t>(ia);
            result.forces[iu][0] += bfs.f[iu][0];
            result.forces[iu][1] += bfs.f[iu][1];
            result.forces[iu][2] += bfs.f[iu][2];
        }
        for (std::size_t k = 0; k < 9; ++k) {
            result.raw_stress[k] += bfs.raw_stress[k];
        }
    }
    return result;
}

OnsiteZoraCorrection onsite_zora_correction(const core::Structure& structure,
                                            const std::vector<core::SpeciesData>& species,
                                            const core::BasisData& basis,
                                            const core::SparsePattern& pattern,
                                            const BeckeGrid& grid, bool with_soc) {
    structure.validate();
    basis.validate();
    pattern.validate();
    const std::size_t nnz_u = static_cast<std::size_t>(pattern.nnz);
    OnsiteZoraCorrection out;
    out.kinetic.assign(nnz_u, 0.0);
    if (with_soc) {
        out.soc_l.assign(3 * nnz_u, 0.0);
    }
    if (grid.n_points == 0 || grid.batch_plan.n_batches == 0) {
        return out;
    }
    const double c2 = core::kSpeedOfLightAu * core::kSpeedOfLightAu;
    // Free-atom ZORA weight k_A = K_A - 1/2 = V / (2 (2c^2 - V)) and dk_A/dr.
    auto k_atom = [&](const core::SpeciesData& sp, double r, double* dk_dr) {
        double dv = 0.0;
        const double v =
            core::eval_radial_table(sp.free_atom_potential, r, dk_dr != nullptr ? &dv : nullptr);
        const double den = std::max(1.0, 2.0 * c2 - v);
        if (dk_dr != nullptr) {
            *dk_dr = c2 * dv / (den * den);
        }
        return v / (2.0 * den);
    };
    const auto orb_ptrs = build_orb_radial_ptrs(structure, species, basis);

    // --- Grid values of the on-site blocks with the free-atom weight ---
    const std::int64_t n_batches = grid.batch_plan.n_batches;
    const std::size_t acc_len = (with_soc ? 4 : 1) * nnz_u;
    const std::int64_t n_blocks = vmat_block_count(n_batches, acc_len);
    std::vector<std::vector<double>> block_acc(static_cast<std::size_t>(n_blocks),
                                               std::vector<double>(acc_len, 0.0));
    const auto& A = structure.cell;
    auto process_batch = [&](const std::int64_t b, std::vector<double>& acc) {
        const auto bu = static_cast<std::size_t>(b);
        const std::int64_t p_beg = grid.batch_plan.batch_point_offsets[bu];
        const std::int64_t p_end = grid.batch_plan.batch_point_offsets[bu + 1];
        const std::int64_t o_beg = grid.batch_plan.batch_orb_offsets[bu];
        const std::int64_t o_end = grid.batch_plan.batch_orb_offsets[bu + 1];
        const auto np = static_cast<std::size_t>(p_end - p_beg);
        const auto na = static_cast<std::size_t>(o_end - o_beg);
        if (np == 0 || na == 0) {
            return;
        }
        std::vector<double> grad(3 * na * np, 0.0);
        eval_batch_orbitals_into(structure, orb_ptrs, basis, grid, b, nullptr, grad.data());
        std::size_t a0 = 0;
        while (a0 < na) {
            const auto& e0 = grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a0];
            const int ia = basis.atom_of_orb[static_cast<std::size_t>(e0.orb_idx)];
            const int isp = basis.species_of_orb[static_cast<std::size_t>(e0.orb_idx)];
            std::size_t a1 = a0 + 1;
            while (a1 < na) {
                const auto& eg = grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a1];
                if (basis.atom_of_orb[static_cast<std::size_t>(eg.orb_idx)] != ia ||
                    eg.shift != e0.shift) {
                    break;
                }
                ++a1;
            }
            const std::size_t ng = a1 - a0;
            const auto& sp = species[static_cast<std::size_t>(isp)];
            const auto& ra = structure.positions[static_cast<std::size_t>(ia)];
            const auto& sh = e0.shift;
            const double ox = ra[0] + sh[0] * A[0] + sh[1] * A[3] + sh[2] * A[6];
            const double oy = ra[1] + sh[0] * A[1] + sh[1] * A[4] + sh[2] * A[7];
            const double oz = ra[2] + sh[0] * A[2] + sh[1] * A[5] + sh[2] * A[8];
            std::vector<double> wk(np, 0.0);
            bool any = false;
            for (std::size_t p = 0; p < np; ++p) {
                const auto& pt = grid.coords[static_cast<std::size_t>(p_beg) + p];
                const double r =
                    std::sqrt((pt[0] - ox) * (pt[0] - ox) + (pt[1] - oy) * (pt[1] - oy) +
                              (pt[2] - oz) * (pt[2] - oz));
                wk[p] = grid.weights[static_cast<std::size_t>(p_beg) + p] * k_atom(sp, r, nullptr);
                any = any || (wk[p] != 0.0);
            }
            if (any) {
                // Packed group gradients G(a, d*np + p) and weighted copy.
                std::vector<double> g(ng * 3 * np);
                std::vector<double> wg(ng * 3 * np);
                for (std::size_t a = 0; a < ng; ++a) {
                    for (std::size_t d = 0; d < 3; ++d) {
                        for (std::size_t p = 0; p < np; ++p) {
                            const double gv = grad[d * na * np + (a0 + a) * np + p];
                            g[a * 3 * np + d * np + p] = gv;
                            wg[a * 3 * np + d * np + p] = wk[p] * gv;
                        }
                    }
                }
                const int ngi = static_cast<int>(ng);
                const int npi = static_cast<int>(np);
                std::vector<double> tk(ng * ng, 0.0);
                gemm_nt(ngi, ngi, 3 * npi, g.data(), 3 * npi, wg.data(), 3 * npi, tk.data(), ngi);
                std::array<std::vector<double>, 3> lk;
                if (with_soc) {
                    constexpr int kBeta[3] = {1, 2, 0};
                    constexpr int kGamma[3] = {2, 0, 1};
                    for (int al = 0; al < 3; ++al) {
                        lk[static_cast<std::size_t>(al)].assign(ng * ng, 0.0);
                        gemm_nt(ngi, ngi, npi, g.data() + kBeta[al] * npi, 3 * npi,
                                wg.data() + kGamma[al] * npi, 3 * npi,
                                lk[static_cast<std::size_t>(al)].data(), ngi);
                    }
                }
                for (std::size_t a = 0; a < ng; ++a) {
                    const int mu =
                        grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a0 + a].orb_idx;
                    for (std::size_t c = 0; c < ng; ++c) {
                        const int nu =
                            grid.batch_active_orbs[static_cast<std::size_t>(o_beg) + a0 + c]
                                .orb_idx;
                        const std::int64_t edge = find_csr_edge(pattern, mu, nu, 0, 0, 0);
                        if (edge < 0) {
                            continue;
                        }
                        const auto eu = static_cast<std::size_t>(edge);
                        acc[eu] += tk[a * ng + c];
                        if (with_soc) {
                            for (std::size_t al = 0; al < 3; ++al) {
                                acc[(1 + al) * nnz_u + eu] +=
                                    lk[al][a * ng + c] - lk[al][c * ng + a];
                            }
                        }
                    }
                }
            }
            a0 = a1;
        }
    };
    Kokkos::parallel_for(
        "siesta_kokkos_onsite_zora",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_blocks),
        [&](const std::int64_t blk) {
            const std::int64_t lo = blk * n_batches / n_blocks;
            const std::int64_t hi = (blk + 1) * n_batches / n_blocks;
            for (std::int64_t b = lo; b < hi; ++b) {
                process_batch(b, block_acc[static_cast<std::size_t>(blk)]);
            }
        });
    Kokkos::fence();
    std::vector<double> grid_vals(acc_len, 0.0);
    sum_block_accumulators(block_acc, grid_vals);

    // --- Exact one-centre radial integrals per pair of radial functions with equal l ---
    // Composite Simpson in x = ln r on [r0, min r_cut], 8 sub-intervals per table interval.
    auto radial = [&](const core::SpeciesData& sp, const core::RadialTable& t1,
                      const core::RadialTable& t2) {
        const int l = t1.l;
        const double r_end = std::min(t1.r_cut, t2.r_cut);
        const double r_beg = std::max(t1.r0, t2.r0);
        if (r_end <= r_beg) {
            return std::pair<double, double>{0.0, 0.0};
        }
        const double x0 = std::log(r_beg);
        const double x1 = std::log(r_end);
        int n = 8 * static_cast<int>(std::ceil((x1 - x0) / std::min(t1.h, t2.h)));
        n += n % 2;
        const double dx = (x1 - x0) / static_cast<double>(n);
        const double ll = static_cast<double>(l * (l + 1));
        double tk = 0.0;
        double so = 0.0;
        for (int i = 0; i <= n; ++i) {
            const double r = std::exp(x0 + static_cast<double>(i) * dx);
            double d1 = 0.0;
            double d2 = 0.0;
            const double f1 = core::eval_radial_table(t1, r, &d1);
            const double f2 = core::eval_radial_table(t2, r, &d2);
            const double rl = (l == 0) ? 1.0 : std::pow(r, l);
            const double rlm1 = (l == 0) ? 0.0 : static_cast<double>(l) * std::pow(r, l - 1);
            const double R1 = rl * f1;
            const double R2 = rl * f2;
            const double dR1 = rlm1 * f1 + rl * d1;
            const double dR2 = rlm1 * f2 + rl * d2;
            double dk = 0.0;
            const double k = k_atom(sp, r, &dk);
            const double wq = ((i == 0 || i == n) ? 1.0 : ((i % 2 != 0) ? 4.0 : 2.0)) * r;
            tk += wq * k * (dR1 * dR2 * r * r + ll * R1 * R2);
            so += wq * R1 * R2 * dk * r; // (k'/r) r^2
        }
        return std::pair<double, double>{tk * dx / 3.0, so * dx / 3.0};
    };
    // Angular <Y_lm | r x grad | Y_lm'> of the real solid harmonics used by the orbitals.
    constexpr int kL = 4; // orbital l <= 4 (two-centre engine limit)
    constexpr int kNSh = (kL + 1) * (kL + 1);
    std::vector<double> ang(with_soc ? 3 * kNSh * kNSh : 0, 0.0);
    std::vector<double> norm(kNSh, 0.0);
    {
        const LebedevRule leb = lebedev_rule(590);
        double c_lm[kNSh];
        double dc_lm[3 * kNSh];
        for (std::size_t q = 0; q < leb.weights.size(); ++q) {
            const auto& u = leb.coords[q];
            core::real_solid_harmonics_and_grad(u[0], u[1], u[2], kL, c_lm, dc_lm);
            for (int i = 0; i < kNSh; ++i) {
                norm[static_cast<std::size_t>(i)] += leb.weights[q] * c_lm[i] * c_lm[i];
            }
            if (!with_soc) {
                continue;
            }
            for (int j = 0; j < kNSh; ++j) {
                const double gx = dc_lm[3 * j + 0];
                const double gy = dc_lm[3 * j + 1];
                const double gz = dc_lm[3 * j + 2];
                const double cr[3] = {u[1] * gz - u[2] * gy, u[2] * gx - u[0] * gz,
                                      u[0] * gy - u[1] * gx};
                for (int i = 0; i < kNSh; ++i) {
                    for (int al = 0; al < 3; ++al) {
                        ang[(static_cast<std::size_t>(al) * kNSh + i) * kNSh + j] +=
                            leb.weights[q] * c_lm[i] * cr[al];
                    }
                }
            }
        }
    }
    // Exact on-site values, then correction = exact - grid on on-site edges.
    std::map<std::pair<const core::RadialTable*, const core::RadialTable*>,
             std::pair<double, double>>
        cache;
    for (int mu = 0; mu < basis.n_orb; ++mu) {
        const auto muu = static_cast<std::size_t>(mu);
        const int ia = basis.atom_of_orb[muu];
        const auto& sp = species[static_cast<std::size_t>(basis.species_of_orb[muu])];
        const int l1 = basis.l_of_orb[muu];
        const int i1 = l1 * l1 + basis.m_of_orb[muu] + l1;
        for (std::int64_t e = pattern.row_ptr[muu]; e < pattern.row_ptr[muu + 1]; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const auto nuu = static_cast<std::size_t>(pattern.col_idx[eu]);
            if (basis.atom_of_orb[nuu] != ia || pattern.cell_shifts[3 * eu] != 0 ||
                pattern.cell_shifts[3 * eu + 1] != 0 || pattern.cell_shifts[3 * eu + 2] != 0) {
                continue;
            }
            double t_exact = 0.0;
            std::array<double, 3> l_exact{0.0, 0.0, 0.0};
            const int l2 = basis.l_of_orb[nuu];
            if (l1 == l2) {
                const auto key = std::make_pair(orb_ptrs[muu], orb_ptrs[nuu]);
                auto it = cache.find(key);
                if (it == cache.end()) {
                    it = cache.emplace(key, radial(sp, *orb_ptrs[muu], *orb_ptrs[nuu])).first;
                }
                const int i2 = l2 * l2 + basis.m_of_orb[nuu] + l2;
                if (i1 == i2) {
                    // Angular factor: int c_lm(r^)^2 dOmega of the real solid harmonics.
                    t_exact = it->second.first * norm[static_cast<std::size_t>(i1)];
                }
                if (with_soc && l1 > 0) {
                    for (std::size_t al = 0; al < 3; ++al) {
                        l_exact[al] = -it->second.second *
                                      ang[(al * kNSh + static_cast<std::size_t>(i1)) * kNSh +
                                          static_cast<std::size_t>(i2)];
                    }
                }
            }
            out.kinetic[eu] = t_exact - grid_vals[eu];
            if (with_soc) {
                for (std::size_t al = 0; al < 3; ++al) {
                    out.soc_l[al * nnz_u + eu] = l_exact[al] - grid_vals[(1 + al) * nnz_u + eu];
                }
            }
        }
    }
    return out;
}

} // namespace siesta_kokkos::grid
