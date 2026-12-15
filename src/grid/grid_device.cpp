/**
 * @file grid_device.cpp
 * @brief Device kernels of the grid density and potential matrix (OPEN_ISSUES D1, D-029).
 *
 * One team per batch (at most \c GridBatchPlan::max_batch_size points). Orbital values are stored
 * per batch as [a][p] (gradients [d][a][p]) exactly as in the host cache, so consecutive threads
 * (points) read consecutive addresses.
 *
 * Density: \f$\rho_p = \sum_{ac} \phi_a(p) D_{ac} \phi_c(p)\f$. For each block of 32 rows a, a
 * thread keeps \f$x_a(p) = \sum_c D_{ac}\phi_c(p)\f$ in registers while the team streams 32 x 32
 * tiles of D (gathered from the sparse density matrix through the edge tables) through scratch.
 *
 * Potential matrix: per pair of 32-blocks (A, C >= A), the symmetric tile
 * \f$S_{ac} = \sum_p \phi_a Y_c + \phi_c Y_a\f$ with \f$Y_c = w_p(\tfrac12 v_p \phi_c +
 * \nabla v_p\cdot\nabla\phi_c)\f$ is accumulated over 32-point chunks in scratch and added to the
 * CSR edges (a, c) and (c, a) with atomics (the host loops add \f$M_{ac} + M_{ca}\f$ per edge).
 */

#include "grid_device.hpp"

#include "siesta_kokkos/core/kokkos_ctx.hpp"

#include <Kokkos_Core.hpp>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime_api.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace siesta_kokkos::grid {

namespace {

using Exec = core::ExecSpace;
using Mem = core::DeviceMemSpace;
using HostUnmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
using Team = Kokkos::TeamPolicy<Exec>::member_type;
using ScratchD = Kokkos::View<double*, Exec::scratch_memory_space, HostUnmanaged>;

constexpr int kTile = 32;
constexpr int kTile2 = kTile * kTile;
/// Leading dimension of the VmatFunctor operand tiles (R-E3): one double of padding per row,
/// so the lanes of a warp reading column q of rows j = 0..31 hit 32 different shared-memory
/// banks instead of one (stride 32 doubles = 256 bytes put every row in the same bank).
constexpr int kLd = kTile + 1;
constexpr int kTileLd = kTile * kLd;

template <class T> Kokkos::View<T*, Mem> upload(const std::vector<T>& h, const char* label) {
    Kokkos::View<T*, Mem> d(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
                            h.size());
    if (!h.empty()) {
        Kokkos::View<const T*, Kokkos::HostSpace, HostUnmanaged> hv(h.data(), h.size());
        Kokkos::deep_copy(d, hv);
    }
    return d;
}

/// Bytes of the host staging buffer used to pack consecutive batches for one device copy (T-8).
constexpr std::size_t kUploadStagingBytes = std::size_t{32} << 20;

/// Copies the host batches \p parts into \p d at offsets \p offset_of(b) (contiguous in b):
/// directly when the host can write \p d, else packed into a bounded staging buffer, one device
/// copy per full buffer (a batch larger than the buffer is copied alone).
template <class OffsetOf>
void upload_batches(const std::vector<std::vector<double>>& parts, const OffsetOf& offset_of,
                    const Kokkos::View<double*, Mem>& d) {
    using HostV = Kokkos::View<const double*, Kokkos::HostSpace, HostUnmanaged>;
    if constexpr (Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible) {
        for (std::size_t b = 0; b < parts.size(); ++b) {
            std::copy(parts[b].begin(), parts[b].end(), d.data() + offset_of(b));
        }
        Kokkos::fence();
    } else {
        const std::size_t cap = kUploadStagingBytes / sizeof(double);
        std::vector<double> stage;
        stage.reserve(cap);
        std::size_t stage_off = 0;
        const auto flush = [&] {
            if (!stage.empty()) {
                Kokkos::deep_copy(
                    Kokkos::subview(d, std::make_pair(stage_off, stage_off + stage.size())),
                    HostV(stage.data(), stage.size()));
                stage.clear();
            }
        };
        for (std::size_t b = 0; b < parts.size(); ++b) {
            const auto& p = parts[b];
            if (stage.size() + p.size() > cap) {
                flush();
            }
            if (p.size() > cap) {
                const std::size_t off = offset_of(b);
                Kokkos::deep_copy(Kokkos::subview(d, std::make_pair(off, off + p.size())),
                                  HostV(p.data(), p.size()));
                continue;
            }
            if (stage.empty()) {
                stage_off = offset_of(b);
            }
            stage.insert(stage.end(), p.begin(), p.end());
        }
        flush();
    }
}

template <class T> void download(const Kokkos::View<T*, Mem>& d, std::vector<T>& h) {
    h.resize(d.extent(0));
    if (!h.empty()) {
        Kokkos::View<T*, Kokkos::HostSpace, HostUnmanaged> hv(h.data(), h.size());
        Kokkos::deep_copy(hv, d);
    }
}

int team_size_for(int max_batch) {
    // One thread per point on GPUs; one thread per team on host back-ends.
    if constexpr (!core::kHasDeviceExecution) {
        return 1;
    }
    return std::clamp(max_batch, kTile, 256);
}

} // namespace

/// Device-resident batch orbitals, offsets and CSR edge tables of one grid (see grid_device.hpp).
struct DeviceGridCache {
    std::int64_t n_batches = 0;
    std::int64_t n_points = 0;
    std::int64_t nnz = 0;
    int max_batch = 0;
    Kokkos::View<std::int64_t*, Mem> pt_off;  // [n_batches + 1]
    Kokkos::View<std::int64_t*, Mem> phi_off; // [n_batches + 1], start of phi_b (doubles)
    Kokkos::View<std::int64_t*, Mem> act_off; // [n_batches + 1], start of the batch actives
    Kokkos::View<std::int64_t*, Mem> pb_off;  // [n_batches], start of the pair-block table
    Kokkos::View<int*, Mem> n_groups;         // [n_batches]
    Kokkos::View<int*, Mem> act_mu;           // unit-cell orbital of each active
    Kokkos::View<int*, Mem> act_group;        // (shift, atom) group of each active
    Kokkos::View<int*, Mem> pair_block;       // per batch n_g x n_g block ids
    Kokkos::View<std::int64_t*, Mem> row_ptr;
    Kokkos::View<int*, Mem> orb_local;
    Kokkos::View<std::int64_t*, Mem> block_start;
    Kokkos::View<int*, Mem> block_ncols;
    Kokkos::View<int*, Mem> block_offsets;
    Kokkos::View<double*, Mem> phi;  // per batch [a][p]
    Kokkos::View<double*, Mem> grad; // per batch [d][a][p], at 3 * phi_off
    Kokkos::View<double*, Mem> weights;
};

namespace {

/// CSR edge of the batch actives (a, c), or -1 (device copy of for_each_batch_edge's lookup).
struct EdgeLookup {
    Kokkos::View<const int*, Mem> act_mu, act_group, pair_block, orb_local, block_ncols,
        block_offsets;
    Kokkos::View<const std::int64_t*, Mem> row_ptr, block_start;

    explicit EdgeLookup(const DeviceGridCache& dc)
        : act_mu(dc.act_mu), act_group(dc.act_group), pair_block(dc.pair_block),
          orb_local(dc.orb_local), block_ncols(dc.block_ncols), block_offsets(dc.block_offsets),
          row_ptr(dc.row_ptr), block_start(dc.block_start) {}

    KOKKOS_INLINE_FUNCTION std::int64_t operator()(std::int64_t ob, std::int64_t pbo, int ng, int a,
                                                   int c) const {
        const int mu = act_mu(ob + a);
        const int nu = act_mu(ob + c);
        const int blk =
            pair_block(pbo + static_cast<std::int64_t>(act_group(ob + a)) * ng + act_group(ob + c));
        if (blk < 0) {
            return -1;
        }
        const int off = block_offsets(block_start(blk) +
                                      static_cast<std::int64_t>(orb_local(mu)) * block_ncols(blk) +
                                      orb_local(nu));
        return (off < 0) ? -1 : row_ptr(mu) + off;
    }
};

struct DensityFunctor {
    Kokkos::View<const std::int64_t*, Mem> pt_off, phi_off, act_off, pb_off;
    Kokkos::View<const int*, Mem> n_groups;
    Kokkos::View<const double*, Mem> phi, grad, dm;
    Kokkos::View<double*, Mem> rho, grad_rho, sigma;
    EdgeLookup edge;
    std::int64_t n_points;
    std::int64_t nnz;
    int nspin;

    KOKKOS_INLINE_FUNCTION void operator()(const Team& m) const {
        const std::int64_t b = m.league_rank();
        const std::int64_t p_beg = pt_off(b);
        const int np = static_cast<int>(pt_off(b + 1) - p_beg);
        const std::int64_t ob = act_off(b);
        const int na = static_cast<int>(act_off(b + 1) - ob);
        if (np == 0 || na == 0) {
            return;
        }
        const std::int64_t pbo = pb_off(b);
        const int ng = n_groups(b);
        const double* ph = phi.data() + phi_off(b);
        const double* gr = grad.data() + 3 * phi_off(b);
        const std::int64_t plane = static_cast<std::int64_t>(na) * np;
        ScratchD dt(m.team_scratch(0), kTile2);
        const int n_blk = (na + kTile - 1) / kTile;
        const int ts = m.team_size();
        const int n_pot = nspin;

        for (int s = 0; s < n_pot; ++s) {
            const std::int64_t dm_off = static_cast<std::int64_t>(s) * nnz;
            for (int p0 = 0; p0 < np; p0 += ts) {
                const int p = p0 + m.team_rank();
                const bool valid = p < np;
                double rval = 0.0;
                double gx = 0.0;
                double gy = 0.0;
                double gz = 0.0;
                for (int ab = 0; ab < n_blk; ++ab) {
                    double x[kTile];
                    for (double& xi : x) {
                        xi = 0.0;
                    }
                    for (int cb = 0; cb < n_blk; ++cb) {
                        m.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(m, kTile2), [&](int idx) {
                            const int a = ab * kTile + idx / kTile;
                            const int c = cb * kTile + idx % kTile;
                            double val = 0.0;
                            if (a < na && c < na) {
                                const std::int64_t e = edge(ob, pbo, ng, a, c);
                                if (e >= 0) {
                                    val = dm(dm_off + e);
                                }
                            }
                            dt(idx) = val;
                        });
                        m.team_barrier();
                        if (valid) {
                            const int c_end = (na - cb * kTile < kTile) ? na - cb * kTile : kTile;
                            for (int j = 0; j < c_end; ++j) {
                                const double pc =
                                    ph[static_cast<std::int64_t>(cb * kTile + j) * np + p];
                                for (int i = 0; i < kTile; ++i) {
                                    x[i] += dt(i * kTile + j) * pc;
                                }
                            }
                        }
                    }
                    if (valid) {
                        const int a_end = (na - ab * kTile < kTile) ? na - ab * kTile : kTile;
                        for (int i = 0; i < a_end; ++i) {
                            const std::int64_t ap =
                                static_cast<std::int64_t>(ab * kTile + i) * np + p;
                            rval += ph[ap] * x[i];
                            gx += gr[ap] * x[i];
                            gy += gr[plane + ap] * x[i];
                            gz += gr[2 * plane + ap] * x[i];
                        }
                    }
                }
                if (valid) {
                    gx *= 2.0;
                    gy *= 2.0;
                    gz *= 2.0;
                    const std::int64_t gp = p_beg + p;
                    const std::int64_t n = n_points;
                    if (nspin == 1) {
                        const double hr = 0.5 * rval;
                        const double hx = 0.5 * gx;
                        const double hy = 0.5 * gy;
                        const double hz = 0.5 * gz;
                        rho(gp) = hr;
                        rho(n + gp) = hr;
                        grad_rho(gp) = hx;
                        grad_rho(n + gp) = hy;
                        grad_rho(2 * n + gp) = hz;
                        grad_rho(3 * n + gp) = hx;
                        grad_rho(4 * n + gp) = hy;
                        grad_rho(5 * n + gp) = hz;
                        const double suu = hx * hx + hy * hy + hz * hz;
                        sigma(gp) = suu;
                        sigma(n + gp) = suu;
                        sigma(2 * n + gp) = suu;
                    } else {
                        rho(s * n + gp) = rval;
                        grad_rho(s * 3 * n + gp) = gx;
                        grad_rho(s * 3 * n + n + gp) = gy;
                        grad_rho(s * 3 * n + 2 * n + gp) = gz;
                    }
                }
            }
        }
    }
};

struct VmatFunctor {
    Kokkos::View<const std::int64_t*, Mem> pt_off, phi_off, act_off, pb_off;
    Kokkos::View<const int*, Mem> n_groups;
    Kokkos::View<const double*, Mem> phi, grad, weights, v_loc, grad_pot;
    Kokkos::View<double*, Mem> vmat;
    EdgeLookup edge;
    std::int64_t n_points;
    std::int64_t nnz;
    int n_pot;
    bool has_grad;

    KOKKOS_INLINE_FUNCTION double y_val(const double* ph, const double* gr, std::int64_t plane,
                                        std::int64_t ap, std::int64_t gp, int s) const {
        const std::int64_t n = n_points;
        double y = 0.5 * v_loc(s * n + gp) * ph[ap];
        if (has_grad) {
            const std::int64_t g0 = static_cast<std::int64_t>(s) * 3 * n;
            y += grad_pot(g0 + gp) * gr[ap] + grad_pot(g0 + n + gp) * gr[plane + ap] +
                 grad_pot(g0 + 2 * n + gp) * gr[2 * plane + ap];
        }
        return weights(gp) * y;
    }

    KOKKOS_INLINE_FUNCTION void operator()(const Team& m) const {
        const std::int64_t b = m.league_rank();
        const std::int64_t p_beg = pt_off(b);
        const int np = static_cast<int>(pt_off(b + 1) - p_beg);
        const std::int64_t ob = act_off(b);
        const int na = static_cast<int>(act_off(b + 1) - ob);
        if (np == 0 || na == 0) {
            return;
        }
        const std::int64_t pbo = pb_off(b);
        const int ng = n_groups(b);
        const double* ph = phi.data() + phi_off(b);
        const double* gr = grad.data() + 3 * phi_off(b);
        const std::int64_t plane = static_cast<std::int64_t>(na) * np;
        ScratchD pa(m.team_scratch(0), kTileLd);
        ScratchD ya(m.team_scratch(0), kTileLd);
        ScratchD pc(m.team_scratch(0), kTileLd);
        ScratchD yc(m.team_scratch(0), kTileLd);
        ScratchD st(m.team_scratch(0), kTile2);
        const int n_blk = (na + kTile - 1) / kTile;

        for (int s = 0; s < n_pot; ++s) {
            for (int ab = 0; ab < n_blk; ++ab) {
                for (int cb = ab; cb < n_blk; ++cb) {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, kTile2),
                                         [&](int idx) { st(idx) = 0.0; });
                    for (int p0 = 0; p0 < np; p0 += kTile) {
                        m.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(m, kTile2), [&](int idx) {
                            const int i = idx / kTile;
                            const int q = idx % kTile;
                            const int p = p0 + q;
                            const int a = ab * kTile + i;
                            const int c = cb * kTile + i;
                            double fa = 0.0, ga = 0.0, fc = 0.0, gc = 0.0;
                            if (p < np) {
                                const std::int64_t gp = p_beg + p;
                                if (a < na) {
                                    const std::int64_t ap = static_cast<std::int64_t>(a) * np + p;
                                    fa = ph[ap];
                                    ga = y_val(ph, gr, plane, ap, gp, s);
                                }
                                if (c < na) {
                                    const std::int64_t cp = static_cast<std::int64_t>(c) * np + p;
                                    fc = ph[cp];
                                    gc = y_val(ph, gr, plane, cp, gp, s);
                                }
                            }
                            const int t = i * kLd + q;
                            pa(t) = fa;
                            ya(t) = ga;
                            pc(t) = fc;
                            yc(t) = gc;
                        });
                        m.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(m, kTile2), [&](int idx) {
                            const int i = idx / kTile;
                            const int j = idx % kTile;
                            double acc = 0.0;
                            for (int q = 0; q < kTile; ++q) {
                                acc += pa(i * kLd + q) * yc(j * kLd + q) +
                                       pc(j * kLd + q) * ya(i * kLd + q);
                            }
                            st(idx) += acc;
                        });
                    }
                    m.team_barrier();
                    const std::int64_t v_off = static_cast<std::int64_t>(s) * nnz;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(m, kTile2), [&](int idx) {
                        const int a = ab * kTile + idx / kTile;
                        const int c = cb * kTile + idx % kTile;
                        if (a >= na || c >= na) {
                            return;
                        }
                        const double val = st(idx);
                        const std::int64_t e = edge(ob, pbo, ng, a, c);
                        if (e >= 0) {
                            Kokkos::atomic_add(&vmat(v_off + e), val);
                        }
                        if (ab != cb) {
                            const std::int64_t e2 = edge(ob, pbo, ng, c, a);
                            if (e2 >= 0) {
                                Kokkos::atomic_add(&vmat(v_off + e2), val);
                            }
                        }
                    });
                    m.team_barrier();
                }
            }
        }
    }
};

} // namespace

namespace detail {

std::shared_ptr<const DeviceGridCache> build_device_grid_cache(const BeckeGrid& grid,
                                                               const GridEvalContext& ctx,
                                                               const core::SparsePattern& pattern) {
    if (!ctx.orbitals_cached) {
        throw std::invalid_argument("build_device_grid_cache requires cached batch orbitals.");
    }
    auto dc = std::make_shared<DeviceGridCache>();
    const std::int64_t n_b = grid.batch_plan.n_batches;
    const auto nb_u = static_cast<std::size_t>(n_b);
    dc->n_batches = n_b;
    dc->n_points = grid.n_points;
    dc->nnz = pattern.nnz;

    std::vector<std::int64_t> phi_off(nb_u + 1, 0);
    std::vector<std::int64_t> pb_off(nb_u, 0);
    std::vector<int> n_groups(nb_u, 0);
    std::vector<int> act_mu(grid.batch_active_orbs.size(), 0);
    std::vector<int> act_group(grid.batch_active_orbs.size(), 0);
    std::vector<int> pair_block;
    for (std::size_t b = 0; b < nb_u; ++b) {
        const std::int64_t np =
            grid.batch_plan.batch_point_offsets[b + 1] - grid.batch_plan.batch_point_offsets[b];
        const std::int64_t o_beg = grid.batch_plan.batch_orb_offsets[b];
        const std::int64_t na = grid.batch_plan.batch_orb_offsets[b + 1] - o_beg;
        phi_off[b + 1] = phi_off[b] + np * na;
        dc->max_batch = std::max(dc->max_batch, static_cast<int>(np));
        const auto& gf = ctx.batch_group_first[b];
        const int ng = gf.size() >= 2 ? static_cast<int>(gf.size()) - 1 : 0;
        n_groups[b] = ng;
        pb_off[b] = static_cast<std::int64_t>(pair_block.size());
        pair_block.insert(pair_block.end(), ctx.batch_pair_block[b].begin(),
                          ctx.batch_pair_block[b].end());
        for (int g = 0; g < ng; ++g) {
            for (std::int32_t a = gf[static_cast<std::size_t>(g)];
                 a < gf[static_cast<std::size_t>(g) + 1]; ++a) {
                act_group[static_cast<std::size_t>(o_beg + a)] = g;
            }
        }
        for (std::int64_t a = 0; a < na; ++a) {
            act_mu[static_cast<std::size_t>(o_beg + a)] =
                grid.batch_active_orbs[static_cast<std::size_t>(o_beg + a)].orb_idx;
        }
    }
    for (std::size_t b = 0; b < nb_u; ++b) {
        const auto len = static_cast<std::size_t>(phi_off[b + 1] - phi_off[b]);
        if (ctx.phi_batches[b].size() != len || ctx.grad_phi_batches[b].size() != 3 * len) {
            throw std::runtime_error("build_device_grid_cache: cached batch size mismatch.");
        }
    }
    std::vector<int> block_ncols(ctx.block_ncols.begin(), ctx.block_ncols.end());
    std::vector<int> block_offsets(ctx.block_offsets.begin(), ctx.block_offsets.end());
    std::vector<int> orb_local(ctx.orb_local.begin(), ctx.orb_local.end());

    dc->pt_off = upload(grid.batch_plan.batch_point_offsets, "skk_grid_pt_off");
    dc->phi_off = upload(phi_off, "skk_grid_phi_off");
    dc->act_off = upload(grid.batch_plan.batch_orb_offsets, "skk_grid_act_off");
    dc->pb_off = upload(pb_off, "skk_grid_pb_off");
    dc->n_groups = upload(n_groups, "skk_grid_n_groups");
    dc->act_mu = upload(act_mu, "skk_grid_act_mu");
    dc->act_group = upload(act_group, "skk_grid_act_group");
    dc->pair_block = upload(pair_block, "skk_grid_pair_block");
    dc->row_ptr = upload(pattern.row_ptr, "skk_grid_row_ptr");
    dc->orb_local = upload(orb_local, "skk_grid_orb_local");
    dc->block_start = upload(ctx.block_start, "skk_grid_block_start");
    dc->block_ncols = upload(block_ncols, "skk_grid_block_ncols");
    dc->block_offsets = upload(block_offsets, "skk_grid_block_offsets");
    // Orbital values and gradients go batch by batch into the device arrays (T-8): no flattened
    // host copy of the whole cache next to the batches.
    const auto n_phi = static_cast<std::size_t>(phi_off.back());
    dc->phi = Kokkos::View<double*, Mem>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("skk_grid_phi")), n_phi);
    dc->grad = Kokkos::View<double*, Mem>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("skk_grid_grad")), 3 * n_phi);
    upload_batches(
        ctx.phi_batches, [&](std::size_t b) { return static_cast<std::size_t>(phi_off[b]); },
        dc->phi);
    upload_batches(
        ctx.grad_phi_batches,
        [&](std::size_t b) { return 3 * static_cast<std::size_t>(phi_off[b]); }, dc->grad);
    dc->weights = upload(grid.weights, "skk_grid_weights");
    return dc;
}

bool device_memory_fits(std::size_t bytes) {
    std::size_t free_b = 0;
    std::size_t total_b = 0;
#if defined(KOKKOS_ENABLE_CUDA)
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return false;
    }
#elif defined(KOKKOS_ENABLE_HIP)
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
        return false;
    }
#else
    (void)bytes;
    (void)free_b;
    (void)total_b;
    return true;
#endif
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    return static_cast<double>(bytes) <= 0.8 * static_cast<double>(free_b);
#endif
}

bool device_grid_supported(const GridEvalContext* ctx, int nspin, bool tau, bool k_weight) {
    return ctx != nullptr && ctx->device != nullptr && (nspin == 1 || nspin == 2) && !tau &&
           !k_weight;
}

void compute_density_device(const DeviceGridCache& dc, const std::vector<double>& dm_sparse,
                            int nspin, GridDensityResult& out) {
    const std::int64_t n = dc.n_points;
    Kokkos::View<double*, Mem> rho("skk_grid_rho", static_cast<std::size_t>(2 * n));
    Kokkos::View<double*, Mem> grad_rho("skk_grid_grad_rho", static_cast<std::size_t>(6 * n));
    Kokkos::View<double*, Mem> sigma("skk_grid_sigma", static_cast<std::size_t>(3 * n));
    const auto dm = upload(dm_sparse, "skk_grid_dm");

    DensityFunctor f{dc.pt_off, dc.phi_off,     dc.act_off, dc.pb_off, dc.n_groups,
                     dc.phi,    dc.grad,        dm,         rho,       grad_rho,
                     sigma,     EdgeLookup(dc), n,          dc.nnz,    nspin};
    const int ts = team_size_for(dc.max_batch);
    Kokkos::TeamPolicy<Exec> policy(static_cast<int>(dc.n_batches), ts);
    policy.set_scratch_size(0, Kokkos::PerTeam(ScratchD::shmem_size(kTile2)));
    Kokkos::parallel_for("siesta_kokkos_rhoofd_device", policy, f);
    if (nspin == 2) {
        Kokkos::parallel_for(
            "siesta_kokkos_sigma_device", Kokkos::RangePolicy<Exec>(0, n),
            KOKKOS_LAMBDA(const std::int64_t p) {
                const double ux = grad_rho(p), uy = grad_rho(n + p), uz = grad_rho(2 * n + p);
                const double dx = grad_rho(3 * n + p), dy = grad_rho(4 * n + p),
                             dz = grad_rho(5 * n + p);
                sigma(p) = ux * ux + uy * uy + uz * uz;
                sigma(n + p) = ux * dx + uy * dy + uz * dz;
                sigma(2 * n + p) = dx * dx + dy * dy + dz * dz;
            });
    }
    Kokkos::fence();
    download(rho, out.rho);
    download(grad_rho, out.grad_rho);
    download(sigma, out.sigma);
}

std::vector<double> assemble_potential_matrix_device(const DeviceGridCache& dc,
                                                     const std::vector<double>& v_loc,
                                                     const std::vector<double>& grad_pot,
                                                     int nspin) {
    const int n_pot = nspin;
    Kokkos::View<double*, Mem> vmat("skk_grid_vmat", static_cast<std::size_t>(n_pot) *
                                                         static_cast<std::size_t>(dc.nnz));
    const auto d_v = upload(v_loc, "skk_grid_v");
    const bool has_grad = !grad_pot.empty();
    // Branch around the upload: `has_grad ? grad_pot : vector(1)` would copy grad_pot (T-8).
    const auto d_g = has_grad ? upload(grad_pot, "skk_grid_gpot")
                              : upload(std::vector<double>(1, 0.0), "skk_grid_gpot");
    VmatFunctor f{dc.pt_off,   dc.phi_off, dc.act_off, dc.pb_off, dc.n_groups, dc.phi,
                  dc.grad,     dc.weights, d_v,        d_g,       vmat,        EdgeLookup(dc),
                  dc.n_points, dc.nnz,     n_pot,      has_grad};
    const int ts = team_size_for(dc.max_batch);
    Kokkos::TeamPolicy<Exec> policy(static_cast<int>(dc.n_batches), ts);
    policy.set_scratch_size(
        0, Kokkos::PerTeam(4 * ScratchD::shmem_size(kTileLd) + ScratchD::shmem_size(kTile2)));
    Kokkos::parallel_for("siesta_kokkos_vmat_device", policy, f);
    Kokkos::fence();
    std::vector<double> out;
    download(vmat, out);
    return out;
}

} // namespace detail

} // namespace siesta_kokkos::grid
