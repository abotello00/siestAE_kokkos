/**
 * @file grid_kernels.hpp
 * @brief Batched BLAS-3 GEMM Becke-grid density evaluation (\c rhoofd) and potential assembly (\c
 * vmat).
 *
 * @par Theory
 * Evaluates electron spin densities \f$\rho_s(\mathbf{r}_p)\f$ and spatial gradients
 * \f$\nabla\rho_s(\mathbf{r}_p)\f$ across active spatial batches via \f$X_b^{(s)} = D_b^{(s)}
 * \Phi_b\f$, and constructs the real-space potential matrix \f$V_{\mu\nu}^{(s)}(\mathbf{T})\f$
 * using integration by parts for GGA gradient potentials:
 * \f[
 * V_{\mu\nu}^{(s)} = \sum_p w_p \left[ V_{\text{loc},s}(\mathbf{r}_p)\phi_\mu\phi_\nu
 * + \mathbf{g}_s(\mathbf{r}_p)\cdot(\phi_\mu\nabla\phi_\nu + \phi_\nu\nabla\phi_\mu) \right].
 * \f]
 *
 * @par Algorithm
 * Evaluates active orbitals \f$\Phi_b \in \mathbb{R}^{M_b \times B_b}\f$ and Cartesian gradients
 * \f$\nabla\Phi_b\f$ once per batch, performs local dense BLAS-3 \c cblas_dgemm contractions in
 * parallel across spatial batches via \c Kokkos::parallel_for, and merges batch sparse
 * contributions deterministically into CSR vectors matching \c core::SparsePattern.
 *
 * @par Invariants
 * - Exact discrete adjoint identity:
 *   \f$\mathrm{Tr}[D V_{\text{grid}}] = \sum_p w_p (V_{\text{loc}} \rho_p + \mathbf{g}_p \cdot
 *   \nabla\rho_p)\f$ to \f$\le 10^{-13}\f$.
 * - Total electron integral satisfies \f$\sum_p w_p \rho_p = \mathrm{Tr}[D S]\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c rhoofd.F / \c vmat.F and upgrades \c jsiesta \c rhoofd_vmat.cu to all-electron
 * Becke/SSF batches.
 */

#pragma once

#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/grid/becke_grid.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace siesta_kokkos::grid {

/**
 * @brief Evaluated spin densities, spatial gradients, and gradient invariants on a \c BeckeGrid.
 *
 * @par Theory
 * Stores spin-resolved densities \f$(\rho_\uparrow, \rho_\downarrow)\f$, Cartesian gradients
 * \f$\nabla\rho_s\f$, and GGA invariants \f$\sigma_{ss'} = \nabla\rho_s\cdot\nabla\rho_{s'}\f$
 * directly compatible with \c xc::eval_xc_kokkos and \c xc::LibxcEvaluator.
 *
 * @par Algorithm
 * Populated in batched BLAS-3 GEMMs by \c compute_density_on_grid().
 *
 * @par Invariants
 * - \c rho.size() == \c 2 * grid.n_points.
 * - \c grad_rho.size() == \c 6 * grid.n_points.
 * - \c sigma.size() == \c 3 * grid.n_points.
 * - \c tau.size() == \c 0 or \c 2 * grid.n_points when kinetic density is requested.
 *
 * @par SIESTA/AE Mapping
 * Equivalent to SIESTA \c rhoofd outputs mapped onto Kokkos XC buffers.
 */
struct GridDensityResult {
    /// Spin densities `(rho_up, rho_dn)` of shape `(2, n_pts)` (total length `2 * n_pts`).
    std::vector<double> rho;
    /// Spin density Cartesian gradients `(gx, gy, gz)` for up then down (length `6 * n_pts`).
    std::vector<double> grad_rho;
    /// GGA invariants `(sigma_uu, sigma_ud, sigma_dd)` of shape `(3, n_pts)`.
    std::vector<double> sigma;
    /// Spin kinetic energy densities `(tau_up, tau_dn)` (\f$\frac{1}{2}\sum D\nabla\phi\cdot
    /// \nabla\phi\f$, length `2 * n_pts` when requested, empty otherwise).
    std::vector<double> tau;
    /// Non-collinear 4-component spinor grid density `[rho_uu, rho_dd, Re rho_ud, Im rho_ud]`
    /// (length `4 * n_pts` for `nspin in {4, 8}`, empty otherwise).
    std::vector<double> rho_nc;
    /// Non-collinear 4-component density gradients (length `12 * n_pts` for `nspin in {4, 8}`).
    std::vector<double> grad_rho_nc;
    /// Non-collinear 4-component kinetic density when requested (length `4 * n_pts`).
    std::vector<double> tau_nc;
    /// Local spin-frame unit axis `(u_x, u_y, u_z)` (zero where masked; length `3 * n_pts` for
    /// `nspin in {4, 8}`).
    std::vector<double> spin_axis;
    /// Integrated total electrons \f$\sum_p w_p (\rho_{\uparrow,p} + \rho_{\downarrow,p})\f$.
    double total_electrons = 0.0;
};

/**
 * @brief Orbital-on-grid Pulay force and strain virial contributions plus kinetic density.
 *
 * @par Theory
 * Holds variational forces \f$-\partial E_{\text{grid}}/\partial\mathbf{R}_K\f$ and raw
 * column-major strain derivatives \f$\frac{1}{\Omega}\partial
 * E_{\text{grid}}/\partial\epsilon_{\alpha\beta}\f$ arising from explicit orbital motion
 * \f$\phi_\mu(\mathbf{r}_p - \mathbf{R}_A - \mathbf{T})\f$ on a rigid-atom Becke grid
 * \f$\mathbf{r}_p = \mathbf{R}_I + \mathbf{u}_p\f$.
 *
 * @par Algorithm
 * Returned by \c compute_orbital_grid_forces_stress().
 *
 * @par Invariants
 * - \c forces.size() == \c structure.n_atoms() and sums to zero by translational invariance.
 *
 * @par SIESTA/AE Mapping
 * Replaces grid-orbital Pulay contractions in \c vmat / \c dfscf for all-electron Becke tiles.
 */
struct OrbitalGridForceStress {
    /// Atomic forces in Hartree/Bohr (length \c n_atoms).
    std::vector<std::array<double, 3>> forces;
    /// Unsymmetrized column-major virial stress tensor in Hartree/Bohr^3.
    std::array<double, 9> raw_stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    /// Total gradient kinetic scalar \f$\sum_{s,\mu,\nu} D_{\mu\nu}^{(s)}
    /// \nabla\phi_\mu\cdot\nabla\phi_\nu\f$ on grid (length \c grid.n_points).
    std::vector<double> tau_grad;
};

/**
 * @brief Valid CSR sparse matrix edge mapping for a spatial quadrature batch pair.
 *
 * @par Theory
 * Maps a batch-local active orbital pair \f$(a, c)\f$ to its unique non-zero index in
 * \c core::SparsePattern, eliminating redundant \f$O(\log \text{deg})\f$ CSR searches during SCF
 * density and Hamiltonian assembly.
 *
 * @par Algorithm
 * Populated once per geometry by \c build_grid_eval_context().
 *
 * @par Invariants
 * - \c edge is strictly non-negative (\c 0 <= edge < pattern.nnz).
 *
 * @par SIESTA/AE Mapping
 * Replaces per-iteration sparse index lookups in \c rhoofd and \c vmat.
 */
struct BatchEdge {
    /// Batch-local row active orbital index \f$a\f$.
    int a = 0;
    /// Batch-local column active orbital index \f$c\f$.
    int c = 0;
    /// Global CSR edge index in \c core::SparsePattern.
    std::int64_t edge = -1;
};

/// Device copy of the cached batch orbitals and edge tables (defined in \c grid_device.cpp).
struct DeviceGridCache;

/**
 * @brief Reusable per-geometry grid evaluation cache of batch CSR edges and orbitals.
 *
 * @par Theory
 * Caches fixed-geometry CSR connectivity (compact per atom-pair edge tables, expanded per batch by
 * \c expand_batch_edges) and (when total memory fits within
 * \c max_cache_bytes) precomputed batch orbital matrices \f$\Phi_b\f$ and gradients
 * \f$\nabla\Phi_b\f$ across all SCF iterations and post-SCF passes.
 *
 * @par Algorithm
 * Built once in parallel across spatial batches via \c build_grid_eval_context(). When total
 * orbital storage exceeds \c max_cache_bytes, \c orbitals_cached remains false and orbitals are
 * re-evaluated on the fly while still reusing the edge tables.
 *
 * @par Invariants
 * - \c n_batches == grid.batch_plan.n_batches.
 * - When \c orbitals_cached == true, \c phi_batches and \c grad_phi_batches have size
 *   \c n_batches.
 *
 * @par SIESTA/AE Mapping
 * Eliminates repeated orbital/spline evaluation and CSR lookup across SCF iterations (D-002).
 */
struct GridEvalContext {
    /// Number of spatial batches in the associated \c BeckeGrid.
    std::int64_t n_batches = 0;
    /// Whether \c phi_batches and \c grad_phi_batches are populated.
    bool orbitals_cached = false;
    /// Whether double-buffered pinned host chunk streaming (on-the-fly re-evaluation) is active.
    bool use_pinned_streaming = false;
    /// Total orbital and gradient buffer footprint across all batches in bytes.
    std::size_t total_orbital_bytes = 0;
    /// Configured batch count per ping-pong streaming chunk (`0` when cached).
    int stream_chunk_batches = 0;
    /// Total number of streaming chunks covering `[0, n_batches)`.
    int stream_num_chunks = 0;
    /// Maximum `(M_b * B_b)` sum across any single streaming chunk.
    std::int64_t max_chunk_phi_elems = 0;
    /// Index of each unit-cell orbital within its atom (order of appearance in the basis).
    std::vector<std::int32_t> orb_local;
    /// Start of each (atom pair, lattice shift) block in \c block_offsets.
    std::vector<std::int64_t> block_start;
    /// Column count (orbitals of the second atom) of each block.
    std::vector<std::int32_t> block_ncols;
    /// Dense blocks \f$n_I \times n_J\f$: CSR edge minus the row start, or -1 (no edge).
    std::vector<std::int32_t> block_offsets;
    /// Per batch: first batch-local active index of each (shift, atom) group, plus \c n_act.
    std::vector<std::vector<std::int32_t>> batch_group_first;
    /// Per batch: block id of each group pair (row-major \f$n_g \times n_g\f$), or -1.
    std::vector<std::vector<std::int32_t>> batch_pair_block;
    /// Cached batch orbital values \f$\Phi_b\f$ of shape `(M_b, B_b)` when cached.
    std::vector<std::vector<double>> phi_batches;
    /// Cached batch orbital gradients \f$\nabla\Phi_b\f$ of shape `(3, M_b, B_b)` when cached.
    std::vector<std::vector<double>> grad_phi_batches;
    /// Double-buffered pinned host staging views for \f$\Phi\f$ chunks (read directly by the
    /// `HostExecSpace` grid consumers; no device mirror is kept until those consumers are ported
    /// to the device execution space).
    std::array<Kokkos::View<double*, core::PinnedHostMemSpace>, 2> pinned_phi;
    /// Double-buffered pinned host staging views for \f$\nabla\Phi\f$ chunks.
    std::array<Kokkos::View<double*, core::PinnedHostMemSpace>, 2> pinned_grad;
    /// Device copy of the cached orbitals and edge tables for the device density and potential
    /// matrix kernels (D-029); null when those run on the host.
    std::shared_ptr<const DeviceGridCache> device;
};

/**
 * @brief Visit the CSR edges of one batch, f(a, c, edge), without materialising them.
 *
 * Same tables, order and result as \c expand_batch_edges(); used by the grid kernels so that no
 * per-batch edge list is allocated (OPEN_ISSUES C7).
 */
template <class F>
void for_each_batch_edge(const GridEvalContext& ctx, const BeckeGrid& grid,
                         const core::SparsePattern& pattern, std::int64_t b, F&& f) {
    const auto bu = static_cast<std::size_t>(b);
    const auto o_beg = static_cast<std::size_t>(grid.batch_plan.batch_orb_offsets[bu]);
    const auto& gf = ctx.batch_group_first[bu];
    const auto& pb = ctx.batch_pair_block[bu];
    if (gf.size() < 2) {
        return;
    }
    const std::size_t ng = gf.size() - 1;
    for (std::size_t g1 = 0; g1 < ng; ++g1) {
        for (std::int32_t a = gf[g1]; a < gf[g1 + 1]; ++a) {
            const auto mu = static_cast<std::size_t>(
                grid.batch_active_orbs[o_beg + static_cast<std::size_t>(a)].orb_idx);
            const std::int64_t base = pattern.row_ptr[mu];
            const auto li = static_cast<std::size_t>(ctx.orb_local[mu]);
            for (std::size_t g2 = 0; g2 < ng; ++g2) {
                const std::int32_t blk = pb[g1 * ng + g2];
                if (blk < 0) {
                    continue;
                }
                const auto bk = static_cast<std::size_t>(blk);
                const std::int32_t* row = ctx.block_offsets.data() + ctx.block_start[bk] +
                                          li * static_cast<std::size_t>(ctx.block_ncols[bk]);
                for (std::int32_t c = gf[g2]; c < gf[g2 + 1]; ++c) {
                    const auto nu = static_cast<std::size_t>(
                        grid.batch_active_orbs[o_beg + static_cast<std::size_t>(c)].orb_idx);
                    const std::int32_t off = row[ctx.orb_local[nu]];
                    if (off >= 0) {
                        f(static_cast<int>(a), static_cast<int>(c), base + off);
                    }
                }
            }
        }
    }
}

/**
 * @brief Expand the CSR edges of one batch from the compact tables of a \c GridEvalContext.
 *
 * @par Theory
 * The edge of an active pair (a, c) depends only on the two orbitals and their relative lattice
 * shift, so it is shared by all batches in which the pair is active.
 *
 * @par Algorithm
 * For every pair of (shift, atom) groups of the batch the (atom pair, relative shift) block gives,
 * per row orbital, the offset of each column orbital in its CSR row. Edges are emitted row-major
 * (a, then c ascending), the order of a direct \c find_csr_edge scan.
 *
 * @par Invariants
 * - \p out holds exactly the pairs with a stored CSR edge, each once.
 *
 * @par SIESTA/AE Mapping
 * Replaces the per-batch edge lists cached since D-002, which held 16 bytes per active pair and
 * batch (OPEN_ISSUES C7: 2.0 of 2.8 GB for Si tier2).
 *
 * @param ctx Context built by \c build_grid_eval_context() for \p grid and \p pattern.
 * @param grid Constructed \c BeckeGrid.
 * @param pattern CSR pattern the context was built for.
 * @param b Batch index.
 * @param out Output edge list (cleared first).
 */
void expand_batch_edges(const GridEvalContext& ctx, const BeckeGrid& grid,
                        const core::SparsePattern& pattern, std::int64_t b,
                        std::vector<BatchEdge>& out);

/**
 * @brief Precompute per-batch sparse CSR edge mappings and optional cached orbital batches.
 *
 * @par Theory
 * Exploits the fixed atomic geometry across SCF iterations to hoist CSR sparse edge discovery and
 * radial/solid-harmonic orbital evaluation out of the inner SCF loop. When total orbital storage
 * exceeds \p max_cache_bytes (or \p force_pinned_streaming is requested), pre-allocates two
 * ping-pong \c core::PinnedHostMemSpace and \c core::DeviceMemSpace chunk buffers for streaming.
 *
 * @par Algorithm
 * Scans active orbital pairs per batch in parallel via \c Kokkos::parallel_for and checks total
 * `(Phi, grad Phi)` byte size against \p max_cache_bytes before populating cached orbital buffers
 * or double-buffered chunk views.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param species Validated \c core::SpeciesData list.
 * @param basis Validated \c core::BasisData.
 * @param pattern Validated CSR \c core::SparsePattern.
 * @param grid Constructed \c BeckeGrid.
 * @param max_cache_bytes Memory budget in bytes for caching batch orbitals/gradients (default 1
 *        GiB).
 * @param force_pinned_streaming Force double-buffered pinned streaming even within cache budget.
 * @param stream_chunk_batches Explicit batches per streaming chunk (`0` selects automatically).
 * @param device_kernels Also upload the cached orbitals and edge tables for the device density
 *        and potential-matrix kernels (ignored when the orbitals are streamed).
 * @param device_reserve_bytes Device memory other stages need while the orbital copy is resident
 *        (Hartree W_G scratch, dense eigensolver buffers; review T-9): the copy is made only if it
 *        fits next to them.
 * @return Populated \c GridEvalContext.
 *
 * @par Invariants
 * - Thread-safe and deterministic across OpenMP and Serial execution spaces.
 *
 * @par SIESTA/AE Mapping
 * Pre-SCF batch preparation pass replacing per-step \c rhoofd / \c vmat setup.
 */
[[nodiscard]] GridEvalContext
build_grid_eval_context(const core::Structure& structure,
                        const std::vector<core::SpeciesData>& species, const core::BasisData& basis,
                        const core::SparsePattern& pattern, const BeckeGrid& grid,
                        std::size_t max_cache_bytes = 1024ULL * 1024ULL * 1024ULL,
                        bool force_pinned_streaming = false, int stream_chunk_batches = 0,
                        bool device_kernels = false, std::size_t device_reserve_bytes = 0);

/**
 * @brief Automatic grid-orbital cache budget (D-030): a quarter of the memory this process may
 * use, at least 1 GiB.
 *
 * The usable memory is the smaller of the physical memory and the cgroup memory limit of the
 * process (cgroup v2 \c memory.max or v1 \c memory.limit_in_bytes, the smallest along the cgroup
 * path), so that a Slurm job that owns part of a node keeps within its allocation. Caching avoids
 * re-evaluating the orbitals in every density and potential-matrix call (streaming) and is
 * required by the device grid kernels.
 *
 * @return Budget in bytes for \c build_grid_eval_context.
 */
[[nodiscard]] std::size_t default_grid_cache_bytes();

/**
 * @brief Evaluate active orbital values \f$\Phi_b\f$, gradients \f$\nabla\Phi_b\f$, and optional
 * Hessians \f$\nabla\nabla\Phi_b\f$ on one spatial batch.
 *
 * @par Theory
 * Combines radial spline values \f$f(r) = R(r)/r^l\f$ and real solid harmonics \f$C_{lm}\f$ using
 * the product rule for first and second Cartesian derivatives.
 *
 * @par Algorithm
 * Evaluates each active supercell orbital row over all points in batch \p batch_idx.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param species Validated \c core::SpeciesData list.
 * @param basis Validated \c core::BasisData.
 * @param grid Multi-center \c BeckeGrid containing point coordinates and active orbital batches.
 * @param batch_idx Spatial batch index in \f$[0, n_{\text{batches}})\f$.
 * @param phi_out Output row-major matrix of shape `(M_b, B_b)`.
 * @param grad_phi_out Optional output tensor of shape `(3, M_b, B_b)` (may be nullptr).
 * @param hess_phi_out Optional output symmetric Hessian tensor `(xx, xy, xz, yy, yz, zz)` of
 *        shape `(6, M_b, B_b)` (may be nullptr).
 *
 * @par Invariants
 * - Zero NaNs at \f$\mathbf{r}_p = \mathbf{R}_a\f$.
 *
 * @par SIESTA/AE Mapping
 * All-electron batched orbital evaluation replacing Cartesian \c phi_atm.
 */
void eval_batch_orbitals(const core::Structure& structure,
                         const std::vector<core::SpeciesData>& species,
                         const core::BasisData& basis, const BeckeGrid& grid,
                         std::int64_t batch_idx, std::vector<double>& phi_out,
                         std::vector<double>* grad_phi_out,
                         std::vector<double>* hess_phi_out = nullptr);

/**
 * @brief Evaluate spin densities \f$\rho_s\f$ and GGA invariants \f$\sigma_{ss'}\f$ on \p grid via
 * BLAS-3 GEMMs.
 *
 * @par Theory
 * Uses \f$X_b^{(s)} = D_b^{(s)} \Phi_b\f$ to compute \f$\rho_s(p) = \sum_a \Phi_b(a,p)
 * X_b^{(s)}(a,p)\f$ and \f$\nabla\rho_s(p) = 2\sum_a \nabla\Phi_b(a,p) X_b^{(s)}(a,p)\f$. For
 * unpolarized runs (\p nspin = 1), \p dm_sparse stores the total density matrix
 * \f$D_{\text{tot}}\f$ and splits \f$\rho_\uparrow = \rho_\downarrow = \rho_{\text{tot}}/2\f$.
 *
 * @par Algorithm
 * Parallelizes across batches via \c Kokkos::parallel_for and invokes \c cblas_dgemm per batch.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param species Validated \c core::SpeciesData list.
 * @param basis Validated \c core::BasisData.
 * @param pattern Validated CSR \c core::SparsePattern.
 * @param grid Constructed \c BeckeGrid.
 * @param dm_sparse Sparse density matrix (`nspin * pattern.nnz` entries).
 * @param nspin Spin channels (`1` unpolarized, `2` collinear, `4` non-collinear, `8` ZORA-SOC).
 * @param ctx Optional precomputed \c GridEvalContext reusing batch CSR edges and cached orbitals.
 * @param compute_tau Whether to compute Libxc-normalized meta-GGA \f$\tau_s\f$ into \c result.tau.
 * @return Populated \c GridDensityResult.
 *
 * @par Invariants
 * - Throws \c std::invalid_argument on mismatched sizes or unsupported \p nspin.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c rhoofd.F and \c jsiesta \c rhoofd.
 */
[[nodiscard]] GridDensityResult
compute_density_on_grid(const core::Structure& structure,
                        const std::vector<core::SpeciesData>& species, const core::BasisData& basis,
                        const core::SparsePattern& pattern, const BeckeGrid& grid,
                        const std::vector<double>& dm_sparse, int nspin = 1,
                        const GridEvalContext* ctx = nullptr, bool compute_tau = false);

/**
 * @brief Transverse exchange-correlation field of non-collinear GGA and meta-GGA at one point.
 *
 * @par Theory
 * In the local spin frame of \c compute_density_on_grid the functional depends on the
 * magnetisation \f$\mathbf{m}\f$ through \f$|\mathbf{m}|\f$, \f$g_d = \hat{\mathbf{u}}\cdot
 * \partial_d\mathbf{m}\f$ and \f$\tau_m = \hat{\mathbf{u}}\cdot\boldsymbol{\tau}_m\f$ with
 * \f$\hat{\mathbf{u}} = \mathbf{m}/|\mathbf{m}|\f$. Holding \f$\hat{\mathbf{u}}\f$ fixed gives the
 * longitudinal potential; the variation \f$\delta\hat{\mathbf{u}} = (\delta\mathbf{m} -
 * \hat{\mathbf{u}}(\hat{\mathbf{u}}\cdot\delta\mathbf{m}))/|\mathbf{m}|\f$ adds the local field
 * \f[ B_k = \frac{1}{|\mathbf{m}|}\Big[\sum_d a_d\,(\partial_d m_k - \hat u_k g_d) +
 * b\,(\tau_{m,k} - \hat u_k \tau_m)\Big],\f]
 * \f$a_d = \partial e_{xc}/\partial g_d\f$, \f$b = \partial e_{xc}/\partial\tau_m\f$, which is
 * perpendicular to \f$\hat{\mathbf{u}}\f$ and vanishes for collinear magnetisation (OPEN_ISSUES
 * R-P7). With it the potential is the exact derivative of the energy.
 *
 * The prefactor \f$1/|\mathbf{m}|\f$ is regularised to \f$|\mathbf{m}|/(|\mathbf{m}|^2 +
 * (\epsilon n)^2)\f$, \f$\epsilon\f$ = \c kTransverseFieldEps (OPEN_ISSUES A16). Where the
 * magnetisation passes through zero (sign changes between atoms, tails) the exact field is
 * unbounded and made \f$H_{out}\f$ rough in the density matrix: Co hcp ZORA-SOC with the
 * j-resolved core stalled at dm ~1e-5 for 100 iterations, and converges in 22 with
 * \f$\epsilon = 10^{-3}\f$ (energy +1.2e-7 Ha). The canted Cr3 force still matches finite
 * differences to 1e-6 Ha/Bohr (3e-5 with \f$\epsilon = 10^{-2}\f$, 7e-4 without the field).
 *
 * @param dens Non-collinear density (\c rho_nc, \c grad_rho_nc, \c spin_axis; \c tau_nc for
 * meta-GGA) of \c compute_density_on_grid.
 * @param v_sigma \f$\partial e_{xc}/\partial\sigma_{ss'}\f$ in the local frame (`3 * n_pts`).
 * @param v_tau \f$\partial e_{xc}/\partial\tau_s\f$ in the local frame (`2 * n_pts`, or empty).
 * @param p Grid point.
 * @return \f$(B_x, B_y, B_z)\f$, to be added like \f$v_B\hat{\mathbf{u}}\f$ to the spin channels.
 */
/// Relative magnetisation floor of the transverse XC field (see \c
/// noncollinear_transverse_xc_field).
inline constexpr double kTransverseFieldEps = 1.0e-3;

[[nodiscard]] std::array<double, 3>
noncollinear_transverse_xc_field(const GridDensityResult& dens, const std::vector<double>& v_sigma,
                                 const std::vector<double>& v_tau, std::size_t p);

/**
 * @brief Assemble sparse Hamiltonian grid potential matrix \f$V_{\text{grid}}\f$ via BLAS-3 GEMMs.
 *
 * @par Theory
 * Computes \f$M_b^{(s)} = \Phi_b Y_b^{(s)T}\f$ with \f$Y_b^{(s)}(a,p) = w_p [\frac{1}{2}
 * V_{\text{loc},s}(p)\Phi_b(a,p) + \mathbf{g}_s(p)\cdot\nabla\Phi_b(a,p)]\f$ and symmetrizes
 * \f$V^{(s)} = M_b^{(s)} + M_b^{(s)T}\f$, plus optional meta-GGA kinetic potential term
 * \f$\sum_p w_p k_{w,s}(p) \nabla\phi_\mu\cdot\nabla\phi_\nu\f$ with \f$k_{w,s} = \frac{1}{2}
 * v_{\tau,s}\f$.
 *
 * @par Algorithm
 * Runs batched \c cblas_dgemm in parallel over spatial batches and merges sparse updates
 * deterministically into a `n_ch * pattern.nnz` buffer (`n_ch = 6` for `nspin in {4, 8}`).
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param species Validated \c core::SpeciesData list.
 * @param basis Validated \c core::BasisData.
 * @param pattern Validated CSR \c core::SparsePattern.
 * @param grid Constructed \c BeckeGrid.
 * @param v_loc Local grid potentials (`n_pot * grid.n_points`, where `n_pot = 4` for `nspin in
 *        {4, 8}`).
 * @param grad_pot Optional GGA gradient potentials (`3 * n_pot * grid.n_points`).
 * @param nspin Spin mode (`1`, `2`, `4`, or `8`).
 * @param ctx Optional precomputed \c GridEvalContext reusing batch CSR edges and cached orbitals.
 * @param k_weight_spin Optional kinetic weights \f$k_{w,s}\f$ (empty or `n_pot * grid.n_points`)
 *        for meta-GGA \f$\frac{1}{2}v_{\tau,s}\f$.
 * @return Sparse real-space potential matrix (`n_ch * pattern.nnz`).
 *
 * @par Invariants
 * - Exactly satisfies adjoint identity \f$\mathrm{Tr}[D V_{\text{grid}}] = \langle
 * V|\rho\rangle\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c vmat.F and \c jsiesta \c vmat.
 */
[[nodiscard]] std::vector<double> assemble_potential_matrix(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const BeckeGrid& grid,
    const std::vector<double>& v_loc, const std::vector<double>& grad_pot = {}, int nspin = 1,
    const GridEvalContext* ctx = nullptr, const std::vector<double>& k_weight_spin = {});

/**
 * @brief Assemble sparse singularity-free ZORA spin-orbit matrix \f$H^{\text{SOC}}\f$ in 6-channel
 * spinor storage.
 *
 * @par Theory
 * Evaluates the exact Hermitian integration-by-parts spin-orbit integral
 * \f[
 * \mathbf{L}_{\mu\nu} = \int w_p\, k_{\text{zora}}(\mathbf{r}_p)\,
 * (\nabla\phi_\mu \times \nabla\phi_\nu)\, d\mathbf{r}, \qquad
 * H^{\text{SOC}}_{\mu\nu} = i\,\boldsymbol{\sigma}\cdot\mathbf{L}_{\mu\nu}
 * \f]
 * using the smoothly regularized atomic ZORA weight \f$k_{\text{zora}} = V_{\text{free}} /
 * (2\max(1, 2c^2 - V_{\text{free}}))\f$, packed into 6-channel Hermitian spinor layout
 * \c {0, 0, +L_y, +L_x, +L_z, -L_z}.
 *
 * @par Algorithm
 * Executes 3 antisymmetrized batched \c cblas_dgemm contractions over spatial orbital gradients per
 * batch in parallel via \c Kokkos::parallel_for.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param species Validated \c core::SpeciesData list.
 * @param basis Validated \c core::BasisData.
 * @param pattern Validated CSR \c core::SparsePattern.
 * @param grid Constructed \c BeckeGrid.
 * @param k_weight Pointwise atomic ZORA weight \f$k_{\text{zora}}\f$ (length \c grid.n_points).
 * @param ctx Optional precomputed \c GridEvalContext reusing batch CSR edges and cached orbitals.
 * @return Sparse 6-channel Hermitian spin-orbit matrix of length \c 6 * pattern.nnz.
 *
 * @par Invariants
 * - Strictly Hermitian (\f$L_{\nu\mu} = -L_{\mu\nu}\f$) and time-reversal invariant.
 * - Singularity-free (does not differentiate \f$V_{\text{nuc}} \sim -Z/r\f$).
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA relativistic pseudopotential \f$V_{\text{SO}}\f$ with exact all-electron
 * ZORA-SOC bilinear form.
 */
[[nodiscard]] std::vector<double> assemble_zora_soc_matrix(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const BeckeGrid& grid,
    const std::vector<double>& k_weight, const GridEvalContext* ctx = nullptr);

/**
 * @brief Assemble sparse gradient-weighted kinetic correction matrix \f$\Delta T\f$ via BLAS-3
 * GEMMs.
 *
 * @par Theory
 * Computes the real-space integral
 * \f[
 * \Delta T_{\mu\nu} = \sum_p w_p\, k_w(\mathbf{r}_p)\,
 * \nabla\phi_\mu(\mathbf{r}_p)\cdot\nabla\phi_\nu(\mathbf{r}_p),
 * \f]
 * used for scalar-relativistic atomic ZORA (\f$k_w(p) = \frac{V_{\text{at}}(p)}{2(2c^2 -
 * V_{\text{at}}(p))}\f$) so \f$T^{\text{ZORA}} = T_{\text{nonrel}} + \Delta T\f$.
 *
 * @par Algorithm
 * Stacks Cartesian gradient components `(x, y, z)` per batch and executes one symmetric \c
 * cblas_dgemm contraction per spatial batch, merging deterministically into CSR entries matching
 * \p pattern.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param species Validated \c core::SpeciesData list.
 * @param basis Validated \c core::BasisData.
 * @param pattern Validated CSR \c core::SparsePattern.
 * @param grid Constructed \c BeckeGrid.
 * @param k_weight Pointwise kinetic weight factor (length \c grid.n_points).
 * @param ctx Optional precomputed \c GridEvalContext reusing batch CSR edges and cached orbitals.
 * @return Sparse matrix of length \c pattern.nnz.
 *
 * @par Invariants
 * - Output length equals \c pattern.nnz and is symmetric under transpose.
 *
 * @par SIESTA/AE Mapping
 * Implements all-electron atomic ZORA kinetic integral without uniform FFT grids.
 */
[[nodiscard]] std::vector<double> assemble_kinetic_weighted_matrix(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const BeckeGrid& grid,
    const std::vector<double>& k_weight, const GridEvalContext* ctx = nullptr);

/**
 * @brief On-site (one-centre) corrections to the grid ZORA kinetic and spin-orbit matrices.
 *
 * @par Theory
 * Exact radial minus grid value of the free-atom part \f$K_A - 1/2\f$ of the ZORA kinetic factor
 * between orbitals on the same atom (see \c onsite_zora_correction).
 *
 * @par Algorithm
 * Filled by \c onsite_zora_correction; added to the grid matrices by the SCF driver.
 *
 * @par Invariants
 * - Non-zero only on on-site CSR edges; \c kinetic symmetric, \c soc_l antisymmetric.
 *
 * @par SIESTA/AE Mapping
 * No SIESTA equivalent (all-electron nuclear region).
 */
struct OnsiteZoraCorrection {
    /// Kinetic correction, length \c pattern.nnz (non-zero only on on-site edges).
    std::vector<double> kinetic;
    /// Spin-orbit vector correction \f$(L_x, L_y, L_z)\f$, length \c 3 * pattern.nnz (empty
    /// unless requested).
    std::vector<double> soc_l;
};

/**
 * @brief Replace the grid quadrature of the free-atom part of the ZORA kinetic and spin-orbit
 * integrals between orbitals on the same atom by exact radial integrals.
 *
 * @par Theory
 * ZORA s (and p1/2-like) functions behave as \f$r^{\gamma - 1}\f$, \f$\gamma = \sqrt{1 -
 * Z^2/c^2}\f$, near the nucleus, where \f$K = c^2/(2c^2 - V)\f$ falls from 1/2 to 0 within
 * \f$r \lesssim Z/(2c^2)\f$; the atom-centred radial quadrature (90 shells for \c tight) misses
 * Hartrees of \f$\int (K - 1/2)|\nabla\phi|^2\f$ for heavy atoms (Au 1s: 1.5 Ha). For orbitals
 * \f$\mu, \nu\f$ on atom A (same lattice image) the integrand is split as
 * \f$(K_Z - K_A) + (K_A - 1/2)\f$ with the spherical free-atom factor \f$K_A\f$: the first part
 * is smooth at the nucleus and stays on the grid; the second is one-centre and exact on the radial
 * grid: \f$\delta_{ll'}\delta_{mm'} \int (K_A - \tfrac12)(R_\mu' R_\nu' + l(l+1) R_\mu
 * R_\nu / r^2) r^2 dr\f$, and for spin-orbit (integration by parts)
 * \f$\int k_A \nabla\phi_\mu \times \nabla\phi_\nu = -\int R_\mu R_\nu (k_A'/r) r^2 dr\,
 * \langle Y_\mu | \mathbf{r} \times \nabla | Y_\nu \rangle\f$, \f$k_A = K_A - 1/2\f$.
 *
 * @par Algorithm
 * One pass over the batches: per (atom, image) group of active orbitals, the weight
 * \f$w_p k_A(|\mathbf{r}_p - \mathbf{R}_A|)\f$ and two GEMMs give the grid values of the
 * on-site block; the result is exact minus grid on the on-site CSR edges. Radial integrals by
 * composite Simpson in \f$\ln r\f$; angular \f$\mathbf{r}\times\nabla\f$ elements by the 590-point
 * Lebedev rule.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param species Species with \c free_atom_potential tables.
 * @param basis Validated \c core::BasisData.
 * @param pattern Validated CSR \c core::SparsePattern.
 * @param grid Constructed \c BeckeGrid.
 * @param with_soc Also return the spin-orbit vector correction.
 * @return Corrections to add to \c assemble_kinetic_weighted_matrix and to the
 *         \c assemble_zora_soc_matrix vector components.
 *
 * @par Invariants
 * - Zero on edges between different atoms or images; symmetric (kinetic) and antisymmetric (L).
 *
 * @par SIESTA/AE Mapping
 * No SIESTA equivalent (pseudopotentials remove the nuclear region); cf. the on-site treatment of
 * atomic ZORA in FHI-aims.
 */
[[nodiscard]] OnsiteZoraCorrection
onsite_zora_correction(const core::Structure& structure,
                       const std::vector<core::SpeciesData>& species, const core::BasisData& basis,
                       const core::SparsePattern& pattern, const BeckeGrid& grid, bool with_soc);

/**
 * @brief Evaluate grid gradient-kinetic scalar \f$\tau_{\text{grad}}(\mathbf{r}_p) =
 * \sum_{s,\mu,\nu} D_{\mu\nu}^{(s)} \nabla\phi_\mu\cdot\nabla\phi_\nu\f$ on \p grid.
 *
 * @par Theory
 * Computes the ZORA/meta-GGA positive-definite kinetic density contracted from the sparse density
 * matrix across active spatial batches via \c cblas_dgemm.
 *
 * @par Algorithm
 * Evaluates batch orbital gradients and contracts \f$X_{g,d}^{(s)} = D_b^{(s)}
 * \partial_d\Phi_b\f$ in parallel via \c Kokkos::parallel_for.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param species Validated \c core::SpeciesData list.
 * @param basis Validated \c core::BasisData.
 * @param pattern Validated CSR \c core::SparsePattern.
 * @param grid Constructed \c BeckeGrid.
 * @param dm_sparse Sparse density matrix (`nspin * pattern.nnz`).
 * @param nspin Spin channels (`1` or `2`).
 * @param ctx Optional precomputed \c GridEvalContext reusing batch CSR edges and cached orbitals.
 * @return Vector of length \c grid.n_points.
 *
 * @par Invariants
 * - \f$\sum_p w_p k_w(p) \tau_{\text{grad}}(p) = \mathrm{Tr}[D\,\Delta T]\f$.
 *
 * @par SIESTA/AE Mapping
 * Supplies ZORA kinetic density for variational \f$V^{\text{free}}\f$ force/stress derivatives.
 */
[[nodiscard]] std::vector<double> compute_tau_grad_on_grid(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const BeckeGrid& grid,
    const std::vector<double>& dm_sparse, int nspin = 1, const GridEvalContext* ctx = nullptr);

/**
 * @brief Evaluate orbital-on-grid Pulay forces and virial stress at fixed \p dm_sparse.
 *
 * @par Theory
 * Differentiates \f$\sum_p w_p [V_{\text{eff}}\rho + \mathbf{g}\cdot\nabla\rho +
 * k_w\tau_{\text{grad}}]\f$ wrt orbital and rigid grid-owner coordinates via analytical orbital
 * gradients and Hessians.
 *
 * @par Algorithm
 * Contracts batch local density matrices with orbital values and gradients via \c cblas_dgemm,
 * applies pointwise potential multipliers, and accumulates per-batch force/stress tensors before
 * deterministic serial reduction.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param species Validated \c core::SpeciesData list.
 * @param basis Validated \c core::BasisData.
 * @param pattern Validated CSR \c core::SparsePattern.
 * @param grid Constructed \c BeckeGrid.
 * @param dm_sparse Sparse density matrix (`n_ch * pattern.nnz`).
 * @param v_eff_loc Local effective potential (`n_pot * grid.n_points`).
 * @param grad_pot Optional GGA gradient potential (empty or `3 * n_pot * grid.n_points`).
 * @param k_weight Optional ZORA/meta-GGA kinetic weight (empty, `grid.n_points`, or `n_pot *
 *        grid.n_points`).
 * @param nspin Spin mode (`1`, `2`, `4`, or `8`).
 * @param ctx Optional precomputed \c GridEvalContext reusing batch CSR edges and cached orbitals.
 * @param include_soc_pulay If true (with `nspin == 8`), include the ZORA-SOC antisymmetric
 *        spin-current \f$\mathbf{J}_{\mu\nu}\cdot(\nabla\phi_\mu\times\nabla\phi_\nu)\f$ Pulay
 *        force/stress and add its scalar \f$\tau_{\text{soc}}\f$ to \c result.tau_grad.
 * @param soc_k_weight Optional ZORA kinetic weight \f$k_{\text{zora}}\f$ (length \c grid.n_points)
 *        used by \p include_soc_pulay.
 * @return \c OrbitalGridForceStress with forces, raw strain virial, and \c tau_grad.
 *
 * @par Invariants
 * - Exact discrete derivative wrt fixed-\f$(D, E)\f$ coordinates and affine strain.
 *
 * @par SIESTA/AE Mapping
 * Replaces Cartesian-mesh orbital derivative loops in SIESTA \c vmat / \c dfscf.
 */
[[nodiscard]] OrbitalGridForceStress compute_orbital_grid_forces_stress(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const BeckeGrid& grid,
    const std::vector<double>& dm_sparse, const std::vector<double>& v_eff_loc,
    const std::vector<double>& grad_pot = {}, const std::vector<double>& k_weight = {},
    int nspin = 1, const GridEvalContext* ctx = nullptr, bool include_soc_pulay = false,
    const std::vector<double>& soc_k_weight = {});

} // namespace siesta_kokkos::grid
