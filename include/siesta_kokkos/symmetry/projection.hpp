/**
 * @file projection.hpp
 * @brief Fibonacci Wigner-\f$D^l\f$, Shepperd \f$SU(2)\f$, symmetry-closed CSR, and ELL
 * \f$\mathcal{P}_{\text{sym}}\f$.
 *
 * @par Theory
 * Constructs real spherical-harmonic rotation matrices \f$D^l(S)\f$ up to \f$l_{\max}\f$,
 * spin-1/2 \f$SU(2)\f$ matrices \f$U_S\f$ via Shepperd's quaternion method, closes the sparse
 * orbital-pair CSR graph under all space/magnetic group operations \f$S \in G\f$, and precompiles
 * the idempotent matrix projector:
 * \f[
 * \mathcal{P}_{\text{sym}}(M)_{\mu'\nu'}(\mathbf{T}')
 * = \frac{1}{|G|} \sum_{S \in G} \sum_{\mu\nu}
 *   D^{l(\mu)}_{m(\mu'), m(\mu)}(S)\, D^{l(\nu)}_{m(\nu'), m(\nu)}(S)\,
 *   \mathcal{S}_S\!\left[M_{\mu\nu}(\mathbf{T})\right].
 * \f]
 *
 * @par Algorithm
 * Evaluates \f$D^l(S)\f$ by overdetermined Fibonacci-sphere least squares using LAPACK \c dgels_,
 * closes shell-pair blocks and transposes in parallelizable tuple order, builds ELL-packed
 * Kokkos \c DualView buffers, and executes projection as a contention-free parallel gather-sum.
 *
 * @par Invariants
 * - \f$\|D^l(S) D^l(S)^T - I\|_\infty \le 10^{-10}\f$ verified at startup.
 * - \f$\mathcal{P}_{\text{sym}}^2 = \mathcal{P}_{\text{sym}}\f$ and
 *   \f$\mathrm{Tr}[\mathcal{P}_{\text{sym}}(D)S] = \mathrm{Tr}[DS]\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c m_dm_symmetrize.F90 and mirrors \c jax_siesta.symmetry.projection.
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/symmetry/spacegroup.hpp"

#include <array>
#include <complex>
#include <cstdint>
#include <vector>

namespace siesta_kokkos::symmetry {

/**
 * @brief Sequential per-atom angular-shell metadata extracted from \c core::BasisData.
 *
 * @par Theory
 * Groups contiguous \f$(2l+1)\f$ magnetic orbitals \f$m \in [-l, l]\f$ belonging to one radial
 * basis function on atom \c atom into a single shell block for orbit rotation.
 *
 * @par Algorithm
 * Built once by \c extract_basis_shells() which verifies contiguous shell ordering and
 * species-consistent shell ordering across symmetry-equivalent atoms.
 *
 * @par Invariants
 * - \c shells[sh].mu_start + (2 * l + 1) <= \c basis.n_orb.
 * - \c orb_to_shell.size() == \c basis.n_orb.
 *
 * @par SIESTA/AE Mapping
 * Analogous to SIESTA shell-block indexing in \c m_dm_symmetrize.F90.
 */
struct BasisShellLayout {
    /**
     * @brief Single contiguous atomic orbital shell descriptor within \c BasisShellLayout.
     *
     * @par Theory
     * Identifies an angular momentum block of \f$2l+1\f$ sequential orbitals sharing identical
     * radial profile, atom, zeta, and core classification.
     *
     * @par Algorithm
     * Populated sequentially while scanning \c core::BasisData in \c extract_basis_shells().
     *
     * @par Invariants
     * - \c l >= 0 and \c mu_start >= 0.
     *
     * @par SIESTA/AE Mapping
     * Represents one angular shell block in SIESTA \c m_dm_symmetrize.F90.
     */
    struct Shell {
        int atom = 0;        ///< Owning unit-cell atom index.
        int l = 0;           ///< Angular momentum quantum number.
        int zeta = 1;        ///< Zeta index within shell channel.
        int is_core = 0;     ///< Core shell flag (`1` core, `0` valence/polarization).
        int mu_start = 0;    ///< Starting orbital index in \c BasisData.
        int local_index = 0; ///< Zero-based shell index on owning atom.
    };

    /// Contiguous shell list covering `[0, basis.n_orb)`.
    std::vector<Shell> shells;
    /// Map from orbital index `mu` to index in `shells`.
    std::vector<int> orb_to_shell;
    /// Per-atom list of shell indices `(atom -> [sh_0, sh_1, ...])`.
    std::vector<std::vector<int>> atom_shells;
};

/**
 * @brief Real spherical-harmonic Wigner-\f$D^l(S)\f$ tables for \f$0 \le l \le l_{\max}\f$.
 *
 * @par Theory
 * Satisfies \f$Y_{lm}(\mathbf{C}_S^T \hat{\mathbf{u}}) = \sum_{m'} Y_{lm'}(\hat{\mathbf{u}})
 * D^l_{m',m}(S)\f$ under SIESTA's orthonormal real spherical harmonic convention.
 *
 * @par Algorithm
 * Stores contiguous row-major \f$(2l+1)\times(2l+1)\f$ blocks per operation index `op`.
 *
 * @par Invariants
 * - \c mats.size() == \c l_max + 1.
 * - Each \c mats[l] has length \c n_ops * (2*l + 1) * (2*l + 1).
 *
 * @par SIESTA/AE Mapping
 * Replaces Euler-angle Wigner-\f$D\f$ evaluation up to high multipole order (\f$l \le 10\f$).
 */
struct WignerDTable {
    /// Number of operations in associated symmetry group.
    int n_ops = 1;
    /// Maximum angular momentum supported by this table.
    int l_max = 0;
    /// Packed row-major \f$D^l(S)\f$ buffers indexed by `l`, then `(op * dim + r) * dim + c`.
    std::vector<std::vector<double>> mats;

    /// Return pointer to row-major `(2*l + 1) x (2*l + 1)` matrix \f$D^l(op)\f$.
    [[nodiscard]] const double* block(int l, int op) const noexcept;
};

/**
 * @brief Translation-factorized ELL Kokkos table executing \f$\mathcal{P}_{\text{sym}}(M)\f$.
 *
 * @par Theory
 * The pure lattice translations without time reversal \f$T \subseteq G\f$ form a normal
 * subgroup, so the group-average projector factorizes exactly as
 * \f[
 * \mathcal{P}_G = \frac{1}{|G|}\sum_{g\in G}\mathcal{T}(g)
 * = \Big[\frac{1}{|G/T|}\sum_{p\in G/T}\mathcal{T}(p)\Big]
 *   \circ \Big[\frac{1}{|T|}\sum_{t\in T}\mathcal{T}(t)\Big],
 * \f]
 * where \f$p\f$ runs over one coset representative per distinct
 * (rotation, time-reversal) pair and \f$\mathcal{T}(t)\f$ acts with \f$D^l(t) = I\f$ and an
 * identity spin rule. Because \f$\mathcal{P}_G(M)\f$ is translation invariant, the coset stage is
 * stored only for one representative edge per \f$T\f$-orbit.
 *
 * @par Algorithm
 * Three contention-free gather passes:
 * 1. \f$x_{c,r} = |T|^{-1}\sum_{j} M_{c,\,\text{trans\_orbit}(r,j)}\f$ over representative edges.
 * 2. \f$y_{c,r} = \sum_k w_{(c,r),k}\,x_{\text{src\_idx}((c,r),k)}\f$ (padded ELL coset stage).
 * 3. \f$\mathcal{P}(M)_{c,e} = y_{c,\,\text{rep\_of\_edge}(e)}\f$ broadcast to every edge.
 * For a supercell of \f$N_T\f$ primitive cells this shrinks the ELL table and its compilation
 * from \f$O(\text{nnz}\,|G|)\f$ to \f$O(\text{nnz}\,|G| / N_T^2)\f$ plus one
 * \f$O(\text{nnz})\f$ orbit list. With \f$|T| = 1\f$ it reduces to the unfactorized projector.
 *
 * @par Invariants
 * - \c n_segments == n_channels * \c n_edges (`n_channels` = 1, 2, or 6 for `nspin` = 1, 2, or
 * 4/8).
 * - \c n_rep_segments == n_channels * \c n_rep_edges and \c n_rep_edges * \c n_translations ==
 * \c n_edges.
 * - \c trans_orbit has extents `(n_rep_edges, n_translations)`; \c rep_of_edge has extent
 * `n_edges`.
 * - \c src_idx and \c weights have Kokkos extents `(n_rep_segments, row_width)` and index
 * representative segments `ch * n_rep_edges + r`.
 *
 * @par SIESTA/AE Mapping
 * C++20/Kokkos translation of \c jax_siesta.symmetry.projection.ProjectionTable, extended with
 * the exact pure-translation factorization required for large supercells.
 */
struct ProjectionTable {
    /// Active spin mode (`1`, `2`, `4`, or `8`).
    int nspin = 1;
    /// Number of spin channels (`1` for nspin=1, `2` for nspin=2, `6` for nspin=4/8).
    int n_channels = 1;
    /// Number of sparse CSR edges (`pattern.nnz`).
    std::int64_t n_edges = 0;
    /// Total flattened segments (`n_channels * n_edges`).
    std::int64_t n_segments = 0;
    /// Order of the pure-translation subgroup \f$|T|\f$ (`1` when not factorized).
    std::int64_t n_translations = 1;
    /// Number of coset representatives \f$|G/T|\f$ used in the ELL stage.
    std::int64_t n_coset_ops = 1;
    /// Number of translation-orbit representative edges (`n_edges / n_translations`).
    std::int64_t n_rep_edges = 0;
    /// Flattened representative segments (`n_channels * n_rep_edges`).
    std::int64_t n_rep_segments = 0;
    /// Padded ELL row width of the coset stage.
    std::int64_t row_width = 1;
    /// Translation orbit edges `(n_rep_edges, n_translations)` averaged in stage 1.
    core::DualView2D<std::int64_t> trans_orbit;
    /// Representative edge index of every sparse edge `(n_edges)` used in stage 3.
    core::DualView1D<std::int64_t> rep_of_edge;
    /// Coset-stage source representative segment indices `(n_rep_segments, row_width)`.
    core::DualView2D<std::int64_t> src_idx;
    /// Coset-stage pre-aggregated linear projection weights `(n_rep_segments, row_width)`.
    core::DualView2D<double> weights;
};

/**
 * @brief Validate sequential \f$(m = -l \dots +l)\f$ orbital shell ordering across \p basis.
 *
 * @par Theory
 * Groups atomic orbitals into contiguous shells and verifies equivalent atoms share identical
 * shell sequences under all group operations \p sg.
 *
 * @par Algorithm
 * Single pass over \c basis.n_orb followed by operation compatibility checks when \p sg != nullptr.
 *
 * @param basis Validated \c core::BasisData.
 * @param sg Optional \c SpaceGroupData to verify shell-list equivalence across mapped atoms.
 * @return Populated \c BasisShellLayout.
 *
 * @par Invariants
 * - Throws \c std::invalid_argument if orbital shells are non-contiguous or incompatible with \p
 * sg.
 *
 * @par SIESTA/AE Mapping
 * Equivalent to \c _validate_sequential_shells in \c jax_siesta.symmetry.projection.
 */
[[nodiscard]] BasisShellLayout extract_basis_shells(const core::BasisData& basis,
                                                    const SpaceGroupData* sg = nullptr);

/**
 * @brief Compute real spherical-harmonic Wigner-\f$D^l(S)\f$ matrices on an overdetermined
 * Fibonacci sphere.
 *
 * @par Theory
 * Uses \f$N_{\text{fib}} \ge (2l_{\max}+1)^2\f$ golden-angle sphere nodes so \f$Y_{\text{src}}
 * D^l(S) = Y_{\text{rot}}\f$ is well-conditioned up to multipole order \f$l_{\max} \le 10\f$.
 *
 * @par Algorithm
 * Evaluates orthonormal harmonics with \c core::real_solid_harmonics_and_grad(), solves dense
 * linear least squares with LAPACK \c dgels_, and checks \f$\|D^l D^{l,T} - I\|_\infty \le \p
 * orth_tol\f$.
 *
 * @param sg Validated \c SpaceGroupData.
 * @param l_max Maximum angular momentum (\f$0 \le l_{\max} \le 10\f$).
 * @param n_fib_pts Optional sphere node count (`0` selects `max(16, (2*l_max+1)^2)`).
 * @param orth_tol Startup orthogonality check threshold (default `1.0e-10`).
 * @return Populated \c WignerDTable.
 *
 * @par Invariants
 * - Identity op `0` stores exact \f$(2l+1)\times(2l+1)\f$ identity matrix.
 *
 * @par SIESTA/AE Mapping
 * Equivalent to \c compute_wigner_d_matrices in \c jax_siesta.symmetry.projection.
 */
[[nodiscard]] WignerDTable compute_wigner_d_matrices(const SpaceGroupData& sg, int l_max,
                                                     int n_fib_pts = 0, double orth_tol = 1.0e-10);

/**
 * @brief Compute \f$2\times 2\f$ spin-1/2 \f$SU(2)\f$ rotation matrix using Shepperd's quaternion
 * method.
 *
 * @par Theory
 * Extracts proper part \f$\mathbf{R} = (\det \mathbf{C}_S)\mathbf{C}_S \in SO(3)\f$, computes
 * unit quaternion \f$(w, x, y, z)\f$, forms \f$U = w I_2 - i(x\sigma_x + y\sigma_y + z\sigma_z)\f$,
 * and right-multiplies by \f$i\sigma_y\f$ when \p time_reversal is true.
 *
 * @par Algorithm
 * Singularity-free 4-branch Shepperd trace/diagonal extraction.
 *
 * @param rot_cart Row-major orthogonal \f$3\times 3\f$ Cartesian matrix \f$\mathbf{C}_S\f$.
 * @param time_reversal True if operation contains anti-unitary time reversal.
 * @return Row-major \f$2\times 2\f$ complex unitary matrix `[U00, U01, U10, U11]`.
 *
 * @par Invariants
 * - Unitary to machine precision (\f$\|U U^\dagger - I_2\|_\infty \le 10^{-13}\f$).
 *
 * @par SIESTA/AE Mapping
 * Direct C++20 port of \c jax_siesta.symmetry.projection.su2_spinor_matrix.
 */
[[nodiscard]] std::array<std::complex<double>, 4>
su2_spinor_matrix(const std::array<double, 9>& rot_cart, bool time_reversal);

/**
 * @brief Close sparse neighbor CSR graph under all space/magnetic group operations and transposes.
 *
 * @par Theory
 * Generates all symmetry partner shell-pair blocks \f$(I', \text{sh}_1, J', \text{sh}_2,
 * W_S\mathbf{T} + \mathbf{n}_{S,J} - \mathbf{n}_{S,I})\f$ and their Hermitian transposes
 * \f$(\nu, \mu, -\mathbf{T})\f$, sorting into canonical \c int64_t CSR order.
 *
 * @par Algorithm
 * Starts from \p base (or computes \c integrals::build_neighbor_pattern if null), closes shell
 * pairs under \p sg, expands to orbitals, and syncs \c SparsePattern to Kokkos device.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param basis Validated \c core::BasisData.
 * @param sg Validated \c SpaceGroupData.
 * @param base Optional base distance-cutoff pattern to reuse.
 * @return Symmetry-closed, validated, device-synced \c core::SparsePattern.
 *
 * @par Invariants
 * - Returned pattern has \c is_symmetry_closed == true.
 * - Zero missing partner or transpose edges under any \f$S \in G\f$.
 *
 * @par SIESTA/AE Mapping
 * Equivalent to \c build_symmetry_closed_pattern in \c jax_siesta.symmetry.projection.
 */
[[nodiscard]] core::SparsePattern
build_symmetry_closed_pattern(const core::Structure& structure, const core::BasisData& basis,
                              const SpaceGroupData& sg, const core::SparsePattern* base = nullptr);

/**
 * @brief Compute exact edge-wise transpose lookup mapping \f$(\mu, \nu, \mathbf{T}) \mapsto (\nu,
 * \mu, -\mathbf{T})\f$.
 *
 * @par Theory
 * Identifies the conjugate/transpose partner index in symmetric or Hermitian sparse matrices.
 *
 * @par Algorithm
 * Binary searches each row \c col_idx / \c cell_shifts lexicographically.
 *
 * @param pattern Validated symmetric CSR \c core::SparsePattern.
 * @return Array of length \c pattern.nnz mapping each edge `e` to its transpose edge `e^T`.
 *
 * @par Invariants
 * - \c trans[trans[e]] == e for all edges.
 *
 * @par SIESTA/AE Mapping
 * Supplies transpose indices required by \f$SU(2)\f$ Hermitian block symmetrization.
 */
[[nodiscard]] std::vector<std::int64_t>
build_transpose_edge_map(const core::SparsePattern& pattern);

/**
 * @brief Compile ELL Kokkos \c ProjectionTable for spin mode \p nspin.
 *
 * @par Theory
 * Aggregates \f$\frac{1}{|G|} D^{l_1}_{m',m}(S) D^{l_2}_{n',n}(S)\f$ combined with spin-flip
 * (\c nspin=2) or full \f$SU(2)\f$ (\c nspin=4,8) matrix conjugation rules over every orbit edge.
 *
 * @par Algorithm
 * Identifies the pure-translation subgroup \f$T\f$ (identity rotation, no time reversal) and one
 * coset representative per (rotation, time-reversal) pair, partitions shell-pair blocks into
 * \f$T\f$-orbits, then accumulates `(dst_rep_seg, src_rep_seg, weight)` triplets only for
 * representative source blocks under coset representatives, sorts and reduces duplicates, drops
 * entries \f$\le 10^{-13}\f$, packs ELL rows, and syncs to device.
 *
 * @param basis Validated \c core::BasisData.
 * @param pattern Validated symmetry-closed \c core::SparsePattern.
 * @param sg Validated \c SpaceGroupData.
 * @param wigner_d Precomputed \c WignerDTable covering all orbital angular momenta.
 * @param nspin Spin channel mode (`1`, `2`, `4`, or `8`).
 * @param factor_translations When true (default), factor out the pure-translation subgroup
 * \f$T\f$ (see \c ProjectionTable); when false, sum all \f$|G|\f$ operations directly (reference
 * path used for verification).
 * @return Populated and device-synced \c ProjectionTable.
 *
 * @par Invariants
 * - Throws if \p pattern is not symmetry-closed when \c sg.n_ops > 1 or missing any partner.
 *
 * @par SIESTA/AE Mapping
 * Direct C++20 port of \c compile_projection_table replacing \c m_dm_symmetrize.F90.
 */
[[nodiscard]] ProjectionTable compile_projection_table(const core::BasisData& basis,
                                                       const core::SparsePattern& pattern,
                                                       const SpaceGroupData& sg,
                                                       const WignerDTable& wigner_d, int nspin,
                                                       bool factor_translations = true);

/**
 * @brief Apply precompiled \f$\mathcal{P}_{\text{sym}}\f$ projection to a sparse matrix buffer.
 *
 * @par Theory
 * Projects \f$D\f$, \f$E\f$, or \f$H\f$ cleanly onto the group-invariant Hermitian subspace.
 *
 * @par Algorithm
 * Executes three contention-free Kokkos gather passes: translation-orbit averaging onto
 * \c table.n_rep_segments representatives, the coset-stage ELL multiply-accumulate, and a
 * broadcast back to all \c table.n_segments (see \c ProjectionTable).
 *
 * @param matrix_edges Flattened sparse matrix (`n_channels * pattern.nnz`).
 * @param table Precompiled \c ProjectionTable matching \p matrix_edges length.
 * @return Projected sparse matrix buffer of identical size.
 *
 * @par Invariants
 * - Preserves \f$\mathrm{Tr}[DS]\f$ and satisfies \f$\mathcal{P}_{\text{sym}}^2 =
 * \mathcal{P}_{\text{sym}}\f$.
 *
 * @par SIESTA/AE Mapping
 * Runtime matrix projector replacing SIESTA \c dm_symmetrize calls.
 */
[[nodiscard]] std::vector<double> apply_projection_table(const std::vector<double>& matrix_edges,
                                                         const ProjectionTable& table);

} // namespace siesta_kokkos::symmetry
