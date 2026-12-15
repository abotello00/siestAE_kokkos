/**
 * @file engine.hpp
 * @brief Unified native \c spglib symmetry coordinator implementing \c core::ISymmetryEngine
 * (Phase 2).
 *
 * @par Theory
 * Integrates space/magnetic group detection (\c extract_space_group), IBZ Brillouin-zone reduction
 * (\c build_ibz_kpoint_mesh), Wigner-\f$D^l\f$ / \f$SU(2)\f$ matrix projection (\c
 * ProjectionTable), irreducible-atom multipole unfolding (\c hartree::MultipoleSymmetryMap),
 * irreducible two-center integral orbit evaluation, and exact symmetry projection of atomic forces
 * and virial stress.
 *
 * @par Algorithm
 * Precomputes \c WignerDTable and \c ProjectionTable once per geometry, provides stateless and
 * precompiled interfaces satisfying \c core::SymmetryEngine, and unfolds partner blocks strictly
 * without scatter contention.
 *
 * @par Invariants
 * - Satisfies \c core::SymmetryEngine C++20 concept.
 * - \f$[H, U_S] = 0\f$ and \f$[S, U_S] = 0\f$ across all \f$S \in G\f$.
 *
 * @par SIESTA/AE Mapping
 * Unifies \c m_symmetry.F90, \c m_dm_symmetrize.F90, \c kpoint_scf.F90, and mirrors
 * \c jax_siesta.symmetry.engine.NativeSymmetryEngine.
 */

#pragma once

#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/hartree/multipole_hartree.hpp"
#include "siesta_kokkos/integrals/two_center.hpp"
#include "siesta_kokkos/symmetry/projection.hpp"
#include "siesta_kokkos/symmetry/spacegroup.hpp"

#include <array>
#include <vector>

namespace siesta_kokkos::symmetry {

/**
 * @brief Precompiled crystal/magnetic symmetry engine implementing \c core::ISymmetryEngine.
 *
 * @par Theory
 * Enforces exact space/magnetic group equivariance across two-center integrals, Hamiltonian/density
 * matrices, irreducible-atom multipole Hartree fields, atomic forces, and column-major virial
 * stress tensors.
 *
 * @par Algorithm
 * Constructed either default (for stateless \c n_irreducible_atoms queries) or from
 * `(structure, basis, pattern, sg, config)` to cache \c WignerDTable and ELL \c ProjectionTable
 * instances for the SCF lifecycle.
 *
 * @par Invariants
 * - \c sg().n_ops >= 1.
 * - \c project_matrix(), \c project_forces(), and \c project_stress() are exact linear idempotent
 *   projectors.
 *
 * @par SIESTA/AE Mapping
 * Direct C++20/Kokkos counterpart to \c jax_siesta.symmetry.engine.NativeSymmetryEngine.
 */
class NativeSymmetryEngine final : public core::ISymmetryEngine {
public:
    /// Default constructor supporting stateless \c core::ISymmetryEngine queries.
    NativeSymmetryEngine() = default;

    /**
     * @brief Construct precompiled symmetry engine for \p structure, \p basis, and symmetry-closed
     * \p pattern.
     *
     * @par Theory
     * Initializes real-harmonic Wigner-\f$D^l\f$ matrices up to \f$\max(l_{\text{orb}},
     * l_{\text{hartree}}, l_{\text{ewald}})\f$ and compiles ELL sparse matrix projection tables.
     *
     * @par Algorithm
     * Validates basis shell layout compatibility with \p sg and precompiles tables for
     * `nspin = 1` and `config.nspin`.
     *
     * @param structure Validated unit-cell \c core::Structure.
     * @param basis Validated \c core::BasisData.
     * @param pattern Validated symmetry-closed \c core::SparsePattern.
     * @param sg Closed \c SpaceGroupData from \c extract_space_group().
     * @param config Validated \c core::SCFConfig.
     *
     * @par Invariants
     * - Throws if \p pattern is not symmetry-closed when \c sg.n_ops > 1.
     *
     * @par SIESTA/AE Mapping
     * Pre-SCF symmetry initialization stage.
     */
    NativeSymmetryEngine(const core::Structure& structure, const core::BasisData& basis,
                         const core::SparsePattern& pattern, SpaceGroupData sg,
                         const core::SCFConfig& config);

    /// Implement \c core::ISymmetryEngine::n_irreducible_atoms().
    [[nodiscard]] int n_irreducible_atoms(const core::Structure& structure,
                                          const core::SCFConfig& config) const override;

    /// Return underlying closed \c SpaceGroupData.
    [[nodiscard]] const SpaceGroupData& space_group() const noexcept { return sg_; }

    /// Return precomputed \c WignerDTable.
    [[nodiscard]] const WignerDTable& wigner_d() const noexcept { return wigner_d_; }

    /**
     * @brief Project sparse matrix buffer (`D`, `E`, `H`, or `V`) onto the symmetric subspace.
     *
     * @par Theory
     * Applies \f$\mathcal{P}_{\text{sym}}\f$ using the precompiled ELL table for \p nspin.
     *
     * @par Algorithm
     * Returns \p matrix_edges directly when \c sg_.n_ops == 1; otherwise runs
     * \c apply_projection_table().
     *
     * @param matrix_edges Sparse matrix buffer (`n_channels * pattern.nnz`).
     * @param nspin Spin mode (`1`, `2`, `4`, or `8`).
     * @return Projected sparse matrix buffer.
     *
     * @par Invariants
     * - Output size matches \p matrix_edges size.
     *
     * @par SIESTA/AE Mapping
     * Replaces runtime SIESTA \c dm_symmetrize calls.
     */
    [[nodiscard]] std::vector<double> project_matrix(const std::vector<double>& matrix_edges,
                                                     int nspin) const;

    /**
     * @brief Project atomic forces onto the crystal/magnetic invariant subspace.
     *
     * @par Theory
     * Computes \f$\mathbf{F}^{\text{sym}}_I = \frac{1}{|G|} \sum_{S \in G} \mathbf{C}_S^T
     * \mathbf{F}_{\text{atom\_map}[S, I]}\f$, preserving zero net force.
     *
     * @par Algorithm
     * Loops over atoms and group operations; returns copy when \c sg_.n_ops == 1.
     *
     * @param forces Atomic forces in Hartree/Bohr (length \c n_atoms).
     * @return Symmetry-projected atomic forces.
     *
     * @par Invariants
     * - Preserves acoustic sum rule \f$\sum_I \mathbf{F}_I\f$.
     *
     * @par SIESTA/AE Mapping
     * Replaces \c symmetrize_forces in SIESTA \c siesta_forces.F.
     */
    [[nodiscard]] std::vector<std::array<double, 3>>
    project_forces(const std::vector<std::array<double, 3>>& forces) const;

    /**
     * @brief Project column-major 3x3 virial stress tensor onto the point-group invariant subspace.
     *
     * @par Theory
     * Evaluates \f$\sigma^{\text{sym}} = \frac{1}{|G|} \sum_{S \in G} \mathbf{C}_S \sigma
     * \mathbf{C}_S^T\f$ and symmetrizes \f$\frac{1}{2}(\sigma + \sigma^T)\f$.
     *
     * @par Algorithm
     * Transforms column-major stress entries with row-major \c sg_.rotations_cart.
     *
     * @param stress Column-major 3x3 virial stress tensor in Hartree/Bohr^3.
     * @return Projected symmetric column-major 3x3 stress tensor.
     *
     * @par Invariants
     * - Returned tensor is symmetric and invariant under all \f$\mathbf{C}_S\f$.
     *
     * @par SIESTA/AE Mapping
     * Replaces stress symmetrization in SIESTA \c siesta_forces.F.
     */
    [[nodiscard]] std::array<double, 9> project_stress(const std::array<double, 9>& stress) const;

    /**
     * @brief Build a \c hartree::MultipoleSymmetryMap descriptor up to angular order \p l_max.
     *
     * @par Theory
     * Packages irreducible-atom indices, orbit transformation op indices, site stabilizers, and
     * precomputed \f$D^l(S)\f$ tables for irreducible-atom multipole Poisson unfolding.
     *
     * @par Algorithm
     * Copies sliced metadata and \c WignerDTable matrices up to \p l_max.
     *
     * @param l_max Multipole angular momentum bound (`<= wigner_d_.l_max`).
     * @return Populated \c hartree::MultipoleSymmetryMap.
     *
     * @par Invariants
     * - Returned descriptor satisfies \c sym_map.l_max >= \p l_max.
     *
     * @par SIESTA/AE Mapping
     * Connects Phase 2 symmetry maps to Phase 1 multipole Hartree without cyclic headers.
     */
    [[nodiscard]] hartree::MultipoleSymmetryMap make_multipole_symmetry_map(int l_max) const;

    /**
     * @brief Evaluate two-center \f$S, T, \nabla S, \nabla T\f$ once per shell-pair orbit and
     * unfold partners.
     *
     * @par Theory
     * Partitions all shell-pair blocks \f$(\text{sh}_1, \text{sh}_2, \mathbf{T})\f$ into
     * space-group orbits, computes Fourier-Bessel integrals via \p tc_engine only on representative
     * blocks, and unfolds every partner block \f$b'\f$ using
     * \f$M(b') = D^{l_1}(S)\,M(b_0)\,D^{l_2}(S)^T\f$ and
     * \f$\nabla_{\mathbf{r}'} M(b') = D^{l_1}(S)\,(\mathbf{C}_S \nabla_{\mathbf{r}}
     * M(b_0))\,D^{l_2}(S)^T\f$.
     *
     * @par Algorithm
     * Builds a compact representative \c core::SparsePattern covering orbit leaders, delegates to
     * \c tc_engine.evaluate_with_derivatives(), and rotates values and gradients to partner edges
     * in parallel. Falls back directly to \c tc_engine when \c sg_.n_ops == 1.
     *
     * @param tc_engine Initialized \c integrals::TwoCenterEngine.
     * @param structure Validated unit-cell \c core::Structure.
     * @param basis Validated \c core::BasisData.
     * @param pattern Validated symmetry-closed \c core::SparsePattern.
     * @param out_irred_blocks Optional pointer receiving count of irreducible shell-pair blocks.
     * @param out_total_blocks Optional pointer receiving total shell-pair block count.
     * @param with_derivatives Also evaluate and unfold \f$\nabla S, \nabla T\f$ (default true);
     *        false fills only \c overlap and \c kinetic, for runs without forces or stress (S-6).
     * @return Full \c integrals::TwoCenterDerivativeResult matching direct evaluation to machine
     * precision.
     *
     * @par Invariants
     * - \c *out_irred_blocks <= *out_total_blocks.
     * - Output matches direct \c tc_engine.evaluate_with_derivatives() identically up to rounding.
     *
     * @par SIESTA/AE Mapping
     * Equivalent to \c evaluate_irreducible_two_center in \c jax_siesta.symmetry.engine.
     */
    [[nodiscard]] integrals::TwoCenterDerivativeResult evaluate_irreducible_two_center(
        const integrals::TwoCenterEngine& tc_engine, const core::Structure& structure,
        const core::BasisData& basis, const core::SparsePattern& pattern,
        std::size_t* out_irred_blocks = nullptr, std::size_t* out_total_blocks = nullptr,
        bool with_derivatives = true) const;

private:
    SpaceGroupData sg_;
    WignerDTable wigner_d_;
    ProjectionTable proj_nspin1_;
    ProjectionTable proj_primary_;
    bool has_primary_proj_ = false;
};

static_assert(core::SymmetryEngine<NativeSymmetryEngine>);

} // namespace siesta_kokkos::symmetry
