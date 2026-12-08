/**
 * @file becke_grid.hpp
 * @brief Multi-center Becke/SSF radial x Lebedev quadrature grids and spatial batching (D-002).
 *
 * @par Theory
 * Partitions 3D molecular or periodic unit-cell integrals over atom-centered Mura-Knowles
 * logarithmic radial grids crossed with octahedral (\f$O_h\f$) Lebedev angular rules via smooth
 * Stratmann-Scuseria-Frisch (SSF, \f$a = 0.64\f$) Voronoi partition weights \f$w_I(\mathbf{r})\f$
 * satisfying \f$\sum_I w_I(\mathbf{r}) = 1\f$ everywhere. Groups surviving quadrature points into
 * compact spatial batches \f$\mathcal{B}_b\f$ with \c int64_t offsets and precomputed active
 * orbital lists \f$\mathcal{A}_b\f$.
 *
 * @par Algorithm
 * Generates per-atom radial shells (\f$r_i = -\alpha \ln(1 - x_i^3)\f$), expands octahedral
 * Lebedev orbits (\f$50\dots 590\f$ points, \f$\sum w_{\text{ang}} = 4\pi\f$), evaluates SSF
 * weights over all periodic image centers within cutoff, and produces a validated
 * \c core::GridBatchPlan. Provides analytical SSF weight derivatives wrt atomic coordinates
 * and lattice strain for variational forces and stresses.
 *
 * @par Invariants
 * - Partition of unity: \f$\sum_J w_J(\mathbf{r}) = 1\f$ for all \f$\mathbf{r}\f$.
 * - Angular weights sum to \f$4\pi\f$ and integrate orthonormal real spherical harmonics exactly.
 * - \c BeckeGridGenerator satisfies \c core::BeckeGridOps at compile time.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA's uniform 3D Cartesian mesh (\c dhscf.F, \c m_grid) and \c jsiesta's uniform
 * \c GridOps with cusp-resolving atom-centered all-electron Becke/SSF quadrature.
 */

#pragma once

#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace siesta_kokkos::grid {

/**
 * @brief Octahedral Lebedev angular quadrature rule on the unit sphere \f$S^2\f$.
 *
 * @par Theory
 * Holds \f$N_{\text{ang}}\f$ Cartesian unit vectors \f$\hat{\mathbf{r}}_k\f$ and spherical solid
 * angle weights \f$w_k\f$ integrating spherical harmonics up to exact degree \f$L\f$.
 *
 * @par Algorithm
 * Constructed by \c lebedev_rule() via \f$O_h\f$ symmetry expansion of unique positive generators.
 *
 * @par Invariants
 * - \f$\sum_{k=0}^{N_{\text{ang}}-1} w_k = 4\pi\f$ and \f$|\hat{\mathbf{r}}_k| = 1\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces Cartesian angular stencils for multi-center atomic quadrature and multipole projection.
 */
struct LebedevRule {
    /// Unit-sphere Cartesian direction vectors \f$(x, y, z)\f$.
    std::vector<std::array<double, 3>> coords;
    /// Angular quadrature weights in steradians (\f$\sum w_k = 4\pi\f$).
    std::vector<double> weights;
    /// Total number of angular quadrature points.
    int order = 0;
};

/**
 * @brief Active supercell orbital reference within one spatial quadrature batch.
 *
 * @par Theory
 * Identifies an orbital \f$\phi_\mu(\mathbf{r} - \mathbf{R}_I - \mathbf{T})\f$ whose localization
 * sphere intersects a batch bounding sphere.
 *
 * @par Algorithm
 * Stored contiguously in \c BeckeGrid::batch_active_orbs aligned with
 * \c GridBatchPlan::batch_orb_offsets.
 *
 * @par Invariants
 * - Non-periodic axes carry \c shift == 0.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jsiesta uniform-grid box-orbital active lists for Becke tiles.
 */
struct ActiveOrbEntry {
    /// Unit-cell orbital index \f$\mu \in [0, N_{\text{orb}})\f$.
    int orb_idx = 0;
    /// Integer lattice translation shifts \f$(n_1, n_2, n_3)\f$.
    std::array<int, 3> shift = {0, 0, 0};
};

/**
 * @brief Analytical derivatives of an atom's SSF weight \f$w_I(\mathbf{r}_p)\f$ wrt positions and
 * strain.
 *
 * @par Theory
 * Holds \f$\partial w_I / \partial \mathbf{R}_K\f$ (with relative offset
 * \f$\mathbf{r}_p - \mathbf{R}_I\f$ held fixed) and \f$\partial w_I / \partial
 * \epsilon_{\alpha\beta}\f$ under affine lattice/position strain \f$(I+\epsilon)(\mathbf{R}_J +
 * \mathbf{T})\f$.
 *
 * @par Algorithm
 * Computed in a single reverse-mode pass by \c eval_ssf_weight_and_grad().
 *
 * @par Invariants
 * - Translational invariance: \f$\sum_{K=0}^{N_{\text{atoms}}-1} \partial w_I / \partial
 *   \mathbf{R}_K = \mathbf{0}\f$.
 *
 * @par SIESTA/AE Mapping
 * Supplies exact grid-weight Pulay forces and virial stress terms.
 */
struct SSFDerivativeResult {
    /// SSF Voronoi partition weight \f$w_I(\mathbf{r}_p) \in [0, 1]\f$.
    double weight = 0.0;
    /// Derivative \f$\partial w_I / \partial \mathbf{R}_K\f$ in Bohr^-1 (length \c n_atoms).
    std::vector<std::array<double, 3>> d_pos;
    /// Strain derivative \f$\partial w_I / \partial \epsilon_{\alpha\beta}\f$ (row-major 3x3).
    std::array<double, 9> d_strain = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

/**
 * @brief Complete multi-center Becke/SSF quadrature mesh, per-atom shell lookup, and batch plan.
 *
 * @par Theory
 * Combines surviving pruned atom-centered radial x Lebedev quadrature points with total weights
 * \f$w_p = w_{\text{rad}} w_{\text{ang}} w_{\text{SSF}}\f$, retaining per-atom radial/angular
 * index maps so \c hartree/multipole_hartree can project \f$\delta\rho_{I,lm}(r)\f$ without
 * re-gridding.
 *
 * @par Algorithm
 * Built on host by \c BeckeGridGenerator::build_becke_grid() and backed by \c GridBatchPlan
 * synced to Kokkos device memory.
 *
 * @par Invariants
 * - \c coords.size() == \c weights.size() == \c ssf_weights.size() == \c n_points.
 * - \c batch_plan.validate() succeeds and matches \c batch_active_orbs.size().
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA's 3D Cartesian \c cell_mesh for all-electron grid quadrature.
 */
struct BeckeGrid {
    /// Total number of surviving quadrature points (64-bit).
    std::int64_t n_points = 0;
    /// Cartesian point coordinates in Bohr.
    std::vector<std::array<double, 3>> coords;
    /// Combined radial x angular x SSF quadrature weights in Bohr^3.
    std::vector<double> weights;
    /// Pure SSF Voronoi partition weights \f$w_I \in [0, 1]\f$.
    std::vector<double> ssf_weights;
    /// Owning unit-cell atom index \f$I\f$ for each quadrature point.
    std::vector<int> atom_of_point;
    /// Radial shell index \f$i_r\f$ on atom \f$I\f$ for each quadrature point.
    std::vector<int> rad_idx_of_point;
    /// Lebedev angular index \f$i_a\f$ on atom \f$I\f$ for each quadrature point.
    std::vector<int> ang_idx_of_point;

    /// Per-atom Mura-Knowles radial coordinates \f$r_i\f$ in Bohr.
    std::vector<std::vector<double>> atom_r;
    /// Per-atom radial quadrature weights \f$w_i^{\text{rad}} = r_i^2 dr_i\f$ in Bohr^3.
    std::vector<std::vector<double>> atom_w_rad;
    /// Per-atom Mura-Knowles radial scale \f$\alpha_I\f$ in Bohr.
    std::vector<double> atom_alpha;
    /// Number of radial shells per atom.
    std::vector<int> atom_n_rad;
    /// Number of Lebedev points per radial shell for each atom.
    std::vector<int> atom_n_ang;
    /// Dense shell-to-point index lookup `[ir * atom_n_ang[I] + ia]` (`-1` if pruned).
    std::vector<std::vector<std::int64_t>> atom_shell_point_idx;

    /// True when grid points live only on symmetry-irreducible representative atoms.
    bool is_irreducible = false;
    /// Unit-cell indices of active atoms whose shells are populated in \c coords.
    std::vector<int> active_atoms;
    /// Per-atom multiplicity scale applied to \c weights (`1.0` full, orbit size on irred reps).
    std::vector<double> atom_weight_scale;

    /// Spatial quadrature batch plan with \c int64_t offsets.
    core::GridBatchPlan batch_plan;
    /// Active supercell orbital entries concatenated across all batches.
    std::vector<ActiveOrbEntry> batch_active_orbs;
};

/**
 * @brief Return octahedral Lebedev angular quadrature rule for the requested point count.
 *
 * @par Theory
 * Expands canonical positive octant orbit generators under all 48 \f$O_h\f$ symmetries so weights
 * sum to \f$4\pi\f$ and integrate real spherical harmonics exactly up to the rule's algebraic
 * degree.
 *
 * @par Algorithm
 * Dispatches among precomputed orbit tables for orders 50, 110, 194, 302, 434, and 590 (rounding
 * any intermediate count up to the smallest supported rule >= \p n_ang).
 *
 * @param n_ang Requested Lebedev angular point count (e.g., 50, 110, 194, 302, 434, 590).
 * @return Validated \c LebedevRule with unit vectors and weights summing to \f$4\pi\f$.
 *
 * @par Invariants
 * - Throws \c std::invalid_argument if \p n_ang <= 0 or \p n_ang > 590.
 *
 * @par SIESTA/AE Mapping
 * Standard molecular/periodic Lebedev angular integration rule (D-002).
 */
[[nodiscard]] LebedevRule lebedev_rule(int n_ang);

/**
 * @brief Return default (n_rad, n_ang) pair for a given \c core::GridTier preset.
 *
 * @par Theory
 * Maps coarse-to-ultra-tight quadrature accuracy tiers to Mura-Knowles radial and Lebedev angular
 * counts.
 *
 * @par Algorithm
 * Pure lookup: Light (45, 110), Intermediate (65, 194), Tight (85, 302), ReallyTight (110, 434).
 *
 * @param tier Configured grid quality tier.
 * @return Pair `(n_rad, n_ang)`.
 *
 * @par Invariants
 * - Both returned counts are strictly positive.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA `MeshCutoff` single-number grid knob with all-electron radial x angular tiers.
 */
[[nodiscard]] std::pair<int, int> default_grid_counts(core::GridTier tier) noexcept;

/**
 * @brief Evaluate smooth Stratmann-Scuseria-Frisch (SSF, a = 0.64) weight \f$w_I(\mathbf{r}_p)\f$.
 *
 * @par Theory
 * Computes the \f$C^\infty\f$-like seventh-order polynomial Voronoi cell weight around atom
 * \p owner_atom in molecular or periodic lattice geometry.
 *
 * @par Algorithm
 * Enumerates image centers within cutoff of \p r_point and forms \f$w_I = P_I / \sum_c P_c\f$.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param owner_atom Owning unit-cell atom index \f$I\f$ (with primary image shift \f$(0,0,0)\f$).
 * @param r_point Cartesian quadrature point coordinates in Bohr.
 * @return Partition weight \f$w_I(\mathbf{r}_p) \in [0, 1]\f$.
 *
 * @par Invariants
 * - Summing over all unit-cell atoms at fixed \p r_point equals 1.0 up to floating-point rounding.
 *
 * @par SIESTA/AE Mapping
 * Multi-center Voronoi weight function replacing uniform grid weighting (D-002).
 */
[[nodiscard]] double eval_ssf_weight(const core::Structure& structure, int owner_atom,
                                     const std::array<double, 3>& r_point);

/**
 * @brief Evaluate SSF weight \f$w_I(\mathbf{r}_p)\f$ plus analytical position and strain
 * gradients.
 *
 * @par Theory
 * Differentiates \f$w_I(\mathbf{r}_p)\f$ wrt all unit-cell atomic coordinates \f$\mathbf{R}_K\f$
 * and affine strain \f$\epsilon_{\alpha\beta}\f$ while holding the owning relative offset
 * \f$\mathbf{r}_p - \mathbf{R}_I\f$ fixed.
 *
 * @par Algorithm
 * Evaluates forward pair screening factors \f$s(\mu_{cd})\f$ over nearby periodic image centers
 * and applies exact reverse-mode accumulation onto center positions and inter-center vectors.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param owner_atom Owning unit-cell atom index \f$I\f$.
 * @param r_point Cartesian quadrature point coordinates in Bohr.
 * @return \c SSFDerivativeResult containing weight, position gradients, and strain tensor.
 *
 * @par Invariants
 * - Analytical gradients match 4th-order finite differences to \f$\le 10^{-10}\f$.
 *
 * @par SIESTA/AE Mapping
 * Eliminates grid-motion Pulay inconsistencies for analytical forces and virial stress.
 */
[[nodiscard]] SSFDerivativeResult eval_ssf_weight_and_grad(const core::Structure& structure,
                                                           int owner_atom,
                                                           const std::array<double, 3>& r_point);

/**
 * @brief Weighted sums of SSF weight gradients over all grid points.
 *
 * @par Theory
 * \f$\sum_p c_p\, \partial w_{I(p)}(\mathbf{r}_p)/\partial \mathbf{R}_K\f$ and the strain
 * analogue, with \f$I(p)\f$ the owner of point \f$p\f$: the partition-weight (grid Pulay) force
 * and virial for \f$c_p\f$ = energy density times the non-SSF part of the quadrature weight.
 *
 * @par Algorithm
 * Filled by \c contract_ssf_weight_gradients.
 *
 * @par Invariants
 * - \c d_pos has one entry per unit-cell atom and sums to zero (translation invariance).
 *
 * @par SIESTA/AE Mapping
 * No SIESTA equivalent (the uniform mesh does not move with the atoms).
 */
struct SSFGradientSum {
    /// \f$\sum_p c_p\, \partial w / \partial \mathbf{R}_K\f$ per unit-cell atom (Bohr^-1 x units of
    /// c).
    std::vector<std::array<double, 3>> d_pos;
    /// \f$\sum_p c_p\, \partial w / \partial \epsilon_{\alpha\beta}\f$, row-major 3x3.
    std::array<double, 9> d_strain = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

/**
 * @brief Contract the SSF weight gradients of every grid point with per-point coefficients.
 *
 * @par Theory
 * Same derivatives as \c eval_ssf_weight_and_grad, summed with weights \p coeff.
 *
 * @par Algorithm
 * Per point, only the centres with a non-zero cell function \f$P_c\f$ and the pairs in the
 * switching region \f$|\nu| < a\f$ that touch them are visited (a centre with a factor \f$\nu \ge
 * a\f$ has \f$P_c = 0\f$ and no derivative), so the cost per point is \f$O(m\,k)\f$ for \f$m\f$
 * neighbour images and \f$k\f$ contributing centres instead of \f$O(m^2)\f$. Points in parallel
 * chunks with private accumulators; points with \f$|c_p| < 10^{-18}\f$ are skipped.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param grid Becke grid (coordinates and owners).
 * @param coeff Coefficient per grid point (length \c grid.n_points).
 * @return Summed position and strain gradients.
 *
 * @par Invariants
 * - Equal to summing \c eval_ssf_weight_and_grad over points (up to summation order).
 *
 * @par SIESTA/AE Mapping
 * Grid-weight Pulay force and stress of the atom-centred quadrature.
 */
[[nodiscard]] SSFGradientSum contract_ssf_weight_gradients(const core::Structure& structure,
                                                           const BeckeGrid& grid,
                                                           const std::vector<double>& coeff);

/**
 * @brief Multi-center Becke/SSF grid and spatial batch plan builder satisfying \c
 * core::BeckeGridOps.
 *
 * @par Theory
 * Generates atom-centered Mura-Knowles x Lebedev quadrature meshes pruned by weight threshold
 * \f$10^{-14}\f$, partitioned by SSF weights, and tiled into spatial batches of size \f$\le B\f$.
 *
 * @par Algorithm
 * Implements \c core::IBeckeGridOps::build_batch_plan() alongside \c build_becke_grid() which
 * retains full quadrature coordinates, weights, per-atom shell indices, and active supercell
 * orbital shifts.
 *
 * @par Invariants
 * - \c GridBatchPlan produced satisfies \c validate() and \c sync_to_device().
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jsiesta \c GridOps uniform-mesh partitioning.
 */
class BeckeGridGenerator final : public core::IBeckeGridOps {
public:
    /**
     * @brief Construct Becke grid generator with optional resolution and batch-size overrides.
     *
     * @par Theory
     * Configures radial/angular counts (or selects defaults from \c SCFConfig::grid_tier when 0).
     *
     * @par Algorithm
     * Stores validated overrides; checks positivity of \p max_batch_size.
     *
     * @param n_rad_override Explicit radial shell count (0 uses \c GridTier default).
     * @param n_ang_override Explicit Lebedev order (0 uses \c GridTier default).
     * @param max_batch_size Maximum quadrature points per spatial batch (default 128).
     *
     * @par Invariants
     * - Throws \c std::invalid_argument if \p max_batch_size <= 0 or \p n_rad_override < 0.
     *
     * @par SIESTA/AE Mapping
     * Analogous to grid configuration construction in \c jsiesta.
     */
    explicit BeckeGridGenerator(int n_rad_override = 0, int n_ang_override = 0,
                                int max_batch_size = 128);

    /// Build complete \c BeckeGrid and spatial \c GridBatchPlan for \p structure and \p basis.
    [[nodiscard]] BeckeGrid build_becke_grid(const core::Structure& structure,
                                             const core::BasisData& basis,
                                             const core::SCFConfig& config) const;

    /**
     * @brief Build symmetry-reduced \c BeckeGrid restricted to irreducible representative atoms.
     *
     * @par Theory
     * Evaluates quadrature shells and SSF weights only on \p irred_atoms and scales radial weights
     * by each orbit's integer multiplicity \p irred_multiplicity while keeping raw \c ssf_weights
     * unscaled.
     *
     * @par Algorithm
     * Shares radial grid construction and batching with \c build_becke_grid() while skipping
     * redundant symmetry-equivalent atom shells.
     *
     * @param structure Validated unit-cell \c core::Structure.
     * @param basis Validated \c core::BasisData.
     * @param config Validated \c core::SCFConfig.
     * @param irred_atoms Unit-cell indices of symmetry-irreducible representative atoms.
     * @param irred_multiplicity Orbit multiplicity for each entry of \p irred_atoms.
     * @return Populated irreducible \c BeckeGrid with \c is_irreducible == true.
     *
     * @par Invariants
     * - \p irred_atoms.size() == \p irred_multiplicity.size().
     * - Sums of scaled quadrature weights match full grid integrals on symmetry-invariant fields.
     *
     * @par SIESTA/AE Mapping
     * Reduces all-electron grid quadrature cost by up to symmetry group order (Phase 2).
     */
    [[nodiscard]] BeckeGrid
    build_irreducible_becke_grid(const core::Structure& structure, const core::BasisData& basis,
                                 const core::SCFConfig& config, const std::vector<int>& irred_atoms,
                                 const std::vector<int>& irred_multiplicity) const;

    /// Implement \c IBeckeGridOps::build_batch_plan() returning validated \c GridBatchPlan.
    [[nodiscard]] core::GridBatchPlan
    build_batch_plan(const core::Structure& structure, const core::BasisData& basis,
                     const core::SCFConfig& config) const override;

private:
    int n_rad_override_;
    int n_ang_override_;
    int max_batch_size_;
};

} // namespace siesta_kokkos::grid
