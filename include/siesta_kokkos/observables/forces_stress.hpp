/**
 * @file forces_stress.hpp
 * @brief Variational analytical atomic forces and virial stress tensor evaluator.
 *
 * @par Theory
 * Evaluates exact variational gradients \f$\mathbf{F}_I = -\partial E_{\text{KS}}/\partial
 * \mathbf{R}_I\f$ and column-major virial stress \f$\sigma_{\alpha\beta} =
 * \frac{1}{\Omega}\partial E_{\text{KS}}/\partial\epsilon_{\alpha\beta}\f$ at fixed converged
 * density and energy-density matrices \f$(D_{\text{out}}, E_{\text{out}})\f$ across five
 * physical contributions:
 * 1. Two-center overlap/kinetic Pulay forces and virials via \c TwoCenterEngine.
 * 2. Orbital-on-grid gradients and Hessians (LDA, GGA, Atomic ZORA) via \c grid_kernels.
 * 3. Neutral-atom pair, free-field motion, multipole Hartree geometry, and periodic Ewald terms
 *    paired with exact reverse-mode Step 3–4 multipole adjoints via \c MultipoleHartreeEngine.
 * 4. Stratmann–Scuseria–Frisch (SSF) partition-weight derivatives \f$\partial w_I/\partial
 *    \mathbf{R}_K\f$ and \f$\partial w_I/\partial\epsilon_{\alpha\beta}\f$.
 * 5. Optional dispersion (\c core::IDispersionModel) forces and virial stresses.
 *
 * @par Algorithm
 * Decomposes each term cleanly into \c ForceStressResult for term-by-term 4th-order finite
 * difference auditing and wraps post-SCF observable assembly in \c VariationalObservableEvaluator
 * satisfying \c core::ObservableEvaluator.
 *
 * @par Invariants
 * - Translational invariance: \f$\sum_I \mathbf{F}_I = \mathbf{0}\f$ to floating-point precision.
 * - Symmetric total virial stress \f$\sigma_{\alpha\beta} = \sigma_{\beta\alpha}\f$.
 * - \c VariationalObservableEvaluator satisfies \c core::ObservableEvaluator at compile time.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA force/stress routines (\c forhar, \c vmat, \c kinefsm, \c naefs, \c poison)
 * and \c jax_siesta.observables with cusp-exact all-electron variational derivatives.
 */

#pragma once

#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/grid/becke_grid.hpp"
#include "siesta_kokkos/grid/grid_kernels.hpp"
#include "siesta_kokkos/hartree/multipole_hartree.hpp"
#include "siesta_kokkos/integrals/two_center.hpp"

#include <array>
#include <vector>

namespace siesta_kokkos::observables {

/**
 * @brief Complete component-resolved variational force and virial stress bundle.
 *
 * @par Theory
 * Exposes both total forces/symmetrized stress and per-contribution breakdowns (plus unsymmetrized
 * \c raw_stress tensors) so every physical contribution can be verified independently against
 * 4th-order central finite differences at fixed \f$(D, E)\f$.
 *
 * @par Algorithm
 * Populated by \c compute_variational_forces_and_stress().
 *
 * @par Invariants
 * - Every force vector has size \c structure.n_atoms().
 * - Strain virials follow column-major storage \c [alpha + 3 * beta].
 *
 * @par SIESTA/AE Mapping
 * Replaces global SIESTA force/stress accumulators (\c fa, \c stress).
 */
struct ForceStressResult {
    /// Total atomic forces \f$\mathbf{F}_I = -\partial E/\partial\mathbf{R}_I\f$ (Ha/Bohr).
    std::vector<std::array<double, 3>> forces;
    /// Symmetrized total column-major virial stress tensor in Ha/Bohr^3.
    std::array<double, 9> stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    /// Unsymmetrized column-major strain derivative \f$\frac{1}{\Omega}\partial
    /// E/\partial\epsilon_{\alpha\beta}\f$.
    std::array<double, 9> raw_stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    /// Two-center overlap + kinetic Pulay forces (Ha/Bohr).
    std::vector<std::array<double, 3>> f_two_center;
    /// Two-center overlap + kinetic raw column-major virial (Ha/Bohr^3).
    std::array<double, 9> raw_stress_two_center = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    /// Orbital-on-grid gradient/Hessian Pulay forces (Ha/Bohr).
    std::vector<std::array<double, 3>> f_orb_grid;
    /// Orbital-on-grid raw column-major virial (Ha/Bohr^3).
    std::array<double, 9> raw_stress_orb_grid = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    /// Neutral-atom pair overlap forces (Ha/Bohr).
    std::vector<std::array<double, 3>> f_na_pair;
    /// Neutral-atom pair raw column-major virial (Ha/Bohr^3).
    std::array<double, 9> raw_stress_na_pair = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    /// Rigid-grid \f$V^{\text{free}}\f$ and \f$\rho^{\text{free}}\f$ motion forces (Ha/Bohr).
    std::vector<std::array<double, 3>> f_free_fields;
    /// Rigid-grid free-field raw column-major virial (Ha/Bohr^3).
    std::array<double, 9> raw_stress_free_fields = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    /// Multipole Hartree + periodic Ewald geometry forces (Ha/Bohr).
    std::vector<std::array<double, 3>> f_hartree_geom;
    /// Multipole Hartree + periodic Ewald raw column-major virial (Ha/Bohr^3).
    std::array<double, 9> raw_stress_hartree_geom = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    /// Becke/SSF partition-weight forces (Ha/Bohr).
    std::vector<std::array<double, 3>> f_ssf_weight;
    /// Becke/SSF partition-weight raw column-major virial (Ha/Bohr^3).
    std::array<double, 9> raw_stress_ssf_weight = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    /// Optional dispersion forces (Ha/Bohr).
    std::vector<std::array<double, 3>> f_disp;
    /// Optional dispersion raw column-major virial (Ha/Bohr^3).
    std::array<double, 9> raw_stress_disp = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    /// Wall time of the stages in seconds: two-centre Pulay terms, grid density and XC
    /// derivatives, multipole Hartree forces (evaluate_with_forces), orbital-grid forces,
    /// partition weights and dispersion.
    std::array<double, 5> stage_s = {0.0, 0.0, 0.0, 0.0, 0.0};
    /// Of the Hartree-force stage: point loops with forces, rigid-grid free-field forces (s).
    std::array<double, 2> hartree_stage_s = {0.0, 0.0};
};

/**
 * @brief Optional fixed-geometry reusable caches passed from \c SCFDriver to force/stress assembly.
 *
 * @par Theory
 * Allows \c compute_variational_forces_and_stress() to reuse invariant per-geometry quantities
 * already evaluated during SCF initialization (two-center pair derivatives, free-atom grid fields,
 * multipole Hartree engine, and batch orbital/CSR edge caches) without altering numerical outputs.
 *
 * @par Algorithm
 * Holds non-owning pointers to validated precomputed structures; any null pointer falls back
 * transparently to on-demand local evaluation.
 *
 * @par Invariants
 * - All non-null pointers must remain valid for the duration of
 *   \c compute_variational_forces_and_stress() and match the active geometry, basis, and grid.
 *
 * @par SIESTA/AE Mapping
 * Eliminates duplicate setup and radial evaluation passes between SCF and post-SCF gradients.
 */
struct ForceStressReuseCache {
    /// Precomputed two-center overlap, kinetic, and Cartesian derivative CSR arrays.
    const integrals::TwoCenterDerivativeResult* tc_der = nullptr;
    /// Constructed multipole Hartree engine holding free-atom radial antiderivatives.
    const hartree::MultipoleHartreeEngine* hartree_engine = nullptr;
    /// Precomputed static free-atom superposition fields (\c rho_free_grid, \c v_free_grid).
    const hartree::MultipoleHartreeResult* free_atom_cache = nullptr;
    /// Precomputed Becke grid CSR edge and cached orbital context.
    const grid::GridEvalContext* grid_ctx = nullptr;
    /// Optional irreducible-atom multipole symmetry map (`nullptr` solves all atoms).
    const hartree::MultipoleSymmetryMap* multipole_sym = nullptr;
};

/**
 * @brief Compute exact variational analytical forces and virial stress at fixed \p dm_sparse / \p
 * edm_sparse.
 *
 * @par Theory
 * Differentiates the total all-electron Kohn-Sham free energy evaluated on the multi-center
 * Becke/SSF grid with respect to atomic positions and affine cell strain under rigid-atom
 * shell offsets \f$\mathbf{r}_p = \mathbf{R}_I + \mathbf{u}_p\f$.
 *
 * @par Algorithm
 * Evaluates two-center Pulay terms, grid density & XC, Hartree/Ewald geometry + exact multipole
 * transpose adjoints, orbital-on-grid gradient/Hessian Pulay contractions, SSF Voronoi weight
 * derivatives, and optional dispersion terms.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param species Validated \c core::SpeciesData list.
 * @param basis Validated \c core::BasisData.
 * @param pattern Validated CSR \c core::SparsePattern.
 * @param grid Multi-center \c grid::BeckeGrid.
 * @param config Validated \c core::SCFConfig.
 * @param dm_sparse Converged sparse density matrix (`nspin * pattern.nnz`).
 * @param edm_sparse Converged sparse energy-density matrix (`nspin * pattern.nnz`).
 * @param dispersion Optional dispersion evaluator (required when \c config.dispersion != None).
 * @param reuse Optional fixed-geometry caches from \c SCFDriver eliminating duplicate setup work.
 * @return Populated \c ForceStressResult with total and component-wise forces/stresses.
 *
 * @par Invariants
 * - Throws \c std::invalid_argument on dimension/mode mismatches or missing dispersion backend.
 *
 * @par SIESTA/AE Mapping
 * Replaces post-SCF \c post_scf_work / \c forces stress assembly.
 */
[[nodiscard]] ForceStressResult compute_variational_forces_and_stress(
    const core::Structure& structure, const std::vector<core::SpeciesData>& species,
    const core::BasisData& basis, const core::SparsePattern& pattern, const grid::BeckeGrid& grid,
    const core::SCFConfig& config, const std::vector<double>& dm_sparse,
    const std::vector<double>& edm_sparse, const core::IDispersionModel* dispersion = nullptr,
    const ForceStressReuseCache* reuse = nullptr);

/**
 * @brief Post-SCF \c DM_out observable, force, and stress evaluator satisfying \c
 * core::ObservableEvaluator.
 *
 * @par Theory
 * Enforces the explicit \c DM_out provenance contract (D-007) by combining post-SCF energy and
 * population observables with exact variational analytical forces and symmetrized virial stress.
 *
 * @par Algorithm
 * Binds converged SCF matrices and grids safely by value/const-pointer and delegates force/stress
 * computation to \c compute_variational_forces_and_stress().
 *
 * @par Invariants
 * - \c evaluate_post_scf() returns a validated \c core::Observables with \c dm_out_recomputed ==
 *   true.
 *
 * @par SIESTA/AE Mapping
 * Concrete C++20 implementation of \c core::IObservableEvaluator and \c jsiesta.observables.
 */
class VariationalObservableEvaluator final : public core::IObservableEvaluator {
public:
    /**
     * @brief Construct evaluator bound to converged SCF matrices and grid descriptors.
     *
     * @par Theory
     * Captures explicit immutable snapshots of converged \f$(D_{\text{out}}, E_{\text{out}})\f$
     * and basis/grid data without global state.
     *
     * @par Algorithm
     * Moves input vectors into member storage.
     *
     * @param species Validated species radial definitions.
     * @param basis Unit-cell basis metadata.
     * @param pattern CSR sparsity pattern.
     * @param grid Multi-center Becke/SSF grid.
     * @param dm_sparse Converged \f$D_{\text{out}}\f$.
     * @param edm_sparse Converged \f$E_{\text{out}}\f$.
     * @param base_observables Post-SCF energy/population bundle (with \c dm_out_recomputed ==
     *        true).
     * @param dispersion Optional dispersion evaluator pointer (must outlive evaluator if non-null).
     *
     * @par Invariants
     * - Stateless during \c evaluate_post_scf().
     *
     * @par SIESTA/AE Mapping
     * Replaces implicit SIESTA post-SCF state handoff to \c forces.
     */
    VariationalObservableEvaluator(std::vector<core::SpeciesData> species, core::BasisData basis,
                                   core::SparsePattern pattern, grid::BeckeGrid grid,
                                   std::vector<double> dm_sparse, std::vector<double> edm_sparse,
                                   core::Observables base_observables,
                                   const core::IDispersionModel* dispersion = nullptr);

    /// Compute variational forces and stress and return validated \c core::Observables.
    [[nodiscard]] core::Observables evaluate_post_scf(const core::Structure& structure,
                                                      const core::SCFConfig& config,
                                                      const core::SCFState& state) const override;

private:
    std::vector<core::SpeciesData> species_;
    core::BasisData basis_;
    core::SparsePattern pattern_;
    grid::BeckeGrid grid_;
    std::vector<double> dm_sparse_;
    std::vector<double> edm_sparse_;
    core::Observables base_observables_;
    const core::IDispersionModel* dispersion_;
};

static_assert(core::ObservableEvaluator<VariationalObservableEvaluator>);

} // namespace siesta_kokkos::observables
