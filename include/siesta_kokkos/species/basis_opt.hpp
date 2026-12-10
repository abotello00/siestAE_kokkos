/**
 * @file basis_opt.hpp
 * @brief Junquera basis-enthalpy optimizer for variationally optimal confined NAOs (D-001).
 *
 * @par Theory
 * Minimizes the fictitious Junquera basis enthalpy (Junquera et al., PRB 64, 235111 (2001))
 * \f[
 * H_{\text{basis}}(\{r_{c,k}\}) = E_{\text{KS}}(\{r_{c,k}\}) + P_{\text{conf}}
 * \sum_{k} m_k \frac{4\pi}{3} r_{c,k}^3
 * \f]
 * over valence \f$1\zeta\f$ confinement radii \f$\{r_{c,k}\}\f$, where \f$m_k\f$ is the atomic
 * multiplicity of species shell \f$k\f$ in the unit cell and \f$P_{\text{conf}} > 0\f$ is the
 * external confinement pressure preventing diffuse basis linear dependencies in condensed phases.
 *
 * @par Algorithm
 * Evaluates full all-electron SCF energies (with Phase 2 crystal/magnetic symmetry enabled and
 * analytical force/stress post-processing disabled for trial evaluations) under derivative-free
 * Nelder-Mead simplex or coordinate Powell optimization with box-constraint projection.
 *
 * @par Invariants
 * - Guarantees \c optimal_enthalpy_ha <= \c initial_enthalpy_ha and bounded cutoffs
 *   \f$r_{c,k} \in [\text{min\_rcut\_bohr}, \text{max\_rcut\_bohr}]\f$.
 *
 * @par SIESTA/AE Mapping
 * Native C++20 counterpart of SIESTA \c Utils/optimizer (\c simplex.f / \c powell.f) and
 * \c jsiesta \c optimize_basis_enthalpy.
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/scf/driver.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"

#include <utility>
#include <vector>

namespace siesta_kokkos::species {

/**
 * @brief Configuration options controlling Junquera basis-enthalpy optimization.
 *
 * @par Theory
 * Parameterizes confinement pressure \f$P_{\text{conf}}\f$, trial cutoff bounds, stopping
 * tolerance, and optimization method (Nelder-Mead simplex or coordinate Powell).
 *
 * @par Algorithm
 * Passed by value to \c optimize_basis_enthalpy().
 *
 * @par Invariants
 * - \c pressure_ha_per_bohr3 >= 0, \c max_evals >= 1, \c 2.5 <= min_rcut_bohr < max_rcut_bohr.
 *
 * @par SIESTA/AE Mapping
 * Mirrors Junquera enthalpy optimization settings in SIESTA/jsiesta.
 */
struct BasisOptConfig {
    /// Confinement pressure \f$P_{\text{conf}}\f$ in Hartree/Bohr^3: default 0.2 GPa, as in
    /// SIESTA and the Python interface (1 Ha/Bohr^3 = 29421.0157 GPa; the old 0.002 was 58.8 GPa).
    double pressure_ha_per_bohr3 = 0.2 / 29421.015697;
    /// Maximum number of SCF basis evaluations.
    int max_evals = 60;
    /// Enthalpy convergence tolerance in Hartree.
    double tol_ha = 1.0e-4;
    /// Lower cutoff bound per valence \f$1\zeta\f$ shell in Bohr.
    double min_rcut_bohr = 3.0;
    /// Upper cutoff bound per valence \f$1\zeta\f$ shell in Bohr.
    double max_rcut_bohr = 12.0;
    /// Initial simplex perturbation step in Bohr.
    double initial_step_bohr = 0.35;
    /// Use coordinate-wise Powell line search instead of Nelder-Mead simplex.
    bool use_powell = false;
    /// Baseline basis tier, split-norm, and soft-confinement parameters.
    BasisGenOptions base_basis_options{};
};

/**
 * @brief Output summary and optimal species tables from basis-enthalpy optimization.
 *
 * @par Theory
 * Records baseline and optimized confinement radii, Kohn-Sham energies, basis enthalpies
 * \f$H_{\text{basis}}\f$, and ready-to-use \c SpeciesData tables.
 *
 * @par Algorithm
 * Returned by \c optimize_basis_enthalpy().
 *
 * @par Invariants
 * - \c optimal_enthalpy_ha <= \c initial_enthalpy_ha.
 * - \c optimal_rcuts.size() == \c initial_rcuts.size().
 *
 * @par SIESTA/AE Mapping
 * Supplies optimized PAO parameters and validated \c SpeciesData.
 */
struct BasisOptResult {
    /// Baseline \f$1\zeta\f$ valence confinement radii in Bohr (one per distinct species valence
    /// shell).
    std::vector<double> initial_rcuts;
    /// Optimal \f$1\zeta\f$ valence confinement radii in Bohr achieving lowest enthalpy.
    std::vector<double> optimal_rcuts;
    /// `[begin, end)` of each species (in \c structure.species_labels order) within
    /// \c initial_rcuts / \c optimal_rcuts; reuse a species' slice as
    /// \c scf::SCFRunOptions::valence_rcuts_bohr (OPEN_ISSUES E4).
    std::vector<std::pair<int, int>> species_param_ranges;
    /// Baseline basis enthalpy \f$E_{\text{KS}} + P_{\text{conf}}\sum V\f$ in Hartree.
    double initial_enthalpy_ha = 0.0;
    /// Optimized basis enthalpy in Hartree.
    double optimal_enthalpy_ha = 0.0;
    /// Baseline Kohn-Sham total energy in Hartree.
    double initial_energy_ha = 0.0;
    /// Optimized Kohn-Sham total energy in Hartree.
    double optimal_energy_ha = 0.0;
    /// Number of candidate basis evaluations performed.
    int n_evals = 0;
    /// Whether optimizer met \c BasisOptConfig::tol_ha before hitting \c max_evals.
    bool converged = false;
    /// Optimal generated \c SpeciesData tables matching \c structure.species_labels.
    std::vector<core::SpeciesData> optimal_species;
};

/**
 * @brief Optimize confined NAO cutoff radii by minimizing the Junquera basis enthalpy.
 *
 * @par Theory
 * Minimizes \f$H_{\text{basis}}(\{r_{c,k}\}) = E_{\text{KS}}(\{r_{c,k}\}) + P_{\text{conf}}
 * \sum_k m_k \frac{4\pi}{3} r_{c,k}^3\f$ over distinct species valence \f$1\zeta\f$ cutoff radii.
 *
 * @par Algorithm
 * Computes baseline cutoffs via \c AllElectronSpeciesGenerator::default_valence_rcuts() and runs
 * bounded Nelder-Mead simplex or Powell coordinate minimization over \c
 * SCFDriver::run_with_species() with symmetry active and forces/stress disabled during trial
 * evaluations.
 *
 * @param structure Validated molecular or crystalline geometry.
 * @param config Validated SCF configuration.
 * @param scf_options Runtime SCF options (k-mesh, convergence tolerance, basis options).
 * @param opt_config Optimization pressure, bounds, and iteration budget.
 * @return Populated \c BasisOptResult with optimal cutoffs and species tables.
 *
 * @par Invariants
 * - Throws \c std::invalid_argument if configuration parameters or cutoff bounds are invalid.
 *
 * @par SIESTA/AE Mapping
 * Automates variational confined NAO generation analogous to SIESTA/jsiesta basis optimization.
 */
[[nodiscard]] BasisOptResult optimize_basis_enthalpy(const core::Structure& structure,
                                                     const core::SCFConfig& config,
                                                     const scf::SCFRunOptions& scf_options = {},
                                                     const BasisOptConfig& opt_config = {});

} // namespace siesta_kokkos::species