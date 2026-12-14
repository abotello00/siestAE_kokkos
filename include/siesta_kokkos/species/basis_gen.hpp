/**
 * @file basis_gen.hpp
 * @brief Confined all-electron Numerical Atomic Orbital (NAO) generator and basis builder (D-001).
 *
 * @par Theory
 * Generates strictly localized all-electron NAOs \f$\phi_{nl\zeta m}(\mathbf{r}) =
 * R_{nl\zeta}(r) Y_{lm}(\hat{\mathbf{r}})\f$ (vanishing identically for \f$r \ge r_c\f$):
 * - Core orbitals confined by natural asymptotic decay threshold.
 * - Valence \f$1\zeta\f$ orbitals confined by energy shift \f$\Delta E_{\text{shift}}\f$ and
 *   Junquera soft confinement \f$V_{\text{conf}}(r; r_i, r_c, V_0)\f$.
 * - Multiple-\f$\zeta\f$ (\f$2\zeta, 3\zeta\f$) split-valence shells via SIESTA \c fit_parabola.
 * - Polarization (\c P) shells via SIESTA perturbative electric-field linear response on \f$l+1\f$.
 * - Free-atom neutral density \f$\rho_I^{\text{free}}(r)\f$, screened potential
 *   \f$V_I^{\text{free}}(r) = -Z_I/r + V_H[\rho_I^{\text{free}}](r)\f$, and exact one-centre
 *   self-energy constant \f$C_I^{\text{AE}}\f$.
 *
 * @par Algorithm
 * Calls \c solve_all_electron_atom(), determines confinement radii by bisection, builds
 * split-valence and polarization shells, normalizes \f$\int_0^{r_c} r^2 R^2 dr = 1\f$, and stores
 * all radial tables in SIESTA's reduced \f$R(r)/r^l\f$ cubic-spline representation.
 *
 * @par Invariants
 * - Generated \c SpeciesData and \c BasisData pass \c validate().
 * - All orbitals vanish strictly for \f$r \ge r_c\f$ and satisfy \f$\int r^2 R^2 dr = 1\f$.
 * - Neutral-atom potential \f$V_I^{\text{free}}(r)\f$ vanishes outside \f$r_{c,\max}\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jax_siesta.species.pao_generator and SIESTA \c atom.F (\c SPLIT, \c POLgen).
 */

#pragma once

#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace siesta_kokkos::species {

/// Standard NAO basis tier presets matching SIESTA conventions.
enum class BasisTier : std::uint8_t {
    SZ = 0,  ///< Single-zeta minimal valence (+ core).
    DZ = 1,  ///< Double-zeta split-valence (+ core).
    DZP = 2, ///< Double-zeta + polarization (+ core, production default).
    TZP = 3  ///< Triple-zeta + polarization (+ core).
};

/**
 * @brief Configurable parameters controlling confined all-electron NAO generation.
 *
 * @par Theory
 * Encapsulates confinement energy shift, split-norm thresholds, Junquera soft-confinement
 * potential parameters, and basis tier.
 *
 * @par Algorithm
 * Immutable configuration struct passed to \c AllElectronSpeciesGenerator.
 *
 * @par Invariants
 * - \c energy_shift_ha, \c energy_shift_tm_ha, \c energy_shift_heavy_ha > 0; \c split_norm in
 * \f$(0, 1)\f$.
 *
 * @par SIESTA/AE Mapping
 * Mirrors SIESTA \c PAO.BasisSize, \c PAO.EnergyShift, \c PAO.SplitNorm, and \c PAO.SoftDefault.
 */
struct BasisGenOptions {
    /// Basis cardinality tier (\c DZP default).
    BasisTier tier = BasisTier::DZP;
    /// Confinement energy shift \f$\Delta E_{\text{shift}}\f$ in Hartree for main-group species
    /// (default 0.02 eV = 7.35e-4 Ha; D-021: best ACWF equations of state for C, Na, Mg, Ge).
    double energy_shift_ha = 0.02 / 27.211386245988;
    /// Confinement energy shift in Hartree for 3d, 4d and 5d transition metals (\f$Z\f$ = 21-30,
    /// 39-48, 72-80; default 5 mHa = 0.136 eV; D-021: best ACWF equations of state for Fe, Cu, Mo,
    /// Ag; D-023: also for W and Pt once the on-site integrals were exact).
    double energy_shift_tm_ha = 0.005;
    /// Confinement energy shift in Hartree for lanthanides (\f$Z\f$ = 57-71; species stop at Z =
    /// 86; default 0.05 eV = 1.84e-3 Ha, untested; the 5d metals used it until D-023).
    double energy_shift_heavy_ha = 0.05 / 27.211386245988;
    /// Split-valence norm fraction for 2Z (default 0.15).
    double split_norm_2z = 0.15;
    /// Split-valence norm fraction for 3Z (default 0.05).
    double split_norm_3z = 0.05;
    /// Soft confinement prefactor \f$V_0\f$ in Hartree (default 20.0 Ha).
    double soft_v0_ha = 20.0;
    /// Soft confinement onset ratio \f$r_i / r_c\f$ (default 0.90).
    double soft_ri_ratio = 0.90;
    /// Onset \f$r / r_c\f$ of the smooth cutoff taper applied to every radial function, in
    /// \f$(0.5, 1]\f$ (default 0.80; 1 disables it). R-A3: it starts inside the soft confinement
    /// and shrinks the functions; 0.95 lowers the DZP energy (Cu -25 mHa, Si -2.8 mHa per cell) and
    /// shifts the pressure (Cu -9.3, Al -3.2, Si -0.6 GPa), all from the valence functions. The
    /// D-021 energy shifts were fitted with 0.80.
    double taper_onset_ratio = 0.80;
    /// Freeze all core shells (\c SpeciesData::frozen_core). The basis itself is unchanged: the
    /// eigensolver keeps the core span occupied and solves the valence states orthogonal to it.
    bool frozen_core = false;
    /// Confined-spectrum basis (A8): number of valence radial functions for l = 0, 1, 2, ... (the
    /// occupied valence shells count). Empty (default): split-norm basis of \c tier. When set,
    /// \c tier, the split norms and the energy shifts of the individual shells are not used.
    std::vector<int> spectrum_per_l{};
    /// Confined-spectrum tier (\c spectrum_tier_counts per species; 0: off). Ignored when
    /// \c spectrum_per_l is set.
    int spectrum_tier = 0;
    /// Confinement radius in Bohr of all confined-spectrum functions (<= 0: the radius at which the
    /// outermost valence shell rises by \c spectrum_shift_ha).
    double spectrum_rc_bohr = 0.0;
    /// Energy shift in Hartree that sets the default confined-spectrum radius (default 0.2 eV:
    /// Al 7.8, Si 6.7, Cu 6.9, W 7.0 Bohr).
    double spectrum_shift_ha = 0.2 / 27.211386245988;
    /// Radial functions per semicore shell (the s and p shells of principal number n_max - 1, e.g.
    /// Ag 4s4p, Au 5s5p; default 1, the core function alone). 2 or 3 add split-norm zetas of the
    /// core function (split norms \c split_norm_2z, \c split_norm_3z) so the semicore can relax
    /// in the solid (OPEN_ISSUES A4); they are variational, also with a frozen core.
    int semicore_zeta = 1;
    /// ZORA-SOC: add the j = l - 1/2 radial function of every core shell with l >= 1 (default on;
    /// off reproduces the bases before the spin-orbit superposition fix).
    bool soc_core_j_half = true;
};

/**
 * @brief Radial functions per angular momentum of the confined-spectrum tier \c tier (A8).
 *
 * @par Theory
 * The eigenstates of one radial Hamiltonian in a confining sphere form a complete set inside the
 * sphere for each \f$l\f$. Taking the lowest \f$N_l\f$ of them for \f$l \le l_{\max}\f$ gives a
 * basis that converges systematically as \f$N_l\f$ and \f$l_{\max}\f$ grow (the primitive orbitals
 * of OpenMX). Tier \f$k\f$ adds one radial function per occupied channel and one polarisation
 * channel per step.
 *
 * @par Algorithm
 * With \f$L\f$ the largest valence \f$l\f$ and \f$n_l\f$ the number of valence shells of \f$l\f$:
 * \f$N_l = n_l + k\f$ for \f$l \le L\f$, \f$N_{L+j} = k + 1 - j\f$ for \f$j \ge 1\f$, up to \f$l =
 * 4\f$. Tier 1 is DZP-sized; Al: s2p2d1 (1), s3p3d2f1 (2), s4p4d3f2g1 (3).
 *
 * @param atomic_number Nuclear charge \f$Z \in [1, 86]\f$.
 * @param tier Tier \f$k \ge 1\f$.
 * @return \f$N_l\f$ for \f$l = 0, 1, \ldots\f$.
 *
 * @par Invariants
 * - \f$N_l \ge n_l\f$ for every valence channel.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c PAO.BasisSize by a convergeable sequence; cf. OpenMX \c Al7.0-s3p3d2.
 */
[[nodiscard]] std::vector<int> spectrum_tier_counts(int atomic_number, int tier);

/**
 * @brief Confinement energy shift used for a species of atomic number \c z.
 *
 * @par Theory
 * The best confinement depends on the element class: one energy shift is not equally good for
 * diffuse main-group valence shells and compact d shells. The class values were chosen from the
 * ACWF all-electron equations of state of 15 crystals (D-021, re-measured with exact on-site
 * integrals in D-023); they are a practical default for the DZP/TZP bases, not a convergence
 * parameter (use the confined-spectrum tiers for that).
 *
 * @par Algorithm
 * Returns \c options.energy_shift_tm_ha for \f$Z\f$ in 21-30, 39-48 or 72-80,
 * \c options.energy_shift_heavy_ha for 57-71 or 89-103, otherwise \c options.energy_shift_ha.
 *
 * @param z Atomic number.
 * @param options Basis generation options.
 * @return Energy shift in Hartree.
 *
 * @par Invariants
 * - Equals \c options.energy_shift_ha for every main-group element.
 *
 * @par SIESTA/AE Mapping
 * SIESTA's \c PAO.EnergyShift, with an element-class default instead of one global value.
 */
[[nodiscard]] double energy_shift_for_species(int z, const BasisGenOptions& options) noexcept;

/**
 * @brief Freeze the innermost core shells of a species holding \p n_core_electrons electrons.
 *
 * @par Theory
 * A pseudopotential replaces the \f$Z - Z_{\text{val}}\f$ core electrons; the matching
 * all-electron frozen-core calculation freezes exactly those shells and keeps the others (semicore
 * shells such as W 5s5p in PseudoDojo) variational, so the two differ only by the pseudisation.
 *
 * @par Algorithm
 * Orders \c core_orbitals by \f$(n, l)\f$ (the convention of pseudopotential cores: W 4f is in
 * the PseudoDojo core although it lies above 5s5p in energy) and marks shells from the innermost
 * in \c core_shell_frozen until \p n_core_electrons are reached; sets \c frozen_core (false for
 * 0).
 *
 * @par Invariants
 * - Throws if the count does not end at a closed core shell or exceeds the core.
 *
 * @par SIESTA/AE Mapping
 * \p n_core_electrons = \f$Z\f$ minus the pseudopotential valence charge (\c z_valence in PSML).
 */
void select_frozen_core_electrons(core::SpeciesData& species, int n_core_electrons);

/**
 * @brief Clean-room confined all-electron NAO generator implementing \c ISpeciesAndBasis.
 *
 * @par Theory
 * Constructs all-electron core, confined valence, split-valence, and polarization NAOs plus
 * neutral-atom screening fields directly from atomic number \f$Z\f$ and \c SCFConfig.
 *
 * @par Algorithm
 * Runs \c solve_all_electron_atom(), confines valence shells to \c energy_shift_ha, constructs
 * split-zeta parabolic differences and perturbative polarization shells, and builds \c BasisData.
 *
 * @par Invariants
 * - Satisfies \c core::SpeciesAndBasis concept at compile time.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jax_siesta.species.pao_generator and \c basis_specs.f.
 */
class AllElectronSpeciesGenerator final : public core::ISpeciesAndBasis {
public:
    /**
     * @brief Construct generator with basis options.
     *
     * @par Theory
     * Stores basis tier, energy shift, and split-norm parameters.
     *
     * @par Algorithm
     * Value-initializing constructor.
     *
     * @param options Basis generation options.
     *
     * @par Invariants
     * - Stateless across calls.
     *
     * @par SIESTA/AE Mapping
     * Equivalent to SIESTA \c PAO.* FDF options.
     */
    explicit AllElectronSpeciesGenerator(BasisGenOptions options = {});

    /**
     * @brief Generate confined all-electron \c SpeciesData for element \p symbol (\p
     * atomic_number).
     *
     * @par Theory
     * Solves the spherical AE/ZORA atom, confines valence orbitals, builds split-valence and
     * polarization shells, and computes \f$\rho^{\text{free}}, V^{\text{free}}, C_I^{\text{AE}}\f$.
     *
     * @par Algorithm
     * Converts radial functions to reduced \f$R(r)/r^l\f$ spline tables via \c
     * build_log_cubic_spline().
     *
     * @param symbol Species label (e.g., "Si").
     * @param atomic_number Nuclear charge \f$Z \in [1, 86]\f$.
     * @param config Active \c SCFConfig (determines XC and relativistic mode).
     * @return Validated \c core::SpeciesData.
     *
     * @par Invariants
     * - Every orbital satisfies \f$\int_0^{r_c} r^2 R^2 dr = 1\f$.
     *
     * @par SIESTA/AE Mapping
     * Replaces \c generate_species_from_psml in \c jsiesta.
     */
    [[nodiscard]] core::SpeciesData generate_species(const std::string& symbol, int atomic_number,
                                                     const core::SCFConfig& config) const override;

    /**
     * @brief Generate confined all-electron \c SpeciesData using explicit valence \f$1\zeta\f$
     * cutoff radii.
     *
     * @par Theory
     * Used by the Junquera basis-enthalpy optimizer to evaluate confined NAO trial sets at
     * candidate cutoff radii \f$\{r_{c,k}\}\f$ without re-running energy-shift bisection.
     *
     * @par Algorithm
     * Solves the atomic radial eigenproblem once, solves each valence \f$1\zeta\f$ orbital at
     * the supplied \p valence_rcuts_bohr[k], reconstructs \f$2\zeta/3\zeta/P\f$ shells, and
     * builds neutral-atom densities and potentials.
     *
     * @param symbol Species label (e.g., "Si").
     * @param atomic_number Nuclear charge \f$Z \in [1, 86]\f$.
     * @param config Active \c SCFConfig.
     * @param valence_rcuts_bohr Explicit \f$1\zeta\f$ confinement radii in Bohr for each valence
     *        shell of atom \p atomic_number.
     * @return Validated \c core::SpeciesData.
     *
     * @par Invariants
     * - Throws \c std::invalid_argument if \p valence_rcuts_bohr size does not match the valence
     *   shell count for \p atomic_number.
     *
     * @par SIESTA/AE Mapping
     * Parameterized trial basis builder for SIESTA \c BasisOptimize / Junquera enthalpy search.
     */
    [[nodiscard]] core::SpeciesData
    generate_species_with_rcuts(const std::string& symbol, int atomic_number,
                                const core::SCFConfig& config,
                                const std::vector<double>& valence_rcuts_bohr) const;

    /**
     * @brief Compute default energy-shift \f$1\zeta\f$ valence confinement radii for an element.
     *
     * @par Theory
     * Determines the baseline cutoff radii \f$r_{c,k}\f$ shifted in eigenvalue by
     * \c options_.energy_shift_ha to initialize basis-enthalpy optimization.
     *
     * @par Algorithm
     * Runs \c generate_species() and extracts the \f$\zeta = 1\f$ non-polarization valence radii.
     *
     * @param atomic_number Nuclear charge \f$Z \in [1, 86]\f$.
     * @param config Active \c SCFConfig.
     * @return Vector of baseline \f$1\zeta\f$ cutoff radii in Bohr.
     *
     * @par Invariants
     * - All returned radii are strictly positive.
     *
     * @par SIESTA/AE Mapping
     * Supplies starting simplex coordinates matching \c PAO.EnergyShift.
     */
    [[nodiscard]] std::vector<double> default_valence_rcuts(int atomic_number,
                                                            const core::SCFConfig& config) const;

    /**
     * @brief Assemble unit-cell \c BasisData orbital index tables from \p structure and \p species.
     *
     * @par Theory
     * Expands each radial shell \f$(n, l, \zeta)\f$ into \f$2l + 1\f$ real spherical harmonic
     * basis orbitals \f$m \in [-l, l]\f$ per atom.
     *
     * @par Algorithm
     * Iterates over unit-cell atoms and their species shells, populating host metadata vectors
     * and syncing to Kokkos \c DualView s.
     *
     * @param structure Validated unit-cell \c Structure.
     * @param species Vector of \c SpeciesData indexed by \c structure.species_indices.
     * @return Validated \c core::BasisData.
     *
     * @par Invariants
     * - \c BasisData::validate() passes on return.
     *
     * @par SIESTA/AE Mapping
     * Replaces \c build_basis in \c jsiesta and SIESTA \c initatom.
     */
    [[nodiscard]] core::BasisData
    build_basis(const core::Structure& structure,
                const std::vector<core::SpeciesData>& species) const override;

private:
    BasisGenOptions options_;
};

} // namespace siesta_kokkos::species
