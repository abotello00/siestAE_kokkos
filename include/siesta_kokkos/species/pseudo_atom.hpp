/**
 * @file pseudo_atom.hpp
 * @brief Pseudo-atom with Kleinman-Bylander projectors and its PAO basis for SIESTA `.ion.nc`
 *        files (OPEN_ISSUES F4, D-027).
 *
 * @par Theory
 * The free pseudo-atom is solved with the KB Hamiltonian SIESTA uses in the solid, and its
 * confined basis is built with the all-electron recipe (see \c generate_pseudo_basis).
 *
 * @par Algorithm
 * Input tables (local potential, projectors, partial core) on uniform radial grids; output basis,
 * \f$V_{na}\f$ and projector tables interpolated to the \c .ion.nc table grid.
 *
 * @par Invariants
 * - All radial quantities in atomic units (Bohr, Hartree).
 *
 * @par SIESTA/AE Mapping
 * Replaces the basis generation of SIESTA's \c atom.F for \c .ion.nc export.
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"

#include <vector>

namespace siesta_kokkos::species {

/**
 * @brief A radial function on SIESTA's uniform table grid \f$r_i = i\,\delta\f$, \f$i = 0..n-1\f$.
 *
 * @par Theory
 * The form of every radial table in a SIESTA `.ion.nc` file (orbitals, projectors, \f$V_{na}\f$,
 * local potential, core charge).
 *
 * @par Algorithm
 * Plain storage; evaluation by natural cubic spline (\c core::UniformCubicSpline).
 *
 * @par Invariants
 * - \c delta > 0 when \c f is non-empty; \c cutoff = (n - 1) delta.
 *
 * @par SIESTA/AE Mapping
 * SIESTA \c rad_func (\c f, \c delta, \c cutoff).
 */
struct UniformRadialTable {
    /// Grid spacing in Bohr.
    double delta = 0.0;
    /// Last grid point in Bohr.
    double cutoff = 0.0;
    /// Values at \f$r_i = i\,\delta\f$.
    std::vector<double> f;
};

/**
 * @brief One Kleinman-Bylander projector as stored in a SIESTA `.ion.nc` file.
 *
 * @par Theory
 * \f$V_{NL} = \sum_p |\chi_p\rangle E_p \langle\chi_p|\f$ with
 * \f$\chi_p(\mathbf r) = f_p(r)\, r^l\, Y_{lm}(\hat r)\f$.
 *
 * @par Algorithm
 * Plain storage of SIESTA's \c proj, \c pjnl_l, \c pjnl_ekb.
 *
 * @par Invariants
 * - \c l >= 0.
 *
 * @par SIESTA/AE Mapping
 * SIESTA \c pjnl (projector table) and \c pjnl_ekb (Rydberg).
 */
struct KbProjectorTable {
    /// Angular momentum.
    int l = 0;
    /// KB energy \f$E_p\f$ in Rydberg (SIESTA units).
    double ekb_ry = 0.0;
    /// \f$f_p(r) = \chi_p(r)/r^l\f$.
    UniformRadialTable table;
};

/**
 * @brief One valence shell of the pseudo-atom and the basis functions requested for it.
 *
 * @par Theory
 * The occupied shells define the reference pseudo-atom; each shell receives \c nzeta confined
 * radial functions (split norm for zeta > 1) and optionally a perturbative polarisation shell
 * \f$l + 1\f$, as in the all-electron basis (\c AllElectronSpeciesGenerator).
 *
 * @par Algorithm
 * Plain storage.
 *
 * @par Invariants
 * - \c nzeta in [1, 3]; \c population >= 0.
 *
 * @par SIESTA/AE Mapping
 * One line of SIESTA's \c PAO.Basis block.
 */
struct PseudoShellSpec {
    /// Principal quantum number (labels the shell; nodes = shells of the same l below it).
    int n = 0;
    /// Angular momentum.
    int l = 0;
    /// Electrons in the shell in the reference configuration.
    double population = 0.0;
    /// First-zeta confinement radius in Bohr (<= 0: from \c PseudoAtomOptions::energy_shift_ha).
    double rc_bohr = 0.0;
    /// Number of zetas.
    int nzeta = 1;
    /// Add a perturbative polarisation shell l + 1.
    bool polarize = false;
};

/**
 * @brief Numerical and basis-shape options of the pseudo-atom basis.
 *
 * @par Theory
 * Defaults reproduce the all-electron basis of \c BasisGenOptions (soft confinement \f$V_0\f$ =
 * 20 Ha from 0.9 \f$r_c\f$, taper from 0.8 \f$r_c\f$, split norms 0.15 / 0.05), so radii optimised
 * against the all-electron reference transfer unchanged. \c hard_confinement reproduces SIESTA's
 * default PAOs (hard wall, no taper) for validation.
 *
 * @par Algorithm
 * Plain storage.
 *
 * @par Invariants
 * - \c grid_h > 0, \c r0 > 0.
 *
 * @par SIESTA/AE Mapping
 * SIESTA \c PAO.SoftDefault, \c PAO.SplitNorm, \c PAO.EnergyShift.
 */
struct PseudoAtomOptions {
    /// Exchange-correlation functional of the pseudopotential.
    core::XCFunctional xc = core::XCFunctional::GgaPbe;
    /// Soft confinement prefactor in Hartree (all-electron default).
    double soft_v0_ha = 20.0;
    /// Soft confinement onset as a fraction of \f$r_c\f$.
    double soft_ri_ratio = 0.90;
    /// Hard wall at \f$r_c\f$ without taper (SIESTA default PAOs) instead of soft confinement.
    bool hard_confinement = false;
    /// Taper onset as a fraction of \f$r_c\f$ (soft confinement only).
    double taper_onset = 0.80;
    /// Energy shift in Hartree for shells without an explicit radius.
    double energy_shift_ha = 0.005;
    /// Split norm of the second zeta.
    double split_norm_2z = 0.15;
    /// Split norm of the third zeta.
    double split_norm_3z = 0.05;
    /// Step \f$a\f$ of the eigenproblem grid \f$r_i = b(e^{a i} - 1)\f$.
    double grid_h = 0.01;
    /// Scale \f$b\f$ of that grid in Bohr (spacing \f$ab\f$ at the origin).
    double r0 = 0.005;
    /// Box radius of the free pseudo-atom in Bohr.
    double r_max_free = 40.0;
    /// Points of the output tables (SIESTA \c ntbmax).
    int n_table = 500;
    /// SIESTA-style polarisation (> 0): weight the perturbative source \f$r u_l\f$ by
    /// \f$(r + b)^{-3/2}\f$ with this \f$b\f$ (Bohr), as SIESTA's \c polarization routine does
    /// (its Numerov source lacks the \f$(dr/di)^{3/2}\f$ factor of its log grid). 0: the
    /// first-order response \f$(H_{l+1} - \varepsilon)u_p = -r u_l\f$ of the all-electron basis.
    double siesta_pol_b = 0.0;
    /// Confined-spectrum tier (> 0) instead of the per-shell zetas: for each l the lowest
    /// \f$N_l\f$ eigenstates in one sphere, \f$N_l = n_l + k\f$ for \f$l \le L\f$ (\f$n_l\f$
    /// valence shells of the pseudopotential, semicore included), \f$N_{L+j} = k + 1 - j\f$ up to
    /// g, as
    /// \c spectrum_tier_counts of the all-electron tiers (core function plus valence there).
    int spectrum_tier = 0;
    /// Highest l of a \c spectrum_tier basis (4 = g, SIESTA's limit; 3 for SIESTA builds whose
    /// density-matrix symmetrisation stops at f).
    int spectrum_lmax = 4;
    /// Explicit confined-spectrum counts per l (overrides \c spectrum_tier).
    std::vector<int> spectrum_per_l;
    /// Radius of the confined-spectrum sphere in Bohr (<= 0: where the outermost shell rises by
    /// \c spectrum_shift_ha, clamped to [2.5, 14], as the all-electron tiers).
    double spectrum_rc_bohr = 0.0;
    /// Energy shift in Hartree that sets the default confined-spectrum radius (0.2 eV).
    double spectrum_shift_ha = 0.2 / 27.211386245988;
};

/**
 * @brief Pseudopotential of one species, as read from a SIESTA `.ion.nc` file, plus the basis
 *        request.
 *
 * @par Theory
 * Local part from \f$r V_{loc}(r) + 2 Z_{val}\f$ (Rydberg, SIESTA's \c reduced_vlocal), KB
 * projectors, partial core density for non-linear core correction, and the valence shells.
 *
 * @par Algorithm
 * Plain storage.
 *
 * @par Invariants
 * - \c z_valence equals the sum of the shell populations.
 *
 * @par SIESTA/AE Mapping
 * SIESTA's species data from \c atom.F (\c red_vlocal, \c pjnl, \c core).
 */
struct PseudoAtomInput {
    /// Valence charge \f$Z_{val}\f$.
    double z_valence = 0.0;
    /// \f$r V_{loc}(r) + 2 Z_{val}\f$ in Rydberg; beyond its cutoff \f$V_{loc} = -2 Z_{val}/r\f$.
    UniformRadialTable reduced_vlocal_ry;
    /// KB projectors.
    std::vector<KbProjectorTable> projectors;
    /// Partial core density \f$\rho_c(r)\f$ (electrons/Bohr^3); empty without core correction.
    UniformRadialTable core_density;
    /// Valence shells and basis request.
    std::vector<PseudoShellSpec> shells;
    /// Options.
    PseudoAtomOptions options;
};

/**
 * @brief One radial basis function in SIESTA's table form.
 *
 * @par Theory
 * \f$\phi(\mathbf r) = f(r)\, r^l\, Y_{lm}(\hat r)\f$, \f$\int (f r^l)^2 r^2 dr = 1\f$.
 *
 * @par Algorithm
 * Plain storage.
 *
 * @par Invariants
 * - \c f.size() == \c n_table, \c f.back() == 0, \c delta = rc/(n_table - 1).
 *
 * @par SIESTA/AE Mapping
 * SIESTA \c orbnl (\c orb, \c orbnl_n/l/z/ispol/pop, \c cutoff, \c delta).
 */
struct PseudoBasisOrbital {
    /// Principal quantum number of the shell.
    int n = 0;
    /// Angular momentum.
    int l = 0;
    /// Zeta index (1-based).
    int zeta = 1;
    /// Polarisation function.
    bool polarization = false;
    /// Electrons assigned (first zeta of occupied shells), SIESTA \c orbnl_pop.
    double population = 0.0;
    /// Eigenvalue of the confined first zeta in Hartree (0 for other zetas).
    double eigenvalue_ha = 0.0;
    /// Table of \f$f(r)\f$ up to the cutoff.
    UniformRadialTable table;
};

/**
 * @brief Result of \c generate_pseudo_basis.
 *
 * @par Theory
 * The basis functions, the neutral-atom potential \f$V_{na} = V_{loc} + V_H[\rho_{PAO}]\f$ and
 * diagnostics of the free pseudo-atom.
 *
 * @par Algorithm
 * Plain storage.
 *
 * @par Invariants
 * - \c free_eigenvalues_ha has one entry per input shell.
 *
 * @par SIESTA/AE Mapping
 * SIESTA \c comBasis + \c Vna output.
 */
struct PseudoAtomResult {
    /// Basis functions in SIESTA order (by l, then shell, then zeta; polarisation after).
    std::vector<PseudoBasisOrbital> orbitals;
    /// Neutral-atom potential in Rydberg (SIESTA \c vna).
    UniformRadialTable vna_ry;
    /// Free pseudo-atom eigenvalues in Hartree, per input shell.
    std::vector<double> free_eigenvalues_ha;
    /// First-zeta radii in Bohr, per input shell.
    std::vector<double> rc_bohr;
    /// Valence charge of the first-zeta orbitals before renormalisation to \f$Z_{val}\f$.
    double basis_charge = 0.0;
    /// Self-consistency iterations of the free pseudo-atom.
    int scf_iterations = 0;
};

/**
 * @brief Solve the free pseudo-atom with KB projectors and generate its confined PAO basis.
 *
 * @par Theory
 * Radial Kohn-Sham equation \f$[-\tfrac12 d^2/dr^2 + l(l+1)/2r^2 + V_{loc} + V_H + V_{xc}]u +
 * \sum_p \beta_p E_p\langle\beta_p|u\rangle = \varepsilon u\f$ with \f$\beta_p = f_p r^{l+1}\f$,
 * \f$V_{xc}\f$ of valence plus partial core. This is the Hamiltonian SIESTA uses in the solid
 * (its own PAOs use the semilocal potentials instead). The basis follows the all-electron recipe:
 * confined eigenstates (soft confinement, taper), split-norm zetas, perturbative polarisation
 * \f$(H_{l+1} + V_c - \varepsilon)u_p = -r u\f$. \f$V_{na}\f$ is SIESTA's: \f$V_{loc}\f$ plus the
 * Hartree potential of the first-zeta density, scaled to \f$Z_{val}\f$.
 *
 * @par Algorithm
 * On \f$r_i = b(e^{ai} - 1)\f$ (starts at \f$r = 0\f$, \f$w = dr/di\f$), \f$u = w^{1/2} y\f$
 * turns each channel into a symmetric generalised eigenproblem \f$A y = \varepsilon B y\f$,
 * \f$B = 2w^2\f$: 5-point second derivative (parity ghost at the origin, odd reflection at the
 * wall) plus the projectors as rank-one terms \f$2E_p (w^{3/2}\beta_p)(w^{3/2}\beta_p)^T\f$.
 * LAPACK \c dsyevr gives starting states, refined by Rayleigh-quotient inverse iteration on
 * \f$A - \sigma B\f$ (banded LU plus Woodbury). The free atom is iterated to self-consistency
 * (DIIS); densities, Hartree and XC potentials, taper and split norm use a fine logarithmic grid.
 * Radii without input come from the energy shift by bisection. Tables are interpolated to
 * \c n_table uniform points.
 *
 * @param input Pseudopotential and basis request.
 * @return Basis tables, \f$V_{na}\f$ and diagnostics.
 *
 * @par Invariants
 * - Throws \c std::invalid_argument for an empty or inconsistent input and
 *   \c std::runtime_error if the free atom does not converge.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c atom.F \c SPLIT / \c POLgen / \c Vna for `.ion.nc` export (OPEN_ISSUES F4).
 */
[[nodiscard]] PseudoAtomResult generate_pseudo_basis(const PseudoAtomInput& input);

} // namespace siesta_kokkos::species
