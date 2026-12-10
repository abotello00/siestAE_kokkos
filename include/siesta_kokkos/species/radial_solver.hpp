/**
 * @file radial_solver.hpp
 * @brief 1D logarithmic-grid spherical all-electron and atomic-ZORA Kohn-Sham solver (D-001).
 *
 * @par Theory
 * Solves the spherical all-electron Kohn-Sham equations on a fine logarithmic radial mesh
 * \f$r_i = r_0 \exp(ih)\f$ (\f$r_0 = 10^{-6}/Z\f$, \f$h = 0.004\f$) with bare nuclear potential
 * \f$-Z/r\f$, spherical Hartree potential \f$V_H[\rho](r)\f$, spherical XC \f$v_{\text{xc}}(r)\f$,
 * and optional Junquera soft confinement \f$V_{\text{conf}}(r; r_i, r_c, V_0)\f$. Supports both
 * non-relativistic mode (\f$w(r) = 1/2\f$) and scalar-relativistic atomic ZORA
 * (\f$w(r) = c^2/(2c^2 - V_{\text{eff}}(r))\f$).
 *
 * @par Algorithm
 * Transforms \f$u(r) = \sqrt{r / w(r)}\,y(x)\f$ (\f$x = \ln(r/r_0)/h\f$) to eliminate first
 * derivatives and integrates outward/inward via 4th-order Numerov shooting with node-counting
 * bracketed perturbation updates to \f$|\delta\varepsilon| < 10^{-12}\text{ Ha}\f$. Spherical
 * Hartree uses 4th-order cumulative quadrature in \f$O(N_{\text{rad}})\f$, and atomic SCF uses
 * Pulay/DIIS mixing.
 *
 * @par Invariants
 * - Non-relativistic total energies match NIST SRD 141 to \f$\le 10^{-6}\text{ Ha}\f$
 * (light/medium) and satisfy the virial theorem \f$|-2T/V - 1| \le 10^{-6}\f$.
 * - Every eigenstate satisfies \f$\int_0^\infty u_{nl}(r)^2\,dr = 1\f$ with exact node count \f$n -
 * l - 1\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces pseudopotential \c atom.F with an all-electron + atomic-ZORA radial solver.
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"

#include <string>
#include <vector>

namespace siesta_kokkos::species {

/**
 * @brief Quantum numbers and occupation for a single spherical atomic shell.
 *
 * @par Theory
 * Represents a bound atomic shell \f$(n, l)\f$ with total occupation \f$f \in [0, 2(2l+1)]\f$
 * and converged radial wavefunction \f$R_{nl}(r) = u_{nl}(r)/r\f$.
 *
 * @par Algorithm
 * Populated by \c solve_all_electron_atom().
 *
 * @par Invariants
 * - \f$n \ge 1\f$, \f$0 \le l < n\f$, and \f$4\pi \int r^2 R_{nl}(r)^2 dr = 1\f$ (spherical norm
 *   \f$\int u_{nl}^2 dr = 1\f$).
 *
 * @par SIESTA/AE Mapping
 * Equivalent to SIESTA \c atom.F shell eigenvalue/wavefunction tables.
 */
struct AtomicShellState {
    /// Principal quantum number \f$n \ge 1\f$.
    int n = 1;
    /// Angular momentum quantum number \f$l \ge 0\f$.
    int l = 0;
    /// Total occupation number across both spins.
    double occ = 0.0;
    /// Spin-up occupation (for spin-polarized atomic SCF).
    double occ_up = 0.0;
    /// Spin-down occupation (for spin-polarized atomic SCF).
    double occ_dn = 0.0;
    /// Whether this shell is classified as a deep core shell.
    bool is_core = false;
    /// Converged Kohn-Sham eigenvalue (or spin-up eigenvalue) in Hartree.
    double eigenvalue_ha = 0.0;
    /// Spin-down eigenvalue in Hartree (equals \c eigenvalue_ha when unpolarized).
    double eigenvalue_dn_ha = 0.0;
    /// Radial wavefunction \f$R_{nl}(r) = u_{nl}(r)/r\f$ on the logarithmic mesh.
    std::vector<double> radial_r;
};

/**
 * @brief Complete converged output of the 1D spherical all-electron atomic solver.
 *
 * @par Theory
 * Contains radial mesh, decomposed total energy (\f$E_{\text{tot}}, E_{\text{kin}},
 * E_{\text{coul}}, E_{\text{enuc}}, E_{\text{xc}}\f$), virial ratio \f$-2T/V\f$, self-consistent
 * density and potential, and all occupied shells.
 *
 * @par Algorithm
 * Produced by \c solve_all_electron_atom() in atomic units (Bohr, Hartree).
 *
 * @par Invariants
 * - \f$E_{\text{tot}} = E_{\text{kin}} + E_{\text{coul}} + E_{\text{enuc}} + E_{\text{xc}}\f$.
 * - \f$4\pi \int r^2 \rho(r)\,dr = Z\f$ (for neutral atom).
 *
 * @par SIESTA/AE Mapping
 * Replaces \c atom.F atomic reference output.
 */
struct RadialAtomResult {
    /// Chemical symbol.
    std::string symbol;
    /// Nuclear charge \f$Z\f$.
    int atomic_number = 1;
    /// Relativistic mode used.
    core::RelativisticMode relativistic_mode = core::RelativisticMode::NonRelativistic;
    /// Logarithmic grid origin \f$r_0\f$ in Bohr.
    double r0 = 1.0e-6;
    /// Logarithmic step \f$h\f$.
    double h = 0.004;
    /// Radial mesh points \f$r_i = r_0 e^{ih}\f$ in Bohr.
    std::vector<double> r;
    /// Total spherical electron density \f$\rho(r)\f$ (such that \f$\int 4\pi r^2 \rho dr =
    /// N_e\f$).
    std::vector<double> rho_total;
    /// Converged effective potential \f$V_{\text{eff}}(r)\f$ (spin-up/averaged) in Hartree.
    std::vector<double> v_eff;
    /// Converged Hartree potential \f$V_H[\rho](r)\f$ in Hartree.
    std::vector<double> v_hartree;
    /// Total atomic energy in Hartree.
    double e_total_ha = 0.0;
    /// Kinetic energy \f$T\f$ in Hartree.
    double e_kin_ha = 0.0;
    /// Classical electron-electron Coulomb energy \f$\frac{1}{2}\int \rho V_H d\mathbf{r}\f$ in
    /// Hartree.
    double e_coul_ha = 0.0;
    /// Electron-nuclear attraction energy \f$-\int Z\rho(r)/r\,d\mathbf{r}\f$ in Hartree.
    double e_enuc_ha = 0.0;
    /// Exchange-correlation energy \f$E_{\text{xc}}\f$ in Hartree.
    double e_xc_ha = 0.0;
    /// Virial ratio \f$-2T / (E_{\text{enuc}} + E_{\text{coul}} + \dots)\f$ (1.0 exact non-rel
    /// LDA).
    double virial_ratio = 1.0;
    /// Whether atomic SCF converged within tolerance.
    bool converged = false;
    /// Converged SCF iterations.
    int scf_iterations = 0;
    /// Converged atomic shells.
    std::vector<AtomicShellState> shells;
};

/**
 * @brief Ground-state shell configuration and core/valence partition of a neutral atom.
 *
 * @par Theory
 * Aufbau occupations with the standard d/f exceptions; core shells are those below the outermost
 * principal shell of the period (s and p of the second outermost shell included, its d shell
 * excluded); the lanthanide 4f (Ce-Lu) is valence. The period's ns shell is always listed, with
 * zero occupation for Pd (OPEN_ISSUES R-P5).
 *
 * @par Algorithm
 * Table lookup; no Kohn-Sham solve (eigenvalues and radial functions are left empty).
 *
 * @param atomic_number Nuclear charge \f$Z \in [1, 86]\f$.
 * @return Shells in Aufbau order with \c n, \c l, occupations and \c is_core set.
 *
 * @par Invariants
 * - The occupations sum to \c atomic_number; equals the shells of \c solve_all_electron_atom().
 *
 * @par SIESTA/AE Mapping
 * The electron configuration SIESTA reads from a pseudopotential header.
 */
[[nodiscard]] std::vector<AtomicShellState> element_shell_configuration(int atomic_number);

/**
 * @brief Solve the spherical all-electron Kohn-Sham equations on a logarithmic radial grid.
 *
 * @par Theory
 * Computes exact self-consistent spherical atomic orbitals, total energy components, and
 * effective potentials for neutral atoms \f$Z = 1 \dots 86\f$ in either non-relativistic or
 * scalar-relativistic atomic ZORA mode.
 *
 * @par Algorithm
 * Builds a logarithmic grid \f$r_i = r_0 e^{ih}\f$ (\f$r_0 = 10^{-6}/Z\f$, \f$h = 0.004\f$,
 * \f$r_{\max} = 50\text{ Bohr}\f$), solves 4th-order Numerov eigenstates with node-bracketed
 * perturbation updates, solves \f$O(N)\f$ 4th-order radial Poisson, and mixes
 * \f$V_{\text{eff}}(r)\f$ with Pulay/DIIS to \f$\Delta E < 10^{-11}\text{ Ha}\f$.
 *
 * @param atomic_number Nuclear charge \f$Z \in [1, 86]\f$.
 * @param xc Exchange-correlation functional (e.g., \c LdaVwn5 for NIST SRD 141, \c GgaPbe).
 * @param rel_mode \c NonRelativistic or \c AtomicZora.
 * @param spin_polarized If true, solves spin-polarized LSD/GGA (matching NIST \c LSD).
 * @param h_step Logarithmic grid spacing \f$h\f$ (default 0.004).
 * @param r_max Maximum radial grid extent in Bohr (default 50.0).
 * @return Converged \c RadialAtomResult in Hartree atomic units.
 *
 * @par Invariants
 * - Throws \c std::invalid_argument if \p atomic_number is outside \f$[1, 86]\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c atom.F atomic Kohn-Sham solver for all-electron atoms.
 */
[[nodiscard]] RadialAtomResult
solve_all_electron_atom(int atomic_number, core::XCFunctional xc = core::XCFunctional::LdaVwn5,
                        core::RelativisticMode rel_mode = core::RelativisticMode::NonRelativistic,
                        bool spin_polarized = false, double h_step = 0.004, double r_max = 50.0);

/**
 * @brief Hartree potential \f$V_H(r)\f$ of a spherical density on a logarithmic grid.
 *
 * @par Theory
 * \f$V_H(r) = Q(r)/r + 4\pi\int_r^\infty \rho(r') r'\, dr'\f$ with \f$Q(r)\f$ the charge inside
 * \f$r\f$.
 *
 * @par Algorithm
 * 4th-order cumulative integrals in \f$x\f$ (\f$r_i = r_0 e^{ih}\f$), as in the all-electron atom.
 *
 * @param r, h Logarithmic grid.
 * @param rho Density \f$\rho(r)\f$ (electrons/Bohr^3).
 * @return \f$V_H\f$ in Hartree.
 *
 * @par Invariants
 * - \f$V_H \to N/r\f$ outside the density.
 *
 * @par SIESTA/AE Mapping
 * SIESTA \c vhrtre.
 */
[[nodiscard]] std::vector<double> radial_hartree_potential(const std::vector<double>& r, double h,
                                                           const std::vector<double>& rho);

/**
 * @brief Spin-unpolarised LDA/GGA exchange-correlation potential of a spherical density.
 *
 * @par Theory
 * \f$v_{xc} = \partial e/\partial\rho - r^{-2} d/dr\,(r^2\, 2\, \partial e/\partial\sigma\,
 * \rho')\f$ for GGA.
 *
 * @par Algorithm
 * Pointwise \c xc::eval_semilocal_xc_point with \f$\rho_\uparrow = \rho_\downarrow = \rho/2\f$;
 * the gradient term by 4th-order differences in \f$x\f$, with the low-density taper of the
 * all-electron atom.
 *
 * @param r, h Logarithmic grid.
 * @param xc LDA (PZ81, PW92, VWN5), PBE or PBEsol; throws otherwise.
 * @param rho Total density (valence plus any partial core).
 * @param exc_density Optional output energy density \f$e_{xc}(r)\f$ (Hartree/Bohr^3).
 * @return \f$v_{xc}(r)\f$ in Hartree.
 *
 * @par Invariants
 * - Grid and density lengths match.
 *
 * @par SIESTA/AE Mapping
 * SIESTA \c atomxc for the pseudo-atom.
 */
[[nodiscard]] std::vector<double> radial_xc_potential(const std::vector<double>& r, double h,
                                                      core::XCFunctional xc,
                                                      const std::vector<double>& rho,
                                                      std::vector<double>* exc_density = nullptr);

/**
 * @brief Solve a single radial eigenstate with optional Junquera soft confinement
 * \f$V_{\text{conf}}\f$.
 *
 * @par Theory
 * Finds the bound radial wavefunction \f$R_{nl}(r) = u_{nl}(r)/r\f$ vanishing for \f$r \ge r_c\f$
 * under effective potential \f$V_{\text{eff}}(r) + V_{\text{conf}}(r; r_i, r_c, V_0)\f$.
 *
 * @par Algorithm
 * Truncates the logarithmic mesh at \f$r_c\f$ and solves via 4th-order Numerov shooting with
 * exact node count \f$n - l - 1\f$.
 *
 * @param r Radial grid points in Bohr.
 * @param h Logarithmic step \f$h\f$.
 * @param v_eff Spherical effective potential in Hartree.
 * @param n Principal quantum number.
 * @param l Angular momentum quantum number.
 * @param rel_mode Relativistic mode (\c NonRelativistic or \c AtomicZora).
 * @param r_cut Strict outer confinement cutoff radius \f$r_c\f$ in Bohr.
 * @param v0_ha Soft confinement prefactor \f$V_0\f$ in Hartree (0 for hard wall).
 * @param ri_bohr Soft confinement onset radius \f$r_i < r_c\f$ in Bohr.
 * @param out_eps Output eigenvalue in Hartree.
 * @param v_zora Optional smooth Coulomb potential \f$-Z/r + V_H\f$ used exclusively in the
 *        Atomic ZORA denominator \f$w(r) = c^2 / (2c^2 - V_{\text{ZORA}}(r))\f$.
 * @return Normalized radial wavefunction \f$R_{nl}(r)\f$ (zero for \f$r \ge r_c\f$).
 *
 * @par Invariants
 * - \f$\int_0^{r_c} r^2 R_{nl}(r)^2\,dr = 1\f$ and \f$R(r \ge r_c) = 0\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c atom.F confined orbital solver with all-electron/ZORA cusp accuracy.
 */
[[nodiscard]] std::vector<double>
solve_confined_orbital(const std::vector<double>& r, double h, const std::vector<double>& v_eff,
                       int n, int l, core::RelativisticMode rel_mode, double r_cut, double v0_ha,
                       double ri_bohr, double* out_eps,
                       const std::vector<double>* v_zora = nullptr);

/**
 * @brief Spin-orbit potential per unit \f$\langle\boldsymbol\sigma\cdot\mathbf L\rangle\f$ of the
 * radial ZORA equation.
 *
 * @par Theory
 * For a spherical potential the ZORA Hamiltonian \f$V + \boldsymbol\sigma\cdot\mathbf p\,A\,
 * \boldsymbol\sigma\cdot\mathbf p\f$ with \f$A = c^2/(2c^2 - V)\f$ contains the spin-orbit term
 * \f$(A'(r)/r)\,\boldsymbol\sigma\cdot\mathbf L\f$, where \f$\boldsymbol\sigma\cdot\mathbf L = l\f$
 * for \f$j = l + 1/2\f$ and \f$-(l+1)\f$ for \f$j = l - 1/2\f$.
 *
 * @par Algorithm
 * Central differences of \f$A\f$ on the logarithmic grid, \f$A' = (dA/dx)/r\f$; returns
 * \f$A'(r)/r\f$.
 *
 * @param r Radial grid in Bohr.
 * @param h Logarithmic step.
 * @param v_coulomb Coulomb potential \f$-Z/r + V_H\f$ entering \f$A\f$ (Hartree).
 * @return \f$A'(r)/r\f$ on the grid (Hartree).
 *
 * @par Invariants
 * - Non-negative for an attractive, monotonically increasing \f$V\f$.
 *
 * @par SIESTA/AE Mapping
 * The radial spin-orbit kernel of SIESTA's relativistic pseudopotentials, here from ZORA directly.
 */
[[nodiscard]] std::vector<double> zora_soc_radial_potential(const std::vector<double>& r, double h,
                                                            const std::vector<double>& v_coulomb);

/**
 * @brief j-resolved eigenvalues of one shell of a free ZORA atom.
 *
 * @par Theory
 * Spin-orbit coupling splits a shell with \f$l > 0\f$ into \f$j = l - 1/2\f$ (\f$2l\f$ states) and
 * \f$j = l + 1/2\f$ (\f$2l + 2\f$ states); the splitting is
 * \f$\varepsilon_{j=l+1/2} - \varepsilon_{j=l-1/2}\f$.
 *
 * @par Algorithm
 * Filled by \c solve_atom_zora_soc_levels.
 *
 * @par Invariants
 * - For \f$l = 0\f$ the three eigenvalues are equal.
 *
 * @par SIESTA/AE Mapping
 * The fully relativistic eigenvalue table of SIESTA's \c atom program.
 */
struct AtomicSocLevel {
    /// Principal quantum number.
    int n = 0;
    /// Orbital angular momentum.
    int l = 0;
    /// Scalar-relativistic eigenvalue in Hartree.
    double eps_scalar_ha = 0.0;
    /// Eigenvalue of \f$j = l - 1/2\f$ in Hartree (equals \c eps_scalar_ha for \f$l = 0\f$).
    double eps_j_minus_ha = 0.0;
    /// Eigenvalue of \f$j = l + 1/2\f$ in Hartree (equals \c eps_scalar_ha for \f$l = 0\f$).
    double eps_j_plus_ha = 0.0;
};

/**
 * @brief Spin-orbit-split levels of a free atom from the j-resolved radial ZORA equation.
 *
 * @par Theory
 * Solves the scalar-relativistic ZORA atom self-consistently, then each shell of its potential
 * separately for \f$j = l \mp 1/2\f$ with the spin-orbit term of \c zora_soc_radial_potential. No
 * basis set is involved, so the splittings are the reference that a ZORA-SOC basis calculation
 * should reproduce (D-018); they agree with NIST fully relativistic LDA (RLDA) to about 1 %.
 *
 * @par Algorithm
 * \c solve_all_electron_atom, then \c solve_confined_orbital in a 40 Bohr box per shell and j.
 *
 * @param atomic_number Nuclear charge \f$Z \in [1, 86]\f$.
 * @param xc Exchange-correlation functional (\c LdaVwn5 to compare with NIST).
 * @return One entry per occupied shell.
 *
 * @par Invariants
 * - \f$\varepsilon_{j=l+1/2} > \varepsilon_{j=l-1/2}\f$ for every \f$l > 0\f$.
 *
 * @par SIESTA/AE Mapping
 * Counterpart of a fully relativistic \c atom run.
 */
[[nodiscard]] std::vector<AtomicSocLevel>
solve_atom_zora_soc_levels(int atomic_number, core::XCFunctional xc = core::XCFunctional::LdaVwn5);

} // namespace siesta_kokkos::species
