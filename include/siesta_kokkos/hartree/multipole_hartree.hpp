/**
 * @file multipole_hartree.hpp
 * @brief Neutral-atom screening, 1D radial multipole Poisson, and periodic Ewald electrostatics
 * (D-003).
 *
 * @par Theory
 * Decomposes total electron density into spherical neutral free-atom densities plus a smooth
 * deformation residual \f$\delta\rho(\mathbf{r}) = \rho(\mathbf{r}) - \sum_I \rho_I^{\text{free}}(
 * |\mathbf{r} - \mathbf{R}_I|)\f$, eliminating bare nuclear \f$-Z_I/r\f$ singularities via
 * short-ranged screened potentials \f$V_I^{\text{free}}(r)\f$ and pair terms
 * \f$U_{IJ}^{\text{NA}}(R)\f$. Residual \f$\delta\rho\f$ is partitioned by SSF weights, projected
 * onto real spherical harmonics (\f$l \le l_{\text{hartree}}\f$), solved in \f$O(N_{\text{rad}})\f$
 * via 1D radial Poisson per \f$(I,l,m)\f$, and summed across periodic lattices via
 * Gaussian-screened multipole Ewald summation.
 *
 * @par Algorithm
 * Precomputes exact radial antiderivatives \f$F_J(u) = \int_u^{r_{c,J}}
 * r\,V_J^{\text{free}}(r)\,dr\f$ to evaluate pairwise neutral-atom overlaps
 * \f$U_{IJ}^{\text{NA}}(R)\f$ via real-space bipolar quadrature, solves 1D multipole Poisson in
 * Mura-Knowles coordinates, and evaluates real + reciprocal Ewald sums with exact
 * \f$\gamma_{\text{reg}}(l+\frac{1}{2}, \eta^2 r^2)\f$ screening.
 *
 * @par Invariants
 * - Exact \f$\eta\f$-invariance of periodic Ewald and multipole \f$\delta V_H\f$ to \f$\le
 *   10^{-11}\f$.
 * - \c MultipoleHartreeEngine satisfies \c core::MultipoleHartree at compile time.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA's uniform-grid FFT Poisson (\c poison.F, \c naefs.F) with all-electron
 * neutral-atom multipole + periodic Ewald electrostatics.
 */

#pragma once

#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/grid/becke_grid.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace siesta_kokkos::hartree {

/**
 * @brief Periodic point-charge Ewald energy, forces, and virial stress bundle.
 *
 * @par Theory
 * Holds total Ewald electrostatic energy \f$E_{\text{Ewald}}\f$, forces \f$\mathbf{F}_I =
 * -\partial E/\partial\mathbf{R}_I\f$, and column-major virial stress
 * \f$\sigma_{\alpha\beta} = \frac{1}{\Omega}\partial E/\partial\epsilon_{\alpha\beta}\f$.
 *
 * @par Algorithm
 * Returned by \c eval_point_ewald().
 *
 * @par Invariants
 * - Forces sum to zero (\f$\sum_I \mathbf{F}_I = \mathbf{0}\f$) and stress tensor is symmetric.
 *
 * @par SIESTA/AE Mapping
 * Used for periodic Madelung verification and long-range multipole Ewald benchmarking.
 */
struct EwaldResult {
    /// Total Ewald electrostatic energy in Hartree.
    double energy_ha = 0.0;
    /// Atomic forces in Hartree/Bohr (length \c n_atoms).
    std::vector<std::array<double, 3>> forces_ha_per_bohr;
    /// Column-major 3x3 virial stress tensor in Hartree/Bohr^3.
    std::array<double, 9> stress_ha_per_bohr3 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

/**
 * @brief Neutral-atom screening, residual multipole Hartree potential, and energy decomposition.
 *
 * @par Theory
 * Holds grid-evaluated free-atom neutral fields \f$(V^{\text{free}}, \rho^{\text{free}})\f$,
 * residual Hartree potential \f$\delta V_H[\delta\rho]\f$, exterior atomic multipoles
 * \f$q_{I,lm}\f$, and decomposed electrostatic energy terms in Hartree.
 *
 * @par Algorithm
 * Returned by \c MultipoleHartreeEngine::evaluate().
 *
 * @par Invariants
 * - \c e_electrostatic_total_ha equals the sum of \c e_na_pair_ha, \c e_one_centre_ha,
 *   \c e_na_delta_rho_ha, and \c e_hartree_delta_ha.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA's \c Vna, \c VH, \c Ena, and \c EH terms with cusp-exact all-electron fields.
 */
struct MultipoleHartreeResult {
    /// Screened neutral-atom potential \f$V^{\text{free}}(\mathbf{r}_p)\f$ on grid (Hartree).
    std::vector<double> v_free_grid;
    /// Own-atom-weighted neutral potential for the atomic ZORA kinetic factor (Hartree, D-020):
    /// \f$V^{Z}(\mathbf{r}_p) = \sum_a V_a^3 / \sum_a V_a^2\f$, which equals the potential of the
    /// nearest nucleus up to \f$O(V_b^2/V_a)\f$, so neighbour tails do not shift core ZORA
    /// energies.
    std::vector<double> v_zora_grid;
    /// \f$S_2(\mathbf{r}_p) = \sum_a V_a^2\f$, used for \f$\partial V^{Z}/\partial V_a\f$ in
    /// forces.
    std::vector<double> zora_s2_grid;
    /// Superposed free-atom reference density \f$\rho^{\text{free}}(\mathbf{r}_p)\f$ on grid.
    std::vector<double> rho_free_grid;
    /// Residual multipole Hartree potential \f$\delta V_H(\mathbf{r}_p)\f$ on grid (Hartree).
    std::vector<double> delta_vh_grid;
    /// Symmetrized functional derivative \f$\frac{1}{2}(\delta V_H + \phi_{\text{adj}})\f$ on
    /// grid (Hartree), populated when requested via \c compute_sym_potential = true.
    std::vector<double> delta_vh_sym_grid;
    /// Neutral-atom pairwise electrostatic overlap energy \f$E_{\text{NA}}^{\text{pair}}\f$ (Ha).
    double e_na_pair_ha = 0.0;
    /// Exact free-atom one-centre self-energy constant \f$\sum_I E_{1c,I}\f$ (Ha).
    double e_one_centre_ha = 0.0;
    /// Neutral-atom cross energy \f$\int
    /// V^{\text{free}}(\mathbf{r})\,\delta\rho(\mathbf{r})d\mathbf{r}\f$ (Ha).
    double e_na_delta_rho_ha = 0.0;
    /// Residual Hartree self-energy \f$\frac{1}{2}\int \delta\rho\,\delta V_H\,d\mathbf{r}\f$ (Ha).
    double e_hartree_delta_ha = 0.0;
    /// Total all-electron electrostatic energy \f$E_{\text{nuc}} + E_{\text{e-nuc}} + E_H[\rho]\f$
    /// (Ha).
    double e_electrostatic_total_ha = 0.0;
    /// Exterior multipole moments \f$q_{I,lm}\f$ indexed by `[atom][(l+1)^2]` up to \f$l_{\max}\f$.
    std::vector<std::vector<double>> q_lm;
    /// Wall time of \c evaluate() stages in seconds: multipole projection and radial Poisson,
    /// grid point loop (real and reciprocal space, with adjoint accumulation), adjoint
    /// back-projection.
    std::array<double, 3> stage_s = {0.0, 0.0, 0.0};
    /// Of the point-loop stage on the device backend: upload, point kernel, reciprocal adjoint
    /// (W_G) kernels, download and accumulation, in seconds (zero on the host backend).
    std::array<double, 4> device_s = {0.0, 0.0, 0.0, 0.0};
};

/**
 * @brief Lightweight symmetry unfolding map for irreducible-atom multipole Poisson solves (Phase
 * 2).
 *
 * @par Theory
 * Allows \c MultipoleHartreeEngine to project \f$\delta\rho_{I,lm}(r)\f$ and solve 1D radial
 * Poisson equations only on symmetry-irreducible atoms \f$I_u\f$, unfolding all equivalent atoms'
 * multipole potentials and spline coefficients via real Wigner-\f$D^l(S)\f$ rotations (and folding
 * reverse-mode spline adjoints back via \f$D^l(S)^T\f$).
 *
 * @par Algorithm
 * Self-contained POD descriptor populated by \c symmetry::NativeSymmetryEngine so \c hartree/
 * remains acyclic wrt \c symmetry/.
 *
 * @par Invariants
 * - \c atom_to_irred_idx.size() == \c atom_from_irred_op.size() == \c n_atoms.
 * - \c wigner_d_mats.size() > \c l_max.
 *
 * @par SIESTA/AE Mapping
 * Phase 2 irreducible-atom multipole unfolding descriptor.
 */
struct MultipoleSymmetryMap {
    /// Total number of unit-cell atoms.
    int n_atoms = 0;
    /// Total number of operations in \c wigner_d_mats.
    int n_ops = 1;
    /// Maximum angular momentum covered by \c wigner_d_mats.
    int l_max = 0;
    /// Irreducible representative atom indices.
    std::vector<int> irred_atoms;
    /// Maps unit-cell atom index to position inside \c irred_atoms.
    std::vector<int> atom_to_irred_idx;
    /// Operation index `s` mapping representative atom onto unit-cell atom (`0` for reps).
    std::vector<int> atom_from_irred_op;
    /// Site-stabilizer operation indices per irreducible atom orbit.
    std::vector<std::vector<int>> irred_site_ops;
    /// Row-major Wigner-\f$D^l(s)\f$ matrices `[l][(s * dim + r) * dim + c]`.
    std::vector<std::vector<double>> wigner_d_mats;
};

/**
 * @brief Whether the Hartree point loops use the device implementation (review T-1).
 *
 * \c Device always; \c Auto only on builds with an accelerator (\c core::kHasDeviceExecution);
 * \c Host never. On CPU builds the device implementation runs on host threads.
 *
 * @param config SCF configuration (\c hartree_backend).
 * @return Whether the device Hartree kernels are selected.
 */
[[nodiscard]] bool hartree_uses_device_kernels(const core::SCFConfig& config);

/// Default number of consecutive G per W_G job of the device Hartree path (review T-7).
inline constexpr int kDefaultDeviceWgGroupWidth = 6;

/// Default device memory budget of the reciprocal-space W_G partial sums (review T-9).
inline constexpr std::size_t kDefaultDeviceWgScratchBytes = std::size_t{256} << 20;

/**
 * @brief Set the device memory budget of the W_G partial sums of the device Hartree path.
 *
 * The G vectors are processed in tiles so that the per-block partials (16 bytes per block and G,
 * 64 with forces) stay within it; the reduction order per G does not depend on the tiling. Zero
 * restores \c kDefaultDeviceWgScratchBytes. Process-wide (tests use small budgets).
 *
 * @param bytes Budget in bytes.
 */
void set_device_wg_scratch_bytes(std::size_t bytes) noexcept;

/// Current W_G scratch budget in bytes (\c set_device_wg_scratch_bytes).
[[nodiscard]] std::size_t device_wg_scratch_bytes() noexcept;

/**
 * @brief Number of consecutive G (same m1, m2) per W_G job of the device Hartree path (T-7).
 *
 * 1 evaluates sin/cos per point and G; 2, 4 or 6 (default, \c kDefaultDeviceWgGroupWidth)
 * evaluate one phase per point and group and advance it by complex multiplication (fewer
 * transcendentals, more registers per job; H100 Si-64 DZP: W_G 3.6x faster at 6 than at 1).
 * Values agree to rounding, not bitwise. Process-wide; the engine reads
 * \c SIESTA_KOKKOS_WG_GROUP_WIDTH (1 gives the per-G reference).
 *
 * @param width 1, 2, 4 or 6; throws \c std::invalid_argument otherwise.
 */
void set_device_wg_group_width(int width);

/// Current W_G group width (\c set_device_wg_group_width).
[[nodiscard]] int device_wg_group_width() noexcept;

/**
 * @brief Compute 3D periodic point-charge Ewald energy, analytical forces, and virial stress.
 *
 * @par Theory
 * Evaluates standard 3D Ewald summation with real-space \f$\operatorname{erfc}(\eta r)/r\f$,
 * reciprocal-space \f$\frac{4\pi}{\Omega}\frac{e^{-G^2/(4\eta^2)}}{G^2}|S(\mathbf{G})|^2\f$,
 * self-energy \f$-\frac{\eta}{\sqrt{\pi}}\sum_I q_I^2\f$, and neutralizing background term. Falls
 * back to direct pairwise Coulomb if \p structure is non-periodic.
 *
 * @par Algorithm
 * Chooses \p eta automatically when \p eta <= 0 and scans reciprocal/real shells up to
 * \f$7.5/\eta\f$ and \f$15\eta\f$ for machine-precision convergence.
 *
 * @param structure Validated \c core::Structure.
 * @param charges Point charges \f$q_I\f$ per atom (length \c structure.n_atoms()).
 * @param eta Ewald splitting parameter in Bohr^-1 (0 selects automatic balanced cutoff).
 * @return \c EwaldResult with energy, forces, and virial stress.
 *
 * @par Invariants
 * - Energy, forces, and stress are invariant wrt \p eta to \f$\le 10^{-12}\f$.
 *
 * @par SIESTA/AE Mapping
 * Reference point Ewald kernel validating periodic Madelung constants and multipole Ewald tails.
 */
[[nodiscard]] EwaldResult eval_point_ewald(const core::Structure& structure,
                                           const std::vector<double>& charges, double eta = 0.0);

/**
 * @brief Solve 1D radial Poisson equation for one radial multipole channel \f$(l, m)\f$ on a
 * Mura-Knowles mesh.
 *
 * @par Theory
 * Computes \f$\delta V_{lm}(r) = \frac{4\pi}{2l+1}[r^{-(l+1)}\int_0^r r'^{l+2}\rho_{lm}(r')dr' +
 * r^l\int_r^\infty r'^{1-l}\rho_{lm}(r')dr']\f$ for orthonormal real spherical harmonics
 * \f$Y_{lm}\f$.
 *
 * @par Algorithm
 * Integrates inner and outer moments in uniform coordinate \f$x \in (0, 1)\f$ via 4th-order cubic
 * spline quadrature.
 *
 * @param r Radial grid points \f$r_i\f$ in Bohr (strictly increasing Mura-Knowles grid).
 * @param alpha Mura-Knowles scale parameter \f$\alpha\f$ in Bohr.
 * @param l Multipole angular momentum \f$l \ge 0\f$.
 * @param rho_lm Radial multipole density \f$\delta\rho_{lm}(r_i)\f$.
 * @param out_q_lm Output asymptotic exterior multipole moment \f$\int_0^\infty
 *        r^{l+2}\rho_{lm}(r)\,dr\f$.
 * @return Radial multipole potential \f$\delta V_{lm}(r_i)\f$ on the same grid points.
 *
 * @par Invariants
 * - Matches exact analytic Gaussian multipole potentials to \f$\le 10^{-8}\f$.
 *
 * @par SIESTA/AE Mapping
 * All-electron radial multipole Poisson solver replacing 3D FFT Hartree grids (D-003).
 */
[[nodiscard]] std::vector<double> solve_radial_multipole_poisson(const std::vector<double>& r,
                                                                 double alpha, int l,
                                                                 const std::vector<double>& rho_lm,
                                                                 double* out_q_lm = nullptr);

/**
 * @brief Evaluate regularized lower incomplete gamma ratio \f$\gamma_{\text{reg}}(l+\frac{1}{2},
 * x) / r^{l+1}\f$ without \f$r=0\f$ singularity.
 *
 * @par Theory
 * Computes \f$\gamma(l + 1/2, \eta^2 r^2) / (\Gamma(l + 1/2)\,r^{l+1})\f$ appearing in periodic
 * multipole Ewald short-range screening potentials for Gaussian multipoles of width \f$\eta\f$.
 *
 * @par Algorithm
 * Evaluates \f$\operatorname{erf}(\eta r)\f$ and steps upward via
 * \f$\gamma_{\text{reg}}(s+1, x) = \gamma_{\text{reg}}(s, x) - x^s e^{-x}/\Gamma(s+1)\f$, with
 * Taylor series for tiny \f$\eta r < 0.15\f$.
 *
 * @param l_max Maximum multipole angular momentum \f$l \ge 0\f$.
 * @param eta Ewald Gaussian screening parameter in Bohr^-1.
 * @param r Radial distance in Bohr (\f$r \ge 0\f$).
 * @param out Output array of length \p l_max + 1 storing \f$\gamma_{\text{reg}}(l+1/2,
 *        \eta^2 r^2) / r^{l+1}\f$.
 *
 * @par Invariants
 * - Smoothly approaches \f$\eta^{2l+1} r^l / \Gamma(l + 3/2)\f$ as \f$r \to 0\f$.
 *
 * @par SIESTA/AE Mapping
 * Enables exact periodic multipole Ewald potential synthesis on Becke grids (D-003).
 */
void eval_gaussian_multipole_gamma(int l_max, double eta, double r, double* out);

/**
 * @brief Evaluate \f$\gamma_{\text{reg}}(l+\frac{1}{2}, \eta^2 r^2) / r^{l+1}\f$ and reduced
 * radial derivative \f$\frac{1}{r}\frac{d}{dr}(\gamma_{\text{reg}} / r^{2l+1})\f$.
 *
 * @par Theory
 * Supplies both the Gaussian multipole radial kernel \f$G_l(r)\f$ and the singularity-free
 * derivative factor \f$h_l'(r)/r = \frac{1}{r}\frac{d}{dr}(G_l(r)/r^l)\f$ needed for exact
 * Cartesian gradients \f$\nabla [h_l(r) C_{lm}(\mathbf{r})]\f$ across all \f$r \ge 0\f$.
 *
 * @par Algorithm
 * Uses explicit Taylor series for \f$\eta r < 0.12\f$ and exact analytical recurrence derivatives
 * for \f$\eta r \ge 0.12\f$.
 *
 * @param l_max Maximum multipole angular momentum \f$l \ge 0\f$.
 * @param eta Ewald Gaussian screening parameter in Bohr^-1.
 * @param r Radial distance in Bohr (\f$r \ge 0\f$).
 * @param gam_out Output array of length \p l_max + 1 receiving \f$G_l(r)\f$.
 * @param d_hl_dr_over_r_out Output array of length \p l_max + 1 receiving \f$h_l'(r)/r\f$.
 *
 * @par Invariants
 * - Smoothly approaches \f$-\frac{2\eta^{2l+3}}{\Gamma(l+1/2)(l+3/2)}\f$ as \f$r \to 0\f$.
 *
 * @par SIESTA/AE Mapping
 * Enables analytical real-space multipole Ewald forces and virial stresses.
 */
void eval_gaussian_multipole_gamma_and_deriv(int l_max, double eta, double r, double* gam_out,
                                             double* d_hl_dr_over_r_out);

/**
 * @brief Analytical electrostatic forces, virial stresses, and discrete Hartree adjoint bundle.
 *
 * @par Theory
 * Couples \c MultipoleHartreeResult with exact fixed-\f$D\f$ nuclear/free-field/multipole-geometry
 * forces \f$-\partial E/\partial\mathbf{R}_K\f$, raw column-major virials \f$\frac{1}{\Omega}
 * \partial E/\partial\epsilon_{\alpha\beta}\f$, and the discrete reverse-mode Hartree transpose
 * potential \f$\Phi^{\text{adj}}\f$ so \f$v_H^{\text{sym}} = \frac{1}{2}(\delta V_H +
 * \Phi^{\text{adj}})\f$.
 *
 * @par Algorithm
 * Returned by \c MultipoleHartreeEngine::evaluate_with_forces().
 *
 * @par Invariants
 * - All force vectors have length \c structure.n_atoms() and sum to zero.
 *
 * @par SIESTA/AE Mapping
 * Supplies exact electrostatic force, strain, and adjoint terms to \c observables/forces_stress.
 */
struct MultipoleHartreeForceData {
    /// Forward multipole Hartree fields, multipoles, and energy breakdown.
    MultipoleHartreeResult eval;
    /// Forces from pairwise neutral-atom overlap \f$E_{\text{NA}}^{\text{pair}}\f$ (Ha/Bohr).
    std::vector<std::array<double, 3>> f_na_pair;
    /// Unsymmetrized column-major virial from \f$E_{\text{NA}}^{\text{pair}}\f$ (Ha/Bohr^3).
    std::array<double, 9> raw_stress_na_pair = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    /// Forces from rigid-grid \f$V^{\text{free}}\f$ and \f$\rho^{\text{free}}\f$ motion (Ha/Bohr).
    std::vector<std::array<double, 3>> f_free_fields;
    /// Unsymmetrized column-major virial from \f$V^{\text{free}}\f$ and \f$\rho^{\text{free}}\f$.
    std::array<double, 9> raw_stress_free_fields = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    /// Forces from residual Hartree multipole and Ewald kernel geometry (Ha/Bohr).
    std::vector<std::array<double, 3>> f_hartree_geom;
    /// Unsymmetrized column-major virial from residual Hartree and Ewald kernel geometry.
    std::array<double, 9> raw_stress_hartree_geom = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    /// Exact discrete transpose potential \f$\Phi^{\text{adj}}(\mathbf{r}_p)\f$ (Hartree).
    std::vector<double> phi_adj_grid;
    /// Wall time in seconds of the rigid-grid free-field force stage (after the adjoint); the
    /// earlier stages are in \c eval.stage_s (projection, point loops with forces, adjoint).
    double free_field_s = 0.0;
};

/**
 * @brief Neutral-atom + multipole Hartree + periodic Ewald electrostatics engine satisfying
 * \c core::MultipoleHartree.
 *
 * @par Theory
 * Evaluates exact neutral-atom pair overlaps \f$U_{IJ}^{\text{NA}}(R)\f$, superposes screened
 * free-atom fields, solves residual multipole Poisson per atom, and synthesizes \f$\delta V_H\f$
 * directly (molecules) or via Gaussian-screened multipole Ewald (periodic crystals).
 *
 * @par Algorithm
 * Precomputes free-atom density Hankel transforms once upon construction and runs multipole
 * projections and grid evaluations in parallel using Kokkos.
 *
 * @par Invariants
 * - Satisfies \c core::MultipoleHartree at compile time.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c poison.F and \c naefs.F.
 */
class MultipoleHartreeEngine final : public core::IMultipoleHartree {
public:
    /**
     * @brief Construct multipole Hartree engine from species free-atom radial tables.
     *
     * @par Theory
     * Precomputes normalized free-atom density Hankel transforms \f$\tilde{n}_I(k)\f$ for exact
     * pairwise neutral-atom overlap evaluation \f$U_{IJ}^{\text{NA}}(R)\f$.
     *
     * @par Algorithm
     * Integrates \f$F_J(u) = \int_u^{r_{c,J}} r\,V_J^{\text{free}}(r)\,dr\f$ on each species'
     * logarithmic radial mesh with 4-point Gauss-Legendre panels for exact real-space bipolar
     * \f$U_{IJ}^{\text{NA}}(R)\f$ pair evaluation.
     *
     * @param species List of validated \c core::SpeciesData.
     *
     * @par Invariants
     * - Throws \c std::invalid_argument if \p species is empty or invalid.
     *
     * @par SIESTA/AE Mapping
     * Precomputes neutral-atom tables analogously to SIESTA \c naefs initialization.
     */
    explicit MultipoleHartreeEngine(std::vector<core::SpeciesData> species);

    /// Return configured multipole angular momentum cutoff \p config.l_hartree.
    [[nodiscard]] int l_max(const core::SCFConfig& config) const override;

    /**
     * @brief Evaluate neutral-atom screening and residual multipole Hartree potential/energies on
     * \p grid.
     *
     * @par Theory
     * Computes \f$V^{\text{free}}, \rho^{\text{free}}, \delta V_H[\rho - \rho^{\text{free}}]\f$
     * and full electrostatic energy breakdown on \p grid.
     *
     * @par Algorithm
     * Solves 1D multipole Poisson on each atom's Mura-Knowles shells for \f$l \le l_{\text{max}}\f$
     * and synthesizes \f$\delta V_H(\mathbf{r}_p)\f$ on all grid points.
     *
     * @param structure Validated unit-cell \c core::Structure.
     * @param grid Multi-center \c grid::BeckeGrid with per-atom shell lookup tables.
     * @param rho_tot Total electron density \f$\rho_\uparrow + \rho_\downarrow\f$ on \p grid.
     * @param config Validated \c core::SCFConfig.
     * @param eta_override Optional Ewald parameter override for periodic cells (0 selects default).
     * @param free_atom_cache Optional precomputed static free-atom Hartree result to reuse
     *        \c v_free_grid, \c rho_free_grid, \c e_na_pair_ha, and \c e_one_centre_ha.
     * @param compute_sym_potential If true, also compute the exact transpose-symmetrized
     *        potential \c delta_vh_sym_grid matching \f$\delta E_H / (w_p\,\delta\rho_p)\f$.
     * @param sym_map Optional irreducible-atom multipole unfolding map (`nullptr` solves all
     * atoms).
     * @return \c MultipoleHartreeResult containing fields, multipoles, and energy breakdown.
     *
     * @par Invariants
     * - Periodic \c delta_vh_grid and \c e_hartree_delta_ha are invariant wrt \p eta_override.
     *
     * @par SIESTA/AE Mapping
     * Replaces per-SCF \c vna / \c vhartree / \c naefs calls.
     */
    [[nodiscard]] MultipoleHartreeResult
    evaluate(const core::Structure& structure, const grid::BeckeGrid& grid,
             const std::vector<double>& rho_tot, const core::SCFConfig& config,
             double eta_override = 0.0, const MultipoleHartreeResult* free_atom_cache = nullptr,
             bool compute_sym_potential = false,
             const MultipoleSymmetryMap* sym_map = nullptr) const;

    /**
     * @brief Evaluate only static neutral free-atom overlap energies and grid fields.
     *
     * @par Theory
     * Computes \f$E_{1\text{c}}\f$, \f$E_{\text{NA}}^{\text{pair}}\f$, \f$\rho^{\text{free}}\f$,
     * and \f$V^{\text{free}}\f$ without solving the residual multipole Poisson or Ewald equations.
     *
     * @par Algorithm
     * Evaluates pairwise neutral-atom interactions and superposes short-ranged free-atom radial
     * tables onto \p grid in parallel, populating a cache passed to \c evaluate() and
     * \c evaluate_with_forces().
     *
     * @param structure Validated unit-cell \c core::Structure.
     * @param grid Multi-center \c grid::BeckeGrid.
     * @return Populated \c MultipoleHartreeResult holding free-atom energies and grid fields.
     *
     * @par Invariants
     * - Output matches the free-atom fields produced by \c evaluate() identically.
     *
     * @par SIESTA/AE Mapping
     * Replaces initial once-per-geometry \c naefs / \c vna table superposition.
     */
    [[nodiscard]] MultipoleHartreeResult
    evaluate_free_atom_fields(const core::Structure& structure, const grid::BeckeGrid& grid) const;

    /**
     * @brief Evaluate Hartree fields together with exact analytical forces, virials, and adjoint.
     *
     * @par Theory
     * Differentiates \f$E_{\text{NA}}^{\text{pair}}\f$, \f$E_{\text{NA}}^{\delta\rho}\f$,
     * \f$E_H[\delta\rho]\f$, and optional atomic ZORA \f$V^{\text{free}}\f$ dependence wrt atomic
     * positions and affine strain while propagating Step 3–4 multipole projection adjoints into
     * \c phi_adj_grid.
     *
     * @par Algorithm
     * Evaluates forward electrostatics, computes exact real/reciprocal Ewald geometry gradients and
     * spline/Poisson transpose adjoints, and accumulates \f$V^{\text{free}}/\rho^{\text{free}}\f$
     * forces cleanly with deterministic chunked reductions.
     *
     * @param structure Validated unit-cell \c core::Structure.
     * @param grid Multi-center \c grid::BeckeGrid.
     * @param rho_tot Total electron density on \p grid.
     * @param config Validated \c core::SCFConfig.
     * @param tau_grad Optional ZORA gradient kinetic density on \p grid (empty if non-ZORA).
     * @param atomic_zora Enable ZORA \f$\partial k_w / \partial V^{\text{free}}\f$ coupling.
     * @param eta_override Optional Ewald parameter override (0 selects automatic).
     * @param free_atom_cache Optional precomputed free-atom result reusing \c rho_free_grid and
     *        \c v_free_grid without recomputing free-atom grid superposition.
     * @param sym_map Optional irreducible-atom multipole unfolding map (`nullptr` solves all
     * atoms).
     * @param free_field_forces Compute \c f_free_fields and \c raw_stress_free_fields (false
     *        leaves them zero, for a later \c add_free_field_forces with a \p tau_grad that
     *        depends on this result, as with spin-orbit).
     * @return \c MultipoleHartreeForceData bundle.
     *
     * @par Invariants
     * - \c f_na_pair, \c f_free_fields, and \c f_hartree_geom match 4th-order finite differences.
     *
     * @par SIESTA/AE Mapping
     * Extends \c naefs / multipole Hartree with full analytical derivatives for forces and stress.
     */
    [[nodiscard]] MultipoleHartreeForceData evaluate_with_forces(
        const core::Structure& structure, const grid::BeckeGrid& grid,
        const std::vector<double>& rho_tot, const core::SCFConfig& config,
        const std::vector<double>& tau_grad = {}, bool atomic_zora = false,
        double eta_override = 0.0, const MultipoleHartreeResult* free_atom_cache = nullptr,
        const MultipoleSymmetryMap* sym_map = nullptr, bool free_field_forces = true) const;

    /**
     * @brief Forces and virial of the rigid free-atom fields (\f$V^{\text{free}}\f$,
     * \f$\rho^{\text{free}}\f$ and, with \p atomic_zora, the ZORA kinetic weight), written to
     * \c f_free_fields, \c raw_stress_free_fields and \c free_field_s of \p hf.
     *
     * The last stage of \c evaluate_with_forces, separate so that spin-orbit, whose ZORA kinetic
     * density comes from an orbital pass that needs \p hf, does not evaluate the Hartree point
     * sums twice (OPEN_ISSUES R-E6).
     *
     * @param structure, grid, rho_tot As passed to \c evaluate_with_forces for \p hf.
     * @param tau_grad ZORA gradient kinetic density on \p grid (empty if non-ZORA).
     * @param atomic_zora Enable the ZORA \f$\partial k_w / \partial V^{\text{free}}\f$ term.
     * @param hf Result of \c evaluate_with_forces on the same structure, grid and density.
     */
    void add_free_field_forces(const core::Structure& structure, const grid::BeckeGrid& grid,
                               const std::vector<double>& rho_tot,
                               const std::vector<double>& tau_grad, bool atomic_zora,
                               MultipoleHartreeForceData& hf) const;

    /**
     * @brief Evaluate pairwise neutral-atom overlap \f$U_{IJ}^{\text{NA}}(R)\f$ and radial
     * derivative \f$dU_{IJ}^{\text{NA}}/dR\f$.
     *
     * @par Theory
     * Computes \f$U_{IJ}^{\text{NA}}(R) = -Z_I V_J^{\text{free}}(R) + \frac{2\pi}{R}\int r_1
     * \rho_I^{\text{free}}(r_1)[F_J(|R-r_1|)-F_J(R+r_1)]\,dr_1\f$ and its exact analytical
     * derivative wrt pair separation \p R.
     *
     * @par Algorithm
     * Evaluates 2/4-point panel Gauss-Legendre bipolar quadrature simultaneously with kernel
     * derivatives \f$F_J'(u)\f$.
     *
     * @param isp Zero-based species index for atom \f$I\f$.
     * @param jsp Zero-based species index for atom \f$J\f$.
     * @param R Pair distance in Bohr.
     * @return Pair `(U_IJ(R), dU_IJ/dR)`.
     *
     * @par Invariants
     * - Derivative matches 4th-order central finite differences to \f$\le 10^{-9}\f$ Ha/Bohr.
     *
     * @par SIESTA/AE Mapping
     * Analytical derivative of SIESTA \c naefs pair interaction.
     */
    [[nodiscard]] std::pair<double, double> eval_na_pair_and_deriv(std::size_t isp, std::size_t jsp,
                                                                   double R) const;

private:
    [[nodiscard]] double eval_f_antideriv(std::size_t jsp, double u, double* dfdu = nullptr) const;
    [[nodiscard]] double eval_u_na_pair(std::size_t isp, std::size_t jsp, double R,
                                        double* du_dr = nullptr) const;

    std::vector<core::SpeciesData> species_;
    std::vector<core::RadialTable> v_free_antideriv_;
    std::vector<double> g_at_r0_;
};

} // namespace siesta_kokkos::hartree
