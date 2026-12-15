/**
 * @file driver.hpp
 * @brief Self-consistent field (SCF) Kohn-Sham driver with mandatory post-SCF \c DM_out pass
 * (D-007).
 *
 * @par Theory
 * Orchestrates the complete all-electron SIESTA-inspired Kohn-Sham SCF cycle in atomic units:
 * 1. Geometry, species/basis, sparsity (\c SparsePattern), and two-center integrals (\f$S,
 *    T_{\text{nonrel}}\f$).
 * 2. Multi-center Becke/SSF grid (\c BeckeGridGenerator), optional atomic ZORA kinetic term
 *    (\f$T^{\text{ZORA}} = T_{\text{nonrel}} + \Delta T^{\text{ZORA}}\f$), and once-per-geometry
 *    Bloch overlap factorization (\c LapackEigenSolver::prepare).
 * 3. Initial guess from superposed neutral free-atom densities \f$\rho_{\text{free}}\f$.
 * 4. Iterative SCF loop with Hamiltonian or density-matrix Krylov mixing (\c KrylovSCFMixer) and
 *    closed-loop adaptive control (\c update_adaptive_state).
 * 5. Mandatory fresh non-mixed post-SCF \c DM_out evaluation computing \c final_post_scf_free_e
 *    distinct from \c last_scf_free_e with \c dm_out_recomputed = true.
 *
 * @par Algorithm
 * Keeps all driver state scoped cleanly inside \c SCFDriver::run() and \c
 * SCFDriver::run_with_species() with zero hidden global variables.
 *
 * @par Invariants
 * - Converged runs satisfy \c observables.dm_out_recomputed == true and \c observables.validate().
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c siesta_forces / \c setup_hamiltonian and mirrors \c jax_siesta.scf.driver.
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/grid/becke_grid.hpp"
#include "siesta_kokkos/scf/eigensolver.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace siesta_kokkos::scf {

/**
 * @brief Detailed per-phase wall-clock breakdown and Kokkos transfer counters for an SCF run.
 *
 * @par Theory
 * Instruments setup, iterative SCF kernels, post-SCF \c DM_out pass, and variational force/stress
 * assembly so performance claims in \c docs/design/known_bottlenecks.md are directly backed by
 * measured wall-clock splits and Kokkos Tools \c HostTransferAuditor counts.
 *
 * @par Algorithm
 * Populated inside \c SCFDriver::run_with_species() using \c std::chrono::steady_clock around each
 * subsystem call and an optional scoped \c core::HostTransferAuditor over the SCF loop.
 *
 * @par Invariants
 * - All duration fields are finite and non-negative in seconds.
 * - \c scf_device_to_host_copies == 0 on converged GPU/CPU cached SCF runs.
 *
 * @par SIESTA/AE Mapping
 * Replaces ad-hoc SIESTA timer summaries (\c timer.F) and \c jsiesta JAX trace profiling.
 */
struct SCFProfileTimings {
    /// Space/magnetic group analysis and projection table construction time in seconds.
    double symmetry_s = 0.0;
    /// CSR neighbor list and two-center \f$S, T\f$ evaluation time in seconds.
    double neighbor_two_center_s = 0.0;
    /// Part of \c neighbor_two_center_s: CSR neighbor pattern construction.
    double neighbor_pattern_s = 0.0;
    /// Part of \c symmetry_s: space group and symmetry-closed pattern.
    double symmetry_group_s = 0.0;
    /// Part of \c symmetry_s: \c NativeSymmetryEngine construction.
    double symmetry_engine_s = 0.0;
    /// Multi-center or irreducible Becke/SSF grid construction time in seconds.
    double becke_grid_s = 0.0;
    /// Fixed-geometry \c GridEvalContext preparation/caching time in seconds.
    double grid_context_s = 0.0;
    /// Free-atom fields, ZORA kinetic correction, ZORA-SOC, and frozen-core setup time in seconds.
    double free_atom_zora_s = 0.0;
    /// Part of \c free_atom_zora_s: free-atom multipole fields on the grid.
    double free_atom_fields_s = 0.0;
    /// Part of \c free_atom_zora_s: grid ZORA kinetic (and SOC) matrices.
    double zora_grid_matrices_s = 0.0;
    /// Part of \c free_atom_zora_s: exact on-site ZORA correction (D-022).
    double zora_onsite_s = 0.0;
    /// Once-per-geometry Bloch overlap factorization time in seconds.
    double eigensolver_prepare_s = 0.0;
    /// Accumulated SCF \c compute_density_on_grid time in seconds.
    double scf_grid_density_s = 0.0;
    /// Accumulated SCF XC evaluation and local potential time in seconds.
    double scf_xc_s = 0.0;
    /// Accumulated SCF multipole Hartree and periodic Ewald time in seconds.
    double scf_hartree_s = 0.0;
    /// Of \c scf_hartree_s: multipole projection and radial Poisson solves.
    double scf_hartree_project_s = 0.0;
    /// Of \c scf_hartree_s: grid point loop (real and reciprocal space, adjoint accumulation).
    double scf_hartree_points_s = 0.0;
    /// Of \c scf_hartree_s: adjoint back-projection onto the atom grids.
    double scf_hartree_adjoint_s = 0.0;
    /// Of \c scf_hartree_points_s on the device backend: host-device upload, point kernel,
    /// reciprocal adjoint (W_G) kernels, download and accumulation.
    double scf_hartree_dev_upload_s = 0.0;   ///< Host-device upload (s).
    double scf_hartree_dev_kernel_s = 0.0;   ///< Point kernel (s).
    double scf_hartree_dev_wg_s = 0.0;       ///< Reciprocal adjoint (W_G) kernels (s).
    double scf_hartree_dev_download_s = 0.0; ///< Download and accumulation (s).
    /// Accumulated SCF \c assemble_potential_matrix time in seconds.
    double scf_vmat_s = 0.0;
    /// Accumulated SCF symmetry projection time in seconds.
    double scf_symmetry_proj_s = 0.0;
    /// Accumulated SCF Krylov mixer time in seconds.
    double scf_mixer_s = 0.0;
    /// Accumulated SCF eigensolver time in seconds.
    double scf_eigensolve_s = 0.0;
    /// Fresh non-mixed post-SCF \c DM_out evaluation time in seconds.
    double post_scf_dm_out_s = 0.0;
    /// Variational analytical forces and virial stress time in seconds.
    double forces_stress_s = 0.0;
    /// Of \c forces_stress_s: two-centre Pulay terms, grid density and XC derivatives, multipole
    /// Hartree forces, orbital-grid forces, partition weights and dispersion.
    double forces_two_center_s = 0.0; ///< Two-centre Pulay terms (s).
    double forces_density_xc_s = 0.0; ///< Grid density and XC derivatives (s).
    double forces_hartree_s = 0.0;    ///< Multipole Hartree forces (s).
    /// Of \c forces_hartree_s: point loops with forces, rigid-grid free-field forces.
    double forces_hartree_points_s = 0.0;     ///< Point loops with forces (s).
    double forces_hartree_free_field_s = 0.0; ///< Rigid-grid free-field forces (s).
    double forces_orbital_grid_s = 0.0;       ///< Orbital-grid forces (s).
    double forces_weights_s = 0.0;            ///< Partition-weight derivatives and dispersion (s).
    /// Total end-to-end wall time of \c SCFDriver::run_with_species() in seconds.
    double total_s = 0.0;
    /// Species generation in \c SCFDriver::run (before the driver clock, not in \c total_s; zero
    /// for \c run_with_species) (review T-2).
    double species_s = 0.0;
    /// Geometry-independent part of \c neighbor_two_center_s: shell Hankel transforms, pair
    /// splines, one-centre integrals (review T-2).
    double two_center_setup_s = 0.0;
    /// Dense eigen-decomposition stages after \c prepare() (\c EigenStageTimes; review T-6):
    /// time inside syevd/heevd (thread-summed when (spin, k) solves run in parallel) and the
    /// cuSOLVER buffer setup, upload, solve and download.
    double eigen_dense_s = 0.0;
    double eigen_device_alloc_s = 0.0; ///< See \c eigen_dense_s.
    double eigen_device_h2d_s = 0.0;   ///< See \c eigen_dense_s.
    double eigen_device_solve_s = 0.0; ///< See \c eigen_dense_s.
    double eigen_device_d2h_s = 0.0;   ///< See \c eigen_dense_s.
    /// Cross-space Device-to-Host copies recorded inside SCF loop (`-1` when audit disabled).
    std::int64_t scf_device_to_host_copies = -1;
    /// Total Kokkos \c deep_copy calls recorded inside SCF loop (`-1` when audit disabled).
    std::int64_t scf_total_deep_copies = -1;
    /// Whether grid orbitals/gradients stayed resident in \c GridEvalContext cache.
    bool grid_orbitals_cached = false;
    /// Whether double-buffered pinned host chunk streaming (orbital re-evaluation) was active.
    bool grid_use_pinned_streaming = false;
    /// Number of streaming chunks when \c grid_use_pinned_streaming is true.
    int grid_stream_num_chunks = 0;
    /// Total orbital + gradient buffer footprint in bytes.
    std::size_t grid_total_orbital_bytes = 0;
    /// Whether the grid density and potential matrix ran on an accelerator: the device grid
    /// kernels were used and the build has a device execution space (T-1).
    bool grid_on_device = false;
    /// Whether the device grid kernels and their flattened orbital cache were used, on whichever
    /// execution space (host threads on CPU builds, used for parity tests).
    bool grid_device_kernels = false;
    /// Whether the dense eigen-decompositions ran on the device (cuSOLVER).
    bool eigen_on_device = false;
    /// Generalized eigenproblems solved on the device with dense S(k) (cuSOLVER sygvd/hegvd, the
    /// \c Gpu / \c Both routes); false after a fallback to the host factor.
    bool eigen_device_factor = false;
    /// k-parallel host work of the eigensolver (\c Cpu / \c Both routes).
    bool eigen_parallel_k = false;
    /// Whether the Hartree point loops ran on an accelerator (device implementation on a build
    /// with a device execution space, T-1).
    bool hartree_on_device = false;
    /// Whether the device Hartree implementation was used, on whichever execution space.
    bool hartree_device_kernels = false;
};

/**
 * @brief Runtime options controlling k-mesh, basis generation, and SCF driver policies.
 *
 * @par Theory
 * Supplements immutable \c core::SCFConfig with Brillouin-zone sampling, species generation
 * tier, and adaptive parameter overrides.
 *
 * @par Algorithm
 * Passed by value to \c SCFDriver::run() and \c SCFDriver::run_with_species().
 *
 * @par Invariants
 * - \c e_tol_ha > 0.0.
 *
 * @par SIESTA/AE Mapping
 * Groups per-run driver options analogous to \c RunOptions in \c jsiesta.
 */
struct SCFRunOptions {
    /// Monkhorst-Pack / Gamma-centered k-point mesh `[nk1, nk2, nk3]`.
    std::array<int, 3> kmesh = {1, 1, 1};
    /// Fractional reciprocal origin shift `[s1, s2, s3]`.
    std::array<double, 3> kshift = {0.0, 0.0, 0.0};
    /// Use Gamma-centered k-grid matching PySCF `make_kpts` when shift is zero.
    bool gamma_centered_k = true;
    /// Override \c config mixing weight/history/mode using \c recommend_scf_defaults().
    bool use_recommended_defaults = false;
    /// Enable adaptive trust-region backoff and 3-spike Krylov quarantine.
    bool enable_adaptive_controller = true;
    /// Confined all-electron NAO generator options (used by \c SCFDriver::run()).
    species::BasisGenOptions basis_options{};
    /// Free-energy convergence threshold in Hartree.
    double e_tol_ha = 1.0e-7;
    /// Net charge in electrons (`total_Z - net_charge` electrons occupied).
    double net_charge = 0.0;
    /// Optional radial shell count override for Becke grid (`0` uses preset tier).
    int n_rad_override = 0;
    /// Optional Lebedev angular order override for Becke grid (`0` uses preset tier).
    int n_ang_override = 0;
    /// Evaluate analytical variational forces and virial stress post-SCF.
    bool compute_forces_stress = true;
    /// Build the energy-density matrix (\c SCFRunResult::edm_out) also when
    /// \c compute_forces_stress is false, for callers that evaluate forces later from the result.
    /// Energy-only runs (the command-line engine) turn it off: no E per iteration (review S-6).
    bool keep_edm = true;
    /// Memory budget in bytes for caching grid orbital batches before chunked streaming; `0`
    /// selects \c grid::default_grid_cache_bytes() (a quarter of the usable memory, D-030).
    std::size_t grid_max_cache_bytes = 0;
    /// Force double-buffered pinned host chunk streaming even within cache budget.
    bool force_pinned_streaming = false;
    /// Explicit batch count per streaming chunk (`0` selects chunk size automatically).
    int stream_chunk_batches = 0;
    /// Enable scoped \c core::HostTransferAuditor around the SCF iteration loop.
    bool audit_scf_transfers = false;
    /// Explicit \f$1\zeta\f$ valence confinement radii in Bohr per species label (one per valence
    /// shell, as returned by the basis optimiser); species not listed use the energy shift
    /// (OPEN_ISSUES E4). Not valid with the confined-spectrum tiers.
    std::map<std::string, std::vector<double>> valence_rcuts_bohr;
    /// Frozen core electrons per species label: freezes the deepest core shells holding that many
    /// electrons (e.g. Z minus the pseudopotential valence) and keeps the others variational
    /// (OPEN_ISSUES A7). Species not listed follow \c basis_options.frozen_core.
    std::map<std::string, int> frozen_core_electrons;
};

/**
 * @brief One completed SCF iteration of \c SCFDriver::run, for convergence reporting.
 *
 * @par Theory
 * Records the quantities the adaptive controller tests each iteration: the Kohn-Sham free energy
 * of the output density matrix and the largest changes of \f$D\f$ and \f$H\f$.
 *
 * @par Algorithm
 * Appended once per loop pass, after convergence is evaluated and before mixing.
 *
 * @par Invariants
 * - \c iteration counts from 1; \c dm_max and \c h_max are \f$\ge 0\f$.
 *
 * @par SIESTA/AE Mapping
 * The per-iteration \c scf: line of SIESTA's output (\c Eharris, \c E_KS, \c dDmax, \c dHmax).
 */
struct SCFIterationRecord {
    /// One-based iteration index.
    int iteration = 0;
    /// Kohn-Sham free energy of the output density matrix in Hartree.
    double free_energy_ha = 0.0;
    /// Harris-Foulkes energy estimate in Hartree.
    double harris_energy_ha = 0.0;
    /// Largest absolute density-matrix change.
    double dm_max = 0.0;
    /// Largest absolute Hamiltonian change in Hartree.
    double h_max = 0.0;
    /// Mixing weight used after this iteration.
    double mixing_weight = 0.0;
    /// Electronic temperature used in this iteration in Kelvin.
    double temperature_k = 0.0;
};

/**
 * @brief Complete converged SCF state, sparse matrices, grids, and post-SCF observables bundle.
 *
 * @par Theory
 * Captures both trajectory metadata (\c state), post-SCF \c DM_out observables (\c observables),
 * and variational state matrices (`dm_out`, `edm_out`, `h_out`, `s_sparse`, `t_eff_sparse`) needed
 * for downstream analytical forces and virial stress.
 *
 * @par Algorithm
 * Returned by \c SCFDriver::run() and \c SCFDriver::run_with_species().
 *
 * @par Invariants
 * - Passed `observables.validate(structure.n_atoms())`.
 *
 * @par SIESTA/AE Mapping
 * Replaces implicit converged SIESTA global arrays before \c post_scf_work.
 */
struct SCFRunResult {
    /// Final SCF trajectory metadata and convergence classification.
    core::SCFState state;
    /// Validated post-SCF observables enforcing \c dm_out_recomputed == true on convergence.
    core::Observables observables;
    /// Converged sparse real-space density matrix \f$D_{\text{out}}\f$ (`nspin * pattern.nnz`).
    std::vector<double> dm_out;
    /// Converged sparse real-space energy-density matrix \f$E_{\text{out}}\f$ (`nspin *
    /// pattern.nnz`).
    std::vector<double> edm_out;
    /// Final non-mixed Kohn-Sham Hamiltonian evaluated from \c dm_out (`nspin * pattern.nnz`).
    std::vector<double> h_out;
    /// Sparse overlap matrix (`pattern.nnz`).
    std::vector<double> s_sparse;
    /// Effective sparse kinetic matrix \f$T_{\text{nonrel}} + \Delta T^{\text{ZORA}}\f$
    /// (`pattern.nnz`).
    std::vector<double> t_eff_sparse;
    /// Orbital metadata.
    core::BasisData basis;
    /// CSR sparsity graph.
    core::SparsePattern pattern;
    /// Multi-center Becke/SSF grid used throughout SCF.
    grid::BeckeGrid grid;
    /// Species radial tables (auto-generated or caller-provided).
    std::vector<core::SpeciesData> species;
    /// Reciprocal-space quadrature grid.
    KPointGrid kgrid;
    /// Mixing variable actually used (Hamiltonian unless the configuration, the recommended
    /// defaults or the empty-spin-channel fallback chose the density matrix).
    core::MixingMode mixing_mode_used = core::MixingMode::Hamiltonian;
    /// Per-iteration SCF trajectory (one record per completed iteration, in order).
    std::vector<SCFIterationRecord> history;
    /// Kohn-Sham eigenvalues of the final SCF diagonalization in Hartree, ordered
    /// `[spin block][k][band]` (`n_blk * kgrid.k_frac.size() * dim`, with `n_blk = nspin` for
    /// collinear runs and `1` with `dim = 2 n_orb` for non-collinear / SOC); with a frozen core,
    /// `dim` counts the valence states only (the frozen core levels are not eigenvalues).
    std::vector<double> eigenvalues_ha;
    /// Number of electrons in the calculation (\f$\sum_I Z_I\f$ minus \c net_charge; frozen core
    /// electrons included).
    double n_electrons = 0.0;
    /// Frozen core: number of frozen core orbitals per cell (their span is kept occupied and the
    /// valence states are orthogonal to it, OPEN_ISSUES A7); 0 without frozen core.
    int n_frozen_core_orbitals = 0;
    /// Smallest reciprocal condition number of \f$S(\mathbf{k})\f$ over the k-points (A11); with
    /// a frozen core, of the reduced valence overlap \f$S_{vv} - S_{vc} S_{cc}^{-1} S_{cv}\f$.
    double overlap_rcond_min = 1.0;
    /// Number of k-points whose \f$S(\mathbf{k})\f$ needed the Lowdin fallback (Cholesky failed).
    int overlap_lowdin_kpoints = 0;
    /// Per-phase wall-clock breakdown and Kokkos transfer audit metrics.
    SCFProfileTimings profile;
};

/**
 * @brief Self-consistent all-electron Kohn-Sham DFT engine driving the full Phase 1 SCF pipeline.
 *
 * @par Theory
 * Combines confined NAO / Gaussian species tables, CSR two-center integrals, Becke/SSF grid
 * evaluation, device/Libxc XC, neutral-atom + multipole Hartree + periodic Ewald, LAPACK
 * eigensolver, Krylov mixing, adaptive control, and fresh post-SCF \c DM_out recomputation.
 *
 * @par Algorithm
 * Stateless coordinator object exposing \c run() and \c run_with_species().
 *
 * @par Invariants
 * - No global mutable state; thread-safe across independent runs.
 *
 * @par SIESTA/AE Mapping
 * Equivalent to \c jsiesta.scf.driver.run_scf().
 */
class SCFDriver {
public:
    /**
     * @brief Run full all-electron SCF after generating confined NAO species for \p structure.
     *
     * @par Theory
     * Automatically builds species tables via \c species::AllElectronSpeciesGenerator and executes
     * self-consistent Kohn-Sham iterations followed by fresh post-SCF \c DM_out evaluation.
     *
     * @par Algorithm
     * Generates unique `SpeciesData` per species index in \p structure and delegates to
     * \c run_with_species().
     *
     * @param structure Validated molecular or periodic geometry.
     * @param config Validated SCF, XC, relativistic, and grid configuration.
     * @param options Runtime k-mesh and basis/controller options.
     * @return Complete converged \c SCFRunResult.
     *
     * @par Invariants
     * - Throws \c std::invalid_argument on invalid structure or config.
     *
     * @par SIESTA/AE Mapping
     * Standard single-point entry point (`siesta_kokkos_run --run-scf`).
     */
    [[nodiscard]] SCFRunResult run(const core::Structure& structure, const core::SCFConfig& config,
                                   const SCFRunOptions& options = {}) const;

    /**
     * @brief Run full all-electron SCF using caller-supplied \p species tables (NAO or GTO).
     *
     * @par Theory
     * Allows exact basis-matched comparison against Gaussian quantum-chemistry codes (PySCF)
     * as well as custom confined NAO trials during basis optimization.
     *
     * @par Algorithm
     * Initializes fixed one-body operators and overlap factorization once, iterates SCF until
     * convergence or cap exhaustion, and performs fresh non-mixed post-SCF \c DM_out evaluation.
     *
     * @param structure Validated molecular or periodic geometry.
     * @param species Validated species radial tables matching \c structure.species_indices.
     * @param config Validated SCF configuration.
     * @param options Runtime k-mesh and controller options.
     * @return Complete converged \c SCFRunResult.
     *
     * @par Invariants
     * - Always sets \c observables.dm_out_recomputed = true on valid SCF completion.
     *
     * @par SIESTA/AE Mapping
     * Core SCF execution loop corresponding to \c jax_siesta.scf.driver.
     */
    [[nodiscard]] SCFRunResult run_with_species(const core::Structure& structure,
                                                const std::vector<core::SpeciesData>& species,
                                                const core::SCFConfig& config,
                                                const SCFRunOptions& options = {}) const;
};

} // namespace siesta_kokkos::scf
