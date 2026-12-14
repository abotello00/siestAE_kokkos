/**
 * @file types.hpp
 * @brief Immutable state value structs, enums, and Kokkos \c DualView containers for static AE
 * KS-DFT.
 *
 * @par Theory
 * Encapsulates the complete state of a static all-electron SIESTA-inspired Kohn-Sham DFT
 * calculation in Hartree atomic units (Bohr \f$a_0\f$, Hartree \f$E_h\f$, electron charge
 * \f$|e|=1\f$). Lattice vectors are stored in column-major \f$3\times 3\f$ convention
 * \f$\mathbf{A} = [\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3]\f$ such that
 * \f$\mathbf{r} = \mathbf{A}\mathbf{f}\f$ and \f$\mathbf{A}^T \mathbf{B} = 2\pi\mathbf{I}\f$.
 *
 * @par Algorithm
 * Separates metadata/configuration structs from Kokkos device-resident arrays (\c DualView1D,
 * \c DualView2D) with explicit \c int64_t indexing for \c SparsePattern and \c GridBatchPlan
 * (removing the \f$2^{31}\f$ cap from \c jsiesta). Every struct provides a \c validate() invariant
 * check.
 *
 * @par Invariants
 * - No file-scope or Fortran \c save -style mutable globals anywhere in the engine.
 * - \c nspin is restricted to \c {1, 2, 4, 8}.
 * - \c Observables::dm_out_recomputed defaults to \c false and must only be set \c true by an
 *   explicit post-SCF \c DM_out recomputation pass (\c D-007).
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jax_siesta/core/types.py and SIESTA global modules (\c atomlist.F,
 * \c sparse_matrices.F, \c m_spin.F90, \c m_energies.F90).
 */

#pragma once

#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace siesta_kokkos::core {

/// Relativistic treatment for radial AE solver, kinetic operator, and SOC (D-001).
enum class RelativisticMode : std::uint8_t {
    NonRelativistic = 0, ///< Standard \f$T = -\frac{1}{2}\nabla^2\f$ for exact PySCF/NIST parity.
    AtomicZora = 1,      ///< Scalar-relativistic atomic ZORA (default).
    ZoraSoc = 2          ///< Two-component ZORA with spin-orbit coupling (\c nspin = 8).
};

/// Multi-center Becke/SSF quadrature grid accuracy tier (D-002).
enum class GridTier : std::uint8_t {
    Light = 0,        ///< Fast exploratory radial x Lebedev tier.
    Intermediate = 1, ///< Balanced production default tier.
    Tight = 2,        ///< High-accuracy tier for forces/stress/EOS.
    ReallyTight = 3   ///< Benchmark/reference convergence tier.
};

/// Execution space of the grid density and potential-matrix kernels (OPEN_ISSUES D1, D-029).
enum class GridBackend : std::uint8_t {
    Auto = 0,  ///< Device on GPU builds when the batch orbitals are cached, host otherwise.
    Host = 1,  ///< Host batched BLAS-3 loops (bitwise reproducible).
    Device = 2 ///< One team per batch on the default execution space, atomic matrix accumulation.
};

/// Where the dense Kohn-Sham eigen-decompositions run.
enum class EigenBackend : std::uint8_t {
    Auto = 0,  ///< GPU (cuSOLVER) on CUDA builds for large problems, LAPACK otherwise.
    Host = 1,  ///< LAPACK (dsyevd/zheevd) on the host.
    Device = 2 ///< GPU (cuSOLVER) for every problem size on CUDA builds.
};

/// Execution space of the multipole Hartree point loops (OPEN_ISSUES C1/D1).
enum class HartreeBackend : std::uint8_t {
    Auto = 0,  ///< Device on GPU builds, host (deterministic chunked loops) on CPU builds.
    Host = 1,  ///< Host execution space, per-chunk accumulators (bitwise reproducible).
    Device = 2 ///< Default execution space, one point per thread, atomic adjoint accumulation.
};

/// Explicit SCF run termination classification (D-007 / \c scf_params).
enum class SCFOutcome : std::uint8_t {
    NotRun = 0,                ///< SCF has not yet executed.
    Converged = 1,             ///< Target tolerances met at exact target temperature.
    IterationCapExhausted = 2, ///< Hit \c max_scf_iter (right-censored, non-fatal).
    NumericalBreakdown = 3,    ///< NaN/Inf, singular overlap, or ill-conditioned solver failure.
    InvalidInput = 4,          ///< Pre-SCF validation error in geometry, basis, or config.
    NormalStateCollapse = 5    ///< Magnetic moment collapsed to zero from polarized target.
};

/// Quantity mixed inside the SCF loop (D-007).
enum class MixingMode : std::uint8_t {
    Hamiltonian = 0,  ///< Mix real-space / sparse Hamiltonian \f$H\f$ (default).
    DensityMatrix = 1 ///< Mix sparse density matrix \f$D\f$.
};

/// Krylov/Quasi-Newton SCF mixing algorithm (D-007).
enum class MixerKind : std::uint8_t {
    TikhonovPulay = 0, ///< Scale-invariant multiplicative Tikhonov-Pulay (default).
    Broyden = 1,       ///< Johnson modified Broyden (\f$w_0 = 0.01\f$).
    AdiisToPulay = 2   ///< ADIIS warmup transitioning to Tikhonov-Pulay.
};

/// Spin-channel preconditioning mode for collinear/NC/SOC mixing (D-007).
enum class SpinMixingMode : std::uint8_t {
    Coupled = 0,  ///< Uniform scalar damping across spin channels.
    Decoupled = 1 ///< Synchronized charge/spin preconditioning (\f$w_{\text{spin}} \approx 1.5
                  ///< w_{\text{charge}}\f$).
};

/// Exchange-correlation functional identifier (D-004).
enum class XCFunctional : std::uint8_t {
    LdaPz81 = 0,    ///< Slater exchange + Perdew-Zunger 81 LDA correlation.
    LdaPw92 = 1,    ///< Slater exchange + Perdew-Wang 92 LDA correlation.
    LdaVwn5 = 2,    ///< Slater exchange + Vosko-Wilk-Nusair VWN5 LDA correlation (NIST SRD 141).
    GgaPbe = 3,     ///< Perdew-Burke-Ernzerhof GGA.
    GgaPbesol = 4,  ///< PBE revised for solids.
    MggaR2Scan = 5, ///< Regularized-restored SCAN meta-GGA.
    LibxcCustom = 6 ///< Arbitrary functional dispatched via linked Libxc IDs.
};

/// Van der Waals dispersion correction model (D-004).
enum class DispersionKind : std::uint8_t {
    None = 0,    ///< No dispersion correction.
    DftD3Bj = 1, ///< Grimme DFT-D3(BJ) with ATM three-body (\c s9 = 1) via \c simple-dftd3.
    Rvv10 = 2    ///< Non-local Sabatini rVV10 evaluated on auxiliary coarse valence FFT grid.
};

/**
 * @brief Periodic crystal or molecular atomic geometry in Hartree atomic units.
 *
 * @par Theory
 * Represents lattice matrix \f$\mathbf{A} = [\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3]\f$ (Bohr,
 * stored column-major in a 9-element array) and Cartesian atomic coordinates
 * \f$\mathbf{R}_I \in \mathbb{R}^3\f$ (Bohr).
 *
 * @par Algorithm
 * Immutable-by-convention value type providing deterministic cell volume, reciprocal lattice
 * \f$\mathbf{B} = 2\pi \mathbf{A}^{-T}\f$, and invariant checks.
 *
 * @par Invariants
 * - \c positions.size() == \c species_indices.size() == \c atomic_numbers.size().
 * - \c abs(volume()) > 1e-12 Bohr^3.
 * - All atomic numbers \f$Z_I \ge 1\f$.
 *
 * @par SIESTA/AE Mapping
 * Equivalent to \c jax_siesta.core.types.Structure and SIESTA \c siesta_geom.F90.
 */
struct Structure {
    /// Column-major 3x3 lattice vectors \f$[\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3]\f$ in Bohr:
    /// entry \f$(i, j)\f$ is stored at \c cell[i + 3 * j].
    std::array<double, 9> cell = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    /// Cartesian atomic positions in Bohr.
    std::vector<std::array<double, 3>> positions;
    /// Zero-based species index for each atom.
    std::vector<int> species_indices;
    /// Atomic number \f$Z_I\f$ for each atom.
    std::vector<int> atomic_numbers;
    /// Distinct species symbols indexed by \c species_indices.
    std::vector<std::string> species_labels;
    /// Initial atomic magnetic moments \f$(m_x, m_y, m_z)\f$ in \f$\mu_B\f$.
    std::vector<std::array<double, 3>> initial_moments;
    /// Periodic boundary condition flags along \f$(\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3)\f$:
    /// all true (crystal) or all false (molecule). Slabs and wires are rejected by \c validate():
    /// the Ewald sum is three-dimensional (OPEN_ISSUES R-P4).
    std::array<bool, 3> pbc = {true, true, true};

    /// Return number of atoms in the unit cell.
    [[nodiscard]] int n_atoms() const noexcept;

    /// Compute signed cell determinant \f$\det(\mathbf{A})\f$ in Bohr^3.
    [[nodiscard]] double signed_volume() const noexcept;

    /// Compute positive unit-cell volume \f$\Omega = |\det(\mathbf{A})|\f$ in Bohr^3.
    [[nodiscard]] double volume() const noexcept;

    /// Compute column-major reciprocal lattice \f$\mathbf{B} = 2\pi \mathbf{A}^{-T}\f$ in Bohr^-1.
    [[nodiscard]] std::array<double, 9> reciprocal_cell() const;

    /// Return true if any axis is periodic.
    [[nodiscard]] bool is_periodic() const noexcept;

    /// Validate structural invariants; throws \c std::invalid_argument on violation.
    void validate() const;
};

/**
 * @brief Logarithmic radial grid and reduced cubic-spline table \f$R(r)/r^l\f$.
 *
 * @par Theory
 * Stores radial orbitals, free-atom densities, and screened neutral potentials on
 * \f$r_i = r_0 \exp(ih)\f$ using SIESTA's smooth reduced representation \f$f(r) =
 * R_{nl\zeta}(r)/r^l\f$
 * (\c jsiesta D-017) so \f$l > 0\f$ functions remain smooth at \f$r \to 0\f$.
 *
 * @par Algorithm
 * Precomputes natural/clamped cubic spline coefficients \f$(c_1, c_2, c_3)\f$ in the logarithmic
 * coordinate \f$i = \ln(r/r_0)/h\f$ for \f$O(1)\f$ host/device evaluation.
 *
 * @par Invariants
 * - \c r0 > 0, \c h > 0, \c r_cut > 0, \c l >= 0.
 * - \c values.size() == \c c1.size() == \c c2.size() == \c c3.size() == \c n_pts.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c radial.f and \c jsiesta \c RadialFunction.
 */
struct RadialTable {
    /// Grid origin \f$r_0\f$ in Bohr.
    double r0 = 1.0e-5;
    /// Logarithmic grid spacing \f$h\f$.
    double h = 0.015;
    /// Number of radial grid points.
    int n_pts = 0;
    /// Angular momentum quantum number \f$l \ge 0\f$.
    int l = 0;
    /// Strict confinement cutoff radius \f$r_c\f$ in Bohr (zero beyond \f$r_c\f$).
    double r_cut = 0.0;
    /// Principal quantum number \f$n\f$ (or 0 for densities/potentials).
    int n_quantum = 0;
    /// Multi-zeta index \f$\zeta\f$ (1-based for orbitals).
    int zeta = 1;
    /// Whether this orbital is a perturbative polarization shell (\c P).
    bool is_polarization = false;
    /// Whether this shell is frozen in frozen-core mode.
    bool is_core = false;
    /// Reduced function values \f$R(r_i)/r_i^l\f$.
    std::vector<double> values;
    /// Linear spline coefficients.
    std::vector<double> c1;
    /// Quadratic spline coefficients.
    std::vector<double> c2;
    /// Cubic spline coefficients.
    std::vector<double> c3;

    /// Validate logarithmic grid sizes and positivity.
    void validate() const;
};

/**
 * @brief All-electron species data: free-atom screening fields and confined NAO shells.
 *
 * @par Theory
 * Holds the spherical free-atom neutral density \f$\rho_I^{\text{free}}(r)\f$, neutral-atom
 * potential \f$V_I^{\text{free}}(r) = -Z_I/r + V_H[\rho_I^{\text{free}}](r)\f$, exact one-centre
 * self-energy constant (\c jsiesta D-016), and core/valence confined NAO radial tables.
 *
 * @par Algorithm
 * Generated by the 1D logarithmic-grid radial AE/ZORA solver in \c species/ (Phase 1).
 *
 * @par Invariants
 * - \c atomic_number >= 1.
 * - All radial tables pass \c RadialTable::validate().
 *
 * @par SIESTA/AE Mapping
 * Replaces PSML pseudopotential + \c PAO.Basis species data with all-electron radial tables.
 */
struct SpeciesData {
    /// Chemical element or species label (e.g. "Si", "Co").
    std::string symbol;
    /// Nuclear charge \f$Z_I\f$.
    int atomic_number = 1;
    /// Relativistic mode used to generate the radial orbitals.
    RelativisticMode relativistic_mode = RelativisticMode::AtomicZora;
    /// Spherical free-atom electron density \f$\rho_I^{\text{free}}(r)\f$.
    RadialTable free_atom_density;
    /// Short-ranged neutral-atom potential \f$V_I^{\text{free}}(r)\f$ in Hartree.
    RadialTable free_atom_potential;
    /// Exact one-centre reference self-energy constant in Hartree (D-003).
    double one_centre_self_energy = 0.0;
    /// Valence and polarization confined NAO radial shells.
    std::vector<RadialTable> valence_orbitals;
    /// Core NAO radial shells (frozen when \c frozen_core == true).
    std::vector<RadialTable> core_orbitals;
    /// Spherical frozen-core electron density \f$\rho_I^{\text{core}}(r)\f$ (empty if no core).
    RadialTable core_density;
    /// Atomic Kohn-Sham eigenvalues (Hartree) for each core orbital in \c core_orbitals.
    std::vector<double> core_eigenvalues_ha;
    /// Frozen core: the core orbitals stay in the basis, their span is kept fully occupied and the
    /// valence states are solved in its orthogonal complement (OPEN_ISSUES A7).
    bool frozen_core = false;
    /// With \c frozen_core: which shells of \c core_orbitals are frozen (1) or stay variational
    /// (0), e.g. semicore shells a pseudopotential treats as valence. Empty: all core shells.
    std::vector<int> core_shell_frozen;

    /// Validate species atomic number and radial tables.
    void validate() const;
};

/**
 * @brief Unit-cell orbital index metadata and Kokkos device mirrors.
 *
 * @par Theory
 * Maps global atomic orbital index \f$\mu \in [0, N_{\text{orb}})\f$ to atom \f$I\f$,
 * species, angular numbers \f$(l, m)\f$, zeta \f$\zeta\f$, core flag, and cutoff \f$r_{c,\mu}\f$.
 *
 * @par Algorithm
 * Populated on host from \c Structure + \c SpeciesData and synced once per geometry to
 * device via \c Kokkos::DualView.
 *
 * @par Invariants
 * - Host vectors and \c DualView extents match \c n_orb.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jax_siesta.core.types.BasisData and SIESTA \c atmfuncs / \c basis_types.
 */
struct BasisData {
    /// Total number of atomic orbitals in the unit cell.
    int n_orb = 0;
    /// Host vector mapping orbital index \f$\mu\f$ to atom index \f$I\f$.
    std::vector<int> atom_of_orb;
    /// Host vector mapping orbital index \f$\mu\f$ to species index.
    std::vector<int> species_of_orb;
    /// Host vector mapping orbital index \f$\mu\f$ to angular momentum \f$l_\mu\f$.
    std::vector<int> l_of_orb;
    /// Host vector mapping orbital index \f$\mu\f$ to real-harmonic \f$m_\mu \in [-l, l]\f$.
    std::vector<int> m_of_orb;
    /// Host vector mapping orbital index \f$\mu\f$ to zeta index.
    std::vector<int> zeta_of_orb;
    /// Host vector indicating core orbital membership (0 or 1).
    std::vector<int> is_core_orb;
    /// Frozen-core orbitals (1) of species with \c SpeciesData::frozen_core: the eigensolver keeps
    /// their span fully occupied and solves the valence problem in its orthogonal complement
    /// (OPEN_ISSUES A7). Empty, or length \c n_orb.
    std::vector<int> is_frozen_orb;
    /// Host vector of orbital cutoff radii \f$r_{c,\mu}\f$ in Bohr.
    std::vector<double> rcut_of_orb;

    /// Device-mirrored atom index per orbital.
    DualView1D<int> d_atom_of_orb;
    /// Device-mirrored cutoff radius per orbital.
    DualView1D<double> d_rcut_of_orb;

    /// Synchronize host metadata vectors into device \c DualView s.
    void sync_to_device();

    /// Validate orbital array sizes and consistency.
    void validate() const;
};

/**
 * @brief Symmetry-closed CSR/COO orbital-pair sparse pattern with \c int64_t offsets.
 *
 * @par Theory
 * Encodes all non-zero unit-cell to supercell orbital pairs \f$(\mu, \nu, \mathbf{R})\f$
 * satisfying \f$|\mathbf{r}_{\mu 0} - (\mathbf{r}_{\nu} + \mathbf{R})| < r_{c,\mu} + r_{c,\nu}\f$,
 * closed under all space/magnetic group operations \f$S \in G\f$ (D-006).
 *
 * @par Algorithm
 * Uses strictly 64-bit integer (\c std::int64_t) row pointers and edge counts to avoid the
 * \f$2^{31}\f$ overflow cap discovered in \c jsiesta (\c known_bottlenecks.md).
 *
 * @par Invariants
 * - \c row_ptr.size() == \c n_orb + 1.
 * - \c row_ptr.back() == \c nnz.
 * - \c col_idx.size() == \c nnz and \c cell_shifts.size() == 3 * \c nnz.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c sparse_matrices.F and \c jsiesta.core.types.SparsePattern.
 */
struct SparsePattern {
    /// Number of unit-cell orbitals.
    std::int64_t n_orb = 0;
    /// Total number of sparse non-zero orbital pairs (64-bit).
    std::int64_t nnz = 0;
    /// Whether the neighbor graph has been closed under the crystal symmetry group.
    bool is_symmetry_closed = false;
    /// CSR row pointer array of length \c n_orb + 1 (64-bit offsets).
    std::vector<std::int64_t> row_ptr;
    /// Supercell/unit-cell target orbital column indices of length \c nnz.
    std::vector<std::int64_t> col_idx;
    /// Packed integer lattice translation shifts \f$(n_1, n_2, n_3)\f$ of length \c 3 * nnz.
    std::vector<int> cell_shifts;

    /// Device-mirrored CSR row pointers.
    DualView1D<std::int64_t> d_row_ptr;
    /// Device-mirrored column indices.
    DualView1D<std::int64_t> d_col_idx;
    /// Device-mirrored lattice cell shifts \c (nnz, 3).
    DualView2D<int> d_cell_shifts;

    /// Synchronize CSR host tables to device \c DualView s.
    void sync_to_device();

    /// Validate CSR pointer monotonicity, sizes, and 64-bit bounds.
    void validate() const;
};

/**
 * @brief Spatial quadrature batch plan for BLAS-3 GEMM grid kernels with \c int64_t offsets.
 *
 * @par Theory
 * Groups spatially proximate Becke/SSF quadrature points into compact tiles \f$b\f$ of size
 * \f$B \sim 64\text{--}256\f$ sharing a local active orbital list \f$\mathcal{A}_b\f$
 * (\f$|\mathcal{A}_b| = M_b\f$). Evaluating \f$\Phi_b \in \mathbb{R}^{M_b \times B}\f$ once per
 * batch enables contention-free \c KokkosBatched GEMMs for \c rhoofd, \c tauofd, \c vmat, and
 * \c vmat_tau (D-002).
 *
 * @par Algorithm
 * Stores batch point offsets and active-orbital offsets using \c int64_t indices, supporting
 * either full device residence or double-buffered streaming from \c PinnedHostSpace.
 *
 * @par Invariants
 * - \c batch_point_offsets.size() == \c n_batches + 1.
 * - \c batch_orb_offsets.size() == \c n_batches + 1.
 * - \c batch_point_offsets.back() == \c n_points_total.
 *
 * @par SIESTA/AE Mapping
 * Upgrades \c jsiesta \c cpp/cuda/rhoofd_vmat.cu (\c D-036..D-044) to all-electron Becke tiles.
 */
struct GridBatchPlan {
    /// Total number of spatial point batches.
    std::int64_t n_batches = 0;
    /// Total number of Becke quadrature points across all batches (64-bit).
    std::int64_t n_points_total = 0;
    /// Maximum number of quadrature points in any single batch.
    int max_batch_size = 128;
    /// Whether oversized orbital/Hessian buffers stream from pinned host memory.
    bool use_pinned_streaming = false;
    /// Monotonic 64-bit point offsets of length \c n_batches + 1.
    std::vector<std::int64_t> batch_point_offsets;
    /// Monotonic 64-bit active-orbital offsets of length \c n_batches + 1.
    std::vector<std::int64_t> batch_orb_offsets;
    /// Active orbital indices concatenated across batches.
    std::vector<int> active_orbs;

    /// Device-mirrored batch point offsets.
    DualView1D<std::int64_t> d_batch_point_offsets;
    /// Device-mirrored batch active-orbital offsets.
    DualView1D<std::int64_t> d_batch_orb_offsets;

    /// Synchronize batch offsets to device \c DualView s.
    void sync_to_device();

    /// Validate batch plan offsets and bounds.
    void validate() const;
};

/**
 * @brief Immutable SCF, grid, relativity, symmetry, and functional configuration (D-007).
 *
 * @par Theory
 * Captures every physical and numerical knob needed to reproduce an SCF trajectory, enforcing
 * \c scf_params safe defaults (\c Hamiltonian mixing, Scale-Invariant Tikhonov-Pulay,
 * decoupled spin preconditioning, adaptive trust-region controller).
 *
 * @par Algorithm
 * Validated prior to SCF execution so invalid \c nspin, negative tolerances, or mismatched
 * functional settings fail fast with \c std::invalid_argument.
 *
 * @par Invariants
 * - \c nspin in \c {1, 2, 4, 8}.
 * - \c electronic_temperature_k >= 0.0.
 * - \c w_base in \f$(0, 1]\f$ and \c n_hist >= 1.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jax_siesta.core.types.SCFConfig and \c scf_params defaults.
 */
struct SCFConfig {
    /// Spin mode: 1 (unpolarized), 2 (collinear), 4 (non-collinear), 8 (ZORA-SOC).
    int nspin = 1;
    /// Target Fermi-Dirac electronic temperature in Kelvin.
    double electronic_temperature_k = 300.0;
    /// SCF mixing variable (\c Hamiltonian default).
    MixingMode mixing_mode = MixingMode::Hamiltonian;
    /// Krylov/Quasi-Newton mixer algorithm (\c TikhonovPulay default).
    MixerKind mixer_kind = MixerKind::TikhonovPulay;
    /// Spin channel preconditioning strategy (\c Decoupled default for spin > 1).
    SpinMixingMode spin_mixing_mode = SpinMixingMode::Decoupled;
    /// Base linear damping / initial metric weight \f$w_{\text{base}}\f$.
    double w_base = 0.15;
    /// Maximum Krylov history depth \f$N_{\text{hist}}\f$.
    int n_hist = 8;
    /// Maximum SCF iteration cap.
    int max_scf_iter = 100;
    /// Density-matrix convergence tolerance.
    double dm_tol = 1.0e-5;
    /// Hamiltonian convergence tolerance (Hartree).
    double h_tol = 1.0e-5;
    /// Enable monotonically non-increasing electronic temperature annealing.
    bool enable_annealing = false;
    /// Enable native \c spglib crystal/magnetic symmetry and irreducible-atom grids.
    bool enable_symmetry = true;
    /// Relativistic mode (\c AtomicZora default).
    RelativisticMode relativistic_mode = RelativisticMode::AtomicZora;
    /// Multi-center Becke/SSF grid quality tier.
    GridTier grid_tier = GridTier::Intermediate;
    /// Maximum angular momentum \f$l_{\text{hartree}}\f$ for radial multipole Poisson.
    int l_hartree = 6;
    /// Maximum angular momentum \f$l_{\text{ewald}}\f$ for periodic multipole Ewald sum.
    int ewald_lmax = 6;
    /// Execution space of the Hartree point loops.
    HartreeBackend hartree_backend = HartreeBackend::Auto;
    /// Execution space of the grid density and potential matrix (nspin 1/2, LDA/GGA).
    GridBackend grid_backend = GridBackend::Auto;
    /// Where the dense eigen-decompositions run (LAPACK or cuSOLVER).
    EigenBackend eigen_backend = EigenBackend::Auto;
    /// Ewald splitting parameter \f$\eta\f$ in Bohr^-1 for periodic cells (0 = automatic).
    double ewald_eta = 0.0;
    /// Exchange-correlation functional.
    XCFunctional xc_functional = XCFunctional::GgaPbe;
    /// Dispersion correction model.
    DispersionKind dispersion = DispersionKind::None;
    /// Optional Libxc exchange ID when \c xc_functional == LibxcCustom.
    int libxc_x_id = 0;
    /// Optional Libxc correlation ID when \c xc_functional == LibxcCustom.
    int libxc_c_id = 0;

    /// Validate SCF configuration parameters; throws \c std::invalid_argument on invalid values.
    void validate() const;
};

/**
 * @brief Dynamic per-iteration SCF trajectory snapshot.
 *
 * @par Theory
 * Records Fermi level, annealing temperature, residuals, trajectory free energy, Harris energy,
 * and total magnetic moment at each SCF step.
 *
 * @par Algorithm
 * Returned/updated purely by the SCF driver without hidden global accumulators.
 *
 * @par Invariants
 * - \c iteration >= 0.
 * - \c current_temperature_k >= 0.0.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jax_siesta.core.types.SCFState.
 */
struct SCFState {
    /// Current SCF iteration index.
    int iteration = 0;
    /// Chemical potential (Fermi energy) in Hartree.
    double fermi_energy = 0.0;
    /// Instantaneous smearing temperature in Kelvin (equals target at convergence).
    double current_temperature_k = 300.0;
    /// Maximum/RMS density-matrix residual.
    double dm_residual = 0.0;
    /// Maximum/RMS Hamiltonian residual in Hartree.
    double h_residual = 0.0;
    /// Free energy evaluated on the last SCF trajectory step in Hartree.
    double last_scf_free_e = 0.0;
    /// Harris-Foulkes energy in Hartree.
    double harris_energy = 0.0;
    /// Total magnetic moment vector \f$(M_x, M_y, M_z)\f$ in \f$\mu_B\f$.
    std::array<double, 3> total_magnetic_moment = {0.0, 0.0, 0.0};
    /// Current SCF termination classification.
    SCFOutcome outcome = SCFOutcome::NotRun;
};

/**
 * @brief Breakdown of all-electron Kohn-Sham total and free energy components in Hartree.
 *
 * @par Theory
 * Separates kinetic (\f$T\f$ or \f$T^{\text{ZORA}}\f$), neutral-atom screening
 * (\f$E_{\text{NA}}\f$), residual multipole Hartree (\f$E_H[\delta\rho]\f$), Ewald long-range
 * (\f$E_{\text{Ewald}}\f$), one-centre self-energy (\f$E_{1\text{c}}\f$), exchange-correlation
 * (\f$E_{\text{xc}}\f$), dispersion (\f$E_{\text{disp}}\f$), and electronic entropy
 * (\f$-TS_{\text{el}}\f$).
 *
 * @par Algorithm
 * Populated explicitly from the post-SCF \c DM_out pass.
 *
 * @par Invariants
 * - All energies in Hartree (\f$E_h\f$).
 *
 * @par SIESTA/AE Mapping
 * Replaces \c m_energies.F90 and \c jax_siesta.core.types.EnergyComponents.
 */
struct EnergyComponents {
    /// Kinetic energy (non-relativistic or atomic ZORA) in Hartree.
    double e_kin = 0.0;
    /// Neutral-atom screened nuclear/free-atom electrostatic energy in Hartree.
    double e_na = 0.0;
    /// Residual multipole Hartree energy in Hartree.
    double e_hartree = 0.0;
    /// Periodic multipole Ewald correction energy in Hartree.
    double e_ewald = 0.0;
    /// Exact free-atom one-centre self-energy constant in Hartree.
    double e_one_centre_self = 0.0;
    /// Exchange-correlation energy in Hartree.
    double e_xc = 0.0;
    /// Dispersion energy (DFT-D3(BJ) or rVV10) in Hartree.
    double e_disp = 0.0;
    /// Electronic entropy contribution \f$-T S_{\text{el}}\f$ in Hartree.
    double e_entropy = 0.0;
    /// Total Kohn-Sham energy \f$E_{\text{KS}}\f$ in Hartree.
    double e_total = 0.0;
    /// Mermin free energy \f$F = E_{\text{KS}} - T S_{\text{el}}\f$ in Hartree.
    double e_free = 0.0;
};

/**
 * @brief Final post-SCF physical observables enforcing the \c DM_out provenance contract (D-007).
 *
 * @par Theory
 * Distinguishes the last SCF trajectory free energy (\c last_scf_free_e) from the explicit
 * non-mixed post-SCF free energy recomputed directly from converged \c DM_out
 * (\c final_post_scf_free_e), alongside variational forces \f$\mathbf{F}_I = -\partial
 * E/\partial\mathbf{R}_I\f$ and virial stress \f$\sigma_{\alpha\beta} = \frac{1}{\Omega}\partial
 * E/\partial\epsilon_{\alpha\beta}\f$.
 *
 * @par Algorithm
 * \c dm_out_recomputed starts as \c false and must be set \c true exclusively by the post-SCF
 * evaluator; \c validate() throws if \c outcome == SCFOutcome::Converged while \c
 * !dm_out_recomputed.
 *
 * @par Invariants
 * - Converged runs must satisfy \c dm_out_recomputed == true (no silent fallback to \c
 * last_scf_free_e).
 * - \c stress is stored as column-major 3x3 tensor in Hartree/Bohr^3.
 *
 * @par SIESTA/AE Mapping
 * Enforces \c scf_params and \c jsiesta D-023 post-SCF contract.
 */
struct Observables {
    /// Last SCF trajectory free energy in Hartree.
    double last_scf_free_e = 0.0;
    /// Mandatory fresh post-SCF free energy recomputed from converged \c DM_out in Hartree.
    double final_post_scf_free_e = 0.0;
    /// Explicit provenance flag: true only after fresh non-mixed post-SCF evaluation from \c
    /// DM_out.
    bool dm_out_recomputed = false;
    /// Harris energy in Hartree.
    double harris_energy = 0.0;
    /// Decomposed energy terms in Hartree.
    EnergyComponents energy_components;
    /// Atomic forces \f$\mathbf{F}_I\f$ in Hartree/Bohr (length \c n_atoms).
    std::vector<std::array<double, 3>> forces;
    /// Stress tensor \f$\sigma_{\alpha\beta}\f$ in Hartree/Bohr^3 (column-major 3x3).
    std::array<double, 9> stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    /// True only after \c forces and \c stress were evaluated; otherwise both hold zeros that are
    /// not results (forces disabled, or skipped after a breakdown; review S-2).
    bool forces_stress_computed = false;
    /// Per-atom Mulliken electron populations.
    std::vector<double> mulliken_charges;
    /// Per-atom magnetic moments \f$(m_x, m_y, m_z)\f$ in \f$\mu_B\f$.
    std::vector<std::array<double, 3>> magnetic_moments;
    /// Final SCF classification.
    SCFOutcome outcome = SCFOutcome::NotRun;

    /// Validate post-SCF provenance and shape invariants for a given atom count.
    void validate(int expected_n_atoms) const;
};

} // namespace siesta_kokkos::core
