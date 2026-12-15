/**
 * @file eigensolver.hpp
 * @brief Generalized Hermitian eigensolver, Bloch k-point assembly, and Fermi-Dirac density
 * matrices (D-005).
 *
 * @par Theory
 * Solves the generalized Kohn-Sham eigenproblem at each reciprocal-space wavevector
 * \f$\mathbf{k}\f$:
 * \f[
 * H^{(s)}(\mathbf{k}) C^{(s)}(\mathbf{k}) = S(\mathbf{k}) C^{(s)}(\mathbf{k})
 * \varepsilon^{(s)}(\mathbf{k}),
 * \f]
 * where \f$M(\mathbf{k})_{\mu\nu} = \sum_{\mathbf{T}} e^{+i 2\pi \mathbf{k}\cdot\mathbf{T}}
 * M_{\mu\nu}(\mathbf{T})\f$. Cholesky factorization \f$S(\mathbf{k}) = L(\mathbf{k})
 * L(\mathbf{k})^\dagger\f$ (or Lowdin \f$S(\mathbf{k})^{-1/2}\f$ fallback) is performed once per
 * geometry, dispatching real symmetric BLAS/LAPACK (`dsyevd_`) whenever \f$2\mathbf{k} \in
 * \mathbb{Z}^3\f$ and complex Hermitian (`zheevd_`) otherwise. Fermi-Dirac occupations
 * \f$f(\varepsilon; \mu, T_e)\f$ yield the sparse density matrix \f$D\f$, energy-density matrix
 * \f$E\f$, band energy \f$E_{\text{bs}} = \mathrm{Tr}[D H]\f$, and electronic entropy
 * \f$-T S_{\text{el}}\f$.
 *
 * @par Algorithm
 * Precomputes \f$L(\mathbf{k})\f$ once in \c prepare(), transforms \f$H'(\mathbf{k}) = L^{-1} H
 * L^{-\dagger}\f$ via \c dtrsm_ / \c ztrsm_, solves eigenvalues, determines \f$\mu\f$ via
 * safeguarded bisection, and folds Bloch density matrices back onto \c core::SparsePattern.
 *
 * @par Invariants
 * - Real symmetric path used automatically when \f$2\mathbf{k} \in \mathbb{Z}^3\f$.
 * - \f$\mathrm{Tr}[D S] = N_e\f$ and \f$\mathrm{Tr}[D H] = \mathrm{Tr}[E S] = E_{\text{bs}}\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c diagg.F / \c diagk.F and mirrors \c jax_siesta.scf.eigensolver.
 */

#pragma once

#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace siesta_kokkos::scf {

/**
 * @brief Reciprocal-space k-point sampling grid in fractional reciprocal coordinates.
 *
 * @par Theory
 * Represents Bloch wavevectors \f$\mathbf{k}_\alpha \in [-0.5, 0.5)^3\f$ with normalized
 * quadrature weights summing to \f$\sum_\alpha w_\alpha = 1\f$.
 *
 * @par Algorithm
 * Constructed by \c make_kpoint_grid() for molecules (\f$\Gamma\f$-only) or periodic crystals.
 *
 * @par Invariants
 * - \c k_frac.size() == \c weights.size() >= 1.
 *
 * @par SIESTA/AE Mapping
 * Equivalent to SIESTA \c kpoint_grid.F90.
 */
struct KPointGrid {
    /// Fractional k-points along reciprocal lattice vectors.
    std::vector<std::array<double, 3>> k_frac;
    /// Normalized Brillouin-zone integration weights summing to 1.0.
    std::vector<double> weights;
    /// The weights include the time-reversal partners -k (k and -k folded into one point). The
    /// non-collinear density matrix then adds the Kramers partner of every k (OPEN_ISSUES R-P1).
    bool time_reversal_folded = false;
};

/**
 * @brief Construct a uniform reciprocal-space k-point mesh for molecular or periodic structures.
 *
 * @par Theory
 * Generates Gamma-centered (\f$(i + s)/N\f$) or standard Monkhorst-Pack (\f$(2i - N + 1)/(2N) +
 * s/N\f$) grids wrapped into \f$[-0.5, 0.5)^3\f$ along periodic axes; non-periodic structures
 * always return single \f$\Gamma\f$-point `(0, 0, 0)` with weight `1.0`.
 *
 * @par Algorithm
 * Loops over requested mesh counts along axes where \c structure.pbc[a] is true.
 *
 * @param structure Validated geometry.
 * @param mesh Grid subdivisions `[nk1, nk2, nk3]`.
 * @param shift Fractional origin shift `[s1, s2, s3]`.
 * @param gamma_centered If true (default), includes Gamma when shifts are zero (matching PySCF
 *        `make_kpts`).
 * @return Populated \c KPointGrid.
 *
 * @par Invariants
 * - Weights sum to 1.0 to machine precision.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA Monkhorst-Pack grid generator.
 */
[[nodiscard]] KPointGrid make_kpoint_grid(const core::Structure& structure,
                                          std::array<int, 3> mesh = {1, 1, 1},
                                          std::array<double, 3> shift = {0.0, 0.0, 0.0},
                                          bool gamma_centered = true);

/**
 * @brief Output of generalized Kohn-Sham diagonalization and Fermi-Dirac occupation assembly.
 *
 * @par Theory
 * Bundles the chemical potential \f$\mu\f$, band energy \f$\mathrm{Tr}[D H]\f$, entropy
 * \f$-T S_{\text{el}}\f$, sparse density matrix \f$D\f$, energy-density matrix \f$E\f$,
 * and Mulliken atomic populations/moments.
 *
 * @par Algorithm
 * Returned by \c LapackEigenSolver::solve().
 *
 * @par Invariants
 * - \c dm_sparse.size() == \c nspin * pattern.nnz; \c edm_sparse the same, or empty when the
 *   solver was told not to build it (\c LapackEigenSolver::set_compute_edm).
 *
 * @par SIESTA/AE Mapping
 * Combines outputs of SIESTA \c diagk and \c fermid.
 */
struct EigenSolveResult {
    /// Chemical potential (Fermi energy) in Hartree.
    double fermi_energy_ha = 0.0;
    /// Band-structure energy \f$\mathrm{Tr}[D H]\f$ in Hartree.
    double band_energy_ha = 0.0;
    /// Electronic entropy free-energy term \f$-T S_{\text{el}} \le 0\f$ in Hartree.
    double entropy_ha = 0.0;
    /// Integrated electron count \f$\sum w_k f\f$.
    double total_electrons = 0.0;
    /// Sparse real-space density matrix \f$D\f$ of length \c nspin * pattern.nnz.
    std::vector<double> dm_sparse;
    /// Sparse real-space energy-density matrix \f$E\f$ of length \c nspin * pattern.nnz.
    std::vector<double> edm_sparse;
    /// Per-atom Mulliken gross electron populations (length \c n_atoms).
    std::vector<double> mulliken_charges;
    /// Per-atom Mulliken spin moments \f$(0, 0, q_\uparrow - q_\downarrow)\f$ (length \c n_atoms).
    std::vector<std::array<double, 3>> magnetic_moments;
    /// Sorted Kohn-Sham eigenvalues ordered `[spin][k][orb]` in Hartree.
    std::vector<double> eigenvalues;
};

/// The overlap S(k) is not positive definite for a factorization on the device (device-factor
/// mode, \c LapackEigenSolver::set_device_factor); callers may redo the k-points on the host,
/// whose Lowdin fallback handles it.
class OverlapFactorError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/**
 * @brief Cached per-k-point overlap factorization for repeated SCF Hamiltonian solves.
 *
 * @par Theory
 * Stores either Cholesky factor \f$L(\mathbf{k})\f$ (\f$S = L L^\dagger\f$) or Lowdin factor
 * \f$X(\mathbf{k}) = S(\mathbf{k})^{-1/2}\f$, precomputed once per atomic geometry.
 *
 * @par Algorithm
 * Uses real buffers when \c is_real_k is true (\f$2\mathbf{k} \in \mathbb{Z}^3\f$) and complex
 * buffers otherwise.
 *
 * @par Invariants
 * - Either `chol_real` / `lowdin_real` (if `is_real_k`) or `chol_cplx` / `lowdin_cplx` is sized
 *   `n_orb * n_orb`.
 *
 * @par SIESTA/AE Mapping
 * Eliminates repeated \f$S(\mathbf{k})\f$ factorizations (jsiesta D-032/D-033).
 */
struct PreparedKOverlap {
    /// Fractional reciprocal wavevector.
    std::array<double, 3> k_frac = {0.0, 0.0, 0.0};
    /// Brillouin-zone quadrature weight.
    double weight = 1.0;
    /// True when \f$2\mathbf{k} \in \mathbb{Z}^3\f$ so Bloch matrices are real symmetric.
    bool is_real_k = true;
    /// True if Cholesky succeeded; false when Lowdin \f$S^{-1/2}\f$ fallback is active.
    bool use_cholesky = true;
    /// Reciprocal condition number of \f$S(\mathbf{k})\f$: LAPACK 1-norm estimate after Cholesky
    /// (\c dpocon_ / \c zpocon_), exact \f$\lambda_{\min}/\lambda_{\max}\f$ in the Lowdin fallback.
    double s_rcond = 1.0;
    /// Cached real column-major Cholesky factor \f$L\f$ (if \c is_real_k and \c use_cholesky).
    std::vector<double> chol_real;
    /// Cached real column-major Lowdin matrix \f$S^{-1/2}\f$ (if \c is_real_k and \c
    /// !use_cholesky).
    std::vector<double> lowdin_real;
    /// Cached complex column-major Cholesky factor \f$L\f$ (if \c !is_real_k and \c use_cholesky).
    std::vector<std::complex<double>> chol_cplx;
    /// Cached complex column-major Lowdin matrix \f$S^{-1/2}\f$ (if \c !is_real_k and \c
    /// !use_cholesky).
    std::vector<std::complex<double>> lowdin_cplx;
    /// Frozen core (A7): \f$S_{cc}^{-1}\f$ (\f$n_c \times n_c\f$) and
    /// \f$Z = S_{cc}^{-1} S_{cv}\f$ (\f$n_c \times n_v\f$), real or complex as \c is_real_k; the
    /// Cholesky factor in \c chol_real / \c chol_cplx is then that of the reduced valence overlap
    /// \f$\tilde S = S_{vv} - S_{vc} Z\f$ (\f$n_v \times n_v\f$).
    std::vector<double> fc_sinv_real;
    /// See \c fc_sinv_real.
    std::vector<double> fc_z_real;
    /// See \c fc_sinv_real.
    std::vector<std::complex<double>> fc_sinv_cplx;
    /// See \c fc_sinv_real.
    std::vector<std::complex<double>> fc_z_cplx;
    /// Device-factor mode (\c LapackEigenSolver::set_device_factor): S(k) kept dense in
    /// \c s_real / \c s_cplx and factored on the device at every solve; no host factor, and
    /// \c s_rcond is not estimated (left at 1).
    bool device_factor = false;
    /// Dense S(k), column-major (device-factor mode, real k).
    std::vector<double> s_real;
    /// Dense S(k), column-major (device-factor mode, complex k).
    std::vector<std::complex<double>> s_cplx;
};

/**
 * @brief OpenBLAS/LAPACK generalized Hermitian eigensolver implementing \c core::IEigenSolver.
 *
 * @par Theory
 * Performs once-per-geometry \f$S(\mathbf{k})\f$ orthogonalization factor caching followed by
 * repeated orthogonalized \c dsyevd_ / \c zheevd_ diagonalizations per SCF step.
 *
 * @par Algorithm
 * Call \c prepare() whenever geometry or overlap changes, then \c solve() on each SCF iteration.
 *
 * Frozen core (OPEN_ISSUES A7; orbitals flagged in \c BasisData::is_frozen_orb): the span of the
 * frozen core orbitals \f$\{\chi_c\}\f$ is kept fully occupied and the valence states are
 * solved in its orthogonal complement. With \f$Q = (I_v;\,-Z)\f$, \f$Z = S_{cc}^{-1}S_{cv}\f$,
 * the valence problem is \f$Q^\dagger H Q\,x = \varepsilon\,Q^\dagger S Q\,x\f$ and the states
 * \f$c = Qx\f$ satisfy \f$S_{c\cdot}\,c = 0\f$ exactly. The density matrix is
 * \f$D = D_c + D_v\f$ with \f$D_c = S_{cc}^{-1}\f$ (one electron per spin and core orbital), so
 * the energy is the all-electron functional at a constrained density and is never below the
 * all-electron energy in the same basis. The energy-density matrix for forces and stress is
 * \f$E = D_c H D_c + D_c H D_v + D_v H D_c + \sum_m f_m \varepsilon_m c_m c_m^\dagger\f$
 * (envelope theorem with the core coefficients held fixed).
 *
 * @par Invariants
 * - \c backend_name() returns `"openblas_lapack"`.
 * - Satisfies \c core::EigenSolver concept.
 *
 * @par SIESTA/AE Mapping
 * Implements SIESTA generalized KS solver + jsiesta real Gamma/zone-boundary optimization.
 */
/// Route of the generalized eigenproblems (SCF and band stages): \c Base host Cholesky factor and
/// host triangular solves around the dense eigensolver; \c Cpu adds k-parallel host work
/// (\c LapackEigenSolver::set_parallel_k); \c Gpu solves \f$H x = \varepsilon S x\f$ on the device
/// (\c LapackEigenSolver::set_device_factor); \c Both combines them. The GPU part is inactive where
/// the dense problems stay on LAPACK, so \c Both acts as \c Cpu on host-only runs.
enum class EigenRoute { Base, Cpu, Gpu, Both };

/// Process-wide route new \c LapackEigenSolver objects start from (default \c Both: on H100,
/// Si-64 DZP with 200 band k-points, 24.3 s -> 5.0 s on the device and 44.9 s -> 18.5 s with the
/// host eigensolver). The engine sets it from \c SIESTA_KOKKOS_EIGEN_ROUTE.
void set_default_eigen_route(EigenRoute route) noexcept;

/// Current process-wide default route (\c set_default_eigen_route).
[[nodiscard]] EigenRoute default_eigen_route() noexcept;

/// Parses "base", "cpu", "gpu" or "both"; throws \c std::invalid_argument otherwise.
[[nodiscard]] EigenRoute parse_eigen_route(std::string_view name);

/// Lower-case name of \p route ("base", "cpu", "gpu", "both").
[[nodiscard]] const char* eigen_route_name(EigenRoute route) noexcept;

class LapackEigenSolver : public core::IEigenSolver {
public:
    /// Return active linear-algebra backend identifier.
    [[nodiscard]] std::string backend_name() const override;

    /**
     * @brief Precompute Bloch overlap factors \f$L(\mathbf{k})\f$ for the current geometry.
     *
     * @par Theory
     * Assembles \f$S(\mathbf{k}) = \sum_{\mathbf{T}} e^{+i2\pi\mathbf{k}\cdot\mathbf{T}}
     * S(\mathbf{T})\f$ and computes Cholesky/Lowdin factors once per geometry.
     *
     * @par Algorithm
     * Attempts \c dpotrf_ / \c zpotrf_, falling back cleanly to eigendecomposed \f$S^{-1/2}\f$
     * when minimum eigenvalue falls below Cholesky threshold.
     *
     * @param structure Validated unit-cell geometry.
     * @param basis Validated orbital basis metadata.
     * @param pattern Validated CSR sparsity pattern.
     * @param s_sparse Sparse overlap matrix of length \c pattern.nnz.
     * @param kgrid Reciprocal-space quadrature grid.
     *
     * @par Invariants
     * - Throws \c std::runtime_error if \f$S(\mathbf{k})\f$ is singular (\f$\lambda_{\min} \le
     *   10^{-12}\f$).
     *
     * @par SIESTA/AE Mapping
     * Equivalent to one-time overlap factorization in jsiesta D-032.
     */
    void prepare(const core::Structure& structure, const core::BasisData& basis,
                 const core::SparsePattern& pattern, const std::vector<double>& s_sparse,
                 const KPointGrid& kgrid);

    /**
     * @brief Factor the overlap at new k-points for the geometry, pattern, overlap and frozen core
     * of the last \c prepare() (band chunks; review T-4).
     *
     * Skips the invariant setup (copies of basis, pattern and overlap, translation table, frozen
     * core split); every change of those goes through \c prepare(). The k-points are factored in
     * parallel when LAPACK runs single-threaded (T-3); results equal a sequential \c prepare().
     *
     * @param kgrid Reciprocal-space points and weights.
     */
    void prepare_kpoints(const KPointGrid& kgrid);

    /**
     * @brief Solve \f$H(\mathbf{k}) C = S(\mathbf{k}) C \varepsilon\f$ and build sparse \f$D, E\f$.
     *
     * @par Theory
     * Solves per spin and k-point, finds Fermi level \f$\mu\f$ for \p n_electrons at electronic
     * temperature \p temp_k, and constructs sparse density and energy-density matrices plus
     * Mulliken populations.
     *
     * @par Algorithm
     * Uses real arithmetic at half-integer k-points (`dsyevd_`), complex Hermitian (`zheevd_`)
     * otherwise, and safeguarded Fermi-Dirac bisection.
     *
     * @param h_sparse Sparse real-space Hamiltonian of length \c nspin * pattern.nnz.
     * @param nspin Spin channels (`1` unpolarized or `2` collinear).
     * @param n_electrons Target total electron count (frozen core electrons included; they occupy
     *        the frozen core span and the rest fill the valence states).
     * @param temp_k Electronic Fermi-Dirac smearing temperature (Kelvin).
     * @return Populated \c EigenSolveResult.
     *
     * @par Invariants
     * - Throws if \c prepare() has not been called or sizes mismatch.
     *
     * @par SIESTA/AE Mapping
     * Replaces SIESTA \c diagk + \c fermid + \c dm_construct.
     */
    [[nodiscard]] EigenSolveResult solve(const std::vector<double>& h_sparse, int nspin,
                                         double n_electrons, double temp_k) const;

    /**
     * @brief Eigenvalues only of \f$H(\mathbf{k}) C = S(\mathbf{k}) C \varepsilon\f$ at the
     * prepared k-points (band structures; review S-5).
     *
     * @par Algorithm
     * The diagonalisation of \c solve() (same overlap factors, Lowdin fallback and frozen-core
     * reduction) with \c jobz = 'N' (cuSOLVER \c NOVECTOR on the device); no eigenvectors,
     * occupations, density matrices or Mulliken populations.
     *
     * @param h_sparse Sparse real-space Hamiltonian, as for \c solve().
     * @param nspin Spin mode, as for \c solve().
     * @return Eigenvalues in Hartree, flat `[block][k][state]` in the order of
     *         \c EigenSolveResult::eigenvalues (valence states only with a frozen core).
     *
     * @par Invariants
     * - Equal to \c solve().eigenvalues to rounding (the LAPACK drivers differ only in whether
     *   vectors are formed).
     *
     * @par SIESTA/AE Mapping
     * SIESTA \c bands (eigenvalues only at the band-line k-points).
     */
    [[nodiscard]] std::vector<double> eigenvalues(const std::vector<double>& h_sparse,
                                                  int nspin) const;

    /// Where the dense eigen-decompositions run (R-E2 follow-up): \c Auto uses the GPU (cuSOLVER)
    /// on CUDA builds for dimensions of at least \c kDeviceEigenMinDim, \c Device for every
    /// dimension, \c Host always LAPACK. Without cuSOLVER everything stays on LAPACK.
    void set_backend(core::EigenBackend backend) noexcept { backend_ = backend; }

    /// Whether \c solve() builds the energy-density matrix \c edm_sparse (default true). Off for
    /// runs without forces or stress, where nothing reads it: one GEMM per (spin, k) and its
    /// sparse accumulation fewer; \c edm_sparse is then empty (review S-6).
    void set_compute_edm(bool on) noexcept { compute_edm_ = on; }

    /// Use the Lowdin \f$S(\mathbf{k})^{-1/2}\f$ factor at every k-point instead of Cholesky
    /// (default false; takes effect at the next \c prepare()). For tests and diagnostics: the
    /// fallback otherwise runs only when Cholesky fails with \f$\lambda_{\min} > 10^{-12}\f$,
    /// which no realistic overlap reaches (review S-5). The frozen-core reduction always uses
    /// Cholesky of its reduced valence overlap.
    void set_force_lowdin(bool on) noexcept { force_lowdin_ = on; }

    /// Device-factor mode (default from \c default_eigen_route(): on for \c Gpu and \c Both; next
    /// \c prepare_kpoints()): keep S(k) dense and solve
    /// \f$H x = \varepsilon S x\f$ with cuSOLVER sygvd/hegvd per k-point (factorization, reduction
    /// and eigensolver on the GPU) instead of a host Cholesky factor and host triangular solves.
    /// Only for collinear runs without a frozen core on builds with cuSOLVER where the dense
    /// problems go to the device; otherwise ignored. A non-positive-definite S(k) throws
    /// \c OverlapFactorError (redo on the host). Non-collinear solves keep the host Cholesky route
    /// (factor computed per solve from the dense S(k)); the driver turns the mode off for them.
    void set_device_factor(bool on) noexcept { device_factor_ = on; }

    /// k-parallel host work for large problems (default from \c default_eigen_route(): on for
    /// \c Cpu and \c Both): factor the k-points of
    /// \c prepare_kpoints() concurrently with one LAPACK thread each when there are at least as
    /// many k-points as the threaded LAPACK would use (scratch within 2 GiB), and with device
    /// eigensolves run the per-(spin, k) host work (assembly, reduction) in host worker threads
    /// while other k-points use the GPU (device calls serialized).
    void set_parallel_k(bool on) noexcept { parallel_k_ = on; }

    /// Whether device-factor preparation still estimates the conditioning of S(k) with a host
    /// Cholesky factor that is not kept (default true: \c min_overlap_rcond() stays meaningful,
    /// and a k-point whose S(k) is not positive definite takes the host path). Band stages, which
    /// do not report it, turn it off.
    void set_estimate_rcond(bool on) noexcept { estimate_rcond_ = on; }

    /// Current \c set_device_factor() and \c set_parallel_k() settings.
    [[nodiscard]] bool device_factor() const noexcept { return device_factor_; }
    [[nodiscard]] bool parallel_k() const noexcept { return parallel_k_; }

    /// Smallest problem dimension diagonalised on the GPU under \c EigenBackend::Auto.
    static constexpr int kDeviceEigenMinDim = 1024;

    /// Whether a problem of dimension \p dim is diagonalised on the device.
    [[nodiscard]] bool uses_device_eigen(int dim) const noexcept;

    /// Dimension of the dense eigenproblems after \c prepare(): \c n_orb (twice for spinors), or
    /// the valence count with a frozen core (dispatch of threads and cuSOLVER; review T-5).
    [[nodiscard]] int solve_dimension(int nspin) const noexcept;

    /// Smallest reciprocal condition number of \f$S(\mathbf{k})\f$ over the prepared k-points
    /// (OPEN_ISSUES A11: near-linear dependence of large bases); 1 before \c prepare().
    [[nodiscard]] double min_overlap_rcond() const noexcept {
        double r = 1.0;
        for (const auto& pk : prepared_) {
            r = std::min(r, pk.s_rcond);
        }
        return r;
    }

    /// Number of frozen core orbitals per cell (0 without frozen core).
    [[nodiscard]] int n_frozen_orbitals() const noexcept {
        return static_cast<int>(core_idx_.size());
    }

    /// Number of prepared k-points that fell back from Cholesky to Lowdin \f$S^{-1/2}\f$.
    [[nodiscard]] int n_lowdin_fallbacks() const noexcept {
        int n = 0;
        for (const auto& pk : prepared_) {
            n += pk.use_cholesky ? 0 : 1;
        }
        return n;
    }

    /// Return read-only access to cached per-k-point overlap factors.
    [[nodiscard]] const std::vector<PreparedKOverlap>& prepared_overlaps() const noexcept {
        return prepared_;
    }

private:
    /// Eigenpairs of one (spin, k) block (defined in eigensolver.cpp).
    struct SolvedState;
    /// The (spin, k) eigen-decompositions shared by solve() and eigenvalues(); eigenvectors and
    /// frozen-core terms only when \p vectors.
    [[nodiscard]] std::vector<SolvedState> diagonalize(const std::vector<double>& h_sparse,
                                                       int nspin, bool vectors) const;

    core::EigenBackend backend_ = core::EigenBackend::Auto;
    bool force_lowdin_ = false;
    bool compute_edm_ = true;
    bool is_prepared_ = false;
    bool has_system_ = false; ///< Geometry, pattern and overlap set by prepare() (T-4).
    bool device_factor_ = default_eigen_route() == EigenRoute::Gpu ||
                          default_eigen_route() == EigenRoute::Both; ///< set_device_factor()
    bool estimate_rcond_ = true;                                     ///< set_estimate_rcond()
    bool parallel_k_ = default_eigen_route() == EigenRoute::Cpu ||
                       default_eigen_route() == EigenRoute::Both; ///< set_parallel_k()
    core::Structure structure_;
    core::BasisData basis_;
    core::SparsePattern pattern_;
    /// Index into \c shifts_ of each CSR edge's lattice translation; Bloch phases are evaluated
    /// once per distinct translation instead of once per matrix element (D-022).
    std::vector<int> edge_shift_;
    /// Distinct lattice translations of \c pattern_.
    std::vector<std::array<int, 3>> shifts_;
    std::vector<double> s_sparse_;
    std::vector<PreparedKOverlap> prepared_;
    /// \c KPointGrid::time_reversal_folded of the prepared grid.
    bool tr_folded_ = false;
    /// Frozen core: valence and frozen core orbital indices (both empty without frozen core).
    std::vector<int> val_idx_;
    std::vector<int> core_idx_;
};

/// Cumulative seconds of this process in the dense eigen-decompositions (review T-6): \c dense_s
/// is the time inside the LAPACK or cuSOLVER calls (summed over host threads when (spin, k) solves
/// run in parallel); the \c device_* parts split cuSOLVER calls into buffer setup, host-to-device
/// copy, solve and device-to-host copy. The rest of a solve (Bloch assembly, Cholesky transforms,
/// back-transformation, occupations, density matrices) is the eigensolver time minus \c dense_s.
struct EigenStageTimes {
    double dense_s = 0.0;        ///< Inside syevd/heevd (host or device).
    double device_alloc_s = 0.0; ///< cuSOLVER handle, workspace query and buffer growth.
    double device_h2d_s = 0.0;   ///< Matrix upload.
    double device_solve_s = 0.0; ///< cuSOLVER syevd/heevd to completion.
    double device_d2h_s = 0.0;   ///< Eigenvectors and eigenvalues download.
    double assemble_s = 0.0;     ///< Dense Bloch H(k) (and S(k) in device-factor mode), collinear.
    double reduce_s = 0.0;       ///< Host reduction L^-1 H L^-H (or Lowdin) and symmetrization.
    double prepare_s = 0.0;      ///< Overlap preparation (prepare_kpoints), wall time.
};

/// Snapshot of the process-wide \c EigenStageTimes (differences of two snapshots time a stage).
[[nodiscard]] EigenStageTimes eigen_stage_times() noexcept;

} // namespace siesta_kokkos::scf
