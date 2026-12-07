/**
 * @file concepts.hpp
 * @brief C++20 compile-time concepts and virtual protocol seams for modular KS-DFT extensions
 * (D-005).
 *
 * @par Theory
 * Mirrors \c jsiesta's \c typing.Protocol architecture in C++20 so new physics (DFT+U, RI-V exact
 * exchange, BdG Nambu pairing, or linear-scaling solvers) can plug into the SCF loop cleanly
 * without modifying core kernels or introducing global mutable state.
 *
 * @par Algorithm
 * Defines both zero-overhead C++20 \c concept predicates (for template/Kokkos kernel dispatch)
 * and polymorphic \c I* abstract interfaces (for runtime strategy selection).
 *
 * @par Invariants
 * - Every interface operates solely on explicit immutable/stateful value structs in Hartree atomic
 * units.
 *
 * @par SIESTA/AE Mapping
 * Direct C++20 translation of \c jax_siesta/core/protocols.py.
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"

#include <concepts>
#include <string>
#include <vector>

namespace siesta_kokkos::core {

/**
 * @brief Result bundle for two-center overlap and non-relativistic kinetic evaluation.
 *
 * @par Theory
 * Holds sparse overlap \f$S_{\mu\nu}\f$ and non-relativistic kinetic \f$T_{\mu\nu}\f$ values
 * indexed identically to \c SparsePattern.
 *
 * @par Algorithm
 * Returned by \c TwoCenterIntegrals::evaluate().
 *
 * @par Invariants
 * - \c overlap.size() == \c kinetic.size() == \c pattern.nnz.
 *
 * @par SIESTA/AE Mapping
 * Replaces sparse \c S and \c T outputs from \c matel / \c kinefsm.
 */
struct TwoCenterResult {
    /// Sparse overlap matrix values matching \c SparsePattern::nnz.
    std::vector<double> overlap;
    /// Sparse non-relativistic kinetic matrix values matching \c SparsePattern::nnz.
    std::vector<double> kinetic;
};

/**
 * @brief Pointwise exchange-correlation output bundle in Hartree atomic units.
 *
 * @par Theory
 * Holds pointwise energy density \f$e_{\text{xc}} = n\varepsilon_{\text{xc}}\f$ and partial
 * derivatives \f$(v_\rho, v_\sigma, v_\tau)\f$.
 *
 * @par Algorithm
 * Returned by \c ExchangeCorrelation::evaluate_pointwise().
 *
 * @par Invariants
 * - Zero NaNs for vacuum densities \f$n \to 0\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c libgridxc pointwise energy and potential buffers.
 */
struct XCPointwiseResult {
    /// Energy density \f$e_{\text{xc}} = n\,\varepsilon_{\text{xc}}\f$ per quadrature point.
    std::vector<double> exc_density;
    /// Spin-resolved density derivatives \f$v_{\rho,\sigma} = \partial e_{\text{xc}}/\partial
    /// n_\sigma\f$.
    std::vector<double> v_rho;
    /// Spin-resolved gradient invariant derivatives \f$v_{\sigma,ss'}\f$.
    std::vector<double> v_sigma;
    /// Spin-resolved kinetic-energy-density derivatives \f$v_{\tau,\sigma}\f$ (meta-GGA).
    std::vector<double> v_tau;
};

/**
 * @brief Dispersion energy, atomic forces, and virial stress result.
 *
 * @par Theory
 * Encapsulates Grimme DFT-D3(BJ) or non-local rVV10 dispersion contributions in atomic units.
 *
 * @par Algorithm
 * Returned by \c DispersionModel::evaluate().
 *
 * @par Invariants
 * - Forces obey \f$\sum_I \mathbf{F}_I = \mathbf{0}\f$ up to floating-point rounding.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c m_dftd3 dispersion outputs.
 */
struct DispersionResult {
    /// Dispersion energy in Hartree.
    double energy = 0.0;
    /// Dispersion atomic forces in Hartree/Bohr.
    std::vector<std::array<double, 3>> forces;
    /// Dispersion stress tensor in Hartree/Bohr^3 (column-major 3x3).
    std::array<double, 9> stress = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

// ---------------------------------------------------------------------------
// C++20 Compile-Time Concepts (D-005)
// ---------------------------------------------------------------------------

/// Concept for all-electron species generation and unit-cell NAO basis construction.
template <typename T>
concept SpeciesAndBasis =
    requires(const T& impl, const std::string& sym, int z, const SCFConfig& cfg,
             const Structure& st, const std::vector<SpeciesData>& sp) {
        { impl.generate_species(sym, z, cfg) } -> std::same_as<SpeciesData>;
        { impl.build_basis(st, sp) } -> std::same_as<BasisData>;
    };

/// Concept for symmetry-closed two-center integral evaluation (\f$S, T\f$).
template <typename T>
concept TwoCenterIntegrals = requires(const T& impl, const Structure& st, const BasisData& b,
                                      const SparsePattern& pat, const SCFConfig& cfg) {
    { impl.evaluate(st, b, pat, cfg) } -> std::same_as<TwoCenterResult>;
};

/// Concept for native crystal/magnetic symmetry and matrix projection
/// \f$\mathcal{P}_{\text{sym}}\f$.
template <typename T>
concept SymmetryEngine = requires(const T& impl, const Structure& st, const SCFConfig& cfg) {
    { impl.n_irreducible_atoms(st, cfg) } -> std::convertible_to<int>;
};

/// Concept for multi-center Becke/SSF grid construction and spatial batching.
template <typename T>
concept BeckeGridOps =
    requires(const T& impl, const Structure& st, const BasisData& b, const SCFConfig& cfg) {
        { impl.build_batch_plan(st, b, cfg) } -> std::same_as<GridBatchPlan>;
    };

/// Concept for neutral-atom + multipole radial Poisson + periodic Ewald electrostatics.
template <typename T>
concept MultipoleHartree = requires(const T& impl, const Structure& st, const SCFConfig& cfg) {
    { impl.l_max(cfg) } -> std::convertible_to<int>;
};

/// Concept for device-native or Libxc-backed exchange-correlation evaluation.
template <typename T>
concept ExchangeCorrelation =
    requires(const T& impl, const std::vector<double>& rho, const std::vector<double>& sigma,
             const std::vector<double>& tau, const SCFConfig& cfg) {
        { impl.evaluate_pointwise(rho, sigma, tau, cfg) } -> std::same_as<XCPointwiseResult>;
    };

/// Concept for dispersion energy/force/stress models (DFT-D3(BJ), rVV10).
template <typename T>
concept DispersionModel = requires(const T& impl, const Structure& st, const SCFConfig& cfg) {
    { impl.evaluate(st, cfg) } -> std::same_as<DispersionResult>;
};

/// Concept for dense/batched generalized Hermitian eigensolvers.
template <typename T>
concept EigenSolver = requires(const T& impl) {
    { impl.backend_name() } -> std::convertible_to<std::string>;
};

/// Concept for SCF density/Hamiltonian mixers (Tikhonov-Pulay, Broyden, ADIIS).
template <typename T>
concept SCFMixer = requires(T& impl) {
    { impl.reset() } -> std::same_as<void>;
};

/// Concept for post-SCF \c DM_out observable, force, and stress evaluation.
template <typename T>
concept ObservableEvaluator =
    requires(const T& impl, const Structure& st, const SCFConfig& cfg, const SCFState& state) {
        { impl.evaluate_post_scf(st, cfg, state) } -> std::same_as<Observables>;
    };

// ---------------------------------------------------------------------------
// Virtual Runtime Protocol Interfaces (D-005)
// ---------------------------------------------------------------------------

/**
 * @brief Virtual interface for all-electron species generation and NAO basis construction.
 *
 * @par Theory
 * Encapsulates 1D logarithmic-grid radial AE/atomic-ZORA solving and confined NAO assembly.
 *
 * @par Algorithm
 * Pure stateless interface mapping element/config inputs to \c SpeciesData and \c BasisData.
 *
 * @par Invariants
 * - Generated species and basis must pass \c validate().
 *
 * @par SIESTA/AE Mapping
 * Mirrors \c jax_siesta.core.protocols.BasisAndPseudos for all-electron confined NAOs.
 */
class ISpeciesAndBasis {
public:
    virtual ~ISpeciesAndBasis() = default;

    /// Generate confined all-electron \c SpeciesData for element \p symbol (\p atomic_number).
    [[nodiscard]] virtual SpeciesData generate_species(const std::string& symbol, int atomic_number,
                                                       const SCFConfig& config) const = 0;

    /// Construct unit-cell \c BasisData from \p structure and \p species list.
    [[nodiscard]] virtual BasisData build_basis(const Structure& structure,
                                                const std::vector<SpeciesData>& species) const = 0;
};

/**
 * @brief Virtual interface for two-center overlap and kinetic integrals.
 *
 * @par Theory
 * Evaluates sparse two-center \f$S\f$ and \f$T_{\text{nonrel}}\f$ over \c SparsePattern.
 *
 * @par Algorithm
 * Implementations compute irreducible pair orbits and rotate partners via Wigner-D matrices.
 *
 * @par Invariants
 * - Output vectors have exact length \c pattern.nnz.
 *
 * @par SIESTA/AE Mapping
 * Mirrors \c jax_siesta.core.protocols.TwoCenterIntegrals (\c matel, \c kinefsm).
 */
class ITwoCenterIntegrals {
public:
    virtual ~ITwoCenterIntegrals() = default;

    /// Evaluate sparse overlap and non-relativistic kinetic matrices.
    [[nodiscard]] virtual TwoCenterResult evaluate(const Structure& structure,
                                                   const BasisData& basis,
                                                   const SparsePattern& pattern,
                                                   const SCFConfig& config) const = 0;
};

/**
 * @brief Virtual interface for native \c spglib crystal/magnetic symmetry engine.
 *
 * @par Theory
 * Computes space/magnetic group operations, IBZ k-points, Wigner-D, SU(2), and
 * \f$\mathcal{P}_{\text{sym}}\f$.
 *
 * @par Algorithm
 * Calls \c spglib C API once per geometry to precompile static symmetry maps.
 *
 * @par Invariants
 * - \c n_irreducible_atoms >= 1 for non-empty structures.
 *
 * @par SIESTA/AE Mapping
 * Mirrors \c jax_siesta.core.protocols.SymmetryProjector.
 */
class ISymmetryEngine {
public:
    virtual ~ISymmetryEngine() = default;

    /// Return number of symmetry-irreducible atoms for \p structure under \p config.
    [[nodiscard]] virtual int n_irreducible_atoms(const Structure& structure,
                                                  const SCFConfig& config) const = 0;
};

/**
 * @brief Virtual interface for multi-center Becke/SSF grid generation and spatial batching.
 *
 * @par Theory
 * Builds atom-centered radial x Lebedev quadrature meshes and groups points into BLAS-3 tiles.
 *
 * @par Algorithm
 * Produces a validated \c GridBatchPlan with \c int64_t offsets.
 *
 * @par Invariants
 * - Returned \c GridBatchPlan passes \c validate().
 *
 * @par SIESTA/AE Mapping
 * Replaces uniform 3D grid partitioning in \c jsiesta (\c GridOps).
 */
class IBeckeGridOps {
public:
    virtual ~IBeckeGridOps() = default;

    /// Construct spatial \c GridBatchPlan for \p structure and \p basis.
    [[nodiscard]] virtual GridBatchPlan build_batch_plan(const Structure& structure,
                                                         const BasisData& basis,
                                                         const SCFConfig& config) const = 0;
};

/**
 * @brief Virtual interface for neutral-atom + multipole radial Poisson + Ewald solver.
 *
 * @par Theory
 * Solves the all-electron Hartree problem via neutral-atom screening and multipole decomposition.
 *
 * @par Algorithm
 * Exposes multipole truncation angular momentum and electrostatics evaluation hooks.
 *
 * @par Invariants
 * - \c l_max >= 0.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c poison.F / \c naefs.F with all-electron multipole + Ewald electrostatics.
 */
class IMultipoleHartree {
public:
    virtual ~IMultipoleHartree() = default;

    /// Return active multipole angular momentum cutoff \f$l_{\text{hartree}}\f$.
    [[nodiscard]] virtual int l_max(const SCFConfig& config) const = 0;
};

/**
 * @brief Virtual interface for device-native or Libxc-backed exchange-correlation functionals.
 *
 * @par Theory
 * Evaluates pointwise \f$e_{\text{xc}}\f$ and functional derivatives \f$(v_\rho, v_\sigma,
 * v_\tau)\f$.
 *
 * @par Algorithm
 * Dispatches to device-native Kokkos kernels or linked Libxc backend.
 *
 * @par Invariants
 * - Zero NaNs for vacuum densities \f$\rho \to 0\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c libgridxc and \c jax_siesta.xc.functional.
 */
class IExchangeCorrelation {
public:
    virtual ~IExchangeCorrelation() = default;

    /// Evaluate pointwise XC energy density and derivatives.
    [[nodiscard]] virtual XCPointwiseResult evaluate_pointwise(const std::vector<double>& rho,
                                                               const std::vector<double>& sigma,
                                                               const std::vector<double>& tau,
                                                               const SCFConfig& config) const = 0;
};

/**
 * @brief Virtual interface for van der Waals dispersion models (DFT-D3(BJ), rVV10).
 *
 * @par Theory
 * Computes dispersion energy, atomic forces, and virial stress.
 *
 * @par Algorithm
 * Calls C-native \c simple-dftd3 or auxiliary-grid \c rVV10.
 *
 * @par Invariants
 * - Forces sum to zero (\f$\sum_I \mathbf{F}_I = \mathbf{0}\f$) up to rounding.
 *
 * @par SIESTA/AE Mapping
 * Mirrors \c jax_siesta.xc.dispersion.
 */
class IDispersionModel {
public:
    virtual ~IDispersionModel() = default;

    /// Evaluate dispersion energy, forces, and stress for \p structure.
    [[nodiscard]] virtual DispersionResult evaluate(const Structure& structure,
                                                    const SCFConfig& config) const = 0;
};

/**
 * @brief Virtual interface for dense/batched generalized Hermitian eigensolvers.
 *
 * @par Theory
 * Solves \f$H(\mathbf{k}) C(\mathbf{k}) = S(\mathbf{k}) C(\mathbf{k}) \varepsilon(\mathbf{k})\f$
 * using once-per-geometry Cholesky/Lowdin factorization of \f$S(\mathbf{k})\f$.
 *
 * @par Algorithm
 * Dispatches to cuSOLVER, rocSOLVER, oneMKL, or OpenBLAS/LAPACK.
 *
 * @par Invariants
 * - Uses real symmetric solver when \f$2\mathbf{k} \in \mathbb{Z}^3\f$ and \c nspin in \c {1, 2}.
 *
 * @par SIESTA/AE Mapping
 * Mirrors \c jax_siesta.scf.eigensolver.
 */
class IEigenSolver {
public:
    virtual ~IEigenSolver() = default;

    /// Return active linear-algebra eigensolver backend identifier.
    [[nodiscard]] virtual std::string backend_name() const = 0;
};

/**
 * @brief Virtual interface for SCF Krylov/Quasi-Newton mixers.
 *
 * @par Theory
 * Computes optimal extrapolated next Hamiltonian or density matrix from residual history.
 *
 * @par Algorithm
 * Maintains bounded Krylov history and supports deterministic reset on trust-region quarantine.
 *
 * @par Invariants
 * - \c reset() restores clean cold-start state.
 *
 * @par SIESTA/AE Mapping
 * Mirrors \c jax_siesta.scf.mixer and \c scf_params.
 */
class ISCFMixer {
public:
    virtual ~ISCFMixer() = default;

    /// Clear Krylov history and restore cold-start damping state.
    virtual void reset() = 0;
};

/**
 * @brief Virtual interface for post-SCF \c DM_out observable, force, and stress evaluation.
 *
 * @par Theory
 * Computes exact variational forces and stress at fixed converged \f$(D, E)\f$ after fresh
 * \c DM_out recomputation.
 *
 * @par Algorithm
 * Sets \c Observables::dm_out_recomputed = true only upon explicit post-SCF evaluation.
 *
 * @par Invariants
 * - Returned \c Observables passes \c Observables::validate().
 *
 * @par SIESTA/AE Mapping
 * Mirrors \c jax_siesta.observables and SIESTA \c post_scf_work.F.
 */
class IObservableEvaluator {
public:
    virtual ~IObservableEvaluator() = default;

    /// Evaluate post-SCF observables from converged \p state.
    [[nodiscard]] virtual Observables evaluate_post_scf(const Structure& structure,
                                                        const SCFConfig& config,
                                                        const SCFState& state) const = 0;
};

} // namespace siesta_kokkos::core
