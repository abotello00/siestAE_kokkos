/**
 * @file mixer.hpp
 * @brief Krylov, Broyden, and ADIIS SCF mixers with decoupled spin and deterministic SVD (D-007).
 *
 * @par Theory
 * Accelerates fixed-point convergence \f$x = \mathcal{F}(x)\f$ over bounded Krylov history pairs
 * \f$\{x_j, F_j = \mathcal{F}(x_j) - x_j\}\f$:
 * - **Scale-Invariant Multiplicative Tikhonov-Pulay:** Regularizes normalized residual Gram
 *   matrices via \f$G + \lambda \operatorname{diag}(G) + 10^{-14} I\f$ solved with
 *   deterministic SVD pseudoinversion.
 * - **Johnson Modified Broyden:** Secant inverse-Jacobian update with multiplicative
 *   \f$w_0 = 0.01\f$ regularization.
 * - **ADIIS-to-Tikhonov-Pulay Hybrid:** Simplex-constrained augmented-Roothaan-Hall energy
 *   minimization blending into Tikhonov-Pulay as residual falls from `0.1` to `1e-4` Ha.
 * - **Decoupled Charge/Spin Preconditioning:** Transforms `(up, dn)` to `(Q = up + dn, M = up -
 *   dn)` with `w_charge = w_cur`, `w_spin = 1.6 * w_cur`, and phase-locked Krylov weights.
 *
 * @par Algorithm
 * Maintains rolling history buffers inside \c KrylovSCFMixer (\c ISCFMixer) with explicit support
 * for selective quarantine truncation and reset.
 *
 * @par Invariants
 * - Exact deterministic `1x1` SVD contract (`rank=0, inv=0` when `|A_00| <= tol`).
 * - Satisfies \c core::SCFMixer concept.
 *
 * @par SIESTA/AE Mapping
 * Native C++20 implementation replacing SIESTA \c mixer.F and mirroring \c jax_siesta.scf.mixer.
 */

#pragma once

#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <vector>

namespace siesta_kokkos::scf {

/**
 * @brief Output of deterministic Gram-matrix SVD pseudoinversion.
 *
 * @par Theory
 * Holds status flag, numerical rank, singular values, and column-major pseudoinverse \f$G^+\f$.
 *
 * @par Algorithm
 * Returned by \c deterministic_svd_pinv().
 *
 * @par Invariants
 * - \c info == 0 for valid finite inputs including identically zero \f$1\times 1\f$ matrices.
 * - \c rank == 0 implies all entries of \c inv equal `0.0`.
 *
 * @par SIESTA/AE Mapping
 * Enforces \c scf_params \c 0001-mixing-initialize-scalar-svd.patch.
 */
struct DeterministicSvdResult {
    /// LAPACK / contract completion status (`0` on success).
    int info = 0;
    /// Effective numerical rank above singular-value threshold.
    int rank = 0;
    /// Column-major `m x m` pseudoinverse matrix.
    std::vector<double> inv;
    /// Descending singular values of length `m`.
    std::vector<double> singular_values;
};

/**
 * @brief Compute deterministic SVD pseudoinverse of an `m x m` column-major Gram matrix.
 *
 * @par Theory
 * Explicitly handles \f$m = 1\f$ (`rank=0, inv=0` when `|A_{00}| <= svd_tol`, preventing
 * uninitialized BLAS outputs on zero initial scalar residuals) and uses LAPACK `dgesvd_` for
 * \f$m \ge 2\f$.
 *
 * @par Algorithm
 * Thresholds singular values below \c svd_tol * max(1.0, s_max) (or \c svd_tol when \f$m=1\f$).
 *
 * @param m Matrix dimension (`m >= 1`).
 * @param gram Column-major `m x m` matrix entries.
 * @param svd_tol Relative singular-value cutoff tolerance.
 * @return Populated \c DeterministicSvdResult.
 *
 * @par Invariants
 * - Deterministic for degenerate or zero singular values.
 *
 * @par SIESTA/AE Mapping
 * Mirrors \c _deterministic_svd_pinv_arrays in \c jsiesta.
 */
[[nodiscard]] DeterministicSvdResult deterministic_svd_pinv(int m, const std::vector<double>& gram,
                                                            double svd_tol = 1.0e-12);

/**
 * @brief Adaptive Krylov/Quasi-Newton SCF mixer implementing \c core::ISCFMixer.
 *
 * @par Theory
 * Supports \c TikhonovPulay, \c Broyden, and \c AdiisToPulay mixing on flat real-space sparse
 * Hamiltonian or density arrays (`nspin * n_edges`), with coupled or decoupled charge/spin
 * preconditioning.
 *
 * @par Algorithm
 * Stores up to \c max_hist recent pairs `(x_in, x_out - x_in)` (plus `(d_out, x_out, energy)` for
 * ADIIS)
 * and computes optimal extrapolated next iterate \f$x_{n+1}\f$.
 *
 * @par Invariants
 * - Satisfies \c core::SCFMixer concept (`reset()` restores cold-start empty history).
 * - First step (\c m == 1) always performs pure damped update `x_in + W * (x_out - x_in)`.
 *
 * @par SIESTA/AE Mapping
 * Native C++20 counterpart of \c jax_siesta.scf.mixer.
 */
class KrylovSCFMixer : public core::ISCFMixer {
public:
    /**
     * @brief Construct a Krylov SCF mixer with bounded history and spin preconditioning.
     *
     * @par Theory
     * Configures the Krylov extrapolation strategy, charge/spin decoupling, and Tikhonov / SVD
     * regularization parameters.
     *
     * @par Algorithm
     * Initializes empty rolling history buffers of capacity \p max_hist.
     *
     * @param kind Mixer algorithm (`TikhonovPulay`, `Broyden`, or `AdiisToPulay`).
     * @param nspin Spin mode (`1`, `2`, `4`, or `8`; internal channel count is `6` for `4`/`8`).
     * @param n_edges Sparse edge count per spin channel (`pattern.nnz`).
     * @param spin_mode Charge/spin preconditioning strategy (`Coupled` or `Decoupled`).
     * @param max_hist Maximum stored Krylov vectors (`>= 1`).
     * @param tikhonov_reg Scale-invariant diagonal regularization weight.
     * @param svd_tol SVD singular-value cutoff.
     *
     * @par Invariants
     * - Throws \c std::invalid_argument on invalid \p nspin, \p n_edges, or \p max_hist.
     *
     * @par SIESTA/AE Mapping
     * Equivalent to configuring \c SCFMixer in \c jsiesta.
     */
    KrylovSCFMixer(core::MixerKind kind, int nspin, int n_edges,
                   core::SpinMixingMode spin_mode = core::SpinMixingMode::Decoupled,
                   int max_hist = 8, double tikhonov_reg = 1.0e-3, double svd_tol = 1.0e-12);

    /// Clear Krylov history and restore cold-start empty state.
    void reset() override;

    /**
     * @brief Keep only the \p keep most recent Krylov history entries (trust-region quarantine).
     *
     * @par Theory
     * Discards stale Krylov secant pairs after consecutive trust-region divergences without
     * throwing away the newest gradient information.
     *
     * @par Algorithm
     * Erases the oldest `history_size() - keep` entries from rolling buffers.
     *
     * @param keep Number of newest history vectors to retain (`>= 1`).
     *
     * @par Invariants
     * - `history_size() <= keep` upon return.
     *
     * @par SIESTA/AE Mapping
     * Mirrors adaptive history quarantine in \c jsiesta.scf.controller.
     */
    void quarantine_to_recent(int keep = 2);

    /// Return current number of stored history entries.
    [[nodiscard]] int history_size() const noexcept { return static_cast<int>(hist_x_.size()); }

    /**
     * @brief Advance one SCF mixing step given current iterate pair \p x_in and \p x_out.
     *
     * @par Theory
     * Extrapolates optimal next fixed-point guess \f$x_{\text{next}}\f$ in charge/spin coordinates
     * weighted by instantaneous adaptive damping \p w_cur.
     *
     * @par Algorithm
     * Appends `(x_in, x_out - x_in)` to rolling buffers, solves the Pulay / Broyden / ADIIS-hybrid
     * system, and transforms back to `(up, dn)` if decoupled.
     *
     * @param x_in Input vector for current iteration (`nspin * n_edges`).
     * @param x_out Output vector produced by Kohn-Sham evaluation (`nspin * n_edges`).
     * @param w_cur Instantaneous base preconditioner weight in `(0, 1]`.
     * @param d_out Optional output density matrix for `AdiisToPulay` (`nspin * n_edges` or
     *        nullptr).
     * @param energy_ha Optional Kohn-Sham energy at `d_out` in Hartree (for `AdiisToPulay`).
     * @return Mixed vector `x_next` of length `nspin * n_edges`.
     *
     * @par Invariants
     * - Returns `x_in + W * (x_out - x_in)` whenever `history_size() == 1`.
     *
     * @par SIESTA/AE Mapping
     * Replaces \c mixer_step in \c jsiesta.scf.mixer.
     */
    [[nodiscard]] std::vector<double> step(const std::vector<double>& x_in,
                                           const std::vector<double>& x_out, double w_cur,
                                           const std::vector<double>* d_out = nullptr,
                                           double energy_ha = 0.0);

private:
    core::MixerKind kind_;
    int nspin_;
    int n_edges_;
    core::SpinMixingMode spin_mode_;
    int max_hist_;
    double tikhonov_reg_;
    double svd_tol_;

    std::vector<std::vector<double>> hist_x_;
    std::vector<std::vector<double>> hist_f_;
    std::vector<std::vector<double>> hist_d_;
    /// Output Hamiltonians H[D_out] (ADIIS Fock matrices), with \c hist_d_.
    std::vector<std::vector<double>> hist_fock_;
    std::vector<double> hist_e_;
};

} // namespace siesta_kokkos::scf
