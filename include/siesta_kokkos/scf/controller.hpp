/**
 * @file controller.hpp
 * @brief Native closed-loop adaptive SCF trust-region controller and outcome classifier (D-007).
 *
 * @par Theory
 * Implements the three cooperative SCF stability feedback loops from \c scf_params / \c jsiesta:
 * 1. **Stationary metric preservation:** Holds \f$w_{\text{cur}} = w_{\text{base}}\f$ fixed during
 *    early Krylov construction (`iscf <= 4`) and monotone contraction so secant pairs share a
 *    consistent metric.
 * 2. **Trust-region spike backoff & quarantine:** Detects severe residual spikes (`ratio_max > 3.0`
 *    with `dH > 0.25 eV`, or `ratio_D > 2.2 && ratio_H > 2.2` with `dH > 0.15 eV`), backs off
 *    \f$w_{\text{cur}} \leftarrow \max(w_{\min}, 0.65\,w_{\text{cur}})\f$, and requests selective
 *    Krylov quarantine after 3 consecutive severe spikes (`streak_bad >= 3`).
 * 3. **Monotonically non-increasing Fermi-surface smearing annealing:** Optionally elevates
 *    electronic temperature during early large-residual steps and strictly restores exact target
 *    temperature before convergence can be declared.
 *
 * @par Algorithm
 * Pure state-transition helper \c update_adaptive_state() updating \c AdaptiveControllerState and
 * checking strict convergence / numerical-breakdown criteria.
 *
 * @par Invariants
 * - Convergence NEVER triggers on iteration 1 (`iscf >= 2` required).
 * - Convergence NEVER triggers when instantaneous temperature deviates from exact target
 *   temperature.
 *
 * @par SIESTA/AE Mapping
 * Native C++20 counterpart of \c jax_siesta.scf.controller and \c scf_adaptive.lua.
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"

namespace siesta_kokkos::scf {

/**
 * @brief Mutable per-iteration adaptive controller state tracking damping, streaks, and
 * temperature.
 *
 * @par Theory
 * Holds instantaneous mixing weight \f$w_{\text{cur}}\f$, active electronic temperature \f$T_e\f$,
 * previous iteration residuals, and consecutive spike counter.
 *
 * @par Algorithm
 * Initialized once at cold start from \c SCFConfig::w_base and \c
 * SCFConfig::electronic_temperature_k.
 *
 * @par Invariants
 * - \c w_cur > 0.0 and \c active_temperature_k >= 0.0.
 *
 * @par SIESTA/AE Mapping
 * Mirrors adaptive controller fields stored in \c jsiesta \c SCFState.
 */
struct AdaptiveControllerState {
    /// Completed SCF iteration count (`0` before step 1).
    int iteration = 0;
    /// Base stationary linear mixing weight \f$w_{\text{base}}\f$.
    double w_base = 0.15;
    /// Instantaneous adaptive mixing weight \f$w_{\text{cur}}\f$.
    double w_cur = 0.15;
    /// Active Fermi-Dirac electronic temperature used for the current solve (Kelvin).
    double active_temperature_k = 300.0;
    /// Consecutive severe residual spike counter.
    int streak_bad = 0;
    /// Previous density-matrix residual norm.
    double prev_d_max = 1.0;
    /// Previous Hamiltonian residual norm (Hartree).
    double prev_h_max = 1.0;
    /// True if convergence criteria were satisfied at exact target temperature.
    bool converged = false;
    /// Current outcome status (`NotRun`, `Converged`, `NumericalBreakdown`, etc.).
    core::SCFOutcome outcome = core::SCFOutcome::NotRun;
};

/**
 * @brief Result returned by \c update_adaptive_state() for one completed SCF evaluation.
 *
 * @par Theory
 * Pairs the updated controller state with explicit flags signaling convergence or Krylov history
 * quarantine.
 *
 * @par Algorithm
 * Returned by value from \c update_adaptive_state().
 *
 * @par Invariants
 * - \c quarantine_history == true implies caller should prune mixer history to 2 recent entries.
 *
 * @par SIESTA/AE Mapping
 * Replaces `(state, converged, outcome)` return tuple of \c jsiesta.scf.controller.
 */
struct AdaptiveStepDecision {
    /// Updated controller state for next iteration.
    AdaptiveControllerState next_state;
    /// True if SCF converged on this iteration.
    bool converged = false;
    /// True if 3 consecutive severe spikes triggered Krylov history quarantine.
    bool quarantine_history = false;
    /// Step outcome (`Converged`, `NumericalBreakdown`, or `NotRun` while continuing).
    core::SCFOutcome outcome = core::SCFOutcome::NotRun;
};

/**
 * @brief Advance the closed-loop adaptive SCF controller by one iteration.
 *
 * @par Theory
 * Enforces non-finite breakdown detection, trust-region damping backoff, selective 3-spike
 * history quarantine, annealing temperature schedule restoration, and iteration-1 guard.
 *
 * @par Algorithm
 * Pure stateless transition function operating on \p state and step residuals `(d_max, h_max_ha,
 * e_diff_ha)`.
 *
 * @param state Controller state prior to step completion.
 * @param config Validated SCF configuration.
 * @param d_max Max-norm density-matrix residual \f$\|D_{\text{out}} - D_{\text{in}}\|_\infty\f$.
 * @param h_max_ha Max-norm Hamiltonian residual in Hartree.
 * @param e_diff_ha Absolute free-energy step change in Hartree.
 * @param e_tol_ha Free-energy convergence threshold in Hartree.
 * @param enable_adaptive Enable trust-region backoff and 3-spike quarantine.
 * @return Populated \c AdaptiveStepDecision.
 *
 * @par Invariants
 * - Non-finite `(d_max, h_max_ha, e_diff_ha)` immediately returns `NumericalBreakdown`.
 * - Convergence requires `iscf >= 2` and `used_temp_k == target_temp_k == next_temp_k`.
 *
 * @par SIESTA/AE Mapping
 * Direct C++20 translation of \c update_adaptive_state in \c jsiesta.scf.controller.
 */
[[nodiscard]] AdaptiveStepDecision update_adaptive_state(const AdaptiveControllerState& state,
                                                         const core::SCFConfig& config,
                                                         double d_max, double h_max_ha,
                                                         double e_diff_ha, double e_tol_ha = 1.0e-7,
                                                         bool enable_adaptive = true);

} // namespace siesta_kokkos::scf
