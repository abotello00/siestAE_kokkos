/**
 * @file controller.cpp
 * @brief Implementation of closed-loop adaptive SCF controller and outcome classifier.
 */

#include "siesta_kokkos/scf/controller.hpp"
#include "siesta_kokkos/core/constants.hpp"

#include <algorithm>
#include <cmath>

namespace siesta_kokkos::scf {

AdaptiveStepDecision update_adaptive_state(const AdaptiveControllerState& state,
                                           const core::SCFConfig& config, double d_max,
                                           double h_max_ha, double e_diff_ha, double e_tol_ha,
                                           bool enable_adaptive) {
    AdaptiveStepDecision out;
    out.next_state = state;

    if (!std::isfinite(d_max) || !std::isfinite(h_max_ha) || !std::isfinite(e_diff_ha)) {
        out.next_state.converged = false;
        out.next_state.outcome = core::SCFOutcome::NumericalBreakdown;
        out.converged = false;
        out.outcome = core::SCFOutcome::NumericalBreakdown;
        return out;
    }

    const int iscf = state.iteration + 1;
    const double target_k = config.electronic_temperature_k;
    const double w_base = state.w_base;
    double w_cur = state.w_cur;
    const double w_min = std::max(0.01, 0.2 * w_base);
    int streak_bad = state.streak_bad;
    bool quarantine = false;

    if (enable_adaptive && iscf > 4) {
        const double prev_d = std::max(state.prev_d_max, 1.0e-12);
        const double prev_h = std::max(state.prev_h_max, 1.0e-12);
        const double ratio_d = d_max / prev_d;
        const double ratio_h = h_max_ha / prev_h;
        const double ratio_max = std::max(ratio_d, ratio_h);
        const double dh_ev = h_max_ha * core::kHartreeToEv;

        const bool severe_spike =
            (ratio_max > 3.0 && dh_ev > 0.25) || (ratio_d > 2.2 && ratio_h > 2.2 && dh_ev > 0.15);
        if (severe_spike) {
            w_cur = std::max(w_min, 0.65 * w_cur);
            streak_bad += 1;
            if (streak_bad >= 3) {
                quarantine = true;
                streak_bad = 0;
            }
        } else {
            streak_bad = 0;
            if (ratio_max <= 1.05 && w_cur < w_base) {
                w_cur = std::min(w_base, 1.15 * w_cur);
            }
        }
    }

    double next_temp_k = target_k;
    if (config.enable_annealing && d_max > 0.03 && iscf <= 6) {
        constexpr double kAnnealFloorHa = 0.01;
        const double anneal_k = std::max(target_k, kAnnealFloorHa / core::kKbHartreePerKelvin);
        next_temp_k = (iscf == 1) ? anneal_k : std::min(state.active_temperature_k, anneal_k);
    }

    const double used_temp_k = state.active_temperature_k;
    const bool at_target_temp =
        std::abs(used_temp_k - target_k) <= 1.0e-9 && std::abs(next_temp_k - target_k) <= 1.0e-9;

    // Mandatory iteration-1 guard and exact target-temperature guard
    const bool converged = (iscf >= 2) && at_target_temp && (d_max <= config.dm_tol) &&
                           (h_max_ha <= config.h_tol) && (e_diff_ha <= e_tol_ha);

    out.converged = converged;
    out.quarantine_history = quarantine;
    out.outcome = converged ? core::SCFOutcome::Converged : core::SCFOutcome::NotRun;

    out.next_state.iteration = iscf;
    out.next_state.w_cur = w_cur;
    out.next_state.active_temperature_k = next_temp_k;
    out.next_state.streak_bad = streak_bad;
    out.next_state.prev_d_max = d_max;
    out.next_state.prev_h_max = h_max_ha;
    out.next_state.converged = converged;
    out.next_state.outcome = out.outcome;
    return out;
}

} // namespace siesta_kokkos::scf
