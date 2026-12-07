/**
 * @file observables_json.hpp
 * @brief Serialization of \c Observables and \c BackendInfo to JSON for parity harnesses.
 *
 * @par Theory
 * Emits structured Hartree-atomic-unit observables enforcing explicit \c last_scf_free_e vs.
 * \c final_post_scf_free_e provenance (\c dm_out_recomputed) per D-007.
 *
 * @par Algorithm
 * Serializes \c core::Observables and \c core::BackendInfo using \c nlohmann::json.
 *
 * @par Invariants
 * - Validated against \c Observables::validate(expected_n_atoms) prior to serialization.
 *
 * @par SIESTA/AE Mapping
 * Compatible with \c jsiesta \c observables.json and \c validation.py.
 */

#pragma once

#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <string>

namespace siesta_kokkos::io {

/**
 * @brief Serialize \c BackendInfo to a pretty-printed JSON string.
 *
 * @par Theory
 * Records Kokkos execution space and external library provenance.
 *
 * @par Algorithm
 * Maps every \c BackendInfo field into a JSON object.
 *
 * @param info Populated backend capabilities snapshot.
 * @return Pretty-printed JSON string.
 *
 * @par Invariants
 * - Always produces valid UTF-8 JSON.
 *
 * @par SIESTA/AE Mapping
 * Used by \c siesta_kokkos_run --info.
 */
[[nodiscard]] std::string to_backend_info_json(const core::BackendInfo& info);

/**
 * @brief Serialize validated \c Observables to a pretty-printed JSON string.
 *
 * @par Theory
 * Preserves explicit post-SCF \c DM_out provenance and full energy/force/stress decomposition.
 *
 * @par Algorithm
 * Invokes \c obs.validate(expected_n_atoms) before emitting JSON.
 *
 * @param obs Observables struct to serialize.
 * @param expected_n_atoms Expected atom count for shape validation.
 * @return Pretty-printed JSON string.
 *
 * @par Invariants
 * - Throws \c std::invalid_argument if \c outcome == Converged and \c !dm_out_recomputed.
 *
 * @par SIESTA/AE Mapping
 * Equivalent to \c jsiesta \c observables.json output.
 */
[[nodiscard]] std::string to_observables_json_string(const core::Observables& obs,
                                                     int expected_n_atoms);

} // namespace siesta_kokkos::io
