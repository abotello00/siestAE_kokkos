/**
 * @file case_json.hpp
 * @brief Serialization and validation of \c Structure and \c SCFConfig from/to \c case.json.
 *
 * @par Theory
 * Provides a deterministic JSON schema in Hartree atomic units (Bohr, Kelvin, Hartree)
 * for reproducible single-point inputs across CPU and GPU Kokkos backends.
 *
 * @par Algorithm
 * Uses \c nlohmann::json to deserialize and serialize \c CaseInput (\c structure, \c config),
 * invoking \c validate() on both objects immediately upon load.
 *
 * @par Invariants
 * - Throws \c std::invalid_argument on malformed JSON or violated physical invariants.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c jax_siesta.io case parsing and complements the FDF subset parser.
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"

#include <string>

namespace siesta_kokkos::io {

/**
 * @brief Complete single-point input bundle parsed from \c case.json.
 *
 * @par Theory
 * Combines periodic/molecular \c Structure and \c SCFConfig in atomic units.
 *
 * @par Algorithm
 * Immutable value bundle returned by \c load_case_json().
 *
 * @par Invariants
 * - Both \c structure and \c config pass \c validate() after parsing.
 *
 * @par SIESTA/AE Mapping
 * Equivalent to parsed FDF geometry + SCF options.
 */
struct CaseInput {
    /// Atomic geometry and unit cell (Bohr).
    core::Structure structure;
    /// SCF, relativistic, grid, XC, and symmetry configuration.
    core::SCFConfig config;
};

/**
 * @brief Parse and validate a \c case.json string into \c CaseInput.
 *
 * @par Theory
 * Converts JSON geometry and SCF options into atomic-unit structs.
 *
 * @par Algorithm
 * Parses JSON text via \c nlohmann::json, fills defaults, and runs \c validate().
 *
 * @param json_text UTF-8 JSON payload.
 * @return Validated \c CaseInput.
 *
 * @par Invariants
 * - Throws on missing required geometry fields or invalid tolerances/spin modes.
 *
 * @par SIESTA/AE Mapping
 * Host-side input ingestion replacing FDF parsing in JSON workflows.
 */
[[nodiscard]] CaseInput parse_case_json_string(const std::string& json_text);

/**
 * @brief Load and validate a \c case.json file from disk.
 *
 * @par Theory
 * Reads a \c case.json file and parses it in atomic units.
 *
 * @par Algorithm
 * Reads file contents and delegates to \c parse_case_json_string().
 *
 * @param path Filesystem path to \c case.json.
 * @return Validated \c CaseInput.
 *
 * @par Invariants
 * - Throws \c std::runtime_error if \p path cannot be opened.
 *
 * @par SIESTA/AE Mapping
 * File entry point for \c siesta_kokkos_run.
 */
[[nodiscard]] CaseInput load_case_json(const std::string& path);

/**
 * @brief Serialize a \c CaseInput bundle to formatted JSON.
 *
 * @par Theory
 * Produces canonical atomic-unit JSON suitable for archival and cross-backend replay.
 *
 * @par Algorithm
 * Validates \p input and serializes via \c nlohmann::json.
 *
 * @param input Validated \c CaseInput bundle.
 * @return Pretty-printed JSON string.
 *
 * @par Invariants
 * - Round-tripping through \c parse_case_json_string() preserves all fields.
 *
 * @par SIESTA/AE Mapping
 * Inverse of \c parse_case_json_string().
 */
[[nodiscard]] std::string to_case_json_string(const CaseInput& input);

} // namespace siesta_kokkos::io
