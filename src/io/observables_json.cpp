/**
 * @file observables_json.cpp
 * @brief Implementation of BackendInfo and Observables JSON serialization.
 */

#include "siesta_kokkos/io/observables_json.hpp"

#include <nlohmann/json.hpp>

namespace siesta_kokkos::io {

namespace {

using json = nlohmann::json;

std::string outcome_to_string(core::SCFOutcome outcome) {
    switch (outcome) {
    case core::SCFOutcome::NotRun:
        return "not_run";
    case core::SCFOutcome::Converged:
        return "converged";
    case core::SCFOutcome::IterationCapExhausted:
        return "iteration_cap_exhausted";
    case core::SCFOutcome::NumericalBreakdown:
        return "numerical_breakdown";
    case core::SCFOutcome::InvalidInput:
        return "invalid_input";
    case core::SCFOutcome::NormalStateCollapse:
        return "normal_state_collapse";
    }
    return "not_run";
}

} // namespace

std::string to_backend_info_json(const core::BackendInfo& info) {
    json j = {
        {"execution_space", info.execution_space},
        {"host_execution_space", info.host_execution_space},
        {"device_memory_space", info.device_memory_space},
        {"concurrency", info.concurrency},
        {"has_openmp", info.has_openmp},
        {"has_cuda", info.has_cuda},
        {"has_hip", info.has_hip},
        {"has_sycl", info.has_sycl},
        {"has_spglib", info.has_spglib},
        {"spglib_version", info.spglib_version},
        {"has_libxc", info.has_libxc},
        {"libxc_version", info.libxc_version},
        {"has_blas", info.has_blas},
        {"has_fftw3", info.has_fftw3},
        {"has_dftd3", info.has_dftd3},
        {"has_cusolver", info.has_cusolver},
    };
    return j.dump(2);
}

std::string to_observables_json_string(const core::Observables& obs, int expected_n_atoms) {
    obs.validate(expected_n_atoms);
    json j = {
        {"outcome", outcome_to_string(obs.outcome)},
        {"last_scf_free_e", obs.last_scf_free_e},
        {"final_post_scf_free_e", obs.final_post_scf_free_e},
        {"dm_out_recomputed", obs.dm_out_recomputed},
        {"harris_energy", obs.harris_energy},
        {"energy_components",
         {
             {"e_kin", obs.energy_components.e_kin},
             {"e_na", obs.energy_components.e_na},
             {"e_hartree", obs.energy_components.e_hartree},
             {"e_ewald", obs.energy_components.e_ewald},
             {"e_one_centre_self", obs.energy_components.e_one_centre_self},
             {"e_xc", obs.energy_components.e_xc},
             {"e_disp", obs.energy_components.e_disp},
             {"e_entropy", obs.energy_components.e_entropy},
             {"e_total", obs.energy_components.e_total},
             {"e_free", obs.energy_components.e_free},
         }},
        {"forces", obs.forces},
        {"stress", obs.stress},
        {"forces_stress_computed", obs.forces_stress_computed},
        {"mulliken_charges", obs.mulliken_charges},
        {"magnetic_moments", obs.magnetic_moments},
    };
    return j.dump(2);
}

} // namespace siesta_kokkos::io
