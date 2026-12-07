/**
 * @file dftd3.cpp
 * @brief DFT-D3(BJ) adapter over the simple-dftd3 C API.
 */

#include "siesta_kokkos/xc/dftd3.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#if SIESTA_KOKKOS_HAS_DFTD3
#include <dftd3.h>
#endif

namespace siesta_kokkos::xc {

std::string Dftd3BjModel::method_name(core::XCFunctional functional) {
    switch (functional) {
    case core::XCFunctional::GgaPbe:
        return "pbe";
    case core::XCFunctional::GgaPbesol:
        return "pbesol";
    case core::XCFunctional::MggaR2Scan:
        return "r2scan";
    default:
        throw std::invalid_argument(
            "DFT-D3(BJ) parameters exist for PBE, PBEsol and r2SCAN only (not for LDA or custom "
            "functionals).");
    }
}

bool Dftd3BjModel::available() noexcept {
    return SIESTA_KOKKOS_HAS_DFTD3 != 0;
}

#if SIESTA_KOKKOS_HAS_DFTD3
namespace {

/// Owns the simple-dftd3 handles of one evaluation and turns library errors into exceptions.
struct Dftd3Handles {
    dftd3_error err = dftd3_new_error();
    dftd3_structure mol = nullptr;
    dftd3_model model = nullptr;
    dftd3_param param = nullptr;

    Dftd3Handles() = default;
    Dftd3Handles(const Dftd3Handles&) = delete;
    Dftd3Handles& operator=(const Dftd3Handles&) = delete;
    ~Dftd3Handles() {
        if (param != nullptr) {
            dftd3_delete_param(&param);
        }
        if (model != nullptr) {
            dftd3_delete_model(&model);
        }
        if (mol != nullptr) {
            dftd3_delete_structure(&mol);
        }
        dftd3_delete_error(&err);
    }

    void check(const char* where) const {
        if (dftd3_check_error(err) != 0) {
            std::array<char, 512> buf{};
            const int n = static_cast<int>(buf.size());
            dftd3_get_error(err, buf.data(), &n);
            throw std::runtime_error(std::string("simple-dftd3 ") + where + ": " + buf.data());
        }
    }
};

} // namespace
#endif

core::DispersionResult Dftd3BjModel::evaluate(const core::Structure& structure,
                                              const core::SCFConfig& config) const {
#if SIESTA_KOKKOS_HAS_DFTD3
    structure.validate();
    const int n_at = structure.n_atoms();
    const auto n_u = static_cast<std::size_t>(n_at);
    std::vector<double> pos(3 * n_u);
    for (std::size_t i = 0; i < n_u; ++i) {
        for (std::size_t a = 0; a < 3; ++a) {
            pos[3 * i + a] = structure.positions[i][a];
        }
    }
    // Structure::cell holds the lattice vectors as rows (a1 = cell[0..2]); the library expects
    // lattice[3][3] with one lattice vector per row as well.
    const std::array<double, 9> lattice = structure.cell;
    const std::array<bool, 3> periodic = structure.pbc;

    Dftd3Handles h;
    h.mol = dftd3_new_structure(h.err, n_at, structure.atomic_numbers.data(), pos.data(),
                                structure.is_periodic() ? lattice.data() : nullptr,
                                structure.is_periodic() ? periodic.data() : nullptr);
    h.check("structure");
    h.model = dftd3_new_d3_model(h.err, h.mol);
    h.check("model");
    std::string method = method_name(config.xc_functional);
    h.param = dftd3_load_rational_damping(h.err, method.data(), true);
    h.check("rational damping parameters");

    double energy = 0.0;
    std::vector<double> grad(3 * n_u, 0.0);
    std::array<double, 9> sigma{};
    dftd3_get_dispersion(h.err, h.mol, h.model, h.param, &energy, grad.data(), sigma.data());
    h.check("dispersion");

    core::DispersionResult out;
    out.energy = energy;
    out.forces.assign(n_u, {0.0, 0.0, 0.0});
    for (std::size_t i = 0; i < n_u; ++i) {
        for (std::size_t a = 0; a < 3; ++a) {
            out.forces[i][a] = -grad[3 * i + a];
        }
    }
    if (structure.is_periodic()) {
        const double omega = structure.volume();
        for (std::size_t k = 0; k < 9; ++k) {
            out.stress[k] = sigma[k] / omega; // symmetric virial: row/column order irrelevant
        }
    }
    return out;
#else
    (void)structure;
    (void)config;
    throw std::runtime_error(
        "DFT-D3 requested but siesta_kokkos was built without simple-dftd3 (OPEN_ISSUES B4).");
#endif
}

} // namespace siesta_kokkos::xc
