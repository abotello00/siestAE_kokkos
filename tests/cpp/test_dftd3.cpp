/**
 * @file test_dftd3.cpp
 * @brief DFT-D3(BJ) through simple-dftd3 against the frozen library fixture, and its SCF wiring
 *        (OPEN_ISSUES B4). Skipped when the engine is built without simple-dftd3.
 */

#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/scf/driver.hpp"
#include "siesta_kokkos/xc/dftd3.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <string>

namespace {

using namespace siesta_kokkos;

core::Structure fixture_structure(const nlohmann::json& c) {
    core::Structure st;
    st.positions = c.at("positions_bohr").get<std::vector<std::array<double, 3>>>();
    st.atomic_numbers = c.at("atomic_numbers").get<std::vector<int>>();
    st.pbc = c.at("pbc").get<std::array<bool, 3>>();
    if (c.contains("lattice_rows_bohr")) {
        const auto rows = c.at("lattice_rows_bohr").get<std::vector<std::array<double, 3>>>();
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t a = 0; a < 3; ++a) {
                st.cell[3 * i + a] = rows[i][a];
            }
        }
    } else {
        st.cell = {30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0};
    }
    // One species per distinct element, in order of first appearance.
    for (const int z : st.atomic_numbers) {
        int idx = -1;
        for (std::size_t s = 0; s < st.species_labels.size(); ++s) {
            if (st.species_labels[s] == std::to_string(z)) {
                idx = static_cast<int>(s);
            }
        }
        if (idx < 0) {
            idx = static_cast<int>(st.species_labels.size());
            st.species_labels.push_back(std::to_string(z));
        }
        st.species_indices.push_back(idx);
    }
    st.validate();
    return st;
}

} // namespace

TEST_CASE("DFT-D3(BJ) energy, gradient and virial match the frozen simple-dftd3 fixture",
          "[dftd3][external]") {
    if (!xc::Dftd3BjModel::available()) {
        SKIP("built without simple-dftd3");
    }
    std::ifstream ifs(std::string(SIESTA_KOKKOS_SOURCE_DIR) + "/tests/fixtures/dftd3_refs.json");
    REQUIRE(ifs.good());
    const auto fix = nlohmann::json::parse(ifs);
    REQUIRE(fix.at("provenance").at("damping") == "BJ");
    REQUIRE(fix.at("provenance").at("method") == "pbe");

    core::SCFConfig cfg;
    cfg.xc_functional = core::XCFunctional::GgaPbe;
    cfg.dispersion = core::DispersionKind::DftD3Bj;
    const xc::Dftd3BjModel model;
    for (const auto& [name, c] : fix.at("cases").items()) {
        INFO(name);
        const core::Structure st = fixture_structure(c);
        const auto r = model.evaluate(st, cfg);
        REQUIRE(r.energy == Catch::Approx(c.at("energy_ha").get<double>()).margin(1e-11));
        const auto grad = c.at("gradient_ha_per_bohr").get<std::vector<std::array<double, 3>>>();
        std::array<double, 3> f_sum{0.0, 0.0, 0.0};
        for (std::size_t i = 0; i < grad.size(); ++i) {
            for (std::size_t a = 0; a < 3; ++a) {
                REQUIRE(r.forces[i][a] == Catch::Approx(-grad[i][a]).margin(1e-11));
                f_sum[a] += r.forces[i][a];
            }
        }
        for (const double f : f_sum) {
            REQUIRE(std::abs(f) < 1e-12);
        }
        if (c.contains("virial_ha")) {
            const auto vir = c.at("virial_ha").get<std::vector<std::array<double, 3>>>();
            const double omega = st.volume();
            for (std::size_t a = 0; a < 3; ++a) {
                for (std::size_t b = 0; b < 3; ++b) {
                    REQUIRE(r.stress[a + 3 * b] * omega == Catch::Approx(vir[a][b]).margin(1e-11));
                }
            }
        }
    }
}

TEST_CASE("SCF with DFT-D3(BJ) adds exactly the dispersion energy and forces", "[dftd3][scf]") {
    if (!xc::Dftd3BjModel::available()) {
        SKIP("built without simple-dftd3");
    }
    core::Structure h2o;
    h2o.cell = {30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0};
    h2o.pbc = {false, false, false};
    h2o.positions = {{0.0, 0.0, 0.2217}, {0.0, 1.4309, -0.8867}, {0.0, -1.4309, -0.8867}};
    h2o.species_indices = {0, 1, 1};
    h2o.atomic_numbers = {8, 1, 1};
    h2o.species_labels = {"O", "H"};
    h2o.validate();

    core::SCFConfig cfg;
    cfg.xc_functional = core::XCFunctional::GgaPbe;
    cfg.grid_tier = core::GridTier::Light;
    scf::SCFRunOptions opts;
    opts.basis_options.tier = species::BasisTier::SZ;
    const scf::SCFDriver driver;
    const auto plain = driver.run(h2o, cfg, opts);
    cfg.dispersion = core::DispersionKind::DftD3Bj;
    const auto with_d3 = driver.run(h2o, cfg, opts);
    const auto d3 = xc::Dftd3BjModel().evaluate(h2o, cfg);

    REQUIRE(with_d3.observables.energy_components.e_disp == Catch::Approx(d3.energy).margin(1e-14));
    REQUIRE(with_d3.observables.energy_components.e_free -
                plain.observables.energy_components.e_free ==
            Catch::Approx(d3.energy).margin(1e-10));
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t a = 0; a < 3; ++a) {
            REQUIRE(with_d3.observables.forces[i][a] - plain.observables.forces[i][a] ==
                    Catch::Approx(d3.forces[i][a]).margin(1e-9));
        }
    }
}
