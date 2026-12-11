/**
 * @file case_json.cpp
 * @brief Implementation of case.json parsing and serialization.
 */

#include "siesta_kokkos/io/case_json.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace siesta_kokkos::io {

namespace {

using json = nlohmann::json;

std::string to_string(core::RelativisticMode mode) {
    switch (mode) {
    case core::RelativisticMode::NonRelativistic:
        return "non_relativistic";
    case core::RelativisticMode::AtomicZora:
        return "atomic_zora";
    case core::RelativisticMode::ZoraSoc:
        return "zora_soc";
    }
    return "atomic_zora";
}

core::RelativisticMode parse_rel_mode(const std::string& s) {
    if (s == "non_relativistic") {
        return core::RelativisticMode::NonRelativistic;
    }
    if (s == "atomic_zora") {
        return core::RelativisticMode::AtomicZora;
    }
    if (s == "zora_soc") {
        return core::RelativisticMode::ZoraSoc;
    }
    throw std::invalid_argument("Unknown relativistic_mode: " + s);
}

std::string to_string(core::MixingMode mode) {
    return mode == core::MixingMode::DensityMatrix ? "density_matrix" : "hamiltonian";
}

core::MixingMode parse_mixing_mode(const std::string& s) {
    if (s == "hamiltonian") {
        return core::MixingMode::Hamiltonian;
    }
    if (s == "density_matrix") {
        return core::MixingMode::DensityMatrix;
    }
    throw std::invalid_argument("Unknown mixing_mode: " + s + " (hamiltonian or density_matrix)");
}

std::string to_string(core::MixerKind kind) {
    switch (kind) {
    case core::MixerKind::TikhonovPulay:
        return "tikhonov_pulay";
    case core::MixerKind::Broyden:
        return "broyden";
    case core::MixerKind::AdiisToPulay:
        return "adiis_to_pulay";
    }
    return "tikhonov_pulay";
}

core::MixerKind parse_mixer_kind(const std::string& s) {
    if (s == "tikhonov_pulay") {
        return core::MixerKind::TikhonovPulay;
    }
    if (s == "broyden") {
        return core::MixerKind::Broyden;
    }
    if (s == "adiis_to_pulay") {
        return core::MixerKind::AdiisToPulay;
    }
    throw std::invalid_argument("Unknown mixer_kind: " + s +
                                " (tikhonov_pulay, broyden or adiis_to_pulay)");
}

std::string to_string(core::SpinMixingMode mode) {
    return mode == core::SpinMixingMode::Coupled ? "coupled" : "decoupled";
}

core::SpinMixingMode parse_spin_mixing_mode(const std::string& s) {
    if (s == "coupled") {
        return core::SpinMixingMode::Coupled;
    }
    if (s == "decoupled") {
        return core::SpinMixingMode::Decoupled;
    }
    throw std::invalid_argument("Unknown spin_mixing_mode: " + s + " (coupled or decoupled)");
}

std::string to_string(core::GridTier tier) {
    switch (tier) {
    case core::GridTier::Light:
        return "light";
    case core::GridTier::Intermediate:
        return "intermediate";
    case core::GridTier::Tight:
        return "tight";
    case core::GridTier::ReallyTight:
        return "really_tight";
    }
    return "intermediate";
}

core::GridTier parse_grid_tier(const std::string& s) {
    if (s == "light") {
        return core::GridTier::Light;
    }
    if (s == "intermediate") {
        return core::GridTier::Intermediate;
    }
    if (s == "tight") {
        return core::GridTier::Tight;
    }
    if (s == "really_tight") {
        return core::GridTier::ReallyTight;
    }
    throw std::invalid_argument("Unknown grid_tier: " + s);
}

std::string to_string(core::HartreeBackend b) {
    switch (b) {
    case core::HartreeBackend::Auto:
        return "auto";
    case core::HartreeBackend::Host:
        return "host";
    case core::HartreeBackend::Device:
        return "device";
    }
    return "auto";
}

std::string to_string(core::GridBackend b) {
    switch (b) {
    case core::GridBackend::Auto:
        return "auto";
    case core::GridBackend::Host:
        return "host";
    case core::GridBackend::Device:
        return "device";
    }
    return "auto";
}

std::string to_string(core::EigenBackend b) {
    switch (b) {
    case core::EigenBackend::Auto:
        return "auto";
    case core::EigenBackend::Host:
        return "host";
    case core::EigenBackend::Device:
        return "device";
    }
    return "auto";
}

core::EigenBackend parse_eigen_backend(const std::string& s) {
    if (s == "auto") {
        return core::EigenBackend::Auto;
    }
    if (s == "host") {
        return core::EigenBackend::Host;
    }
    if (s == "device") {
        return core::EigenBackend::Device;
    }
    throw std::invalid_argument("Unknown eigen_backend: " + s);
}

core::GridBackend parse_grid_backend(const std::string& s) {
    if (s == "auto") {
        return core::GridBackend::Auto;
    }
    if (s == "host") {
        return core::GridBackend::Host;
    }
    if (s == "device") {
        return core::GridBackend::Device;
    }
    throw std::invalid_argument("Unknown grid_backend: " + s);
}

core::HartreeBackend parse_hartree_backend(const std::string& s) {
    if (s == "auto") {
        return core::HartreeBackend::Auto;
    }
    if (s == "host") {
        return core::HartreeBackend::Host;
    }
    if (s == "device") {
        return core::HartreeBackend::Device;
    }
    throw std::invalid_argument("Unknown hartree_backend: " + s);
}

std::string to_string(core::XCFunctional xc) {
    switch (xc) {
    case core::XCFunctional::LdaPz81:
        return "lda_pz81";
    case core::XCFunctional::LdaPw92:
        return "lda_pw92";
    case core::XCFunctional::LdaVwn5:
        return "lda_vwn5";
    case core::XCFunctional::GgaPbe:
        return "gga_pbe";
    case core::XCFunctional::GgaPbesol:
        return "gga_pbesol";
    case core::XCFunctional::MggaR2Scan:
        return "mgga_r2scan";
    case core::XCFunctional::LibxcCustom:
        return "libxc_custom";
    }
    return "gga_pbe";
}

core::XCFunctional parse_xc(const std::string& s) {
    if (s == "lda_pz81") {
        return core::XCFunctional::LdaPz81;
    }
    if (s == "lda_pw92") {
        return core::XCFunctional::LdaPw92;
    }
    if (s == "lda_vwn5") {
        return core::XCFunctional::LdaVwn5;
    }
    if (s == "gga_pbe") {
        return core::XCFunctional::GgaPbe;
    }
    if (s == "gga_pbesol") {
        return core::XCFunctional::GgaPbesol;
    }
    if (s == "mgga_r2scan") {
        return core::XCFunctional::MggaR2Scan;
    }
    if (s == "libxc_custom") {
        return core::XCFunctional::LibxcCustom;
    }
    throw std::invalid_argument("Unknown xc_functional: " + s);
}

std::string to_string(core::DispersionKind disp) {
    switch (disp) {
    case core::DispersionKind::None:
        return "none";
    case core::DispersionKind::DftD3Bj:
        return "dft_d3_bj";
    case core::DispersionKind::Rvv10:
        return "rvv10";
    }
    return "none";
}

core::DispersionKind parse_dispersion(const std::string& s) {
    if (s == "none") {
        return core::DispersionKind::None;
    }
    if (s == "dft_d3_bj") {
        return core::DispersionKind::DftD3Bj;
    }
    if (s == "rvv10") {
        return core::DispersionKind::Rvv10;
    }
    throw std::invalid_argument("Unknown dispersion: " + s);
}

} // namespace

CaseInput parse_case_json_string(const std::string& json_text) {
    const json root = json::parse(json_text);
    CaseInput out;

    const json& js = root.at("structure");
    out.structure.cell = js.at("cell").get<std::array<double, 9>>();
    out.structure.positions = js.at("positions").get<std::vector<std::array<double, 3>>>();
    out.structure.species_indices = js.at("species_indices").get<std::vector<int>>();
    out.structure.atomic_numbers = js.at("atomic_numbers").get<std::vector<int>>();
    out.structure.species_labels = js.at("species_labels").get<std::vector<std::string>>();
    if (js.contains("initial_moments")) {
        out.structure.initial_moments =
            js.at("initial_moments").get<std::vector<std::array<double, 3>>>();
    }
    if (js.contains("pbc")) {
        out.structure.pbc = js.at("pbc").get<std::array<bool, 3>>();
    }

    if (root.contains("config")) {
        const json& jc = root.at("config");
        if (jc.contains("nspin")) {
            out.config.nspin = jc.at("nspin").get<int>();
        }
        if (jc.contains("electronic_temperature_k")) {
            out.config.electronic_temperature_k = jc.at("electronic_temperature_k").get<double>();
        }
        if (jc.contains("mixing_mode")) {
            out.config.mixing_mode = parse_mixing_mode(jc.at("mixing_mode").get<std::string>());
        }
        if (jc.contains("mixer_kind")) {
            out.config.mixer_kind = parse_mixer_kind(jc.at("mixer_kind").get<std::string>());
        }
        if (jc.contains("spin_mixing_mode")) {
            out.config.spin_mixing_mode =
                parse_spin_mixing_mode(jc.at("spin_mixing_mode").get<std::string>());
        }
        if (jc.contains("w_base")) {
            out.config.w_base = jc.at("w_base").get<double>();
        }
        if (jc.contains("n_hist")) {
            out.config.n_hist = jc.at("n_hist").get<int>();
        }
        if (jc.contains("max_scf_iter")) {
            out.config.max_scf_iter = jc.at("max_scf_iter").get<int>();
        }
        if (jc.contains("dm_tol")) {
            out.config.dm_tol = jc.at("dm_tol").get<double>();
        }
        if (jc.contains("h_tol")) {
            out.config.h_tol = jc.at("h_tol").get<double>();
        }
        if (jc.contains("enable_annealing")) {
            out.config.enable_annealing = jc.at("enable_annealing").get<bool>();
        }
        if (jc.contains("enable_symmetry")) {
            out.config.enable_symmetry = jc.at("enable_symmetry").get<bool>();
        }
        if (jc.contains("l_hartree")) {
            out.config.l_hartree = jc.at("l_hartree").get<int>();
        }
        if (jc.contains("ewald_lmax")) {
            out.config.ewald_lmax = jc.at("ewald_lmax").get<int>();
        }
        if (jc.contains("relativistic_mode")) {
            out.config.relativistic_mode =
                parse_rel_mode(jc.at("relativistic_mode").get<std::string>());
        }
        if (jc.contains("hartree_backend")) {
            out.config.hartree_backend =
                parse_hartree_backend(jc.at("hartree_backend").get<std::string>());
        }
        if (jc.contains("grid_backend")) {
            out.config.grid_backend = parse_grid_backend(jc.at("grid_backend").get<std::string>());
        }
        if (jc.contains("eigen_backend")) {
            out.config.eigen_backend =
                parse_eigen_backend(jc.at("eigen_backend").get<std::string>());
        }
        if (jc.contains("ewald_eta")) {
            out.config.ewald_eta = jc.at("ewald_eta").get<double>();
        }
        if (jc.contains("grid_tier")) {
            out.config.grid_tier = parse_grid_tier(jc.at("grid_tier").get<std::string>());
        }
        if (jc.contains("xc_functional")) {
            out.config.xc_functional = parse_xc(jc.at("xc_functional").get<std::string>());
        }
        if (jc.contains("dispersion")) {
            out.config.dispersion = parse_dispersion(jc.at("dispersion").get<std::string>());
        }
        if (jc.contains("libxc_x_id")) {
            out.config.libxc_x_id = jc.at("libxc_x_id").get<int>();
        }
        if (jc.contains("libxc_c_id")) {
            out.config.libxc_c_id = jc.at("libxc_c_id").get<int>();
        }
    }

    out.structure.validate();
    out.config.validate();
    return out;
}

CaseInput load_case_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open case.json file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_case_json_string(oss.str());
}

std::string to_case_json_string(const CaseInput& input) {
    input.structure.validate();
    input.config.validate();

    json root;
    root["structure"] = {
        {"cell", input.structure.cell},
        {"positions", input.structure.positions},
        {"species_indices", input.structure.species_indices},
        {"atomic_numbers", input.structure.atomic_numbers},
        {"species_labels", input.structure.species_labels},
        {"initial_moments", input.structure.initial_moments},
        {"pbc", input.structure.pbc},
    };
    root["config"] = {
        {"nspin", input.config.nspin},
        {"electronic_temperature_k", input.config.electronic_temperature_k},
        {"mixing_mode", to_string(input.config.mixing_mode)},
        {"mixer_kind", to_string(input.config.mixer_kind)},
        {"spin_mixing_mode", to_string(input.config.spin_mixing_mode)},
        {"w_base", input.config.w_base},
        {"n_hist", input.config.n_hist},
        {"max_scf_iter", input.config.max_scf_iter},
        {"dm_tol", input.config.dm_tol},
        {"h_tol", input.config.h_tol},
        {"enable_annealing", input.config.enable_annealing},
        {"enable_symmetry", input.config.enable_symmetry},
        {"l_hartree", input.config.l_hartree},
        {"ewald_lmax", input.config.ewald_lmax},
        {"relativistic_mode", to_string(input.config.relativistic_mode)},
        {"grid_tier", to_string(input.config.grid_tier)},
        {"hartree_backend", to_string(input.config.hartree_backend)},
        {"grid_backend", to_string(input.config.grid_backend)},
        {"eigen_backend", to_string(input.config.eigen_backend)},
        {"ewald_eta", input.config.ewald_eta},
        {"xc_functional", to_string(input.config.xc_functional)},
        {"dispersion", to_string(input.config.dispersion)},
        {"libxc_x_id", input.config.libxc_x_id},
        {"libxc_c_id", input.config.libxc_c_id},
    };
    return root.dump(2);
}

} // namespace siesta_kokkos::io
