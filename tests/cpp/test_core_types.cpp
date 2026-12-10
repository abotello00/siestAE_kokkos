#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/io/case_json.hpp"
#include "siesta_kokkos/io/observables_json.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

namespace {

using namespace siesta_kokkos::core;
using namespace siesta_kokkos::io;

struct MockSpecies {
    SpeciesData generate_species(const std::string& sym, int z, const SCFConfig&) const {
        SpeciesData sp;
        sp.symbol = sym;
        sp.atomic_number = z;
        sp.free_atom_density = {1.0e-5, 0.02, 4, 0, 5.0, 0, 1, false, false, {1.0, 0.5, 0.2, 0.0},
                                {},     {},   {}};
        sp.free_atom_potential = {
            1.0e-5, 0.02, 4, 0, 5.0, 0, 1, false, false, {-1.0, -0.5, -0.1, 0.0}, {}, {}, {}};
        return sp;
    }
    BasisData build_basis(const Structure&, const std::vector<SpeciesData>&) const {
        return BasisData{};
    }
};

struct MockTwoCenter {
    TwoCenterResult evaluate(const Structure&, const BasisData&, const SparsePattern&,
                             const SCFConfig&) const {
        return {};
    }
};

struct MockSymmetry {
    int n_irreducible_atoms(const Structure& st, const SCFConfig&) const { return st.n_atoms(); }
};

struct MockGrid {
    GridBatchPlan build_batch_plan(const Structure&, const BasisData&, const SCFConfig&) const {
        return {};
    }
};

struct MockHartree {
    int l_max(const SCFConfig& cfg) const { return cfg.l_hartree; }
};

struct MockXC {
    XCPointwiseResult evaluate_pointwise(const std::vector<double>&, const std::vector<double>&,
                                         const std::vector<double>&, const SCFConfig&) const {
        return {};
    }
};

struct MockDispersion {
    DispersionResult evaluate(const Structure&, const SCFConfig&) const { return {}; }
};

struct MockEigen {
    std::string backend_name() const { return "mock"; }
};

struct MockMixer {
    void reset() {}
};

struct MockObs {
    Observables evaluate_post_scf(const Structure&, const SCFConfig&, const SCFState&) const {
        return {};
    }
};

static_assert(SpeciesAndBasis<MockSpecies>);
static_assert(TwoCenterIntegrals<MockTwoCenter>);
static_assert(SymmetryEngine<MockSymmetry>);
static_assert(BeckeGridOps<MockGrid>);
static_assert(MultipoleHartree<MockHartree>);
static_assert(ExchangeCorrelation<MockXC>);
static_assert(DispersionModel<MockDispersion>);
static_assert(EigenSolver<MockEigen>);
static_assert(SCFMixer<MockMixer>);
static_assert(ObservableEvaluator<MockObs>);

} // namespace

TEST_CASE("Structure volume and reciprocal lattice identity", "[core][types]") {
    Structure st;
    // Non-orthogonal triclinic cell (column-major)
    st.cell = {5.0, 1.0, 0.0, 0.5, 6.0, 0.5, 0.0, 0.2, 7.0};
    st.positions = {{0.0, 0.0, 0.0}, {2.5, 3.0, 3.5}};
    st.species_indices = {0, 0};
    st.atomic_numbers = {14, 14};
    st.species_labels = {"Si"};
    st.validate();

    REQUIRE(st.n_atoms() == 2);
    REQUIRE(st.volume() > 150.0);

    const auto rec = st.reciprocal_cell();
    // Verify A^T * B = 2 * pi * I
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double dot = 0.0;
            for (int k = 0; k < 3; ++k) {
                dot += st.cell[k + 3 * i] * rec[k + 3 * j];
            }
            const double expected = (i == j) ? (2.0 * kPi) : 0.0;
            REQUIRE(dot == Catch::Approx(expected).margin(1.0e-12));
        }
    }
}

TEST_CASE("Structure rejects mixed periodicity (slabs, wires; R-P4)", "[core][types]") {
    Structure st;
    st.positions = {{0.0, 0.0, 0.0}};
    st.species_indices = {0};
    st.atomic_numbers = {14};
    st.species_labels = {"Si"};
    st.pbc = {false, false, false};
    st.validate();
    st.pbc = {true, true, false};
    REQUIRE_THROWS_AS(st.validate(), std::invalid_argument);
    st.pbc = {true, false, false};
    REQUIRE_THROWS_AS(st.validate(), std::invalid_argument);
}

TEST_CASE("SCFConfig and Observables DM_out invariants", "[core][invariants]") {
    SCFConfig cfg;
    cfg.validate();

    SCFConfig bad_spin = cfg;
    bad_spin.nspin = 3;
    REQUIRE_THROWS_AS(bad_spin.validate(), std::invalid_argument);

    SCFConfig bad_soc = cfg;
    bad_soc.relativistic_mode = RelativisticMode::ZoraSoc;
    bad_soc.nspin = 2;
    REQUIRE_THROWS_AS(bad_soc.validate(), std::invalid_argument);

    SCFConfig bad_nc = cfg; // spin-orbit spinors without ZORA SOC (R-U5)
    bad_nc.nspin = 8;
    REQUIRE_THROWS_AS(bad_nc.validate(), std::invalid_argument);

    Observables obs;
    obs.outcome = SCFOutcome::Converged;
    obs.dm_out_recomputed = false;
    REQUIRE_THROWS_AS(obs.validate(2), std::invalid_argument);

    obs.dm_out_recomputed = true;
    obs.forces = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    REQUIRE_NOTHROW(obs.validate(2));
}

TEST_CASE("SparsePattern 64-bit offsets and JSON round-trip", "[core][io]") {
    SparsePattern pat;
    pat.n_orb = 2;
    pat.nnz = 3;
    pat.row_ptr = {0, 2, 3};
    pat.col_idx = {0, 1, 1};
    pat.cell_shifts = {0, 0, 0, 1, 0, 0, 0, 0, 0};
    pat.validate();
    REQUIRE(sizeof(pat.row_ptr[0]) == 8);

    CaseInput input;
    input.structure.positions = {{0.0, 0.0, 0.0}};
    input.structure.species_indices = {0};
    input.structure.atomic_numbers = {1};
    input.structure.species_labels = {"H"};
    input.structure.initial_moments = {{0.0, 0.0, 1.0}};
    input.config.nspin = 2;
    input.config.xc_functional = XCFunctional::GgaPbe;

    const std::string dumped = to_case_json_string(input);
    const CaseInput reparsed = parse_case_json_string(dumped);
    REQUIRE(reparsed.structure.n_atoms() == 1);
    REQUIRE(reparsed.config.nspin == 2);
    REQUIRE(reparsed.config.xc_functional == XCFunctional::GgaPbe);

    // Mixing settings round-trip; unknown values are errors, not silently ignored (R-U5).
    input.config.mixing_mode = MixingMode::DensityMatrix;
    input.config.mixer_kind = MixerKind::Broyden;
    input.config.spin_mixing_mode = SpinMixingMode::Coupled;
    const CaseInput mixed = parse_case_json_string(to_case_json_string(input));
    REQUIRE(mixed.config.mixing_mode == MixingMode::DensityMatrix);
    REQUIRE(mixed.config.mixer_kind == MixerKind::Broyden);
    REQUIRE(mixed.config.spin_mixing_mode == SpinMixingMode::Coupled);
    std::string bad = to_case_json_string(input);
    bad.replace(bad.find("density_matrix"), 14, "density_matrx");
    REQUIRE_THROWS_AS(parse_case_json_string(bad), std::invalid_argument);

    Observables obs;
    obs.outcome = SCFOutcome::Converged;
    obs.dm_out_recomputed = true;
    obs.last_scf_free_e = -0.5;
    obs.final_post_scf_free_e = -0.500001;
    obs.forces = {{0.0, 0.0, 0.0}};
    const std::string obs_json = to_observables_json_string(obs, 1);
    REQUIRE(obs_json.find("\"dm_out_recomputed\": true") != std::string::npos);
}
