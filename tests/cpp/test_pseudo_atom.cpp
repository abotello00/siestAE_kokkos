/**
 * @file test_pseudo_atom.cpp
 * @brief Pseudo-atom with KB projectors for SIESTA `.ion.nc` export (OPEN_ISSUES F4, D-027):
 *        exactly solvable cases and basis invariants.
 */

#include "siesta_kokkos/species/pseudo_atom.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

namespace {

using namespace siesta_kokkos;

/// Hydrogen-like ion of charge z without electrons: r V_loc + 2 Z_val = -2 z (Rydberg), Z_val = 0.
species::PseudoAtomInput coulomb_input(double z) {
    species::PseudoAtomInput in;
    in.z_valence = 0.0;
    in.reduced_vlocal_ry.delta = 0.1;
    in.reduced_vlocal_ry.f.assign(601, -2.0 * z); // cutoff 60 Bohr > free-atom box
    in.options.xc = core::XCFunctional::LdaPw92;
    return in;
}

/// int (f r^l)^2 r^2 dr of a table (trapezoid on its uniform grid).
double table_norm(const species::UniformRadialTable& t, int l) {
    double s = 0.0;
    for (std::size_t i = 0; i < t.f.size(); ++i) {
        const double r = t.delta * static_cast<double>(i);
        const double v = t.f[i] * std::pow(r, l) * r;
        s += (i == 0 || i + 1 == t.f.size() ? 0.5 : 1.0) * v * v;
    }
    return s * t.delta;
}

} // namespace

TEST_CASE("Pseudo-atom solver: hydrogenic eigenvalues of a bare Coulomb potential",
          "[pseudo_atom]") {
    auto in = coulomb_input(2.0);
    in.shells = {{1, 0, 0.0, 6.0, 1, false},
                 {2, 0, 0.0, 6.0, 1, false},
                 {2, 1, 0.0, 6.0, 1, false},
                 {3, 2, 0.0, 8.0, 1, false}};
    const auto res = species::generate_pseudo_basis(in);
    REQUIRE(res.free_eigenvalues_ha.size() == 4);
    // -Z^2 / (2 n^2) with n = node index + l + 1.
    CHECK(res.free_eigenvalues_ha[0] == Catch::Approx(-2.0).margin(1e-6));
    CHECK(res.free_eigenvalues_ha[1] == Catch::Approx(-0.5).margin(1e-6));
    CHECK(res.free_eigenvalues_ha[2] == Catch::Approx(-0.5).margin(1e-6));
    CHECK(res.free_eigenvalues_ha[3] == Catch::Approx(-2.0 / 9.0).margin(1e-6));
    CHECK(res.scf_iterations <= 3);
}

TEST_CASE("Pseudo-atom solver: a KB projector on the exact 1s state lifts it and leaves 2s",
          "[pseudo_atom]") {
    auto in = coulomb_input(1.0);
    // beta(r) = u_1s(r) = 2 r e^{-r}; table f = beta / r^{l+1} = 2 e^{-r}; E = 100 Ry.
    species::KbProjectorTable kb;
    kb.l = 0;
    kb.ekb_ry = 100.0;
    kb.table.delta = 0.05;
    for (int i = 0; i <= 600; ++i) {
        kb.table.f.push_back(2.0 * std::exp(-0.05 * i));
    }
    in.projectors.push_back(kb);
    in.shells = {{1, 0, 0.0, 6.0, 1, false}};
    const auto res = species::generate_pseudo_basis(in);
    // H + 50 Ha |1s><1s|: the lowest s state is now 2s (-1/8 Ha), the 1s moved to +49.5 Ha.
    CHECK(res.free_eigenvalues_ha[0] == Catch::Approx(-0.125).margin(2e-6));
}

TEST_CASE("Pseudo-atom basis: normalised tables, energy-shift radius, split and polarisation",
          "[pseudo_atom]") {
    auto in = coulomb_input(1.0);
    const double shift = 0.01;
    in.options.energy_shift_ha = shift;
    in.shells = {{1, 0, 0.0, 0.0, 2, true}}; // radius from the energy shift, DZ + polarisation
    for (const bool hard : {false, true}) {
        in.options.hard_confinement = hard;
        const auto res = species::generate_pseudo_basis(in);
        REQUIRE(res.orbitals.size() == 3);
        const auto& z1 = res.orbitals[0];
        const auto& z2 = res.orbitals[1];
        const auto& pol = res.orbitals[2];
        INFO("hard confinement " << hard);
        // Energy shift: the confined first zeta lies `shift` above the free 1s (-0.5 Ha).
        CHECK(z1.eigenvalue_ha == Catch::Approx(-0.5 + shift).margin(1e-6));
        CHECK(res.rc_bohr[0] == Catch::Approx(z1.table.cutoff));
        for (const auto& o : res.orbitals) {
            CHECK(table_norm(o.table, o.l) == Catch::Approx(1.0).margin(2e-3));
            CHECK(o.table.f.back() == 0.0);
            CHECK(o.table.f.size() == 500);
        }
        CHECK(z2.zeta == 2);
        CHECK(z2.table.cutoff < z1.table.cutoff);
        CHECK(pol.polarization);
        CHECK(pol.l == 1);
        CHECK(pol.table.cutoff == Catch::Approx(z1.table.cutoff));
        CHECK(pol.table.f[0] > 0.0);
        CHECK(z1.table.f[0] > 0.0);
    }
}

TEST_CASE("Pseudo-atom confined spectrum: tier counts, ordering and orthogonality",
          "[pseudo_atom]") {
    auto in = coulomb_input(1.0);
    in.shells = {{1, 0, 0.0, 0.0, 1, false}, {2, 1, 0.0, 0.0, 1, false}}; // L = 1
    in.options.spectrum_tier = 2;
    in.options.spectrum_rc_bohr = 8.0;
    in.options.hard_confinement = true;
    const auto res = species::generate_pseudo_basis(in);
    // N_l = n_l + k for l <= L, then k + 1 - j: s3 p3 d2 f1.
    std::vector<int> per_l(5, 0);
    for (const auto& o : res.orbitals) {
        ++per_l[static_cast<std::size_t>(o.l)];
        CHECK(o.table.cutoff == Catch::Approx(8.0));
        CHECK(table_norm(o.table, o.l) == Catch::Approx(1.0).margin(2e-3));
    }
    CHECK(per_l == std::vector<int>{3, 3, 2, 1, 0});
    // Same-l functions: eigenstates of one Hamiltonian, ordered and orthogonal.
    for (std::size_t a = 0; a < res.orbitals.size(); ++a) {
        for (std::size_t b = a + 1; b < res.orbitals.size(); ++b) {
            const auto& oa = res.orbitals[a];
            const auto& ob = res.orbitals[b];
            if (oa.l != ob.l) {
                continue;
            }
            CHECK(oa.eigenvalue_ha < ob.eigenvalue_ha);
            double s = 0.0;
            for (std::size_t i = 0; i < oa.table.f.size(); ++i) {
                const double r = oa.table.delta * static_cast<double>(i);
                s += oa.table.f[i] * ob.table.f[i] * std::pow(r, 2 * oa.l + 2);
            }
            CHECK(std::abs(s * oa.table.delta) < 2e-3);
        }
    }
    // Hydrogen in a hard 8-Bohr sphere: 1s barely confined (-0.5 Ha unconfined).
    CHECK(res.orbitals.front().eigenvalue_ha == Catch::Approx(-0.5).margin(5e-3));

    // Two occupied shells of one l (as Fe 3s and 4s): both populations enter the V_na density.
    auto two = coulomb_input(3.0);
    two.z_valence = 2.0;
    two.reduced_vlocal_ry.f.assign(601, -2.0 * 3.0 + 2.0 * two.z_valence);
    two.shells = {{1, 0, 1.0, 0.0, 1, false}, {2, 0, 1.0, 0.0, 1, false}};
    two.options.spectrum_tier = 1;
    two.options.spectrum_rc_bohr = 10.0;
    const auto r2 = species::generate_pseudo_basis(two);
    CHECK(r2.basis_charge == Catch::Approx(2.0).margin(1e-3));
    std::vector<double> pops;
    for (const auto& o : r2.orbitals) {
        if (o.population > 0.0) {
            pops.push_back(o.population);
        }
    }
    CHECK(pops == std::vector<double>{1.0, 1.0});
}
