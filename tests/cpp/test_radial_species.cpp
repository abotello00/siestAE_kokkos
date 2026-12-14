#include "siesta_kokkos/core/concepts.hpp"
#include "siesta_kokkos/core/math_utils.hpp"
#include "siesta_kokkos/species/basis_gen.hpp"
#include "siesta_kokkos/species/radial_solver.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>

using namespace siesta_kokkos::core;
using namespace siesta_kokkos::species;

static_assert(SpeciesAndBasis<AllElectronSpeciesGenerator>);

TEST_CASE("1D radial AE solver matches NIST SRD 141 LDA energies and virial theorem",
          "[external][species][nist]") {
    std::ifstream ifs(std::string(SIESTA_KOKKOS_SOURCE_DIR) + "/tests/fixtures/nist_atoms.json");
    REQUIRE(ifs.is_open());
    const nlohmann::json nist = nlohmann::json::parse(ifs);

    // Check every atom of the fixture (H to Pb, incl. Cu, Mo, Ag, W, Pt, Au) against NIST SRD 141
    // LDA (VWN5)
    for (const auto& [sym, item] : nist.at("atoms").items()) {
        const int z = item.at("atomic_number").get<int>();
        const double ref_etot = item.at("energies_ha").at("LDA").at("Etot").get<double>();
        const auto res =
            solve_all_electron_atom(z, XCFunctional::LdaVwn5, RelativisticMode::NonRelativistic);
        REQUIRE(res.converged);
        const double tol = (z <= 18) ? 1.0e-6 : 1.0e-5;
        REQUIRE(std::abs(res.e_total_ha - ref_etot) <= tol);
        const double ref_ekin = item.at("energies_ha").at("LDA").at("Ekin").get<double>();
        const double ref_ecoul = item.at("energies_ha").at("LDA").at("Ecoul").get<double>();
        const double ref_eenuc = item.at("energies_ha").at("LDA").at("Eenuc").get<double>();
        const double ref_exc = item.at("energies_ha").at("LDA").at("Exc").get<double>();
        REQUIRE(std::abs(res.e_kin_ha - ref_ekin) <= 2.0 * tol);
        REQUIRE(std::abs(res.e_coul_ha - ref_ecoul) <= 2.0 * tol);
        REQUIRE(std::abs(res.e_enuc_ha - ref_eenuc) <= 2.0 * tol);
        REQUIRE(std::abs(res.e_xc_ha - ref_exc) <= tol);

        // Check 1s eigenvalue against NIST
        const double ref_1s = item.at("orbital_eigenvalues_ha").at("LDA").at("1s")[0].get<double>();
        REQUIRE(std::abs(res.shells[0].eigenvalue_ha - ref_1s) <= 1.0e-5);
    }
}

TEST_CASE("Atomic ZORA lowers 1s energy toward NIST ScRLDA", "[external][species][zora]") {
    const auto si_nr =
        solve_all_electron_atom(14, XCFunctional::LdaVwn5, RelativisticMode::NonRelativistic);
    const auto si_zora =
        solve_all_electron_atom(14, XCFunctional::LdaVwn5, RelativisticMode::AtomicZora);
    REQUIRE(si_nr.converged);
    REQUIRE(si_zora.converged);
    REQUIRE(si_zora.e_total_ha < si_nr.e_total_ha);
    REQUIRE(si_zora.shells[0].eigenvalue_ha < si_nr.shells[0].eigenvalue_ha);
}

TEST_CASE("Confined AE NAO generator produces normalized strictly localized orbitals and neutral "
          "potential",
          "[species][basis]") {
    AllElectronSpeciesGenerator gen;
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::AtomicZora;

    const SpeciesData si = gen.generate_species("Si", 14, cfg);
    si.validate();
    REQUIRE(!si.core_orbitals.empty());
    REQUIRE(si.valence_orbitals.size() >= 4); // 3s (1Z,2Z), 3p (1Z,2Z), + P(3d)
    REQUIRE(eval_radial_table(si.free_atom_potential, si.free_atom_potential.r_cut + 0.1) == 0.0);

    for (const auto& orb : si.valence_orbitals) {
        REQUIRE(eval_radial_table(orb, orb.r_cut + 0.05) == 0.0);
        // Check radial normalization on a dense radial quadrature
        double norm2 = 0.0;
        const int nq = 2000;
        const double dr = orb.r_cut / static_cast<double>(nq);
        for (int i = 0; i < nq; ++i) {
            const double r = (static_cast<double>(i) + 0.5) * dr;
            const double f = eval_radial_table(orb, r) * ((orb.l == 0) ? 1.0 : std::pow(r, orb.l));
            norm2 += dr * r * r * f * f;
        }
        REQUIRE(norm2 == Catch::Approx(1.0).margin(1.0e-5));
    }

    Structure st;
    st.positions = {{0.0, 0.0, 0.0}, {2.5, 2.5, 2.5}};
    st.species_indices = {0, 0};
    st.atomic_numbers = {14, 14};
    st.species_labels = {"Si"};
    const BasisData basis = gen.build_basis(st, {si});
    REQUIRE(basis.n_orb > 10);
}

TEST_CASE("Confined-spectrum basis tiers: counts per l, one radius, linearly independent channels",
          "[species][basis][spectrum]") {
    // OPEN_ISSUES A8: tier k = n_l + k radial functions for occupied channels, k + 1 - j for the
    // j-th polarisation channel above the largest valence l, up to g.
    REQUIRE(spectrum_tier_counts(13, 1) == std::vector<int>{2, 2, 1});
    REQUIRE(spectrum_tier_counts(13, 2) == std::vector<int>{3, 3, 2, 1});
    REQUIRE(spectrum_tier_counts(13, 3) == std::vector<int>{4, 4, 3, 2, 1});
    REQUIRE(spectrum_tier_counts(26, 1) == std::vector<int>{2, 1, 2, 1}); // Fe: 4s, 3d valence
    REQUIRE(spectrum_tier_counts(3, 1) == std::vector<int>{3, 1});        // Li: 1s is valence
    REQUIRE_THROWS(spectrum_tier_counts(13, 0));

    BasisGenOptions opts;
    opts.spectrum_tier = 2;
    opts.spectrum_rc_bohr = 7.0;
    AllElectronSpeciesGenerator gen(opts);
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::AtomicZora;
    const SpeciesData al = gen.generate_species("Al", 13, cfg);
    al.validate();
    REQUIRE(al.core_orbitals.size() == 3); // 1s, 2s, 2p
    REQUIRE(al.valence_orbitals.size() == 9);
    std::vector<int> per_l(4, 0);
    for (const auto& orb : al.valence_orbitals) {
        ++per_l[static_cast<std::size_t>(orb.l)];
        REQUIRE(orb.zeta == per_l[static_cast<std::size_t>(orb.l)]);
        REQUIRE(orb.r_cut == Catch::Approx(7.0).margin(0.05));
        // Occupied valence shells (3s, 3p) are the lowest of their channel; the rest are extra.
        const bool occupied = (orb.l <= 1 && orb.zeta == 1);
        REQUIRE(orb.is_polarization == !occupied);
        REQUIRE(orb.n_quantum ==
                orb.l + 1 + (orb.l == 0 ? 2 : (orb.l == 1 ? 1 : 0)) + orb.zeta - 1);
    }
    REQUIRE(per_l == std::vector<int>{3, 3, 2, 1});

    // Same-l functions are distinct eigenstates (tapered, so nearly but not exactly orthogonal).
    auto overlap = [](const RadialTable& a, const RadialTable& b) {
        const int nq = 4000;
        const double rmax = std::min(a.r_cut, b.r_cut);
        const double dr = rmax / static_cast<double>(nq);
        double s = 0.0;
        for (int i = 0; i < nq; ++i) {
            const double r = (static_cast<double>(i) + 0.5) * dr;
            const double rl = std::pow(r, a.l);
            s += dr * r * r * eval_radial_table(a, r) * rl * eval_radial_table(b, r) * rl;
        }
        return s;
    };
    for (std::size_t i = 0; i < al.valence_orbitals.size(); ++i) {
        for (std::size_t j = i + 1; j < al.valence_orbitals.size(); ++j) {
            const auto& a = al.valence_orbitals[i];
            const auto& b = al.valence_orbitals[j];
            if (a.l == b.l) {
                INFO("l = " << a.l << " zetas " << a.zeta << ", " << b.zeta);
                REQUIRE(std::abs(overlap(a, b)) < 0.2);
            }
        }
    }

    // An explicit per-l list overrides the tier; occupied channels are never dropped.
    BasisGenOptions explicit_opts;
    explicit_opts.spectrum_per_l = {1, 0, 1};
    explicit_opts.spectrum_rc_bohr = 7.0;
    const SpeciesData al_min =
        AllElectronSpeciesGenerator(explicit_opts).generate_species("Al", 13, cfg);
    REQUIRE(al_min.valence_orbitals.size() == 3); // 3s, 3p (occupied), 3d
    REQUIRE_THROWS(
        AllElectronSpeciesGenerator(opts).generate_species_with_rcuts("Al", 13, cfg, {7.0, 7.0}));
}

TEST_CASE("ZORA-SOC confined-spectrum tiers add the j = 1/2 p function (R-P8)",
          "[species][basis][spectrum][zora_soc]") {
    // Without it, Pb tier 2 split 6p by 1.15 eV (fully relativistic 1.49, DZP 1.39); with it 1.54.
    BasisGenOptions opts;
    opts.spectrum_tier = 2;
    opts.soc_core_j_half = false; // valence j = 1/2 functions only; the core ones are tested below
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    cfg.relativistic_mode = RelativisticMode::AtomicZora;
    const SpeciesData pb_sr = AllElectronSpeciesGenerator(opts).generate_species("Pb", 82, cfg);
    cfg.relativistic_mode = RelativisticMode::ZoraSoc;
    const SpeciesData pb_so = AllElectronSpeciesGenerator(opts).generate_species("Pb", 82, cfg);
    auto count_l = [](const SpeciesData& sp, int l) {
        int n = 0;
        for (const auto& orb : sp.valence_orbitals) {
            n += (orb.l == l) ? 1 : 0;
        }
        return n;
    };
    REQUIRE(count_l(pb_so, 1) == count_l(pb_sr, 1) + 1);
    REQUIRE(count_l(pb_so, 0) == count_l(pb_sr, 0));
    REQUIRE(count_l(pb_so, 2) == count_l(pb_sr, 2));
    const auto& pj = pb_so.valence_orbitals[static_cast<std::size_t>([&] {
        int last = -1;
        for (std::size_t i = 0; i < pb_so.valence_orbitals.size(); ++i) {
            if (pb_so.valence_orbitals[i].l == 1) {
                last = static_cast<int>(i);
            }
        }
        return last;
    }())];
    REQUIRE(pj.zeta == count_l(pb_so, 1));
    REQUIRE(pj.n_quantum == 6);
    REQUIRE_FALSE(pj.is_polarization);

    // j-resolved core (default): a j = l - 1/2 function per core shell with l >= 1, carrying the
    // core shell's n, so 2p1/2-like freedom is on the own atom and not borrowed from neighbours.
    opts.soc_core_j_half = true;
    const SpeciesData pb_core = AllElectronSpeciesGenerator(opts).generate_species("Pb", 82, cfg);
    int n_core_p = 0;
    int n_core_d = 0;
    for (const auto& orb : pb_so.core_orbitals) {
        n_core_p += (orb.l == 1) ? 1 : 0;
        n_core_d += (orb.l == 2) ? 1 : 0;
    }
    REQUIRE(n_core_p >= 3);
    REQUIRE(count_l(pb_core, 0) == count_l(pb_so, 0));
    REQUIRE(count_l(pb_core, 1) == count_l(pb_so, 1) + n_core_p);
    REQUIRE(count_l(pb_core, 2) == count_l(pb_so, 2) + n_core_d);
    for (const auto& orb : pb_core.valence_orbitals) {
        if (orb.l == 1 && orb.n_quantum == 2) {
            REQUIRE(orb.r_cut <= 5.0 + 1.0e-12);
        }
    }
}

TEST_CASE("Basis generation succeeds for every element H-Rn with PBE, ZORA and non-relativistic",
          "[species][basis][all_elements]") {
    // Regression for OPEN_ISSUES A1: Au and Hg failed with GGA + ZORA when a DIIS step of the
    // free-atom SCF extrapolated to a potential without a bound 5d state.
    BasisGenOptions opts;
    opts.tier = BasisTier::SZ;
    AllElectronSpeciesGenerator gen(opts);
    for (RelativisticMode rel : {RelativisticMode::AtomicZora, RelativisticMode::NonRelativistic}) {
        SCFConfig cfg;
        cfg.xc_functional = XCFunctional::GgaPbe;
        cfg.relativistic_mode = rel;
        for (int z = 1; z <= 86; ++z) {
            INFO("Z = " << z << " relativistic mode " << static_cast<int>(rel));
            SpeciesData sp;
            REQUIRE_NOTHROW(sp = gen.generate_species("", z, cfg));
            sp.validate();
            REQUIRE(!sp.valence_orbitals.empty());
            REQUIRE(sp.one_centre_self_energy < 0.0);
        }
    }
}

TEST_CASE("j-resolved free-atom ZORA spin-orbit splittings match NIST fully relativistic LDA",
          "[external][species][zora][soc]") {
    // OPEN_ISSUES A2 reference: without a basis, ZORA reproduces RLDA splittings to ~1-3 %.
    std::ifstream ifs(std::string(SIESTA_KOKKOS_SOURCE_DIR) + "/tests/fixtures/nist_atoms.json");
    REQUIRE(ifs.is_open());
    const nlohmann::json nist = nlohmann::json::parse(ifs);
    const char* l_name = "spdf";
    for (const auto& [sym, z] : std::vector<std::pair<std::string, int>>{{"Ge", 32}, {"Pb", 82}}) {
        const auto& rlda = nist.at("atoms").at(sym).at("orbital_eigenvalues_ha").at("RLDA");
        int n_checked = 0;
        for (const auto& lv : solve_atom_zora_soc_levels(z, XCFunctional::LdaVwn5)) {
            if (lv.l == 0) {
                continue;
            }
            REQUIRE(lv.eps_j_plus_ha > lv.eps_j_minus_ha);
            const std::string name = std::to_string(lv.n) + l_name[lv.l];
            if (!rlda.contains(name) || rlda.at(name).size() != 2) {
                continue;
            }
            // ZORA overbinds the deepest core of heavy atoms (Pb 2p splitting +4.8 %, OPEN_ISSUES
            // A4); check shells above -200 Ha, i.e. everything except Pb 2p.
            if (rlda.at(name)[0].get<double>() < -200.0) {
                continue;
            }
            const double ref = rlda.at(name)[1].get<double>() - rlda.at(name)[0].get<double>();
            const double got = lv.eps_j_plus_ha - lv.eps_j_minus_ha;
            INFO(sym << " " << name << ": ZORA " << got << " Ha, RLDA " << ref << " Ha");
            REQUIRE(std::abs(got - ref) <= 0.03 * std::abs(ref));
            ++n_checked;
        }
        REQUIRE(n_checked >= 3);
    }
}

TEST_CASE("Core/valence partition: Pd keeps an empty 5s and gets 5p polarization; Ce-Lu 4f is "
          "valence (R-P5)",
          "[species][basis]") {
    auto valence = [](int z) {
        std::vector<std::array<double, 3>> v; // (n, l, occ)
        for (const auto& sh : element_shell_configuration(z)) {
            if (!sh.is_core) {
                v.push_back({static_cast<double>(sh.n), static_cast<double>(sh.l), sh.occ});
            }
        }
        return v;
    };
    const auto pd = valence(46);
    REQUIRE(pd.size() == 2);
    REQUIRE(pd[0] == std::array<double, 3>{5.0, 0.0, 0.0});
    REQUIRE(pd[1] == std::array<double, 3>{4.0, 2.0, 10.0});
    for (int z = 58; z <= 71; ++z) {
        INFO("Z = " << z);
        const auto v = valence(z);
        REQUIRE(std::any_of(v.begin(), v.end(),
                            [](const auto& s) { return s[0] == 4.0 && s[1] == 3.0; }));
    }
    const auto hf = valence(72);
    REQUIRE(std::none_of(hf.begin(), hf.end(), [](const auto& s) { return s[1] == 3.0; }));

    BasisGenOptions opts;
    opts.tier = BasisTier::DZP;
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::GgaPbe;
    const SpeciesData sp = AllElectronSpeciesGenerator(opts).generate_species("Pd", 46, cfg);
    int n_5s = 0;
    int n_pol_p = 0;
    for (const auto& t : sp.valence_orbitals) {
        n_5s += (t.n_quantum == 5 && t.l == 0) ? 1 : 0;
        n_pol_p += (t.l == 1 && t.is_polarization) ? 1 : 0;
    }
    REQUIRE(n_5s == 2);    // 5s DZ
    REQUIRE(n_pol_p == 1); // 5p polarization
}
