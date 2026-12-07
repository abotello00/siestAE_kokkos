#include "siesta_kokkos/core/kokkos_ctx.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#if SIESTA_KOKKOS_HAS_SPGLIB
extern "C" {
#include <spglib.h>
}
#endif

#if SIESTA_KOKKOS_HAS_LIBXC
#include <xc.h>
// libxc >= 7.1 no longer includes the functional-ID macros from xc.h.
#include <xc_funcs.h>
#endif

TEST_CASE("Linked spglib identifies Si diamond space group 227", "[external][spglib]") {
    const auto info = siesta_kokkos::core::query_backend_info();
    REQUIRE(info.has_spglib);

#if SIESTA_KOKKOS_HAS_SPGLIB
    // Si diamond conventional cubic cell (8 atoms, lattice a = 5.43 A -> 10.261 Bohr)
    double lattice[3][3] = {
        {10.261, 0.0, 0.0},
        {0.0, 10.261, 0.0},
        {0.0, 0.0, 10.261},
    };
    double positions[8][3] = {
        {0.00, 0.00, 0.00}, {0.00, 0.50, 0.50}, {0.50, 0.00, 0.50}, {0.50, 0.50, 0.00},
        {0.25, 0.25, 0.25}, {0.25, 0.75, 0.75}, {0.75, 0.25, 0.75}, {0.75, 0.75, 0.25},
    };
    int types[8] = {1, 1, 1, 1, 1, 1, 1, 1};

    SpglibDataset* dataset = spg_get_dataset(lattice, positions, types, 8, 1.0e-5);
    REQUIRE(dataset != nullptr);
    REQUIRE(dataset->spacegroup_number == 227);
    REQUIRE(dataset->n_operations == 192);
    spg_free_dataset(dataset);
#endif
}

TEST_CASE("Linked Libxc evaluates LDA_X + LDA_C_PW accurately", "[external][libxc]") {
    const auto info = siesta_kokkos::core::query_backend_info();
    REQUIRE(info.has_libxc);

#if SIESTA_KOKKOS_HAS_LIBXC
    xc_func_type fx{};
    xc_func_type fc{};
    REQUIRE(xc_func_init(&fx, XC_LDA_X, XC_UNPOLARIZED) == 0);
    REQUIRE(xc_func_init(&fc, XC_LDA_C_PW, XC_UNPOLARIZED) == 0);

    const double rho[1] = {0.1};
    double ex[1] = {0.0};
    double vx[1] = {0.0};
    double ec[1] = {0.0};
    double vc[1] = {0.0};

    xc_lda_exc_vxc(&fx, 1, rho, ex, vx);
    xc_lda_exc_vxc(&fc, 1, rho, ec, vc);

    // Analytic Slater exchange energy per particle: eps_x = -(3/4)*(3/pi)^(1/3) * rho^(1/3)
    const double pi = 3.1415926535897932384626433832795;
    const double expected_ex = -0.75 * std::cbrt(3.0 / pi) * std::cbrt(rho[0]);
    const double expected_vx = (4.0 / 3.0) * expected_ex;

    REQUIRE(ex[0] == Catch::Approx(expected_ex).epsilon(1.0e-13));
    REQUIRE(vx[0] == Catch::Approx(expected_vx).epsilon(1.0e-13));
    REQUIRE(ec[0] < 0.0);
    REQUIRE(vc[0] < 0.0);

    xc_func_end(&fx);
    xc_func_end(&fc);
#endif
}
