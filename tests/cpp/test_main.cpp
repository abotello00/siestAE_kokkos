#include "siesta_kokkos/core/kokkos_ctx.hpp"

#include <catch2/catch_session.hpp>

int main(int argc, char* argv[]) {
    siesta_kokkos::core::KokkosGuard kokkos_guard(argc, argv);
    return Catch::Session().run(argc, argv);
}
