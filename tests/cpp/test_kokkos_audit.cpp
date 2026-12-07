#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/types.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>

using namespace siesta_kokkos::core;

TEST_CASE("Kokkos parallel_for and DualView sync", "[kokkos][dualview]") {
    REQUIRE(Kokkos::is_initialized());

    constexpr int n = 64;
    DualView1D<double> dv("test_vec", n);
    auto h = dv.view_host();
    for (int i = 0; i < n; ++i) {
        h(i) = static_cast<double>(i);
    }
    dv.modify_host();
    dv.sync_device();

    auto d = dv.view_device();
    double sum = 0.0;
    Kokkos::parallel_reduce(
        "sum_iota", Kokkos::RangePolicy<ExecSpace>(0, n),
        KOKKOS_LAMBDA(const int i, double& lsum) { lsum += d(i); }, sum);
    Kokkos::fence();

    REQUIRE(sum == Catch::Approx(0.5 * (n - 1) * n).epsilon(1.0e-12));
}

TEST_CASE("HostTransferAuditor tracks deep_copy and verifies zero copies in device loop",
          "[kokkos][audit]") {
    REQUIRE(Kokkos::is_initialized());

    Kokkos::View<double*, DeviceMemSpace> d_buf("audit_buf", 32);
    Kokkos::View<double*, HostMemSpace> h_buf("audit_host_buf", 32);

    {
        HostTransferAuditor auditor;
        Kokkos::parallel_for(
            "device_only_kernel", Kokkos::RangePolicy<ExecSpace>(0, 32),
            KOKKOS_LAMBDA(const int i) { d_buf(i) = 2.0 * static_cast<double>(i); });
        Kokkos::fence();
        REQUIRE(auditor.total_deep_copies() == 0);
        REQUIRE(auditor.device_to_host_copies() == 0);

        Kokkos::deep_copy(h_buf, d_buf);
        REQUIRE(auditor.total_deep_copies() == 1);
    }
}

TEST_CASE("SparsePattern and GridBatchPlan sync to device cleanly", "[kokkos][plans]") {
    REQUIRE(Kokkos::is_initialized());

    SparsePattern pat;
    pat.n_orb = 2;
    pat.nnz = 2;
    pat.row_ptr = {0, 1, 2};
    pat.col_idx = {0, 1};
    pat.cell_shifts = {0, 0, 0, 1, -1, 0};
    pat.sync_to_device();

    GridBatchPlan plan;
    plan.n_batches = 2;
    plan.n_points_total = 128;
    plan.max_batch_size = 64;
    plan.batch_point_offsets = {0, 64, 128};
    plan.batch_orb_offsets = {0, 2, 4};
    plan.active_orbs = {0, 1, 0, 1};
    plan.sync_to_device();

    REQUIRE(pat.d_row_ptr.extent(0) == 3);
    REQUIRE(plan.d_batch_point_offsets.extent(0) == 3);
}
