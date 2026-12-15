/**
 * @file kokkos_ctx.cpp
 * @brief Implementation of Kokkos runtime guard, backend discovery, and host-transfer auditor.
 */

#include "siesta_kokkos/core/kokkos_ctx.hpp"

#include <atomic>
#include <cstring>
#include <string>

#if SIESTA_KOKKOS_HAS_SPGLIB
extern "C" {
#include <spglib.h>
}
#endif

#if SIESTA_KOKKOS_HAS_LIBXC
#include <xc.h>
#endif

#include "cblas_header.hpp"

#if defined(KOKKOS_ENABLE_OPENMP)
#include <omp.h>
#endif

#if SIESTA_KOKKOS_HAS_OPENBLAS
/// @cond
// Declared here rather than taken from <cblas.h>: netlib-style cblas.h headers (e.g. conda-forge
// libcblas) do not declare the OpenBLAS threading extensions even when libopenblas is linked.
extern "C" {
void openblas_set_num_threads(int num_threads);
int openblas_get_num_threads(void);
}
/// @endcond
#endif

namespace siesta_kokkos::core {

namespace {

void configure_blas_threads() noexcept {
#if defined(KOKKOS_ENABLE_OPENMP) && SIESTA_KOKKOS_HAS_OPENBLAS
    if (HostExecSpace::concurrency() > 1) {
        openblas_set_num_threads(1);
    }
#endif
}

std::atomic<std::int64_t> g_total_deep_copies{0};
std::atomic<std::int64_t> g_device_to_host_copies{0};

void audit_begin_deep_copy(Kokkos::Tools::SpaceHandle dst_handle, const char*, const void*,
                           Kokkos::Tools::SpaceHandle src_handle, const char*, const void*,
                           uint64_t) {
    g_total_deep_copies.fetch_add(1, std::memory_order_relaxed);
    const bool dst_is_host = (std::strcmp(dst_handle.name, "Host") == 0);
    const bool src_is_host = (std::strcmp(src_handle.name, "Host") == 0);
    if (dst_is_host && !src_is_host) {
        g_device_to_host_copies.fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace

KokkosGuard::KokkosGuard(int& argc, char**& argv) {
    if (!Kokkos::is_initialized()) {
        Kokkos::initialize(argc, argv);
        owns_init_ = true;
    }
    configure_blas_threads();
}

KokkosGuard::KokkosGuard() {
    if (!Kokkos::is_initialized()) {
        Kokkos::initialize();
        owns_init_ = true;
    }
    configure_blas_threads();
}

KokkosGuard::~KokkosGuard() {
    if (owns_init_ && Kokkos::is_initialized() && !Kokkos::is_finalized()) {
        Kokkos::finalize();
    }
}

ScopedBlasThreads::ScopedBlasThreads(int n_threads) noexcept {
#if SIESTA_KOKKOS_HAS_OPENBLAS
    bool in_parallel = false;
#if defined(KOKKOS_ENABLE_OPENMP)
    in_parallel = (omp_in_parallel() != 0);
#endif
    if (n_threads >= 1 && !in_parallel) {
        previous_ = openblas_get_num_threads();
        if (previous_ != n_threads) {
            openblas_set_num_threads(n_threads);
            active_ = true;
        }
    }
#else
    (void)n_threads;
#endif
}

ScopedBlasThreads::~ScopedBlasThreads() {
#if SIESTA_KOKKOS_HAS_OPENBLAS
    if (active_) {
        openblas_set_num_threads(previous_);
    }
#endif
}

BackendInfo query_backend_info() {
    BackendInfo info;
    info.execution_space = ExecSpace::name();
    info.host_execution_space = HostExecSpace::name();
    info.device_memory_space = DeviceMemSpace::name();
    if (Kokkos::is_initialized()) {
        info.concurrency = ExecSpace::concurrency();
        info.host_concurrency = HostExecSpace::concurrency();
    }
#ifdef KOKKOS_ENABLE_OPENMP
    info.has_openmp = true;
#endif
#ifdef KOKKOS_ENABLE_CUDA
    info.has_cuda = true;
#endif
#ifdef KOKKOS_ENABLE_HIP
    info.has_hip = true;
#endif
#ifdef KOKKOS_ENABLE_SYCL
    info.has_sycl = true;
#endif
#if SIESTA_KOKKOS_HAS_SPGLIB
    info.has_spglib = true;
    info.spglib_version = std::to_string(spg_get_major_version()) + "." +
                          std::to_string(spg_get_minor_version()) + "." +
                          std::to_string(spg_get_micro_version());
#endif
#if SIESTA_KOKKOS_HAS_LIBXC
    info.has_libxc = true;
    info.libxc_version = xc_version_string();
#endif
#if SIESTA_KOKKOS_HAS_BLAS
    info.has_blas = true;
#endif
#if SIESTA_KOKKOS_HAS_FFTW3
    info.has_fftw3 = true;
#endif
#if SIESTA_KOKKOS_HAS_DFTD3
    info.has_dftd3 = true;
#endif
#if SIESTA_KOKKOS_HAS_CUSOLVER
    info.has_cusolver = true;
#endif
    return info;
}

HostTransferAuditor::HostTransferAuditor() {
    g_total_deep_copies.store(0, std::memory_order_relaxed);
    g_device_to_host_copies.store(0, std::memory_order_relaxed);
    Kokkos::Tools::Experimental::set_begin_deep_copy_callback(audit_begin_deep_copy);
}

HostTransferAuditor::~HostTransferAuditor() {
    Kokkos::Tools::Experimental::set_begin_deep_copy_callback(nullptr);
}

std::int64_t HostTransferAuditor::device_to_host_copies() const noexcept {
    return g_device_to_host_copies.load(std::memory_order_relaxed);
}

std::int64_t HostTransferAuditor::total_deep_copies() const noexcept {
    return g_total_deep_copies.load(std::memory_order_relaxed);
}

} // namespace siesta_kokkos::core
