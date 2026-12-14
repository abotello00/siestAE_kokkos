/**
 * @file dense_eigen_device.cpp
 * @brief Dense Hermitian eigen-decomposition on the GPU through cuSOLVER (CUDA builds).
 *
 * The host eigensolver keeps the Bloch assembly, the Cholesky transforms and the density matrix;
 * only the O(n^3) tridiagonal reduction, its solution and the back-transformation (syevd/heevd)
 * move to the device, which is the part of LAPACK that stops scaling beyond ~20 host threads.
 */

#include "dense_eigen_device.hpp"

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>

#if SIESTA_KOKKOS_HAS_CUSOLVER
#include <cusolverDn.h>
#endif

namespace siesta_kokkos::scf::detail {

#if SIESTA_KOKKOS_HAS_CUSOLVER

namespace {

using DevD = Kokkos::View<double*, Kokkos::CudaSpace>;
using DevI = Kokkos::View<int*, Kokkos::CudaSpace>;
using HostD = Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

std::mutex g_mutex;
cusolverDnHandle_t g_handle = nullptr;

void check(cusolverStatus_t s, const char* what) {
    if (s != CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuSOLVER ") + what + " failed (status " +
                                 std::to_string(static_cast<int>(s)) + ").");
    }
}

/// One handle per process on Kokkos' CUDA stream, destroyed before Kokkos finalizes.
cusolverDnHandle_t handle() {
    if (g_handle == nullptr) {
        check(cusolverDnCreate(&g_handle), "handle creation");
        Kokkos::push_finalize_hook([] {
            if (g_handle != nullptr) {
                cusolverDnDestroy(g_handle);
                g_handle = nullptr;
            }
        });
    }
    check(cusolverDnSetStream(g_handle, Kokkos::Cuda().cuda_stream()), "stream setup");
    return g_handle;
}

DevD dev_buffer(const char* label, std::size_t n) {
    return DevD(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), n);
}

int info_value(const DevI& d_info) {
    const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_info);
    return h(0);
}

} // namespace

bool device_eigen_available() noexcept {
    return true;
}

void device_syevd(int n, double* a, double* w, bool vectors) {
    const auto mode = vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    const std::lock_guard<std::mutex> lock(g_mutex);
    const auto nn = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    const auto nu = static_cast<std::size_t>(n);
    cusolverDnHandle_t h = handle();
    DevD d_a = dev_buffer("skk_eig_a", nn);
    DevD d_w = dev_buffer("skk_eig_w", nu);
    DevI d_info("skk_eig_info", 1);
    Kokkos::deep_copy(d_a, HostD(a, nn));
    int lwork = 0;
    check(cusolverDnDsyevd_bufferSize(h, mode, CUBLAS_FILL_MODE_UPPER, n, d_a.data(), n, d_w.data(),
                                      &lwork),
          "Dsyevd workspace query");
    DevD d_work = dev_buffer("skk_eig_work", static_cast<std::size_t>(lwork > 0 ? lwork : 1));
    check(cusolverDnDsyevd(h, mode, CUBLAS_FILL_MODE_UPPER, n, d_a.data(), n, d_w.data(),
                           d_work.data(), lwork, d_info.data()),
          "Dsyevd");
    if (const int info = info_value(d_info); info != 0) {
        throw std::runtime_error("cuSOLVER Dsyevd diagonalization failed (info " +
                                 std::to_string(info) + ").");
    }
    if (vectors) {
        Kokkos::deep_copy(HostD(a, nn), d_a);
    }
    Kokkos::deep_copy(HostD(w, nu), d_w);
}

void device_heevd(int n, std::complex<double>* a, double* w, bool vectors) {
    const auto mode = vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    const std::lock_guard<std::mutex> lock(g_mutex);
    const auto nn2 = 2 * static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    const auto nu = static_cast<std::size_t>(n);
    cusolverDnHandle_t h = handle();
    DevD d_a = dev_buffer("skk_eig_a", nn2); // interleaved re/im = cuDoubleComplex
    DevD d_w = dev_buffer("skk_eig_w", nu);
    DevI d_info("skk_eig_info", 1);
    Kokkos::deep_copy(d_a, HostD(reinterpret_cast<double*>(a), nn2));
    auto* za = reinterpret_cast<cuDoubleComplex*>(d_a.data());
    int lwork = 0;
    check(
        cusolverDnZheevd_bufferSize(h, mode, CUBLAS_FILL_MODE_UPPER, n, za, n, d_w.data(), &lwork),
        "Zheevd workspace query");
    DevD d_work = dev_buffer("skk_eig_work", 2 * static_cast<std::size_t>(lwork > 0 ? lwork : 1));
    check(cusolverDnZheevd(h, mode, CUBLAS_FILL_MODE_UPPER, n, za, n, d_w.data(),
                           reinterpret_cast<cuDoubleComplex*>(d_work.data()), lwork, d_info.data()),
          "Zheevd");
    if (const int info = info_value(d_info); info != 0) {
        throw std::runtime_error("cuSOLVER Zheevd diagonalization failed (info " +
                                 std::to_string(info) + ").");
    }
    if (vectors) {
        Kokkos::deep_copy(HostD(reinterpret_cast<double*>(a), nn2), d_a);
    }
    Kokkos::deep_copy(HostD(w, nu), d_w);
}

#else

bool device_eigen_available() noexcept {
    return false;
}

void device_syevd(int, double*, double*, bool) {
    throw std::runtime_error("This build has no device eigensolver (CUDA with cuSOLVER).");
}

void device_heevd(int, std::complex<double>*, double*, bool) {
    throw std::runtime_error("This build has no device eigensolver (CUDA with cuSOLVER).");
}

#endif

} // namespace siesta_kokkos::scf::detail
