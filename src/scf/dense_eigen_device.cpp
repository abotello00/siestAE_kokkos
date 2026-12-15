/**
 * @file dense_eigen_device.cpp
 * @brief Dense Hermitian eigen-decomposition on the GPU through cuSOLVER (CUDA builds).
 *
 * The host eigensolver keeps the Bloch assembly, the Cholesky transforms and the density matrix;
 * only the O(n^3) tridiagonal reduction, its solution and the back-transformation (syevd/heevd)
 * move to the device, which is the part of LAPACK that stops scaling beyond ~20 host threads.
 */

#include "dense_eigen_device.hpp"
#include "siesta_kokkos/scf/eigensolver.hpp"

#include <Kokkos_Core.hpp>

#include <chrono>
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
// Device buffers reused across calls under g_mutex, grown to the largest problem seen and
// released before Kokkos finalizes (review T-6: no allocation per (spin, k) solve).
DevD g_a;
DevD g_b;
DevD g_w;
DevD g_work;
DevI g_info;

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
            g_a = DevD();
            g_b = DevD();
            g_w = DevD();
            g_work = DevD();
            g_info = DevI();
            if (g_handle != nullptr) {
                cusolverDnDestroy(g_handle);
                g_handle = nullptr;
            }
        });
    }
    check(cusolverDnSetStream(g_handle, Kokkos::Cuda().cuda_stream()), "stream setup");
    return g_handle;
}

/// \p v holds at least \p n doubles (reallocated, old buffer freed first, only when too small).
void ensure(DevD& v, const char* label, std::size_t n) {
    if (v.extent(0) < n) {
        v = DevD();
        v = DevD(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), n);
    }
}

using Clock = std::chrono::steady_clock;
double lap(Clock::time_point& t) {
    const auto now = Clock::now();
    const double s = std::chrono::duration<double>(now - t).count();
    t = now;
    return s;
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
    auto t = Clock::now();
    cusolverDnHandle_t h = handle();
    ensure(g_a, "skk_eig_a", nn);
    ensure(g_w, "skk_eig_w", nu);
    if (g_info.extent(0) == 0) {
        g_info = DevI("skk_eig_info", 1);
    }
    int lwork = 0;
    check(cusolverDnDsyevd_bufferSize(h, mode, CUBLAS_FILL_MODE_UPPER, n, g_a.data(), n, g_w.data(),
                                      &lwork),
          "Dsyevd workspace query");
    ensure(g_work, "skk_eig_work", static_cast<std::size_t>(lwork > 0 ? lwork : 1));
    add_eigen_time(EigenStage::DeviceAlloc, lap(t));
    Kokkos::deep_copy(Kokkos::subview(g_a, std::make_pair(std::size_t{0}, nn)), HostD(a, nn));
    add_eigen_time(EigenStage::DeviceH2D, lap(t));
    check(cusolverDnDsyevd(h, mode, CUBLAS_FILL_MODE_UPPER, n, g_a.data(), n, g_w.data(),
                           g_work.data(), lwork, g_info.data()),
          "Dsyevd");
    const int info = info_value(g_info); // synchronizes
    add_eigen_time(EigenStage::DeviceSolve, lap(t));
    if (info != 0) {
        throw std::runtime_error("cuSOLVER Dsyevd diagonalization failed (info " +
                                 std::to_string(info) + ").");
    }
    if (vectors) {
        Kokkos::deep_copy(HostD(a, nn), Kokkos::subview(g_a, std::make_pair(std::size_t{0}, nn)));
    }
    Kokkos::deep_copy(HostD(w, nu), Kokkos::subview(g_w, std::make_pair(std::size_t{0}, nu)));
    add_eigen_time(EigenStage::DeviceD2H, lap(t));
}

void device_heevd(int n, std::complex<double>* a, double* w, bool vectors) {
    const auto mode = vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    const std::lock_guard<std::mutex> lock(g_mutex);
    const auto nn2 = 2 * static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    const auto nu = static_cast<std::size_t>(n);
    auto t = Clock::now();
    cusolverDnHandle_t h = handle();
    ensure(g_a, "skk_eig_a", nn2); // interleaved re/im = cuDoubleComplex
    ensure(g_w, "skk_eig_w", nu);
    if (g_info.extent(0) == 0) {
        g_info = DevI("skk_eig_info", 1);
    }
    auto* za = reinterpret_cast<cuDoubleComplex*>(g_a.data());
    int lwork = 0;
    check(
        cusolverDnZheevd_bufferSize(h, mode, CUBLAS_FILL_MODE_UPPER, n, za, n, g_w.data(), &lwork),
        "Zheevd workspace query");
    ensure(g_work, "skk_eig_work", 2 * static_cast<std::size_t>(lwork > 0 ? lwork : 1));
    add_eigen_time(EigenStage::DeviceAlloc, lap(t));
    const auto a_sub = Kokkos::subview(g_a, std::make_pair(std::size_t{0}, nn2));
    Kokkos::deep_copy(a_sub, HostD(reinterpret_cast<double*>(a), nn2));
    add_eigen_time(EigenStage::DeviceH2D, lap(t));
    check(cusolverDnZheevd(h, mode, CUBLAS_FILL_MODE_UPPER, n, za, n, g_w.data(),
                           reinterpret_cast<cuDoubleComplex*>(g_work.data()), lwork, g_info.data()),
          "Zheevd");
    const int info = info_value(g_info); // synchronizes
    add_eigen_time(EigenStage::DeviceSolve, lap(t));
    if (info != 0) {
        throw std::runtime_error("cuSOLVER Zheevd diagonalization failed (info " +
                                 std::to_string(info) + ").");
    }
    if (vectors) {
        Kokkos::deep_copy(HostD(reinterpret_cast<double*>(a), nn2), a_sub);
    }
    Kokkos::deep_copy(HostD(w, nu), Kokkos::subview(g_w, std::make_pair(std::size_t{0}, nu)));
    add_eigen_time(EigenStage::DeviceD2H, lap(t));
}

namespace {

/// cuSOLVER generalized solve: \p upload_a / \p upload_b fill g_a / g_b, \p call runs sygvd/hegvd
/// with lwork, \p doubles_per_elem is 1 (real) or 2 (complex).
template <class Query, class Call>
void generalized(int n, std::size_t doubles_per_elem, double* a, const double* b, double* w,
                 bool vectors, const Query& query, const Call& call, const char* what) {
    const std::lock_guard<std::mutex> lock(g_mutex);
    const auto nn = doubles_per_elem * static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    const auto nu = static_cast<std::size_t>(n);
    auto t = Clock::now();
    cusolverDnHandle_t h = handle();
    ensure(g_a, "skk_eig_a", nn);
    ensure(g_b, "skk_eig_b", nn);
    ensure(g_w, "skk_eig_w", nu);
    if (g_info.extent(0) == 0) {
        g_info = DevI("skk_eig_info", 1);
    }
    const auto mode = vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    int lwork = 0;
    check(query(h, mode, &lwork), "generalized workspace query");
    ensure(g_work, "skk_eig_work",
           doubles_per_elem * static_cast<std::size_t>(lwork > 0 ? lwork : 1));
    add_eigen_time(EigenStage::DeviceAlloc, lap(t));
    const auto a_sub = Kokkos::subview(g_a, std::make_pair(std::size_t{0}, nn));
    const auto b_sub = Kokkos::subview(g_b, std::make_pair(std::size_t{0}, nn));
    Kokkos::deep_copy(a_sub, HostD(a, nn));
    Kokkos::deep_copy(
        b_sub,
        Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
            b, nn));
    add_eigen_time(EigenStage::DeviceH2D, lap(t));
    check(call(h, mode, lwork), what);
    const int info = info_value(g_info); // synchronizes
    add_eigen_time(EigenStage::DeviceSolve, lap(t));
    if (info > n) {
        throw OverlapFactorError(std::string("cuSOLVER ") + what +
                                 ": overlap S(k) not positive definite (leading minor " +
                                 std::to_string(info - n) + ").");
    }
    if (info != 0) {
        throw std::runtime_error(std::string("cuSOLVER ") + what + " failed (info " +
                                 std::to_string(info) + ").");
    }
    if (vectors) {
        Kokkos::deep_copy(HostD(a, nn), a_sub);
    }
    Kokkos::deep_copy(HostD(w, nu), Kokkos::subview(g_w, std::make_pair(std::size_t{0}, nu)));
    add_eigen_time(EigenStage::DeviceD2H, lap(t));
}

} // namespace

void device_sygvd(int n, double* a, const double* b, double* w, bool vectors) {
    generalized(
        n, 1, a, b, w, vectors,
        [&](cusolverDnHandle_t h, cusolverEigMode_t mode, int* lwork) {
            return cusolverDnDsygvd_bufferSize(h, CUSOLVER_EIG_TYPE_1, mode, CUBLAS_FILL_MODE_UPPER,
                                               n, g_a.data(), n, g_b.data(), n, g_w.data(), lwork);
        },
        [&](cusolverDnHandle_t h, cusolverEigMode_t mode, int lwork) {
            return cusolverDnDsygvd(h, CUSOLVER_EIG_TYPE_1, mode, CUBLAS_FILL_MODE_UPPER, n,
                                    g_a.data(), n, g_b.data(), n, g_w.data(), g_work.data(), lwork,
                                    g_info.data());
        },
        "Dsygvd");
}

void device_hegvd(int n, std::complex<double>* a, const std::complex<double>* b, double* w,
                  bool vectors) {
    const auto za = [] { return reinterpret_cast<cuDoubleComplex*>(g_a.data()); };
    const auto zb = [] { return reinterpret_cast<cuDoubleComplex*>(g_b.data()); };
    generalized(
        n, 2, reinterpret_cast<double*>(a), reinterpret_cast<const double*>(b), w, vectors,
        [&](cusolverDnHandle_t h, cusolverEigMode_t mode, int* lwork) {
            return cusolverDnZhegvd_bufferSize(h, CUSOLVER_EIG_TYPE_1, mode, CUBLAS_FILL_MODE_UPPER,
                                               n, za(), n, zb(), n, g_w.data(), lwork);
        },
        [&](cusolverDnHandle_t h, cusolverEigMode_t mode, int lwork) {
            return cusolverDnZhegvd(h, CUSOLVER_EIG_TYPE_1, mode, CUBLAS_FILL_MODE_UPPER, n, za(),
                                    n, zb(), n, g_w.data(),
                                    reinterpret_cast<cuDoubleComplex*>(g_work.data()), lwork,
                                    g_info.data());
        },
        "Zhegvd");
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

void device_sygvd(int, double*, const double*, double*, bool) {
    throw std::runtime_error("This build has no device eigensolver (CUDA with cuSOLVER).");
}

void device_hegvd(int, std::complex<double>*, const std::complex<double>*, double*, bool) {
    throw std::runtime_error("This build has no device eigensolver (CUDA with cuSOLVER).");
}

#endif

} // namespace siesta_kokkos::scf::detail
