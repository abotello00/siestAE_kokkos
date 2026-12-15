// Internal: dense Hermitian eigen-decomposition on the GPU (cuSOLVER) for CUDA builds.
#pragma once

#include <complex>

namespace siesta_kokkos::scf::detail {

/// True when this build can run dense eigen-decompositions on the device (CUDA with cuSOLVER).
bool device_eigen_available() noexcept;

/// Eigenvalues (ascending, into \p w, length \p n) and, when \p vectors, eigenvectors (in place,
/// columns of the column-major \p a, n x n) of a real symmetric matrix on the device
/// (cusolverDnDsyevd, upper triangle; eigenvalues only leave \p a unchanged). Throws
/// std::runtime_error on failure or when the build has no cuSOLVER.
void device_syevd(int n, double* a, double* w, bool vectors = true);

/// As device_syevd for a complex Hermitian matrix (cusolverDnZheevd).
void device_heevd(int n, std::complex<double>* a, double* w, bool vectors = true);

/// Generalized problem H x = e S x on the device (cusolverDnDsygvd, type 1, upper triangles):
/// eigenvalues into \p w and, when \p vectors, S-orthonormal eigenvectors into \p a; the device
/// factors S (\p b is not modified). Throws OverlapFactorError when S is not positive definite,
/// std::runtime_error on other failures or without cuSOLVER.
void device_sygvd(int n, double* a, const double* b, double* w, bool vectors = true);

/// As device_sygvd for complex Hermitian H and S (cusolverDnZhegvd).
void device_hegvd(int n, std::complex<double>* a, const std::complex<double>* b, double* w,
                  bool vectors = true);

/// Stages of the dense eigen-decompositions timed process-wide (review T-6).
enum class EigenStage {
    Dense,
    DeviceAlloc,
    DeviceH2D,
    DeviceSolve,
    DeviceD2H,
    Assemble,
    Reduce,
    Prepare
};

/// Adds \p seconds to \p stage (thread-safe).
void add_eigen_time(EigenStage stage, double seconds) noexcept;

} // namespace siesta_kokkos::scf::detail
