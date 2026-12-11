// Internal: dense Hermitian eigen-decomposition on the GPU (cuSOLVER) for CUDA builds.
#pragma once

#include <complex>

namespace siesta_kokkos::scf::detail {

/// True when this build can run dense eigen-decompositions on the device (CUDA with cuSOLVER).
bool device_eigen_available() noexcept;

/// Eigenvalues (ascending, into \p w, length \p n) and eigenvectors (in place, columns of the
/// column-major \p a, n x n) of a real symmetric matrix on the device (cusolverDnDsyevd, upper
/// triangle). Throws std::runtime_error on failure or when the build has no cuSOLVER.
void device_syevd(int n, double* a, double* w);

/// As device_syevd for a complex Hermitian matrix (cusolverDnZheevd).
void device_heevd(int n, std::complex<double>* a, double* w);

} // namespace siesta_kokkos::scf::detail
