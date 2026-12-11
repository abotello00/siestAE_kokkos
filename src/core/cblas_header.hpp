// Internal: the CBLAS header of the BLAS that CMake chose (R-U4). OpenBLAS and netlib provide
// <cblas.h>, Intel MKL <mkl_cblas.h>, Apple Accelerate its umbrella header.
#pragma once

#if SIESTA_KOKKOS_HAS_BLAS
#if SIESTA_KOKKOS_CBLAS_MKL
#include <mkl_cblas.h>
#elif SIESTA_KOKKOS_CBLAS_ACCELERATE
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif
