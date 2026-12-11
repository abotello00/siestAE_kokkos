cmake_minimum_required(VERSION 3.22)

project(siesta_kokkos VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(FetchContent)

option(SIESTA_KOKKOS_USE_LIBXC "Link against external Libxc if available" ON)
option(SIESTA_KOKKOS_BUILD_TESTS "Build Catch2 C++ unit tests" ON)

# Kokkos, nlohmann_json and Catch2 sources are fetched once into a directory shared by all build presets
# (logs/DECISIONS.md); scripts/snellius/configure_gpu.sh takes nvcc_wrapper from it before configuring.
# Point it elsewhere for a read-only source tree (R-U4).
set(SIESTA_KOKKOS_DEPS_DIR "${PROJECT_SOURCE_DIR}/_deps" CACHE PATH
    "Directory for the fetched Kokkos, nlohmann_json and Catch2 sources")
set(_SIESTA_KOKKOS_DEPS_SRC "${SIESTA_KOKKOS_DEPS_DIR}")

# AppleClang has no OpenMP runtime: use Homebrew's libomp (/opt/homebrew on Apple Silicon, /usr/local on
# Intel) unless OpenMP_CXX_FLAGS is given (R-U4).
if(APPLE AND Kokkos_ENABLE_OPENMP AND NOT OpenMP_CXX_FLAGS)
    set(_libomp_hints "$ENV{HOMEBREW_PREFIX}/opt/libomp" "/opt/homebrew/opt/libomp" "/usr/local/opt/libomp")
    find_path(SIESTA_KOKKOS_LIBOMP_INCLUDE_DIR NAMES omp.h HINTS ${_libomp_hints} PATH_SUFFIXES include
              NO_DEFAULT_PATH)
    find_library(SIESTA_KOKKOS_LIBOMP_LIBRARY NAMES omp HINTS ${_libomp_hints} PATH_SUFFIXES lib
                 NO_DEFAULT_PATH)
    if(SIESTA_KOKKOS_LIBOMP_INCLUDE_DIR AND SIESTA_KOKKOS_LIBOMP_LIBRARY)
        set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${SIESTA_KOKKOS_LIBOMP_INCLUDE_DIR}" CACHE STRING
            "OpenMP flags (Homebrew libomp)")
        set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "OpenMP libraries")
        set(OpenMP_omp_LIBRARY "${SIESTA_KOKKOS_LIBOMP_LIBRARY}" CACHE FILEPATH "Homebrew libomp")
    else()
        message(FATAL_ERROR "Kokkos_ENABLE_OPENMP on macOS needs Homebrew libomp (brew install libomp) or "
                            "OpenMP_CXX_FLAGS / OpenMP_CXX_LIB_NAMES / OpenMP_omp_LIBRARY")
    endif()
endif()

# --- Kokkos 4.x ---
find_package(Kokkos 4.0 QUIET)
if(NOT Kokkos_FOUND)
    set(Kokkos_ENABLE_TESTS OFF CACHE BOOL "Disable Kokkos internal tests" FORCE)
    FetchContent_Declare(
        kokkos
        GIT_REPOSITORY https://github.com/kokkos/kokkos.git
        GIT_TAG 4.5.01
        GIT_SHALLOW TRUE
        SOURCE_DIR "${_SIESTA_KOKKOS_DEPS_SRC}/kokkos-src"
    )
    FetchContent_MakeAvailable(kokkos)
endif()

# --- nlohmann_json ---
find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
    FetchContent_Declare(
        nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.11.3
        GIT_SHALLOW TRUE
        SOURCE_DIR "${_SIESTA_KOKKOS_DEPS_SRC}/nlohmann_json-src"
    )
    FetchContent_MakeAvailable(nlohmann_json)
endif()

include(CTest)

# --- spglib ---
set(SIESTA_KOKKOS_HAS_SPGLIB 0)
find_package(Spglib CONFIG QUIET)
if(Spglib_FOUND AND TARGET Spglib::symspg)
    set(SIESTA_KOKKOS_HAS_SPGLIB 1)
    set(SIESTA_KOKKOS_SPGLIB_TARGET Spglib::symspg)
else()
    find_path(SPGLIB_INCLUDE_DIR
        NAMES spglib.h
        HINTS "$ENV{SPGLIB_ROOT}/include" "/usr/local/opt/spglib/include" "/opt/homebrew/opt/spglib/include" "/usr/local/include"
    )
    find_library(SPGLIB_LIBRARY
        NAMES symspg
        HINTS "$ENV{SPGLIB_ROOT}/lib" "/usr/local/opt/spglib/lib" "/opt/homebrew/opt/spglib/lib" "/usr/local/lib"
    )
    if(SPGLIB_INCLUDE_DIR AND SPGLIB_LIBRARY)
        add_library(siesta_kokkos_spglib INTERFACE)
        target_include_directories(siesta_kokkos_spglib SYSTEM INTERFACE "${SPGLIB_INCLUDE_DIR}")
        target_link_libraries(siesta_kokkos_spglib INTERFACE "${SPGLIB_LIBRARY}")
        set(SIESTA_KOKKOS_HAS_SPGLIB 1)
        set(SIESTA_KOKKOS_SPGLIB_TARGET siesta_kokkos_spglib)
    endif()
endif()

# --- Libxc ---
set(SIESTA_KOKKOS_HAS_LIBXC 0)
if(SIESTA_KOKKOS_USE_LIBXC)
    find_package(Libxc CONFIG QUIET)
    if(Libxc_FOUND AND TARGET Libxc::xc)
        set(SIESTA_KOKKOS_HAS_LIBXC 1)
        set(SIESTA_KOKKOS_LIBXC_TARGET Libxc::xc)
    else()
        find_path(LIBXC_INCLUDE_DIR
            NAMES xc.h
            HINTS "$ENV{LIBXC_ROOT}/include" "${LIBXC_ROOT}/include" "/opt/etsf/include" "/usr/local/include"
        )
        find_library(LIBXC_LIBRARY
            NAMES xc libxc.a
            HINTS "$ENV{LIBXC_ROOT}/lib" "${LIBXC_ROOT}/lib" "/opt/etsf/lib" "/usr/local/lib"
        )
        if(LIBXC_INCLUDE_DIR AND LIBXC_LIBRARY)
            add_library(siesta_kokkos_libxc INTERFACE)
            target_include_directories(siesta_kokkos_libxc SYSTEM INTERFACE "${LIBXC_INCLUDE_DIR}")
            target_link_libraries(siesta_kokkos_libxc INTERFACE "${LIBXC_LIBRARY}")
            set(SIESTA_KOKKOS_HAS_LIBXC 1)
            set(SIESTA_KOKKOS_LIBXC_TARGET siesta_kokkos_libxc)
            if(EXISTS "${LIBXC_INCLUDE_DIR}/xc_version.h")
                file(STRINGS "${LIBXC_INCLUDE_DIR}/xc_version.h" _xc_ver_line REGEX "#define XC_VERSION \"")
                string(REGEX REPLACE ".*XC_VERSION \"([0-9.]+).*" "\\1" Libxc_VERSION "${_xc_ver_line}")
            endif()
        endif()
    endif()
    # The XC kernel test compares the native kernels with Libxc to 1e-14; Libxc 7.1 changed PBE
    # v_sigma at very low density by ~1e-13 relative and zeroes r2SCAN v_tau in an empty spin channel
    # (OPEN_ISSUES B6), so the test suite expects 7.0.
    if(SIESTA_KOKKOS_HAS_LIBXC AND Libxc_VERSION AND Libxc_VERSION VERSION_GREATER_EQUAL 7.1)
        message(WARNING "Libxc ${Libxc_VERSION} found: results are fine, but two Libxc comparisons in "
                        "test_xc.cpp fail with Libxc >= 7.1 (one point of the 1e-14 PBE test, and the "
                        "r2SCAN empty-spin-channel check, where 7.1 sets v_tau to zero). Use Libxc 7.0.x "
                        "to run the test suite.")
    endif()
endif()

# --- BLAS / LAPACK ---
# LAPACK is required. OpenBLAS is preferred ($OPENBLAS_ROOT, Homebrew, then the system or conda paths, e.g.
# Debian/Ubuntu libopenblas-dev): its thread count is pinned inside OpenMP regions (ScopedBlasThreads), which
# avoids N x N oversubscription. Otherwise any LAPACK that CMake finds is used (BLA_VENDOR selects one, e.g.
# Intel10_64lp_seq for MKL or Apple for Accelerate). The CBLAS header (cblas.h, mkl_cblas.h or Accelerate)
# is optional: without it the grid kernels use plain loops (R-U4).
include(CheckCXXSourceCompiles)
set(SIESTA_KOKKOS_HAS_BLAS 0)
set(SIESTA_KOKKOS_HAS_OPENBLAS 0)
set(SIESTA_KOKKOS_CBLAS_MKL 0)
set(SIESTA_KOKKOS_CBLAS_ACCELERATE 0)
set(_skk_lapack_libs "")
set(_skk_cblas_include "")
set(_openblas_hints "$ENV{OPENBLAS_ROOT}" "${OPENBLAS_ROOT}" "/opt/homebrew/opt/openblas" "/usr/local/opt/openblas")
set(_openblas_suffixes openblas-pthread openblas-openmp openblas)
# On macOS the SDK's vecLib framework also has a cblas.h; it must not stand in for OpenBLAS's header.
set(_skk_saved_find_framework "${CMAKE_FIND_FRAMEWORK}")
set(CMAKE_FIND_FRAMEWORK NEVER)
if(NOT BLA_VENDOR OR BLA_VENDOR MATCHES "OpenBLAS")
    find_library(OPENBLAS_LIBRARY NAMES openblas HINTS ${_openblas_hints} PATH_SUFFIXES lib lib64
                 PATHS ENV LD_LIBRARY_PATH)
    if(NOT OPENBLAS_LIBRARY)
        find_library(OPENBLAS_LIBRARY NAMES openblas PATH_SUFFIXES ${_openblas_suffixes})
    endif()
endif()
if(OPENBLAS_LIBRARY)
    get_filename_component(_openblas_libdir "${OPENBLAS_LIBRARY}" DIRECTORY)
    find_path(OPENBLAS_INCLUDE_DIR NAMES cblas.h
              HINTS ${_openblas_hints} "${_openblas_libdir}/.." "${_openblas_libdir}/../.."
              PATH_SUFFIXES include include/openblas ${_openblas_suffixes})
    set(CMAKE_REQUIRED_LIBRARIES "${OPENBLAS_LIBRARY}")
    check_cxx_source_compiles("
        extern \"C\" void dsyevd_(const char*, const char*, const int*, double*, const int*, double*, double*,
                                  const int*, int*, const int*, int*);
        extern \"C\" void openblas_set_num_threads(int);
        int main() { openblas_set_num_threads(1); dsyevd_(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                     nullptr, nullptr, nullptr, nullptr, nullptr); return 0; }" SIESTA_KOKKOS_OPENBLAS_HAS_LAPACK)
    unset(CMAKE_REQUIRED_LIBRARIES)
    set(_skk_lapack_libs "${OPENBLAS_LIBRARY}")
    set(SIESTA_KOKKOS_HAS_OPENBLAS 1)
    if(OPENBLAS_INCLUDE_DIR)
        set(_skk_cblas_include "${OPENBLAS_INCLUDE_DIR}")
        set(SIESTA_KOKKOS_HAS_BLAS 1)
    endif()
endif()
if(NOT SIESTA_KOKKOS_HAS_OPENBLAS OR NOT SIESTA_KOKKOS_OPENBLAS_HAS_LAPACK)
    find_package(LAPACK)
    if(NOT LAPACK_FOUND)
        message(FATAL_ERROR "LAPACK not found. Install OpenBLAS (brew install openblas, apt install "
                            "libopenblas-dev, conda install openblas) and set OPENBLAS_ROOT if needed, or "
                            "choose a vendor with -DBLA_VENDOR=... (Intel10_64lp_seq, Apple, ...)")
    endif()
    list(APPEND _skk_lapack_libs ${LAPACK_LIBRARIES})
    if(NOT SIESTA_KOKKOS_HAS_BLAS)
        if(APPLE AND LAPACK_LIBRARIES MATCHES "Accelerate")
            set(SIESTA_KOKKOS_CBLAS_ACCELERATE 1)
            set(SIESTA_KOKKOS_HAS_BLAS 1)
        else()
            find_path(CBLAS_INCLUDE_DIR NAMES cblas.h mkl_cblas.h HINTS "$ENV{MKLROOT}" PATH_SUFFIXES include)
            if(CBLAS_INCLUDE_DIR)
                set(_skk_cblas_include "${CBLAS_INCLUDE_DIR}")
                set(SIESTA_KOKKOS_HAS_BLAS 1)
                if(NOT EXISTS "${CBLAS_INCLUDE_DIR}/cblas.h")
                    set(SIESTA_KOKKOS_CBLAS_MKL 1)
                endif()
            endif()
        endif()
    endif()
endif()
set(CMAKE_FIND_FRAMEWORK "${_skk_saved_find_framework}")
add_library(siesta_kokkos_blas INTERFACE)
target_link_libraries(siesta_kokkos_blas INTERFACE ${_skk_lapack_libs})
if(_skk_cblas_include)
    target_include_directories(siesta_kokkos_blas SYSTEM INTERFACE "${_skk_cblas_include}")
endif()
set(SIESTA_KOKKOS_BLAS_TARGET siesta_kokkos_blas)
message(STATUS "siesta_kokkos LAPACK: ${_skk_lapack_libs}; CBLAS: ${SIESTA_KOKKOS_HAS_BLAS}; "
               "OpenBLAS thread control: ${SIESTA_KOKKOS_HAS_OPENBLAS}")

# --- cuSOLVER (CUDA builds): dense eigen-decompositions on the GPU (eigen_backend) ---
set(SIESTA_KOKKOS_HAS_CUSOLVER 0)
if(Kokkos_ENABLE_CUDA OR KOKKOS_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(SIESTA_KOKKOS_HAS_CUSOLVER 1)
endif()

# --- Optional FFTW3 ---
set(SIESTA_KOKKOS_HAS_FFTW3 0)
find_path(FFTW3_INCLUDE_DIR
    NAMES fftw3.h
    HINTS "/usr/local/opt/fftw/include" "/opt/homebrew/opt/fftw/include" "/usr/local/include"
)
find_library(FFTW3_LIBRARY
    NAMES fftw3
    HINTS "/usr/local/opt/fftw/lib" "/opt/homebrew/opt/fftw/lib" "/usr/local/lib"
)
if(FFTW3_INCLUDE_DIR AND FFTW3_LIBRARY)
    add_library(siesta_kokkos_fftw3 INTERFACE)
    target_include_directories(siesta_kokkos_fftw3 SYSTEM INTERFACE "${FFTW3_INCLUDE_DIR}")
    target_link_libraries(siesta_kokkos_fftw3 INTERFACE "${FFTW3_LIBRARY}")
    set(SIESTA_KOKKOS_HAS_FFTW3 1)
    set(SIESTA_KOKKOS_FFTW3_TARGET siesta_kokkos_fftw3)
endif()

# --- Optional simple-dftd3 ---
set(SIESTA_KOKKOS_HAS_DFTD3 0)
find_package(s-dftd3 CONFIG QUIET)
if(s-dftd3_FOUND AND TARGET s-dftd3::s-dftd3)
    set(SIESTA_KOKKOS_HAS_DFTD3 1)
endif()

# --- Core Library ---
add_library(siesta_kokkos_core STATIC
    src/core/kokkos_ctx.cpp
    src/core/math_utils.cpp
    src/core/types.cpp
    src/grid/becke_grid.cpp
    src/grid/grid_kernels.cpp
    src/grid/grid_device.cpp
    src/hartree/multipole_hartree.cpp
    src/hartree/multipole_device.cpp
    src/integrals/neighbor_list.cpp
    src/integrals/two_center.cpp
    src/io/case_json.cpp
    src/io/observables_json.cpp
    src/observables/forces_stress.cpp
    src/scf/controller.cpp
    src/scf/descriptors.cpp
    src/scf/driver.cpp
    src/scf/dense_eigen_device.cpp
    src/scf/eigensolver.cpp
    src/scf/mixer.cpp
    src/species/basis_gen.cpp
    src/species/pseudo_atom.cpp
    src/species/basis_opt.cpp
    src/species/radial_solver.cpp
    src/symmetry/engine.cpp
    src/symmetry/projection.cpp
    src/symmetry/spacegroup.cpp
    src/xc/dftd3.cpp
    src/xc/libxc_bridge.cpp
    src/xc/rvv10.cpp
)

target_include_directories(siesta_kokkos_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_compile_features(siesta_kokkos_core PUBLIC cxx_std_20)
target_compile_options(siesta_kokkos_core PRIVATE -Wall -Wextra -Wpedantic)

target_compile_definitions(siesta_kokkos_core
    PUBLIC
        SIESTA_KOKKOS_HAS_SPGLIB=${SIESTA_KOKKOS_HAS_SPGLIB}
        SIESTA_KOKKOS_HAS_LIBXC=${SIESTA_KOKKOS_HAS_LIBXC}
        SIESTA_KOKKOS_HAS_BLAS=${SIESTA_KOKKOS_HAS_BLAS}
        SIESTA_KOKKOS_HAS_OPENBLAS=${SIESTA_KOKKOS_HAS_OPENBLAS}
        SIESTA_KOKKOS_CBLAS_MKL=${SIESTA_KOKKOS_CBLAS_MKL}
        SIESTA_KOKKOS_CBLAS_ACCELERATE=${SIESTA_KOKKOS_CBLAS_ACCELERATE}
        SIESTA_KOKKOS_HAS_FFTW3=${SIESTA_KOKKOS_HAS_FFTW3}
        SIESTA_KOKKOS_HAS_DFTD3=${SIESTA_KOKKOS_HAS_DFTD3}
        SIESTA_KOKKOS_HAS_CUSOLVER=${SIESTA_KOKKOS_HAS_CUSOLVER}
)

target_link_libraries(siesta_kokkos_core
    PUBLIC
        Kokkos::kokkos
        nlohmann_json::nlohmann_json
)

if(SIESTA_KOKKOS_HAS_SPGLIB)
    target_link_libraries(siesta_kokkos_core PUBLIC ${SIESTA_KOKKOS_SPGLIB_TARGET})
endif()
if(SIESTA_KOKKOS_HAS_LIBXC)
    target_link_libraries(siesta_kokkos_core PUBLIC ${SIESTA_KOKKOS_LIBXC_TARGET})
endif()
target_link_libraries(siesta_kokkos_core PUBLIC ${SIESTA_KOKKOS_BLAS_TARGET})
if(SIESTA_KOKKOS_HAS_FFTW3)
    target_link_libraries(siesta_kokkos_core PUBLIC ${SIESTA_KOKKOS_FFTW3_TARGET})
endif()
if(SIESTA_KOKKOS_HAS_DFTD3)
    target_link_libraries(siesta_kokkos_core PUBLIC s-dftd3::s-dftd3)
endif()
if(SIESTA_KOKKOS_HAS_CUSOLVER)
    target_link_libraries(siesta_kokkos_core PUBLIC CUDA::cusolver)
endif()

# --- CLI Runner ---
add_executable(siesta_kokkos_run apps/siesta_kokkos_run.cpp)
target_compile_options(siesta_kokkos_run PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(siesta_kokkos_run PRIVATE siesta_kokkos_core)

# --- Catch2 C++ Tests ---
if(SIESTA_KOKKOS_BUILD_TESTS AND BUILD_TESTING)
    find_package(Catch2 3 QUIET)
    if(NOT Catch2_FOUND)
        FetchContent_Declare(
            Catch2
            GIT_REPOSITORY https://github.com/catchorg/Catch2.git
            GIT_TAG v3.7.1
            GIT_SHALLOW TRUE
            SOURCE_DIR "${_SIESTA_KOKKOS_DEPS_SRC}/catch2-src"
        )
        FetchContent_MakeAvailable(Catch2)
    endif()

    add_executable(siesta_kokkos_tests
        tests/cpp/test_main.cpp
        tests/cpp/test_core_types.cpp
        tests/cpp/test_kokkos_audit.cpp
        tests/cpp/test_external_libs.cpp
        tests/cpp/test_dftd3.cpp
        tests/cpp/test_pseudo_atom.cpp
        tests/cpp/test_xc.cpp
        tests/cpp/test_radial_species.cpp
        tests/cpp/test_scf.cpp
        tests/cpp/test_forces_stress.cpp
        tests/cpp/test_symmetry.cpp
        tests/cpp/test_phase3_physics.cpp
        tests/cpp/test_phase4_profiling_streaming.cpp
        tests/cpp/test_two_center.cpp
        tests/cpp/test_grid_hartree.cpp
    )
    target_compile_definitions(siesta_kokkos_tests PRIVATE
        SIESTA_KOKKOS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    target_compile_options(siesta_kokkos_tests PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(siesta_kokkos_tests PRIVATE siesta_kokkos_core Catch2::Catch2)
    add_test(NAME siesta_kokkos_tests COMMAND siesta_kokkos_tests)
endif()
