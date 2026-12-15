/**
 * @file kokkos_ctx.hpp
 * @brief Kokkos execution/memory space aliases, RAII runtime guard, backend discovery, and transfer
 * auditor.
 *
 * @par Theory
 * Enforces single-source performance portability (D-005) by encapsulating Kokkos execution spaces,
 * \c Kokkos::DualView aliases, and a \c Kokkos::Tools::Experimental deep-copy auditor that verifies
 * zero per-iteration host transfers inside the SCF loop.
 *
 * @par Algorithm
 * \c KokkosGuard initializes Kokkos on construction only if not already initialized and finalizes
 * on destruction only if it performed the initialization. \c HostTransferAuditor registers a
 * Kokkos Tools \c begin_deep_copy callback for the scope lifetime and tracks copies into \c
 * HostSpace.
 *
 * @par Invariants
 * - No hidden global state is mutated outside Kokkos' own runtime lifecycle.
 * - Nested \c HostTransferAuditor scopes are disallowed or tracked cleanly via an explicit atomic
 * counter.
 *
 * @par SIESTA/AE Mapping
 * Replaces JAX/XLA device context management and CUDA-only FFI wrappers in \c jsiesta.
 */

#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_DualView.hpp>

#include <cstdint>
#include <string>
#include <type_traits>

namespace siesta_kokkos::core {

/// Primary Kokkos device execution space (CUDA/HIP/SYCL/OpenMP/Serial).
using ExecSpace = Kokkos::DefaultExecutionSpace;

/// Primary Kokkos host execution space.
using HostExecSpace = Kokkos::DefaultHostExecutionSpace;

/// Primary Kokkos device memory space.
using DeviceMemSpace = ExecSpace::memory_space;

/// Whether the default execution space is an accelerator (it differs from the host execution
/// space). The one definition of "runs on a device" for every stage (review T-1): memory
/// accessibility is not used, since builds whose device memory the host can read (UVM, APUs) still
/// execute on the accelerator, and CPU builds run the device kernels on host threads.
inline constexpr bool kHasDeviceExecution = !std::is_same_v<ExecSpace, HostExecSpace>;

/// Primary Kokkos host memory space.
using HostMemSpace = Kokkos::HostSpace;

/// @cond DOXYGEN_SKIP
namespace detail {
#if defined(KOKKOS_ENABLE_CUDA)
using PinnedHostSpaceSel = Kokkos::CudaHostPinnedSpace;
#elif defined(KOKKOS_ENABLE_HIP)
using PinnedHostSpaceSel = Kokkos::HIPHostPinnedSpace;
#elif defined(KOKKOS_ENABLE_SYCL)
using PinnedHostSpaceSel = Kokkos::SYCLHostUSMSpace;
#else
using PinnedHostSpaceSel = Kokkos::HostSpace;
#endif
} // namespace detail
/// @endcond

/// Portable page-locked pinned host memory space for double-buffered GPU chunk streaming.
using PinnedHostMemSpace = detail::PinnedHostSpaceSel;

/// Rank-1 Kokkos DualView template alias.
template <typename T> using DualView1D = Kokkos::DualView<T*, Kokkos::LayoutRight, ExecSpace>;

/// Rank-2 Kokkos DualView template alias (row-major LayoutRight for C++ interoperability).
template <typename T> using DualView2D = Kokkos::DualView<T**, Kokkos::LayoutRight, ExecSpace>;

/// Rank-3 Kokkos DualView template alias (row-major LayoutRight).
template <typename T> using DualView3D = Kokkos::DualView<T***, Kokkos::LayoutRight, ExecSpace>;

/**
 * @brief Snapshot of active Kokkos execution backend and linked external scientific libraries.
 *
 * @par Theory
 * Reports compile-time and runtime capabilities so benchmarks and parity tests can record exact
 * provenance (backend, concurrency, \c spglib, \c Libxc, BLAS/LAPACK, FFTW3, \c simple-dftd3).
 *
 * @par Algorithm
 * Populated on demand by querying Kokkos space names and external library version symbols.
 *
 * @par Invariants
 * - All boolean availability flags match the linked CMake build configuration.
 *
 * @par SIESTA/AE Mapping
 * Analogous to SIESTA's startup banner and \c jsiesta runtime backend probe.
 */
struct BackendInfo {
    /// Active Kokkos default execution space name.
    std::string execution_space;
    /// Active Kokkos default host execution space name.
    std::string host_execution_space;
    /// Active Kokkos device memory space name.
    std::string device_memory_space;
    /// Runtime concurrency reported by \c ExecSpace::concurrency() (GPU threads on device builds).
    int concurrency = 1;
    /// Host threads, \c HostExecSpace::concurrency() (the OpenMP thread count).
    int host_concurrency = 1;
    /// Whether Kokkos OpenMP backend is enabled.
    bool has_openmp = false;
    /// Whether Kokkos CUDA backend is enabled.
    bool has_cuda = false;
    /// Whether Kokkos HIP backend is enabled.
    bool has_hip = false;
    /// Whether Kokkos SYCL backend is enabled.
    bool has_sycl = false;
    /// Whether \c spglib C API is linked.
    bool has_spglib = false;
    /// Linked \c spglib version string (empty if unavailable).
    std::string spglib_version;
    /// Whether \c Libxc C API is linked.
    bool has_libxc = false;
    /// Linked \c Libxc version string (empty if unavailable).
    std::string libxc_version;
    /// Whether BLAS/LAPACK is linked.
    bool has_blas = false;
    /// Whether FFTW3 is linked.
    bool has_fftw3 = false;
    /// Whether \c simple-dftd3 is linked.
    bool has_dftd3 = false;
    /// Whether cuSOLVER is linked (device eigensolver, CUDA builds).
    bool has_cusolver = false;
};

/**
 * @brief RAII wrapper for \c Kokkos::initialize and \c Kokkos::finalize.
 *
 * @par Theory
 * Guarantees deterministic Kokkos runtime initialization and cleanup across CLI binaries and tests.
 *
 * @par Algorithm
 * Checks \c Kokkos::is_initialized() before calling \c Kokkos::initialize and finalizes on
 * destruction only if this guard initialized Kokkos.
 *
 * @par Invariants
 * - Non-copyable and non-movable.
 * - Safe to construct when Kokkos is already initialized (e.g. inside Catch2 main or sub-scopes).
 *
 * @par SIESTA/AE Mapping
 * Replaces global MPI/JAX runtime bootstrap.
 */
class KokkosGuard {
public:
    /**
     * @brief Construct and initialize Kokkos if not already initialized.
     *
     * @par Theory
     * Initializes the active Kokkos execution spaces from CLI arguments.
     *
     * @par Algorithm
     * Calls \c Kokkos::initialize(argc, argv) when \c !Kokkos::is_initialized().
     *
     * @param argc Argument count passed to Kokkos.
     * @param argv Argument vector passed to Kokkos.
     *
     * @par Invariants
     * - After construction, \c Kokkos::is_initialized() is true.
     *
     * @par SIESTA/AE Mapping
     * Entry-point runtime setup analogous to \c siesta_init.
     */
    KokkosGuard(int& argc, char**& argv);

    /**
     * @brief Default-construct and initialize Kokkos with empty arguments if needed.
     *
     * @par Theory
     * Convenience constructor for library calls and unit tests without \c main arguments.
     *
     * @par Algorithm
     * Calls \c Kokkos::initialize() when \c !Kokkos::is_initialized().
     *
     * @par Invariants
     * - After construction, \c Kokkos::is_initialized() is true.
     *
     * @par SIESTA/AE Mapping
     * Test-harness runtime guard.
     */
    KokkosGuard();

    /// Finalize Kokkos if this guard owned initialization.
    ~KokkosGuard();

    KokkosGuard(const KokkosGuard&) = delete;
    KokkosGuard& operator=(const KokkosGuard&) = delete;
    KokkosGuard(KokkosGuard&&) = delete;
    KokkosGuard& operator=(KokkosGuard&&) = delete;

private:
    bool owns_init_ = false;
};

/**
 * @brief RAII scope that lets OpenBLAS use the host threads for serial-section dense LAPACK work.
 *
 * @par Theory
 * Under `Kokkos::OpenMP`, `KokkosGuard` pins OpenBLAS to one thread so BLAS calls issued from
 * inside host parallel regions never oversubscribe cores. Dense generalized eigensolves run
 * outside any parallel region, where those Kokkos threads are idle; letting OpenBLAS use them
 * there recovers threaded `?syevd`/`?trsm`/`?gemm` throughput.
 *
 * @par Algorithm
 * On construction, when OpenBLAS is linked (`SIESTA_KOKKOS_HAS_OPENBLAS`), `n_threads >= 1`, and
 * the caller is not inside an OpenMP parallel region, records `openblas_get_num_threads()` and
 * calls `openblas_set_num_threads(n_threads)` (when different); the destructor restores the
 * recorded value. `n_threads == 1` thus forces serial BLAS for k-parallel solves nested in a raised
 * scope.
 * Otherwise it is a no-op.
 *
 * @param n_threads Requested OpenBLAS thread count (typically `HostExecSpace::concurrency()`).
 *
 * @par Invariants
 * - The OpenBLAS thread count after destruction equals the count before construction.
 * - Never changes the thread count from inside an OpenMP parallel region.
 *
 * @par SIESTA/AE Mapping
 * Analogue of SIESTA's threaded-LAPACK `diagon` section between OpenMP grid regions.
 */
class ScopedBlasThreads {
public:
    /**
     * @brief Temporarily set the OpenBLAS thread count (see class documentation).
     * @param n_threads Requested OpenBLAS thread count; `1` forces single-threaded BLAS inside an
     * outer scope that raised it (k-parallel solves); values `<= 0` leave it unchanged.
     */
    explicit ScopedBlasThreads(int n_threads) noexcept;

    /// Restore the OpenBLAS thread count recorded at construction.
    ~ScopedBlasThreads();

    ScopedBlasThreads(const ScopedBlasThreads&) = delete;
    ScopedBlasThreads& operator=(const ScopedBlasThreads&) = delete;
    ScopedBlasThreads(ScopedBlasThreads&&) = delete;
    ScopedBlasThreads& operator=(ScopedBlasThreads&&) = delete;

private:
    int previous_ = 0;
    bool active_ = false;
};

/**
 * @brief Query the active Kokkos backend and linked external libraries.
 *
 * @par Theory
 * Collects runtime space descriptors and external dependency versions for diagnostics and
 * provenance.
 *
 * @par Algorithm
 * Calls \c ExecSpace::name(), \c spg_get_*_version, and \c xc_version_string when linked.
 *
 * @return Populated \c BackendInfo structure.
 *
 * @par Invariants
 * - Requires Kokkos to be initialized when querying concurrency.
 *
 * @par SIESTA/AE Mapping
 * Diagnostic metadata equivalent to \c jsiesta environment reporting.
 */
[[nodiscard]] BackendInfo query_backend_info();

/**
 * @brief RAII scope guard auditing Kokkos \c deep_copy transfers via Kokkos Tools callbacks.
 *
 * @par Theory
 * Verifies the D-005 GPU performance rule that zero device-to-host full-array transfers occur
 * inside the SCF loop (eliminating the host-staged Libxc bottleneck from \c jsiesta D-039).
 *
 * @par Algorithm
 * Registers a \c Kokkos::Tools::Experimental::set_begin_deep_copy_callback listener for the
 * lifetime of this object, counting total \c deep_copy events and specifically copies targeting
 * \c HostSpace from a distinct memory space (as well as all host copies when running on CPU-only
 * backends).
 *
 * @par Invariants
 * - Only one \c HostTransferAuditor should be active at a time; restores the previous callback on
 * exit.
 *
 * @par SIESTA/AE Mapping
 * Enforces \c jsiesta \c docs/design/known_bottlenecks.md zero-host-copy SCF rule in C++/Kokkos.
 */
class HostTransferAuditor {
public:
    /**
     * @brief Begin auditing Kokkos \c deep_copy calls.
     *
     * @par Theory
     * Installs a scoped callback to record host-bound memory transfers.
     *
     * @par Algorithm
     * Resets atomic counters and attaches the Kokkos Tools begin-deep-copy callback.
     *
     * @par Invariants
     * - Counters start at zero.
     *
     * @par SIESTA/AE Mapping
     * SCF profiling guard.
     */
    HostTransferAuditor();

    /// Detach the Kokkos Tools deep-copy callback.
    ~HostTransferAuditor();

    HostTransferAuditor(const HostTransferAuditor&) = delete;
    HostTransferAuditor& operator=(const HostTransferAuditor&) = delete;
    HostTransferAuditor(HostTransferAuditor&&) = delete;
    HostTransferAuditor& operator=(HostTransferAuditor&&) = delete;

    /**
     * @brief Return the number of \c deep_copy calls whose destination is HostSpace and source
     * differs.
     *
     * @par Theory
     * Measures true cross-space Device-to-Host transfers.
     *
     * @par Algorithm
     * Reads the atomic device-to-host counter.
     *
     * @return Count of Device-to-Host \c deep_copy invocations observed in scope.
     *
     * @par Invariants
     * - Non-negative monotonic count within the active scope.
     *
     * @par SIESTA/AE Mapping
     * Used in CI to assert zero Device-to-Host transfers per SCF step.
     */
    [[nodiscard]] std::int64_t device_to_host_copies() const noexcept;

    /**
     * @brief Return the total number of \c Kokkos::deep_copy calls observed in scope.
     *
     * @par Theory
     * Tracks all explicit Kokkos copies (including Host-to-Host on CPU backends).
     *
     * @par Algorithm
     * Reads the atomic total-deep-copy counter.
     *
     * @return Total \c deep_copy invocations observed in scope.
     *
     * @par Invariants
     * - \c total_deep_copies() >= \c device_to_host_copies().
     *
     * @par SIESTA/AE Mapping
     * Allows CPU Serial/OpenMP tests to verify zero redundant \c deep_copy calls in tight loops.
     */
    [[nodiscard]] std::int64_t total_deep_copies() const noexcept;
};

} // namespace siesta_kokkos::core
