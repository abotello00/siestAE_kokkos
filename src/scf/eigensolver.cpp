/**
 * @file eigensolver.cpp
 * @brief Generalized LAPACK Kohn-Sham eigensolver with Bloch assembly and Fermi-Dirac
 * occupations.
 */

#include "siesta_kokkos/scf/eigensolver.hpp"
#include "dense_eigen_device.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

/// @cond
extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda,
             double* b, const int* ldb, int* info);
void zpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda,
             double* b, const int* ldb, int* info);
double dlansy_(const char* norm, const char* uplo, const int* n, const double* a, const int* lda,
               double* work);
void dpocon_(const char* uplo, const int* n, const double* a, const int* lda, const double* anorm,
             double* rcond, double* work, int* iwork, int* info);
double zlanhe_(const char* norm, const char* uplo, const int* n, const double* a, const int* lda,
               double* work);
void zpocon_(const char* uplo, const int* n, const double* a, const int* lda, const double* anorm,
             double* rcond, double* work, double* rwork, int* info);
void dtrsm_(const char* side, const char* uplo, const char* transa, const char* diag, const int* m,
            const int* n, const double* alpha, const double* a, const int* lda, double* b,
            const int* ldb);
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w,
             double* work, const int* lwork, int* iwork, const int* liwork, int* info);
void zpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void ztrsm_(const char* side, const char* uplo, const char* transa, const char* diag, const int* m,
            const int* n, const double* alpha, const double* a, const int* lda, double* b,
            const int* ldb);
void zheevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w,
             double* work, const int* lwork, double* rwork, const int* lrwork, int* iwork,
             const int* liwork, int* info);
void dgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
            const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
            const double* beta, double* c, const int* ldc);
void zgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
            const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
            const double* beta, double* c, const int* ldc);
}
/// @endcond

namespace siesta_kokkos::scf {

namespace {

double wrap_k(double x) noexcept {
    double w = x - std::round(x);
    if (w >= 0.5 - 1.0e-12) {
        w -= 1.0;
    }
    return w;
}

bool is_half_integer_k(const std::array<double, 3>& k) noexcept {
    for (int i = 0; i < 3; ++i) {
        const double twice = 2.0 * k[static_cast<std::size_t>(i)];
        if (std::abs(twice - std::round(twice)) > 1.0e-10) {
            return false;
        }
    }
    return true;
}

/// Eigenvalues (and, when \p vectors, eigenvectors in place) of a real symmetric matrix.
void lapack_dsyevd(int n, double* a_col, std::vector<double>& evals, bool vectors = true) {
    const char* jobz = vectors ? "V" : "N";
    evals.assign(static_cast<std::size_t>(n), 0.0);
    int info = 0;
    int lwork = -1;
    int liwork = -1;
    double wk_opt = 0.0;
    int iwk_opt = 0;
    dsyevd_(jobz, "U", &n, a_col, &n, evals.data(), &wk_opt, &lwork, &iwk_opt, &liwork, &info);
    if (info != 0) {
        throw std::runtime_error("LAPACK dsyevd workspace query failed.");
    }
    lwork = std::max(1, static_cast<int>(wk_opt) + 1);
    liwork = std::max(1, iwk_opt);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    dsyevd_(jobz, "U", &n, a_col, &n, evals.data(), work.data(), &lwork, iwork.data(), &liwork,
            &info);
    if (info != 0) {
        throw std::runtime_error("LAPACK dsyevd diagonalization failed.");
    }
}

/// As lapack_dsyevd for a complex Hermitian matrix.
void lapack_zheevd(int n, std::complex<double>* a_col, std::vector<double>& evals,
                   bool vectors = true) {
    const char* jobz = vectors ? "V" : "N";
    evals.assign(static_cast<std::size_t>(n), 0.0);
    int info = 0;
    int lwork = -1;
    int lrwork = -1;
    int liwork = -1;
    double wk_opt[2]{0.0, 0.0};
    double rwk_opt = 0.0;
    int iwk_opt = 0;
    zheevd_(jobz, "U", &n, reinterpret_cast<double*>(a_col), &n, evals.data(), wk_opt, &lwork,
            &rwk_opt, &lrwork, &iwk_opt, &liwork, &info);
    if (info != 0) {
        throw std::runtime_error("LAPACK zheevd workspace query failed.");
    }
    lwork = std::max(1, static_cast<int>(wk_opt[0]) + 1);
    lrwork = std::max(1, static_cast<int>(rwk_opt) + 1);
    liwork = std::max(1, iwk_opt);
    std::vector<std::complex<double>> work(static_cast<std::size_t>(lwork));
    std::vector<double> rwork(static_cast<std::size_t>(lrwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    zheevd_(jobz, "U", &n, reinterpret_cast<double*>(a_col), &n, evals.data(),
            reinterpret_cast<double*>(work.data()), &lwork, rwork.data(), &lrwork, iwork.data(),
            &liwork, &info);
    if (info != 0) {
        throw std::runtime_error("LAPACK zheevd diagonalization failed.");
    }
}

/// Adds the time from construction to stop() (or destruction) to \p stage.
class StageTimer {
public:
    explicit StageTimer(detail::EigenStage stage) : stage_(stage) {}
    StageTimer(const StageTimer&) = delete;
    StageTimer& operator=(const StageTimer&) = delete;
    ~StageTimer() { stop(); }
    void stop() {
        if (running_) {
            running_ = false;
            detail::add_eigen_time(
                stage_,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count());
        }
    }

private:
    detail::EigenStage stage_;
    std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
    bool running_ = true;
};

/// Adds the time since construction to the Dense eigen stage (T-6).
struct DenseTimer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    DenseTimer() = default;
    DenseTimer(const DenseTimer&) = delete;
    DenseTimer& operator=(const DenseTimer&) = delete;
    ~DenseTimer() {
        detail::add_eigen_time(
            detail::EigenStage::Dense,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
};

/// Eigen-decomposition on the device (cuSOLVER) when \p device, else LAPACK; eigenvalues only
/// (\p a destroyed) unless \p vectors.
void dense_eig(int n, double* a, std::vector<double>& w, bool device, bool vectors = true) {
    const DenseTimer timer;
    if (!device) {
        lapack_dsyevd(n, a, w, vectors);
        return;
    }
    w.assign(static_cast<std::size_t>(n), 0.0);
    detail::device_syevd(n, a, w.data(), vectors);
}

void dense_eig(int n, std::complex<double>* a, std::vector<double>& w, bool device,
               bool vectors = true) {
    const DenseTimer timer;
    if (!device) {
        lapack_zheevd(n, a, w, vectors);
        return;
    }
    w.assign(static_cast<std::size_t>(n), 0.0);
    detail::device_heevd(n, a, w.data(), vectors);
}

/// Distinct lattice translations of the CSR edges and, per edge, the index of its translation.
void build_shift_table(const core::SparsePattern& pattern, std::vector<int>& edge_shift,
                       std::vector<std::array<int, 3>>& shifts) {
    const auto nnz = static_cast<std::size_t>(pattern.nnz);
    std::map<std::array<int, 3>, int> index;
    edge_shift.resize(nnz);
    shifts.clear();
    for (std::size_t e = 0; e < nnz; ++e) {
        const std::array<int, 3> t{pattern.cell_shifts[3 * e + 0], pattern.cell_shifts[3 * e + 1],
                                   pattern.cell_shifts[3 * e + 2]};
        const auto [it, inserted] = index.emplace(t, static_cast<int>(shifts.size()));
        if (inserted) {
            shifts.push_back(t);
        }
        edge_shift[e] = it->second;
    }
}

/// Bloch phases exp(+i 2 pi k.T) of the distinct translations T (same arithmetic as the former
/// per-element evaluation, so the matrices are bitwise unchanged).
std::vector<std::complex<double>> bloch_phases(const std::array<double, 3>& k,
                                               const std::vector<std::array<int, 3>>& shifts) {
    const double tp = 2.0 * core::kPi;
    std::vector<std::complex<double>> ph(shifts.size());
    for (std::size_t i = 0; i < shifts.size(); ++i) {
        const double phase = tp * (k[0] * shifts[i][0] + k[1] * shifts[i][1] + k[2] * shifts[i][2]);
        ph[i] = std::complex<double>(std::cos(phase), std::sin(phase));
    }
    return ph;
}

void assemble_bloch_real(int n_orb, const core::SparsePattern& pattern, const double* vals,
                         const std::vector<int>& edge_shift,
                         const std::vector<std::complex<double>>& phases,
                         std::vector<double>& mat_col) {
    mat_col.assign(static_cast<std::size_t>(n_orb * n_orb), 0.0);
    for (int mu = 0; mu < n_orb; ++mu) {
        const auto muu = static_cast<std::size_t>(mu);
        for (std::int64_t e = pattern.row_ptr[muu]; e < pattern.row_ptr[muu + 1]; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const int nu = static_cast<int>(pattern.col_idx[eu]);
            const double cph = phases[static_cast<std::size_t>(edge_shift[eu])].real();
            mat_col[muu + static_cast<std::size_t>(nu * n_orb)] += vals[eu] * cph;
        }
    }
    // Enforce exact column-major symmetry
    for (int j = 0; j < n_orb; ++j) {
        for (int i = j + 1; i < n_orb; ++i) {
            const double avg = 0.5 * (mat_col[i + j * n_orb] + mat_col[j + i * n_orb]);
            mat_col[i + j * n_orb] = avg;
            mat_col[j + i * n_orb] = avg;
        }
    }
}

void assemble_bloch_cplx(int n_orb, const core::SparsePattern& pattern, const double* vals,
                         const std::vector<int>& edge_shift,
                         const std::vector<std::complex<double>>& phases,
                         std::vector<std::complex<double>>& mat_col) {
    mat_col.assign(static_cast<std::size_t>(n_orb * n_orb), std::complex<double>(0.0, 0.0));
    for (int mu = 0; mu < n_orb; ++mu) {
        const auto muu = static_cast<std::size_t>(mu);
        for (std::int64_t e = pattern.row_ptr[muu]; e < pattern.row_ptr[muu + 1]; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const int nu = static_cast<int>(pattern.col_idx[eu]);
            const std::complex<double> ph = phases[static_cast<std::size_t>(edge_shift[eu])];
            mat_col[muu + static_cast<std::size_t>(nu * n_orb)] += vals[eu] * ph;
        }
    }
    for (int j = 0; j < n_orb; ++j) {
        for (int i = j; i < n_orb; ++i) {
            if (i == j) {
                mat_col[i + i * n_orb] = std::complex<double>(mat_col[i + i * n_orb].real(), 0.0);
            } else {
                const auto a = mat_col[i + j * n_orb];
                const auto b = std::conj(mat_col[j + i * n_orb]);
                const auto avg = 0.5 * (a + b);
                mat_col[i + j * n_orb] = avg;
                mat_col[j + i * n_orb] = std::conj(avg);
            }
        }
    }
}

/**
 * Dense occupation-weighted density matrices from real eigenvectors via DGEMM:
 * \f$D_{\mu\nu} = \sum_m w_m c_{\mu m} c_{\nu m}\f$ and
 * \f$E_{\mu\nu} = \sum_m w_m \varepsilon_m c_{\mu m} c_{\nu m}\f$ with \f$w_m = w_k f_m\f$,
 * summed over states with \f$w_m > 0\f$ only. `c` is column-major `rows x n_states`; `d`/`e`
 * are returned column-major `rows x rows` (`d[mu + nu * rows]`). Without \p with_e, \p e is
 * left empty (no second GEMM).
 */
void weighted_density_real(int rows, int n_states, const double* c, const std::vector<double>& occ,
                           const std::vector<double>& evals, double wk, std::vector<double>& d,
                           std::vector<double>& e, bool with_e = true) {
    const auto ru = static_cast<std::size_t>(rows);
    d.assign(ru * ru, 0.0);
    if (with_e) {
        e.assign(ru * ru, 0.0);
    } else {
        e.clear();
    }
    std::vector<double> c_p;
    std::vector<double> c_w;
    std::vector<double> c_e;
    c_p.reserve(ru * static_cast<std::size_t>(n_states));
    c_w.reserve(c_p.capacity());
    if (with_e) {
        c_e.reserve(c_p.capacity());
    }
    int k = 0;
    for (int m = 0; m < n_states; ++m) {
        const auto mu = static_cast<std::size_t>(m);
        const double w_f = wk * occ[mu];
        if (w_f <= 0.0) {
            continue;
        }
        const double w_fe = w_f * evals[mu];
        const double* cm = c + mu * ru;
        for (std::size_t i = 0; i < ru; ++i) {
            c_p.push_back(cm[i]);
            c_w.push_back(w_f * cm[i]);
            if (with_e) {
                c_e.push_back(w_fe * cm[i]);
            }
        }
        ++k;
    }
    if (k == 0) {
        return;
    }
    const double one = 1.0;
    const double zero = 0.0;
    dgemm_("N", "T", &rows, &rows, &k, &one, c_w.data(), &rows, c_p.data(), &rows, &zero, d.data(),
           &rows);
    if (with_e) {
        dgemm_("N", "T", &rows, &rows, &k, &one, c_e.data(), &rows, c_p.data(), &rows, &zero,
               e.data(), &rows);
    }
}

/**
 * Complex Hermitian analogue of weighted_density_real via ZGEMM:
 * \f$D_{ab} = \sum_m w_m c_{am} c^{*}_{bm}\f$, \f$E_{ab} = \sum_m w_m \varepsilon_m c_{am}
 * c^{*}_{bm}\f$, column-major `d[a + b * rows]`.
 */
void weighted_density_cplx(int rows, int n_states, const std::complex<double>* c,
                           const std::vector<double>& occ, const std::vector<double>& evals,
                           double wk, std::vector<std::complex<double>>& d,
                           std::vector<std::complex<double>>& e, bool with_e = true) {
    const auto ru = static_cast<std::size_t>(rows);
    d.assign(ru * ru, {0.0, 0.0});
    if (with_e) {
        e.assign(ru * ru, {0.0, 0.0});
    } else {
        e.clear();
    }
    std::vector<std::complex<double>> c_p;
    std::vector<std::complex<double>> c_w;
    std::vector<std::complex<double>> c_e;
    c_p.reserve(ru * static_cast<std::size_t>(n_states));
    c_w.reserve(c_p.capacity());
    if (with_e) {
        c_e.reserve(c_p.capacity());
    }
    int k = 0;
    for (int m = 0; m < n_states; ++m) {
        const auto mu = static_cast<std::size_t>(m);
        const double w_f = wk * occ[mu];
        if (w_f <= 0.0) {
            continue;
        }
        const double w_fe = w_f * evals[mu];
        const std::complex<double>* cm = c + mu * ru;
        for (std::size_t i = 0; i < ru; ++i) {
            c_p.push_back(cm[i]);
            c_w.push_back(w_f * cm[i]);
            if (with_e) {
                c_e.push_back(w_fe * cm[i]);
            }
        }
        ++k;
    }
    if (k == 0) {
        return;
    }
    const double one[2]{1.0, 0.0};
    const double zero[2]{0.0, 0.0};
    zgemm_("N", "C", &rows, &rows, &k, one, reinterpret_cast<const double*>(c_w.data()), &rows,
           reinterpret_cast<const double*>(c_p.data()), &rows, zero,
           reinterpret_cast<double*>(d.data()), &rows);
    if (with_e) {
        zgemm_("N", "C", &rows, &rows, &k, one, reinterpret_cast<const double*>(c_e.data()), &rows,
               reinterpret_cast<const double*>(c_p.data()), &rows, zero,
               reinterpret_cast<double*>(e.data()), &rows);
    }
}

/// Smallest dense eigenproblem dimension for which LapackEigenSolver lets OpenBLAS use all host
/// threads. Below it, OpenBLAS thread wake-up and the post-call spin-wait of its workers (which
/// contends with the next Kokkos::OpenMP region) cost more than threading saves: measured on a
/// 20-core Xeon E5-2640 v4, Si-8 (n = 72) eigensolve 0.009 s -> 0.216 s threaded.
constexpr int kThreadedLapackMinDim = 256;

/// Upper bound on the OpenBLAS threads of one dense eigenproblem: about one thread per 128 rows,
/// at most 48. The tridiagonal reduction of ?syevd is memory bound; on a 2 x 96-core Genoa node
/// Si-216 AE (n = 3888, 13 solves) took 38 s on 12 threads, 27 s on 24, 30 s on 96 and 218 s on
/// 192 (both sockets).
constexpr int kLapackRowsPerThread = 128;
constexpr int kMaxLapackThreads = 48;

/// OpenBLAS thread count to request for a dense problem of dimension `dim`.
int lapack_threads_for(int dim) {
    if (dim < kThreadedLapackMinDim) {
        return 1;
    }
    return std::min({core::HostExecSpace::concurrency(), std::max(2, dim / kLapackRowsPerThread),
                     kMaxLapackThreads});
}

double fermi_occ(double eps, double mu, double beta) noexcept {
    const double x = beta * (eps - mu);
    if (x > 40.0) {
        return std::exp(-x);
    }
    if (x < -40.0) {
        return 1.0 - std::exp(x);
    }
    return 1.0 / (1.0 + std::exp(x));
}

// ---------------------------------------------------------------------------------------------
// Frozen core (OPEN_ISSUES A7): valence problem in the orthogonal complement of the core span.
// ---------------------------------------------------------------------------------------------

/// Dense BLAS/LAPACK calls shared by the real and complex frozen-core paths (column-major, lower
/// Cholesky factors).
template <class T> struct Dense;

template <> struct Dense<double> {
    static constexpr const char* kAdj = "T";
    static double conj(double x) noexcept { return x; }
    static double real(double x) noexcept { return x; }
    static void gemm(const char* ta, const char* tb, int m, int n, int k, double alpha,
                     const double* a, int lda, const double* b, int ldb, double beta, double* c,
                     int ldc) {
        dgemm_(ta, tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
    }
    static int potrf(int n, double* a) {
        int info = 0;
        dpotrf_("L", &n, a, &n, &info);
        return info;
    }
    static void potrs(int n, int nrhs, const double* l, double* b) {
        int info = 0;
        dpotrs_("L", &n, &nrhs, l, &n, b, &n, &info);
        if (info != 0) {
            throw std::runtime_error("LAPACK dpotrs failed in the frozen-core projection.");
        }
    }
    static double rcond(int n, const double* s, const double* l) {
        std::vector<double> nwork(static_cast<std::size_t>(n));
        const double s_norm = dlansy_("1", "L", &n, s, &n, nwork.data());
        std::vector<double> cwork(static_cast<std::size_t>(3 * n));
        std::vector<int> iwork(static_cast<std::size_t>(n));
        double rc = 0.0;
        int info = 0;
        dpocon_("L", &n, l, &n, &s_norm, &rc, cwork.data(), iwork.data(), &info);
        return rc;
    }
    static void trsm(const char* side, const char* trans, int m, int n, const double* l, int ldl,
                     double* b, int ldb) {
        const double one = 1.0;
        dtrsm_(side, "L", trans, "N", &m, &n, &one, l, &ldl, b, &ldb);
    }
    static void eig(int n, double* a, std::vector<double>& w, bool device, bool vectors = true) {
        dense_eig(n, a, w, device, vectors);
    }
};

template <> struct Dense<std::complex<double>> {
    using C = std::complex<double>;
    static constexpr const char* kAdj = "C";
    static C conj(C x) noexcept { return std::conj(x); }
    static double real(C x) noexcept { return x.real(); }
    static void gemm(const char* ta, const char* tb, int m, int n, int k, C alpha, const C* a,
                     int lda, const C* b, int ldb, C beta, C* c, int ldc) {
        zgemm_(ta, tb, &m, &n, &k, reinterpret_cast<const double*>(&alpha),
               reinterpret_cast<const double*>(a), &lda, reinterpret_cast<const double*>(b), &ldb,
               reinterpret_cast<const double*>(&beta), reinterpret_cast<double*>(c), &ldc);
    }
    static int potrf(int n, C* a) {
        int info = 0;
        zpotrf_("L", &n, reinterpret_cast<double*>(a), &n, &info);
        return info;
    }
    static void potrs(int n, int nrhs, const C* l, C* b) {
        int info = 0;
        zpotrs_("L", &n, &nrhs, reinterpret_cast<const double*>(l), &n,
                reinterpret_cast<double*>(b), &n, &info);
        if (info != 0) {
            throw std::runtime_error("LAPACK zpotrs failed in the frozen-core projection.");
        }
    }
    static double rcond(int n, const C* s, const C* l) {
        std::vector<double> nwork(static_cast<std::size_t>(n));
        const double s_norm =
            zlanhe_("1", "L", &n, reinterpret_cast<const double*>(s), &n, nwork.data());
        std::vector<C> cwork(static_cast<std::size_t>(2 * n));
        std::vector<double> rwork(static_cast<std::size_t>(n));
        double rc = 0.0;
        int info = 0;
        zpocon_("L", &n, reinterpret_cast<const double*>(l), &n, &s_norm, &rc,
                reinterpret_cast<double*>(cwork.data()), rwork.data(), &info);
        return rc;
    }
    static void trsm(const char* side, const char* trans, int m, int n, const C* l, int ldl, C* b,
                     int ldb) {
        const C one(1.0, 0.0);
        ztrsm_(side, "L", trans, "N", &m, &n, reinterpret_cast<const double*>(&one),
               reinterpret_cast<const double*>(l), &ldl, reinterpret_cast<double*>(b), &ldb);
    }
    static void eig(int n, C* a, std::vector<double>& w, bool device, bool vectors = true) {
        dense_eig(n, a, w, device, vectors);
    }
};

/// Replace a square column-major matrix by its Hermitian part.
template <class T> void hermitize(int n, std::vector<T>& a) {
    const auto nu = static_cast<std::size_t>(n);
    for (std::size_t j = 0; j < nu; ++j) {
        a[j + j * nu] = T(Dense<T>::real(a[j + j * nu]));
        for (std::size_t i = j + 1; i < nu; ++i) {
            const T avg = 0.5 * (a[i + j * nu] + Dense<T>::conj(a[j + i * nu]));
            a[i + j * nu] = avg;
            a[j + i * nu] = Dense<T>::conj(avg);
        }
    }
}

/// Sub-matrix a[rows, cols] of a column-major matrix with leading dimension lda.
template <class T>
std::vector<T> gather(const std::vector<T>& a, std::size_t lda, const std::vector<int>& rows,
                      const std::vector<int>& cols) {
    std::vector<T> out(rows.size() * cols.size());
    for (std::size_t j = 0; j < cols.size(); ++j) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            out[i + j * rows.size()] =
                a[static_cast<std::size_t>(rows[i]) + static_cast<std::size_t>(cols[j]) * lda];
        }
    }
    return out;
}

/// Per-k frozen-core factors from the full Bloch overlap S (n x n): S_cc^{-1}, Z = S_cc^{-1} S_cv
/// and the lower Cholesky factor of the reduced overlap S_vv - S_vc Z, with its reciprocal
/// condition number.
template <class T>
void frozen_core_factors(int n, const std::vector<T>& s, const std::vector<int>& vi,
                         const std::vector<int>& ci, std::vector<T>& sinv, std::vector<T>& z,
                         std::vector<T>& chol, double& rcond) {
    const auto nu = static_cast<std::size_t>(n);
    const int nv = static_cast<int>(vi.size());
    const int nc = static_cast<int>(ci.size());
    std::vector<T> lcc = gather(s, nu, ci, ci);
    if (Dense<T>::potrf(nc, lcc.data()) != 0) {
        throw std::runtime_error("Frozen-core overlap S_cc(k) is not positive definite.");
    }
    sinv.assign(static_cast<std::size_t>(nc) * static_cast<std::size_t>(nc), T(0.0));
    for (int i = 0; i < nc; ++i) {
        sinv[static_cast<std::size_t>(i) * (static_cast<std::size_t>(nc) + 1)] = T(1.0);
    }
    Dense<T>::potrs(nc, nc, lcc.data(), sinv.data());
    hermitize(nc, sinv);
    z = gather(s, nu, ci, vi);
    Dense<T>::potrs(nc, nv, lcc.data(), z.data());
    std::vector<T> s_red = gather(s, nu, vi, vi);
    const std::vector<T> s_vc = gather(s, nu, vi, ci);
    Dense<T>::gemm("N", "N", nv, nv, nc, T(-1.0), s_vc.data(), nv, z.data(), nc, T(1.0),
                   s_red.data(), nv);
    hermitize(nv, s_red);
    chol = s_red;
    if (Dense<T>::potrf(nv, chol.data()) != 0) {
        throw std::runtime_error("Reduced valence overlap S_vv - S_vc S_cc^-1 S_cv is not positive "
                                 "definite (valence basis linearly dependent on the frozen core).");
    }
    rcond = Dense<T>::rcond(nv, s_red.data(), chol.data());
    for (int j = 0; j < nv; ++j) {
        for (int i = 0; i < j; ++i) {
            chol[static_cast<std::size_t>(i + j * nv)] = T(0.0);
        }
    }
}

/// Valence states of one (spin, k) block with a frozen core. \p h is the full dim x dim Bloch
/// Hamiltonian; on return \p c holds the dim x n_v states c = (x; -Z x) in full-basis
/// coefficients, \p g = c^H H_{:,c} S_cc^{-1} (n_v x n_c), \p wcc = S_cc^{-1} H_cc S_cc^{-1} and
/// \p tr_core = Tr[S_cc^{-1} H_cc] (the core band energy per spin state). Without \p vectors only
/// \p evals is set.
template <class T>
void frozen_core_solve(int dim, std::vector<T> h, const std::vector<int>& vi,
                       const std::vector<int>& ci, const T* sinv, const T* z, const T* chol,
                       std::vector<double>& evals, std::vector<T>& c, std::vector<T>& g,
                       std::vector<T>& wcc, double& tr_core, bool device_eig, bool vectors = true) {
    const auto du = static_cast<std::size_t>(dim);
    const int nv = static_cast<int>(vi.size());
    const int nc = static_cast<int>(ci.size());
    const auto nvu = static_cast<std::size_t>(nv);
    const auto ncu = static_cast<std::size_t>(nc);
    hermitize(dim, h);
    std::vector<int> all(du);
    for (std::size_t i = 0; i < du; ++i) {
        all[i] = static_cast<int>(i);
    }
    // A = H Q = H_{:,v} - H_{:,c} Z (dim x n_v); H~ = Q^H A = A_v - Z^H A_c.
    std::vector<T> a = gather(h, du, all, vi);
    const std::vector<T> h_c = gather(h, du, all, ci);
    Dense<T>::gemm("N", "N", dim, nv, nc, T(-1.0), h_c.data(), dim, z, nc, T(1.0), a.data(), dim);
    std::vector<T> hr(nvu * nvu);
    std::vector<T> a_c(ncu * nvu);
    for (std::size_t j = 0; j < nvu; ++j) {
        for (std::size_t i = 0; i < nvu; ++i) {
            hr[i + j * nvu] = a[static_cast<std::size_t>(vi[i]) + j * du];
        }
        for (std::size_t i = 0; i < ncu; ++i) {
            a_c[i + j * ncu] = a[static_cast<std::size_t>(ci[i]) + j * du];
        }
    }
    Dense<T>::gemm(Dense<T>::kAdj, "N", nv, nv, nc, T(-1.0), z, nc, a_c.data(), nc, T(1.0),
                   hr.data(), nv);
    // L^{-1} H~ L^{-H}, diagonalise, x = L^{-H} y.
    Dense<T>::trsm("L", "N", nv, nv, chol, nv, hr.data(), nv);
    Dense<T>::trsm("R", Dense<T>::kAdj, nv, nv, chol, nv, hr.data(), nv);
    hermitize(nv, hr);
    Dense<T>::eig(nv, hr.data(), evals, device_eig, vectors);
    if (!vectors) {
        return;
    }
    Dense<T>::trsm("L", Dense<T>::kAdj, nv, nv, chol, nv, hr.data(), nv);
    // c = (x; -Z x).
    std::vector<T> zx(ncu * nvu);
    Dense<T>::gemm("N", "N", nc, nv, nv, T(1.0), z, nc, hr.data(), nv, T(0.0), zx.data(), nc);
    c.assign(du * nvu, T(0.0));
    for (std::size_t j = 0; j < nvu; ++j) {
        for (std::size_t i = 0; i < nvu; ++i) {
            c[static_cast<std::size_t>(vi[i]) + j * du] = hr[i + j * nvu];
        }
        for (std::size_t i = 0; i < ncu; ++i) {
            c[static_cast<std::size_t>(ci[i]) + j * du] = -zx[i + j * ncu];
        }
    }
    // G = H_{:,c} S_cc^{-1}; g = c^H G; wcc = S_cc^{-1} G_c.
    std::vector<T> gm(du * ncu);
    Dense<T>::gemm("N", "N", dim, nc, nc, T(1.0), h_c.data(), dim, sinv, nc, T(0.0), gm.data(),
                   dim);
    g.assign(nvu * ncu, T(0.0));
    Dense<T>::gemm(Dense<T>::kAdj, "N", nv, nc, dim, T(1.0), c.data(), dim, gm.data(), dim, T(0.0),
                   g.data(), nv);
    std::vector<T> g_c(ncu * ncu);
    tr_core = 0.0;
    for (std::size_t j = 0; j < ncu; ++j) {
        for (std::size_t i = 0; i < ncu; ++i) {
            g_c[i + j * ncu] = gm[static_cast<std::size_t>(ci[i]) + j * du];
        }
        tr_core += Dense<T>::real(g_c[j + j * ncu]);
    }
    wcc.assign(ncu * ncu, T(0.0));
    Dense<T>::gemm("N", "N", nc, nc, nc, T(1.0), sinv, nc, g_c.data(), nc, T(0.0), wcc.data(), nc);
    hermitize(nc, wcc);
}

/// Adds the frozen core to the dense density and energy-density matrices of one (spin, k) block:
/// D += wk D_c, E += wk D_c H D_c + (D_v H D_c + h.c.) with D_v H D_c = sum_m wk f_m c_m g_m.
/// Without \p with_e only D.
template <class T>
void add_frozen_core_density(int dim, const std::vector<int>& ci, double wk,
                             const std::vector<double>& occ, const T* sinv, const T* wcc,
                             const std::vector<T>& c, const std::vector<T>& g, std::vector<T>& d,
                             std::vector<T>& e, bool with_e = true) {
    const auto du = static_cast<std::size_t>(dim);
    const auto ncu = ci.size();
    const std::size_t nvu = g.size() / std::max<std::size_t>(ncu, 1);
    if (d.size() != du * du) {
        d.assign(du * du, T(0.0));
    }
    if (with_e && e.size() != du * du) {
        e.assign(du * du, T(0.0));
    }
    for (std::size_t j = 0; j < ncu; ++j) {
        for (std::size_t i = 0; i < ncu; ++i) {
            const std::size_t idx =
                static_cast<std::size_t>(ci[i]) + static_cast<std::size_t>(ci[j]) * du;
            d[idx] += wk * sinv[i + j * ncu];
            if (with_e) {
                e[idx] += wk * wcc[i + j * ncu];
            }
        }
    }
    if (!with_e) {
        return;
    }
    std::vector<T> cw(du * nvu);
    for (std::size_t m = 0; m < nvu; ++m) {
        const double w = wk * occ[m];
        for (std::size_t r = 0; r < du; ++r) {
            cw[r + m * du] = w * c[r + m * du];
        }
    }
    std::vector<T> b(du * ncu, T(0.0));
    if (nvu > 0) {
        Dense<T>::gemm("N", "N", dim, static_cast<int>(ncu), static_cast<int>(nvu), T(1.0),
                       cw.data(), dim, g.data(), static_cast<int>(nvu), T(0.0), b.data(), dim);
    }
    for (std::size_t j = 0; j < ncu; ++j) {
        const auto cj = static_cast<std::size_t>(ci[j]);
        for (std::size_t r = 0; r < du; ++r) {
            const T v = b[r + j * du];
            e[r + cj * du] += v;
            e[cj + r * du] += Dense<T>::conj(v);
        }
    }
}

/// Block-diagonal I_2 (x) M of an m x n column-major matrix (spinor frozen-core factors).
std::vector<std::complex<double>> spinor_block(int m, int n, const std::complex<double>* a) {
    const auto mu = static_cast<std::size_t>(m);
    const auto nu = static_cast<std::size_t>(n);
    std::vector<std::complex<double>> out(4 * mu * nu, {0.0, 0.0});
    for (std::size_t j = 0; j < nu; ++j) {
        for (std::size_t i = 0; i < mu; ++i) {
            out[i + j * 2 * mu] = a[i + j * mu];
            out[(mu + i) + (nu + j) * 2 * mu] = a[i + j * mu];
        }
    }
    return out;
}

} // namespace

KPointGrid make_kpoint_grid(const core::Structure& structure, std::array<int, 3> mesh,
                            std::array<double, 3> shift, bool gamma_centered) {
    structure.validate();
    std::array<int, 3> n_use{1, 1, 1};
    for (int a = 0; a < 3; ++a) {
        const auto au = static_cast<std::size_t>(a);
        n_use[au] = structure.pbc[au] ? std::max(1, mesh[au]) : 1;
    }

    KPointGrid grid;
    const int total = n_use[0] * n_use[1] * n_use[2];
    const double w = 1.0 / static_cast<double>(total);
    grid.k_frac.reserve(static_cast<std::size_t>(total));
    grid.weights.assign(static_cast<std::size_t>(total), w);

    auto axis_coord = [&](int i, int n, double s) -> double {
        if (n <= 1 && std::abs(s) < 1.0e-12) {
            return 0.0;
        }
        const double raw =
            gamma_centered
                ? ((static_cast<double>(i) + s) / static_cast<double>(n))
                : ((2.0 * static_cast<double>(i) - static_cast<double>(n) + 1.0 + 2.0 * s) /
                   (2.0 * static_cast<double>(n)));
        return wrap_k(raw);
    };

    for (int i0 = 0; i0 < n_use[0]; ++i0) {
        for (int i1 = 0; i1 < n_use[1]; ++i1) {
            for (int i2 = 0; i2 < n_use[2]; ++i2) {
                grid.k_frac.push_back({axis_coord(i0, n_use[0], shift[0]),
                                       axis_coord(i1, n_use[1], shift[1]),
                                       axis_coord(i2, n_use[2], shift[2])});
            }
        }
    }
    return grid;
}

std::string LapackEigenSolver::backend_name() const {
    return "openblas_lapack";
}

void LapackEigenSolver::prepare(const core::Structure& structure, const core::BasisData& basis,
                                const core::SparsePattern& pattern,
                                const std::vector<double>& s_sparse, const KPointGrid& kgrid) {
    structure.validate();
    basis.validate();
    pattern.validate();
    if (s_sparse.size() != static_cast<std::size_t>(pattern.nnz)) {
        throw std::invalid_argument("s_sparse length must equal pattern.nnz.");
    }
    if (kgrid.k_frac.empty() || kgrid.k_frac.size() != kgrid.weights.size()) {
        throw std::invalid_argument("KPointGrid must be non-empty with matching weights.");
    }

    is_prepared_ = false;
    has_system_ = false;
    structure_ = structure;
    basis_ = basis;
    pattern_ = pattern;
    build_shift_table(pattern_, edge_shift_, shifts_);
    s_sparse_ = s_sparse;

    const int n = basis_.n_orb;
    val_idx_.clear();
    core_idx_.clear();
    if (!basis_.is_frozen_orb.empty()) {
        for (int mu = 0; mu < n; ++mu) {
            (basis_.is_frozen_orb[static_cast<std::size_t>(mu)] != 0 ? core_idx_ : val_idx_)
                .push_back(mu);
        }
        if (core_idx_.empty()) {
            val_idx_.clear();
        } else if (val_idx_.empty()) {
            throw std::invalid_argument("Frozen core leaves no valence orbitals.");
        }
    }
    has_system_ = true;
    prepare_kpoints(kgrid);
}

void LapackEigenSolver::prepare_kpoints(const KPointGrid& kgrid) {
    if (!has_system_) {
        throw std::logic_error("prepare_kpoints() needs a prior prepare().");
    }
    if (kgrid.k_frac.empty() || kgrid.k_frac.size() != kgrid.weights.size()) {
        throw std::invalid_argument("KPointGrid must be non-empty with matching weights.");
    }
    is_prepared_ = false;
    tr_folded_ = kgrid.time_reversal_folded;
    const int n = basis_.n_orb;
    const auto t_prepare = std::chrono::steady_clock::now();
    const int lapack_threads = lapack_threads_for(n);
    const std::size_t nk = kgrid.k_frac.size();
    const bool frozen = !core_idx_.empty();
    // Device-factor mode: S(k) kept dense for cuSOLVER sygvd/hegvd at every solve.
    const bool device_fac = device_factor_ && !frozen && !force_lowdin_ &&
                            detail::device_eigen_available() && uses_device_eigen(n);
    // k-points in parallel: always with single-threaded LAPACK (T-3); for larger n with
    // set_parallel_k when there are at least as many k-points as LAPACK threads and the
    // per-thread scratch (~2 complex n x n) fits 2 GiB; in device-factor mode (assembly only).
    const auto nn_bytes = 16 * static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    const auto host_threads = static_cast<std::size_t>(core::HostExecSpace::concurrency());
    const bool k_parallel =
        nk > 1 && (lapack_threads == 1 || device_fac ||
                   (parallel_k_ && nk >= static_cast<std::size_t>(lapack_threads) &&
                    host_threads * 2 * nn_bytes <= (std::size_t{2} << 30)));
    const core::ScopedBlasThreads blas_threads(k_parallel ? 1 : lapack_threads);
    prepared_.resize(nk);
    // One k-point: Bloch overlap and its factor; writes only prepared_[ik] (T-3).
    const auto factor_k = [&](const std::size_t ik) {
        auto& pk = prepared_[ik];
        pk.k_frac = kgrid.k_frac[ik];
        pk.weight = kgrid.weights[ik];
        pk.is_real_k = is_half_integer_k(pk.k_frac);
        pk.chol_real.clear();
        pk.lowdin_real.clear();
        pk.chol_cplx.clear();
        pk.lowdin_cplx.clear();
        pk.fc_sinv_real.clear();
        pk.fc_z_real.clear();
        pk.fc_sinv_cplx.clear();
        pk.fc_z_cplx.clear();
        pk.s_real.clear();
        pk.s_cplx.clear();
        pk.device_factor = device_fac;
        pk.s_rcond = 1.0;

        if (device_fac) {
            pk.use_cholesky = true;
            int info = 0;
            if (pk.is_real_k) {
                assemble_bloch_real(n, pattern_, s_sparse_.data(), edge_shift_,
                                    bloch_phases(pk.k_frac, shifts_), pk.s_real);
                if (estimate_rcond_) {
                    // Host Cholesky for the conditioning diagnostic only (not kept).
                    std::vector<double> l = pk.s_real;
                    info = Dense<double>::potrf(n, l.data());
                    if (info == 0) {
                        pk.s_rcond = Dense<double>::rcond(n, pk.s_real.data(), l.data());
                    }
                }
            } else {
                assemble_bloch_cplx(n, pattern_, s_sparse_.data(), edge_shift_,
                                    bloch_phases(pk.k_frac, shifts_), pk.s_cplx);
                if (estimate_rcond_) {
                    std::vector<std::complex<double>> l = pk.s_cplx;
                    info = Dense<std::complex<double>>::potrf(n, l.data());
                    if (info == 0) {
                        pk.s_rcond =
                            Dense<std::complex<double>>::rcond(n, pk.s_cplx.data(), l.data());
                    }
                }
            }
            if (info == 0) {
                return;
            }
            // Not positive definite: this k-point takes the host path (Lowdin fallback).
            pk.device_factor = false;
            pk.s_real.clear();
            pk.s_cplx.clear();
        }

        if (frozen) {
            // Reduced valence overlap in the orthogonal complement of the frozen core (A7).
            pk.use_cholesky = true;
            if (pk.is_real_k) {
                std::vector<double> s_mat;
                assemble_bloch_real(n, pattern_, s_sparse_.data(), edge_shift_,
                                    bloch_phases(pk.k_frac, shifts_), s_mat);
                frozen_core_factors(n, s_mat, val_idx_, core_idx_, pk.fc_sinv_real, pk.fc_z_real,
                                    pk.chol_real, pk.s_rcond);
            } else {
                std::vector<std::complex<double>> s_mat;
                assemble_bloch_cplx(n, pattern_, s_sparse_.data(), edge_shift_,
                                    bloch_phases(pk.k_frac, shifts_), s_mat);
                frozen_core_factors(n, s_mat, val_idx_, core_idx_, pk.fc_sinv_cplx, pk.fc_z_cplx,
                                    pk.chol_cplx, pk.s_rcond);
            }
            return;
        }

        if (pk.is_real_k) {
            std::vector<double> s_mat;
            assemble_bloch_real(n, pattern_, s_sparse_.data(), edge_shift_,
                                bloch_phases(pk.k_frac, shifts_), s_mat);
            std::vector<double> chol = s_mat;
            int info = 0;
            std::vector<double> nwork(static_cast<std::size_t>(n));
            const double s_norm = dlansy_("1", "L", &n, s_mat.data(), &n, nwork.data());
            if (!force_lowdin_) {
                dpotrf_("L", &n, chol.data(), &n, &info);
            }
            if (info == 0 && !force_lowdin_) {
                pk.use_cholesky = true;
                {
                    std::vector<double> cwork(static_cast<std::size_t>(3 * n));
                    std::vector<int> iwork(static_cast<std::size_t>(n));
                    int cinfo = 0;
                    dpocon_("L", &n, chol.data(), &n, &s_norm, &pk.s_rcond, cwork.data(),
                            iwork.data(), &cinfo);
                }
                pk.chol_real = std::move(chol);
                // Zero strict upper triangle of L for clean debugging
                for (int j = 0; j < n; ++j) {
                    for (int i = 0; i < j; ++i) {
                        pk.chol_real[static_cast<std::size_t>(i + j * n)] = 0.0;
                    }
                }
            } else {
                // Lowdin S^{-1/2} fallback
                std::vector<double> evals;
                lapack_dsyevd(n, s_mat.data(), evals);
                if (evals.front() <= 1.0e-12) {
                    throw std::runtime_error(
                        "Overlap matrix S(k) is singular (min eigenvalue <= 1e-12).");
                }
                pk.use_cholesky = false;
                pk.s_rcond = evals.front() / evals.back();
                pk.lowdin_real.assign(static_cast<std::size_t>(n * n), 0.0);
                for (int m = 0; m < n; ++m) {
                    const double inv_sqrt = 1.0 / std::sqrt(evals[static_cast<std::size_t>(m)]);
                    for (int j = 0; j < n; ++j) {
                        const double umj = s_mat[static_cast<std::size_t>(j + m * n)] * inv_sqrt;
                        for (int i = 0; i < n; ++i) {
                            pk.lowdin_real[static_cast<std::size_t>(i + j * n)] +=
                                s_mat[static_cast<std::size_t>(i + m * n)] * umj;
                        }
                    }
                }
            }
        } else {
            std::vector<std::complex<double>> s_mat;
            assemble_bloch_cplx(n, pattern_, s_sparse_.data(), edge_shift_,
                                bloch_phases(pk.k_frac, shifts_), s_mat);
            std::vector<std::complex<double>> chol = s_mat;
            int info = 0;
            std::vector<double> nwork(static_cast<std::size_t>(n));
            const double s_norm = zlanhe_(
                "1", "L", &n, reinterpret_cast<const double*>(s_mat.data()), &n, nwork.data());
            if (!force_lowdin_) {
                zpotrf_("L", &n, reinterpret_cast<double*>(chol.data()), &n, &info);
            }
            if (info == 0 && !force_lowdin_) {
                pk.use_cholesky = true;
                {
                    std::vector<std::complex<double>> cwork(static_cast<std::size_t>(2 * n));
                    std::vector<double> rwork(static_cast<std::size_t>(n));
                    int cinfo = 0;
                    zpocon_("L", &n, reinterpret_cast<const double*>(chol.data()), &n, &s_norm,
                            &pk.s_rcond, reinterpret_cast<double*>(cwork.data()), rwork.data(),
                            &cinfo);
                }
                pk.chol_cplx = std::move(chol);
                for (int j = 0; j < n; ++j) {
                    for (int i = 0; i < j; ++i) {
                        pk.chol_cplx[static_cast<std::size_t>(i + j * n)] =
                            std::complex<double>(0.0, 0.0);
                    }
                }
            } else {
                std::vector<double> evals;
                lapack_zheevd(n, s_mat.data(), evals);
                if (evals.front() <= 1.0e-12) {
                    throw std::runtime_error(
                        "Complex overlap matrix S(k) is singular (min eigenvalue <= 1e-12).");
                }
                pk.use_cholesky = false;
                pk.s_rcond = evals.front() / evals.back();
                pk.lowdin_cplx.assign(static_cast<std::size_t>(n * n),
                                      std::complex<double>(0.0, 0.0));
                for (int m = 0; m < n; ++m) {
                    const double inv_sqrt = 1.0 / std::sqrt(evals[static_cast<std::size_t>(m)]);
                    for (int j = 0; j < n; ++j) {
                        const auto umj =
                            std::conj(s_mat[static_cast<std::size_t>(j + m * n)]) * inv_sqrt;
                        for (int i = 0; i < n; ++i) {
                            pk.lowdin_cplx[static_cast<std::size_t>(i + j * n)] +=
                                s_mat[static_cast<std::size_t>(i + m * n)] * umj;
                        }
                    }
                }
            }
        }
    };
    // Independent k-points in parallel when LAPACK runs single-threaded, as the (spin, k) solves
    // (R-E7); threaded LAPACK keeps them sequential. Scratch per k-point is a few n x n matrices
    // with n below kThreadedLapackMinDim. Errors are rethrown in k order after the loop.
    if (k_parallel) {
        std::vector<std::exception_ptr> errors(nk);
        Kokkos::parallel_for(
            "siesta_kokkos_prepare_k",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, nk),
            [&](const std::size_t ik) {
                try {
                    factor_k(ik);
                } catch (...) {
                    errors[ik] = std::current_exception();
                }
            });
        Kokkos::fence();
        for (const auto& e : errors) {
            if (e) {
                std::rethrow_exception(e);
            }
        }
    } else {
        for (std::size_t ik = 0; ik < nk; ++ik) {
            factor_k(ik);
        }
    }
    detail::add_eigen_time(
        detail::EigenStage::Prepare,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prepare).count());
    is_prepared_ = true;
}

int LapackEigenSolver::solve_dimension(int nspin) const noexcept {
    const bool is_nc = (nspin == 4 || nspin == 8);
    const int n = core_idx_.empty() ? basis_.n_orb : static_cast<int>(val_idx_.size());
    return is_nc ? 2 * n : n;
}

bool LapackEigenSolver::uses_device_eigen(int dim) const noexcept {
    if (!detail::device_eigen_available()) {
        return false;
    }
    switch (backend_) {
    case core::EigenBackend::Host:
        return false;
    case core::EigenBackend::Device:
        return dim > 0;
    case core::EigenBackend::Auto:
        return dim >= kDeviceEigenMinDim;
    }
    return false;
}

/// Eigenpairs of one (spin, k) block (vectors and frozen-core terms only when requested).
struct LapackEigenSolver::SolvedState {
    bool is_real = true;
    std::vector<double> evals;
    std::vector<double> c_real;
    std::vector<std::complex<double>> c_cplx;
    // Frozen core: g = c^H H_{:,c} S_cc^{-1}, wcc = S_cc^{-1} H_cc S_cc^{-1}, core band energy.
    std::vector<double> g_real;
    std::vector<double> wcc_real;
    std::vector<std::complex<double>> g_cplx;
    std::vector<std::complex<double>> wcc_cplx;
    std::vector<std::complex<double>> sinv_spinor;
    double tr_core = 0.0;
};

std::vector<LapackEigenSolver::SolvedState>
LapackEigenSolver::diagonalize(const std::vector<double>& h_sparse, int nspin, bool vectors) const {
    const bool is_nc = (nspin == 4 || nspin == 8);
    const int n_blk = is_nc ? 1 : nspin;
    const std::size_t nnz_u = static_cast<std::size_t>(pattern_.nnz);
    const int n = basis_.n_orb;
    const int dim = is_nc ? (2 * n) : n;
    const bool frozen = !core_idx_.empty();
    // Frozen core: the dense eigenproblem is the valence one (T-5); dispatch on its dimension.
    const int solve_dim = solve_dimension(nspin);
    const std::size_t nu = static_cast<std::size_t>(n);
    const std::size_t dimu = static_cast<std::size_t>(dim);
    const std::size_t nk = prepared_.size();
    std::vector<int> vi_nc;
    std::vector<int> ci_nc;
    if (frozen && is_nc) {
        for (int half = 0; half < 2; ++half) {
            for (const int v : val_idx_) {
                vi_nc.push_back(v + half * n);
            }
            for (const int c : core_idx_) {
                ci_nc.push_back(c + half * n);
            }
        }
    }
    std::vector<SolvedState> states(static_cast<std::size_t>(n_blk) * nk);
    const double one = 1.0;
    const double z_one[2]{1.0, 0.0};
    const double z_zero[2]{0.0, 0.0};

    // (spin, k) solves (R-E7): independent, so with single-threaded LAPACK (dim below
    // kThreadedLapackMinDim) they run in parallel instead of one after another on one thread.
    // Every job writes only its own SolvedState; the band range is taken afterwards.
    // Large problems on CUDA builds diagonalise on the GPU (cuSOLVER; eigen_backend), one after
    // another: device calls are not made from host parallel regions.
    const bool device_eig = uses_device_eigen(solve_dim);
    const std::size_t n_jobs = static_cast<std::size_t>(n_blk) * nk;
    const int lapack_threads = lapack_threads_for(solve_dim);
    // set_parallel_k: per-thread scratch (~2 dim x dim complex) within 2 GiB.
    const auto host_threads = static_cast<std::size_t>(core::HostExecSpace::concurrency());
    const bool kpar_fits = parallel_k_ && host_threads * 32 * dimu * dimu <= (std::size_t{2} << 30);
    // Host worker threads around serialized device solves (set_parallel_k): one host thread's
    // assembly and reduction overlap another's GPU eigensolve. std::thread, not a Kokkos host
    // region: the device calls fence Kokkos, which must not run inside a host parallel region.
    // Only where the per-job host work is light (device-factor jobs: assembly only) or there are
    // enough jobs for single-threaded host reductions to beat threaded ones (H100, Si-64 DZP with
    // 8 SCF k-points: worker-thread reductions 4.9 s against 4.1 s threaded).
    const bool all_device_factor =
        !is_nc && std::all_of(prepared_.begin(), prepared_.end(),
                              [](const PreparedKOverlap& pk) { return pk.device_factor; });
    const bool device_overlap =
        kpar_fits && device_eig && n_jobs > 1 &&
        (all_device_factor || n_jobs >= static_cast<std::size_t>(lapack_threads));
    const bool parallel_jobs =
        n_jobs > 1 && !device_eig &&
        (lapack_threads == 1 || (kpar_fits && n_jobs >= static_cast<std::size_t>(lapack_threads)));
    const core::ScopedBlasThreads blas_threads(parallel_jobs || device_overlap ? 1
                                                                               : lapack_threads);
    const auto run_jobs = [&](const auto& job) {
        if (device_overlap) {
            std::vector<std::exception_ptr> errors(n_jobs);
            std::atomic<std::size_t> next{0};
            const auto worker = [&] {
                for (std::size_t j = next++; j < n_jobs; j = next++) {
                    try {
                        job(j);
                    } catch (...) {
                        errors[j] = std::current_exception();
                    }
                }
            };
            std::vector<std::thread> pool;
            const std::size_t n_workers = std::min(host_threads, n_jobs);
            pool.reserve(n_workers);
            for (std::size_t w = 0; w < n_workers; ++w) {
                pool.emplace_back(worker);
            }
            for (auto& th : pool) {
                th.join();
            }
            for (const auto& e : errors) {
                if (e) {
                    std::rethrow_exception(e);
                }
            }
            return;
        }
        if (!parallel_jobs) {
            for (std::size_t j = 0; j < n_jobs; ++j) {
                job(j);
            }
            return;
        }
        std::vector<std::exception_ptr> errors(n_jobs);
        Kokkos::parallel_for(
            "siesta_kokkos_kpoint_solves",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_jobs),
            [&](const std::size_t j) {
                try {
                    job(j);
                } catch (...) {
                    errors[j] = std::current_exception();
                }
            });
        Kokkos::fence();
        for (const auto& e : errors) {
            if (e) {
                std::rethrow_exception(e);
            }
        }
    };

    if (is_nc) {
        const double* h0 = &h_sparse[0 * nnz_u];
        const double* h1 = &h_sparse[1 * nnz_u];
        const double* h2 = &h_sparse[2 * nnz_u];
        const double* h3 = &h_sparse[3 * nnz_u];
        const double* h4 = &h_sparse[4 * nnz_u];
        const double* h5 = &h_sparse[5 * nnz_u];
        run_jobs([&](const std::size_t ik) {
            const auto& pk = prepared_[ik];
            auto& st = states[ik];
            st.is_real = false;

            std::vector<std::complex<double>> h_2n(dimu * dimu, {0.0, 0.0});
            const auto ph_k = bloch_phases(pk.k_frac, shifts_);
            for (int mu = 0; mu < n; ++mu) {
                const auto muu = static_cast<std::size_t>(mu);
                for (std::int64_t e = pattern_.row_ptr[muu]; e < pattern_.row_ptr[muu + 1]; ++e) {
                    const auto eu = static_cast<std::size_t>(e);
                    const auto nu_i = static_cast<std::size_t>(pattern_.col_idx[eu]);
                    const std::complex<double> ph = ph_k[static_cast<std::size_t>(edge_shift_[eu])];
                    const std::complex<double> huu(h0[eu], h4[eu]);
                    const std::complex<double> hdd(h1[eu], h5[eu]);
                    const std::complex<double> hud(h2[eu], h3[eu]);
                    h_2n[muu + nu_i * dimu] += huu * ph;
                    h_2n[(nu + muu) + (nu + nu_i) * dimu] += hdd * ph;
                    h_2n[muu + (nu + nu_i) * dimu] += hud * ph;
                }
            }
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    h_2n[(nu + static_cast<std::size_t>(j)) + static_cast<std::size_t>(i) * dimu] =
                        std::conj(h_2n[static_cast<std::size_t>(i) +
                                       (nu + static_cast<std::size_t>(j)) * dimu]);
                }
            }
            for (int j = 0; j < dim; ++j) {
                for (int i = j; i < dim; ++i) {
                    if (i == j) {
                        h_2n[i + i * dim] = std::complex<double>(h_2n[i + i * dim].real(), 0.0);
                    } else {
                        const auto avg = 0.5 * (h_2n[i + j * dim] + std::conj(h_2n[j + i * dim]));
                        h_2n[i + j * dim] = avg;
                        h_2n[j + i * dim] = std::conj(avg);
                    }
                }
            }

            if (frozen) {
                const auto n_c = static_cast<int>(core_idx_.size());
                const auto n_v = static_cast<int>(val_idx_.size());
                auto as_cplx = [](const std::vector<double>& r) {
                    return std::vector<std::complex<double>>(r.begin(), r.end());
                };
                const auto sinv1 = pk.is_real_k ? as_cplx(pk.fc_sinv_real) : pk.fc_sinv_cplx;
                const auto z1 = pk.is_real_k ? as_cplx(pk.fc_z_real) : pk.fc_z_cplx;
                const auto chol1 = pk.is_real_k ? as_cplx(pk.chol_real) : pk.chol_cplx;
                st.sinv_spinor = spinor_block(n_c, n_c, sinv1.data());
                const auto z2 = spinor_block(n_c, n_v, z1.data());
                const auto chol2 = spinor_block(n_v, n_v, chol1.data());
                frozen_core_solve(dim, std::move(h_2n), vi_nc, ci_nc, st.sinv_spinor.data(),
                                  z2.data(), chol2.data(), st.evals, st.c_cplx, st.g_cplx,
                                  st.wcc_cplx, st.tr_core, device_eig, vectors);
                return;
            }

            std::vector<std::complex<double>> chol_c;
            std::vector<std::complex<double>> low_c;
            const std::complex<double>* chol_ptr = nullptr;
            const std::complex<double>* low_ptr = nullptr;
            if (pk.device_factor) {
                // Device-factor preparation (dense S(k) only): the spinor problem keeps the host
                // Cholesky route, with the factor of S(k) computed here.
                chol_c = pk.is_real_k
                             ? std::vector<std::complex<double>>(pk.s_real.begin(), pk.s_real.end())
                             : pk.s_cplx;
                int info = 0;
                zpotrf_("L", &n, reinterpret_cast<double*>(chol_c.data()), &n, &info);
                if (info != 0) {
                    throw OverlapFactorError("Cholesky factor of S(k) failed (info " +
                                             std::to_string(info) + ")");
                }
                for (int j = 0; j < n; ++j) {
                    for (int i = 0; i < j; ++i) {
                        chol_c[static_cast<std::size_t>(i + j * n)] = 0.0;
                    }
                }
                chol_ptr = chol_c.data();
            } else if (pk.is_real_k) {
                if (pk.use_cholesky) {
                    chol_c.resize(nu * nu);
                    for (std::size_t k = 0; k < nu * nu; ++k) {
                        chol_c[k] = std::complex<double>(pk.chol_real[k], 0.0);
                    }
                    chol_ptr = chol_c.data();
                } else {
                    low_c.resize(nu * nu);
                    for (std::size_t k = 0; k < nu * nu; ++k) {
                        low_c[k] = std::complex<double>(pk.lowdin_real[k], 0.0);
                    }
                    low_ptr = low_c.data();
                }
            } else {
                chol_ptr = pk.use_cholesky ? pk.chol_cplx.data() : nullptr;
                low_ptr = pk.use_cholesky ? nullptr : pk.lowdin_cplx.data();
            }

            if (pk.use_cholesky) {
                // Transform I_2 x L^{-1} from left and I_2 x L^{-H} from right in column-major 2n x
                // 2n
                ztrsm_("L", "L", "N", "N", &n, &dim, z_one,
                       reinterpret_cast<const double*>(chol_ptr), &n,
                       reinterpret_cast<double*>(h_2n.data()), &dim);
                ztrsm_("L", "L", "N", "N", &n, &dim, z_one,
                       reinterpret_cast<const double*>(chol_ptr), &n,
                       reinterpret_cast<double*>(&h_2n[nu]), &dim);
                ztrsm_("R", "L", "C", "N", &dim, &n, z_one,
                       reinterpret_cast<const double*>(chol_ptr), &n,
                       reinterpret_cast<double*>(h_2n.data()), &dim);
                ztrsm_("R", "L", "C", "N", &dim, &n, z_one,
                       reinterpret_cast<const double*>(chol_ptr), &n,
                       reinterpret_cast<double*>(&h_2n[nu * dimu]), &dim);
            } else {
                std::vector<std::complex<double>> tmp(dimu * dimu, {0.0, 0.0});
                for (int blk_c = 0; blk_c < 2; ++blk_c) {
                    const std::size_t c0 = static_cast<std::size_t>(blk_c) * nu;
                    for (int j = 0; j < n; ++j) {
                        for (int k = 0; k < n; ++k) {
                            const auto xkj = low_ptr[static_cast<std::size_t>(k + j * n)];
                            for (int i = 0; i < dim; ++i) {
                                tmp[static_cast<std::size_t>(i) + (c0 + j) * dimu] +=
                                    h_2n[static_cast<std::size_t>(i) + (c0 + k) * dimu] * xkj;
                            }
                        }
                    }
                }
                std::fill(h_2n.begin(), h_2n.end(), std::complex<double>(0.0, 0.0));
                for (int blk_r = 0; blk_r < 2; ++blk_r) {
                    const std::size_t r0 = static_cast<std::size_t>(blk_r) * nu;
                    for (int j = 0; j < dim; ++j) {
                        for (int k = 0; k < n; ++k) {
                            const auto tkj = tmp[(r0 + static_cast<std::size_t>(k)) + j * dimu];
                            for (int i = 0; i < n; ++i) {
                                h_2n[(r0 + static_cast<std::size_t>(i)) + j * dimu] +=
                                    std::conj(low_ptr[static_cast<std::size_t>(k + i * n)]) * tkj;
                            }
                        }
                    }
                }
            }

            for (int j = 0; j < dim; ++j) {
                for (int i = j; i < dim; ++i) {
                    if (i == j) {
                        h_2n[i + i * dim] = std::complex<double>(h_2n[i + i * dim].real(), 0.0);
                    } else {
                        const auto avg = 0.5 * (h_2n[i + j * dim] + std::conj(h_2n[j + i * dim]));
                        h_2n[i + j * dim] = avg;
                        h_2n[j + i * dim] = std::conj(avg);
                    }
                }
            }
            dense_eig(dim, h_2n.data(), st.evals, device_eig, vectors);
            if (!vectors) {
                return;
            }

            if (pk.use_cholesky) {
                ztrsm_("L", "L", "C", "N", &n, &dim, z_one,
                       reinterpret_cast<const double*>(chol_ptr), &n,
                       reinterpret_cast<double*>(h_2n.data()), &dim);
                ztrsm_("L", "L", "C", "N", &n, &dim, z_one,
                       reinterpret_cast<const double*>(chol_ptr), &n,
                       reinterpret_cast<double*>(&h_2n[nu]), &dim);
                st.c_cplx = std::move(h_2n);
            } else {
                st.c_cplx.assign(dimu * dimu, {0.0, 0.0});
                for (int blk_r = 0; blk_r < 2; ++blk_r) {
                    const std::size_t r0 = static_cast<std::size_t>(blk_r) * nu;
                    for (int j = 0; j < dim; ++j) {
                        for (int k = 0; k < n; ++k) {
                            const auto ckj = h_2n[(r0 + static_cast<std::size_t>(k)) + j * dimu];
                            for (int i = 0; i < n; ++i) {
                                st.c_cplx[(r0 + static_cast<std::size_t>(i)) + j * dimu] +=
                                    low_ptr[static_cast<std::size_t>(i + k * n)] * ckj;
                            }
                        }
                    }
                }
            }
        });
    } else {
        run_jobs([&](const std::size_t job) {
            const auto s = static_cast<int>(job / nk);
            const std::size_t ik = job % nk;
            const double* hs_ptr = &h_sparse[static_cast<std::size_t>(s) * nnz_u];
            const auto& pk = prepared_[ik];
            auto& st = states[static_cast<std::size_t>(s) * nk + ik];
            st.is_real = pk.is_real_k;

            if (frozen) {
                if (pk.is_real_k) {
                    std::vector<double> h_mat;
                    assemble_bloch_real(n, pattern_, hs_ptr, edge_shift_,
                                        bloch_phases(pk.k_frac, shifts_), h_mat);
                    frozen_core_solve(n, std::move(h_mat), val_idx_, core_idx_,
                                      pk.fc_sinv_real.data(), pk.fc_z_real.data(),
                                      pk.chol_real.data(), st.evals, st.c_real, st.g_real,
                                      st.wcc_real, st.tr_core, device_eig, vectors);
                } else {
                    std::vector<std::complex<double>> h_mat;
                    assemble_bloch_cplx(n, pattern_, hs_ptr, edge_shift_,
                                        bloch_phases(pk.k_frac, shifts_), h_mat);
                    frozen_core_solve(n, std::move(h_mat), val_idx_, core_idx_,
                                      pk.fc_sinv_cplx.data(), pk.fc_z_cplx.data(),
                                      pk.chol_cplx.data(), st.evals, st.c_cplx, st.g_cplx,
                                      st.wcc_cplx, st.tr_core, device_eig, vectors);
                }
                return;
            }

            if (pk.is_real_k) {
                std::vector<double> h_mat;
                {
                    const StageTimer timer(detail::EigenStage::Assemble);
                    assemble_bloch_real(n, pattern_, hs_ptr, edge_shift_,
                                        bloch_phases(pk.k_frac, shifts_), h_mat);
                }
                if (pk.device_factor) {
                    // Generalized problem on the device; the vectors come S-orthonormal.
                    {
                        const DenseTimer timer;
                        st.evals.assign(nu, 0.0);
                        detail::device_sygvd(n, h_mat.data(), pk.s_real.data(), st.evals.data(),
                                             vectors);
                    }
                    if (vectors) {
                        st.c_real = std::move(h_mat);
                    }
                    return;
                }
                StageTimer reduce_timer(detail::EigenStage::Reduce);
                if (pk.use_cholesky) {
                    dtrsm_("L", "L", "N", "N", &n, &n, &one, pk.chol_real.data(), &n, h_mat.data(),
                           &n);
                    dtrsm_("R", "L", "T", "N", &n, &n, &one, pk.chol_real.data(), &n, h_mat.data(),
                           &n);
                } else {
                    // H' = X^T H X using simple loop over columns (clean & small dense n)
                    std::vector<double> tmp(nu * nu, 0.0);
                    for (int j = 0; j < n; ++j) {
                        for (int k = 0; k < n; ++k) {
                            const double xkj = pk.lowdin_real[static_cast<std::size_t>(k + j * n)];
                            for (int i = 0; i < n; ++i) {
                                tmp[static_cast<std::size_t>(i + j * n)] +=
                                    h_mat[static_cast<std::size_t>(i + k * n)] * xkj;
                            }
                        }
                    }
                    std::fill(h_mat.begin(), h_mat.end(), 0.0);
                    for (int j = 0; j < n; ++j) {
                        for (int k = 0; k < n; ++k) {
                            const double tkj = tmp[static_cast<std::size_t>(k + j * n)];
                            for (int i = 0; i < n; ++i) {
                                h_mat[static_cast<std::size_t>(i + j * n)] +=
                                    pk.lowdin_real[static_cast<std::size_t>(k + i * n)] * tkj;
                            }
                        }
                    }
                }
                for (int j = 0; j < n; ++j) {
                    for (int i = j + 1; i < n; ++i) {
                        const double avg = 0.5 * (h_mat[i + j * n] + h_mat[j + i * n]);
                        h_mat[i + j * n] = avg;
                        h_mat[j + i * n] = avg;
                    }
                }
                reduce_timer.stop();
                dense_eig(n, h_mat.data(), st.evals, device_eig, vectors);
                if (!vectors) {
                    return;
                }
                if (pk.use_cholesky) {
                    dtrsm_("L", "L", "T", "N", &n, &n, &one, pk.chol_real.data(), &n, h_mat.data(),
                           &n);
                    st.c_real = std::move(h_mat);
                } else {
                    st.c_real.assign(nu * nu, 0.0);
                    for (int j = 0; j < n; ++j) {
                        for (int k = 0; k < n; ++k) {
                            const double ckj = h_mat[static_cast<std::size_t>(k + j * n)];
                            for (int i = 0; i < n; ++i) {
                                st.c_real[static_cast<std::size_t>(i + j * n)] +=
                                    pk.lowdin_real[static_cast<std::size_t>(i + k * n)] * ckj;
                            }
                        }
                    }
                }
            } else {
                std::vector<std::complex<double>> h_mat;
                {
                    const StageTimer timer(detail::EigenStage::Assemble);
                    assemble_bloch_cplx(n, pattern_, hs_ptr, edge_shift_,
                                        bloch_phases(pk.k_frac, shifts_), h_mat);
                }
                if (pk.device_factor) {
                    {
                        const DenseTimer timer;
                        st.evals.assign(nu, 0.0);
                        detail::device_hegvd(n, h_mat.data(), pk.s_cplx.data(), st.evals.data(),
                                             vectors);
                    }
                    if (vectors) {
                        st.c_cplx = std::move(h_mat);
                    }
                    return;
                }
                StageTimer reduce_timer(detail::EigenStage::Reduce);
                if (pk.use_cholesky) {
                    ztrsm_("L", "L", "N", "N", &n, &n, z_one,
                           reinterpret_cast<const double*>(pk.chol_cplx.data()), &n,
                           reinterpret_cast<double*>(h_mat.data()), &n);
                    ztrsm_("R", "L", "C", "N", &n, &n, z_one,
                           reinterpret_cast<const double*>(pk.chol_cplx.data()), &n,
                           reinterpret_cast<double*>(h_mat.data()), &n);
                } else {
                    std::vector<std::complex<double>> tmp(nu * nu, {0.0, 0.0});
                    for (int j = 0; j < n; ++j) {
                        for (int k = 0; k < n; ++k) {
                            const auto xkj = pk.lowdin_cplx[static_cast<std::size_t>(k + j * n)];
                            for (int i = 0; i < n; ++i) {
                                tmp[static_cast<std::size_t>(i + j * n)] +=
                                    h_mat[static_cast<std::size_t>(i + k * n)] * xkj;
                            }
                        }
                    }
                    std::fill(h_mat.begin(), h_mat.end(), std::complex<double>(0.0, 0.0));
                    for (int j = 0; j < n; ++j) {
                        for (int k = 0; k < n; ++k) {
                            const auto tkj = tmp[static_cast<std::size_t>(k + j * n)];
                            for (int i = 0; i < n; ++i) {
                                h_mat[static_cast<std::size_t>(i + j * n)] +=
                                    std::conj(pk.lowdin_cplx[static_cast<std::size_t>(k + i * n)]) *
                                    tkj;
                            }
                        }
                    }
                }
                for (int j = 0; j < n; ++j) {
                    for (int i = j; i < n; ++i) {
                        if (i == j) {
                            h_mat[i + i * n] = std::complex<double>(h_mat[i + i * n].real(), 0.0);
                        } else {
                            const auto avg = 0.5 * (h_mat[i + j * n] + std::conj(h_mat[j + i * n]));
                            h_mat[i + j * n] = avg;
                            h_mat[j + i * n] = std::conj(avg);
                        }
                    }
                }
                reduce_timer.stop();
                dense_eig(n, h_mat.data(), st.evals, device_eig, vectors);
                if (!vectors) {
                    return;
                }
                if (pk.use_cholesky) {
                    ztrsm_("L", "L", "C", "N", &n, &n, z_one,
                           reinterpret_cast<const double*>(pk.chol_cplx.data()), &n,
                           reinterpret_cast<double*>(h_mat.data()), &n);
                    st.c_cplx = std::move(h_mat);
                } else {
                    st.c_cplx.assign(nu * nu, {0.0, 0.0});
                    for (int j = 0; j < n; ++j) {
                        for (int k = 0; k < n; ++k) {
                            const auto ckj = h_mat[static_cast<std::size_t>(k + j * n)];
                            for (int i = 0; i < n; ++i) {
                                st.c_cplx[static_cast<std::size_t>(i + j * n)] +=
                                    pk.lowdin_cplx[static_cast<std::size_t>(i + k * n)] * ckj;
                            }
                        }
                    }
                }
            }
        });
    }
    (void)z_zero;
    return states;
}

std::vector<double> LapackEigenSolver::eigenvalues(const std::vector<double>& h_sparse,
                                                   int nspin) const {
    if (!is_prepared_) {
        throw std::runtime_error("LapackEigenSolver::eigenvalues called before prepare().");
    }
    if (nspin != 1 && nspin != 2 && nspin != 4 && nspin != 8) {
        throw std::invalid_argument("LapackEigenSolver supports nspin in {1, 2, 4, 8}.");
    }
    const bool is_nc = (nspin == 4 || nspin == 8);
    const auto n_ch = static_cast<std::size_t>(is_nc ? 6 : nspin);
    if (h_sparse.size() != n_ch * static_cast<std::size_t>(pattern_.nnz)) {
        throw std::invalid_argument("h_sparse size must equal n_ch * pattern.nnz.");
    }
    const std::vector<SolvedState> states = diagonalize(h_sparse, nspin, false);
    std::vector<double> out;
    for (const auto& st : states) {
        out.insert(out.end(), st.evals.begin(), st.evals.end());
    }
    return out;
}

EigenSolveResult LapackEigenSolver::solve(const std::vector<double>& h_sparse, int nspin,
                                          double n_electrons, double temp_k) const {
    if (!is_prepared_) {
        throw std::runtime_error("LapackEigenSolver::solve called before prepare().");
    }
    if (nspin != 1 && nspin != 2 && nspin != 4 && nspin != 8) {
        throw std::invalid_argument("LapackEigenSolver supports nspin in {1, 2, 4, 8}.");
    }
    const bool is_nc = (nspin == 4 || nspin == 8);
    const int n_ch = is_nc ? 6 : nspin;
    const int n_blk = is_nc ? 1 : nspin;
    const std::size_t nnz_u = static_cast<std::size_t>(pattern_.nnz);
    if (h_sparse.size() != static_cast<std::size_t>(n_ch) * nnz_u) {
        throw std::invalid_argument("h_sparse size must equal n_ch * pattern.nnz.");
    }

    const int n = basis_.n_orb;
    const int dim = is_nc ? (2 * n) : n;
    const core::ScopedBlasThreads blas_threads(lapack_threads_for(dim));
    const std::size_t nu = static_cast<std::size_t>(n);
    const std::size_t dimu = static_cast<std::size_t>(dim);
    const std::size_t nk = prepared_.size();
    const double max_ne = static_cast<double>(2 * n);
    if (n_electrons < 0.0 || n_electrons > max_ne + 1.0e-8) {
        throw std::invalid_argument(
            "Requested electron count outside orbital capacity [0, 2*n_orb].");
    }
    // Frozen core (A7): n_cd frozen states per block are fully occupied outside the eigenproblem;
    // the remaining n_st valence states take the other electrons.
    const bool frozen = !core_idx_.empty();
    const int n_cd = frozen ? (is_nc ? 2 : 1) * static_cast<int>(core_idx_.size()) : 0;
    const int n_st = dim - n_cd;
    const auto n_stu = static_cast<std::size_t>(n_st);
    const double n_val_electrons = n_electrons - 2.0 * static_cast<double>(core_idx_.size());
    if (n_val_electrons < -1.0e-8) {
        throw std::invalid_argument("Electron count is smaller than the frozen core occupation.");
    }
    std::vector<int> vi_nc;
    std::vector<int> ci_nc;
    if (frozen && is_nc) {
        for (int half = 0; half < 2; ++half) {
            for (const int v : val_idx_) {
                vi_nc.push_back(v + half * n);
            }
            for (const int c : core_idx_) {
                ci_nc.push_back(c + half * n);
            }
        }
    }

    // (spin, k) eigen-decompositions with eigenvectors; occupations and D, E follow.
    const std::vector<SolvedState> states = diagonalize(h_sparse, nspin, true);

    double e_min = std::numeric_limits<double>::max();
    double e_max = std::numeric_limits<double>::lowest();
    for (const auto& st : states) {
        e_min = std::min(e_min, st.evals.front());
        e_max = std::max(e_max, st.evals.back());
    }

    const double g_spin = (nspin == 1) ? 2.0 : 1.0;
    std::vector<std::vector<double>> occ(static_cast<std::size_t>(n_blk) * nk,
                                         std::vector<double>(n_stu, 0.0));
    double mu_fermi = 0.5 * (e_min + e_max);
    double entropy_ha = 0.0;

    if (temp_k <= 1.0e-6) {
        // Zero-temperature exact degenerate-manifold occupation filling
        struct LevelRef {
            double eps;
            std::size_t blk;
            std::size_t orb;
            double wt;
        };
        std::vector<LevelRef> levels;
        levels.reserve(static_cast<std::size_t>(n_blk) * nk * n_stu);
        for (int s = 0; s < n_blk; ++s) {
            for (std::size_t ik = 0; ik < nk; ++ik) {
                const std::size_t blk = static_cast<std::size_t>(s) * nk + ik;
                const double wt = g_spin * prepared_[ik].weight;
                for (int m = 0; m < n_st; ++m) {
                    levels.push_back({states[blk].evals[static_cast<std::size_t>(m)], blk,
                                      static_cast<std::size_t>(m), wt});
                }
            }
        }
        std::sort(levels.begin(), levels.end(),
                  [](const LevelRef& a, const LevelRef& b) { return a.eps < b.eps; });

        double rem = n_val_electrons;
        double e_homo = e_min;
        double e_lumo = e_max;
        std::size_t idx = 0;
        while (idx < levels.size() && rem > 1.0e-12) {
            std::size_t end = idx + 1;
            while (end < levels.size() && std::abs(levels[end].eps - levels[idx].eps) <= 1.0e-10) {
                ++end;
            }
            double cap = 0.0;
            for (std::size_t j = idx; j < end; ++j) {
                cap += levels[j].wt;
            }
            const double frac = std::min(1.0, rem / cap);
            for (std::size_t j = idx; j < end; ++j) {
                occ[levels[j].blk][levels[j].orb] = frac;
            }
            e_homo = levels[idx].eps;
            if (end < levels.size()) {
                e_lumo = levels[end].eps;
            } else {
                e_lumo = e_homo;
            }
            rem = std::max(0.0, rem - cap);
            if (frac < 1.0 - 1.0e-12) {
                e_lumo = e_homo;
            }
            idx = end;
        }
        mu_fermi = 0.5 * (e_homo + e_lumo);
    } else {
        const double kt = core::kKbHartreePerKelvin * temp_k;
        const double beta = 1.0 / kt;
        double lo = e_min - 50.0 * kt - 1.0;
        double hi = e_max + 50.0 * kt + 1.0;

        auto count_ne = [&](double mu) {
            double ne = 0.0;
            for (int s = 0; s < n_blk; ++s) {
                for (std::size_t ik = 0; ik < nk; ++ik) {
                    const std::size_t blk = static_cast<std::size_t>(s) * nk + ik;
                    const double wt = g_spin * prepared_[ik].weight;
                    for (int m = 0; m < n_st; ++m) {
                        ne += wt *
                              fermi_occ(states[blk].evals[static_cast<std::size_t>(m)], mu, beta);
                    }
                }
            }
            return ne;
        };

        for (int iter = 0; iter < 120; ++iter) {
            const double mid = 0.5 * (lo + hi);
            const double ne = count_ne(mid);
            if (ne < n_val_electrons) {
                lo = mid;
            } else {
                hi = mid;
            }
            if (std::abs(ne - n_val_electrons) <= 1.0e-14 || (hi - lo) <= 1.0e-15) {
                mu_fermi = mid;
                break;
            }
            mu_fermi = mid;
        }

        double s_el = 0.0;
        for (int s = 0; s < n_blk; ++s) {
            for (std::size_t ik = 0; ik < nk; ++ik) {
                const std::size_t blk = static_cast<std::size_t>(s) * nk + ik;
                const double wt = g_spin * prepared_[ik].weight;
                for (int m = 0; m < n_st; ++m) {
                    const auto mu_idx = static_cast<std::size_t>(m);
                    const double f = fermi_occ(states[blk].evals[mu_idx], mu_fermi, beta);
                    occ[blk][mu_idx] = f;
                    if (f > 1.0e-15 && f < 1.0 - 1.0e-15) {
                        s_el -= wt * (f * std::log(f) + (1.0 - f) * std::log(1.0 - f));
                    }
                }
            }
        }
        entropy_ha = -kt * s_el;
    }

    EigenSolveResult res;
    res.fermi_energy_ha = mu_fermi;
    res.entropy_ha = entropy_ha;
    res.dm_sparse.assign(static_cast<std::size_t>(n_ch) * nnz_u, 0.0);
    // E (forces and stress only) is skipped when not wanted (review S-6).
    const bool with_e = compute_edm_;
    if (with_e) {
        res.edm_sparse.assign(static_cast<std::size_t>(n_ch) * nnz_u, 0.0);
    }
    res.eigenvalues.reserve(static_cast<std::size_t>(n_blk) * nk * n_stu);

    if (is_nc) {
        for (std::size_t ik = 0; ik < nk; ++ik) {
            const auto& st = states[ik];
            const auto& pk = prepared_[ik];
            const double wk = g_spin * pk.weight;
            res.eigenvalues.insert(res.eigenvalues.end(), st.evals.begin(), st.evals.end());

            for (int m = 0; m < n_st; ++m) {
                const double fm = occ[ik][static_cast<std::size_t>(m)];
                const double epsm = st.evals[static_cast<std::size_t>(m)];
                res.total_electrons += wk * fm;
                res.band_energy_ha += wk * fm * epsm;
            }

            // Full 2n x 2n spinor density G_ab = sum_m w_m c_am c*_bm (one ZGEMM each for D, E);
            // uu/dd/ud are its (up,up), (dn,dn), (up,dn) blocks.
            std::vector<std::complex<double>> g_d;
            std::vector<std::complex<double>> g_e;
            weighted_density_cplx(dim, n_st, st.c_cplx.data(), occ[ik], st.evals, wk, g_d, g_e,
                                  with_e);
            if (frozen) {
                add_frozen_core_density(dim, ci_nc, wk, occ[ik], st.sinv_spinor.data(),
                                        st.wcc_cplx.data(), st.c_cplx, st.g_cplx, g_d, g_e, with_e);
                res.band_energy_ha += wk * st.tr_core;
                res.total_electrons += wk * static_cast<double>(n_cd);
            }
            const auto ph_k = bloch_phases(pk.k_frac, shifts_);
            // With k and -k folded (time reversal), the weight wk also covers -k, whose density is
            // the Kramers partner J G(k)^* J^T (J = i sigma_y): uu <- dd^*, dd <- uu^*,
            // ud <- -du^*, with the Bloch phase of -k (OPEN_ISSUES R-P1). Then
            // D(T) = (ph G + conj(ph G_partner)) / 2 per block.
            const bool tr_pair = tr_folded_;
            auto fold = [tr_pair](std::complex<double> own,
                                  std::complex<double> partner) -> std::complex<double> {
                return tr_pair ? 0.5 * (own + std::conj(partner)) : own;
            };
            for (int mu = 0; mu < n; ++mu) {
                const auto muu = static_cast<std::size_t>(mu);
                for (std::int64_t e = pattern_.row_ptr[muu]; e < pattern_.row_ptr[muu + 1]; ++e) {
                    const auto eu = static_cast<std::size_t>(e);
                    const auto nu_i = static_cast<std::size_t>(pattern_.col_idx[eu]);
                    const std::size_t i_uu = muu + nu_i * dimu;
                    const std::size_t i_dd = (nu + muu) + (nu + nu_i) * dimu;
                    const std::size_t i_ud = muu + (nu + nu_i) * dimu;
                    const std::size_t i_du = (nu + muu) + nu_i * dimu;
                    const std::complex<double> ph =
                        std::conj(ph_k[static_cast<std::size_t>(edge_shift_[eu])]);
                    const auto duu_r = fold(ph * g_d[i_uu], ph * g_d[i_dd]);
                    const auto ddd_r = fold(ph * g_d[i_dd], ph * g_d[i_uu]);
                    const auto dud_r = fold(ph * g_d[i_ud], -(ph * g_d[i_du]));
                    res.dm_sparse[0 * nnz_u + eu] += duu_r.real();
                    res.dm_sparse[1 * nnz_u + eu] += ddd_r.real();
                    res.dm_sparse[2 * nnz_u + eu] += dud_r.real();
                    res.dm_sparse[3 * nnz_u + eu] += dud_r.imag();
                    res.dm_sparse[4 * nnz_u + eu] += duu_r.imag();
                    res.dm_sparse[5 * nnz_u + eu] += ddd_r.imag();
                    if (!with_e) {
                        continue;
                    }

                    const auto euu_r = fold(ph * g_e[i_uu], ph * g_e[i_dd]);
                    const auto edd_r = fold(ph * g_e[i_dd], ph * g_e[i_uu]);
                    const auto eud_r = fold(ph * g_e[i_ud], -(ph * g_e[i_du]));
                    res.edm_sparse[0 * nnz_u + eu] += euu_r.real();
                    res.edm_sparse[1 * nnz_u + eu] += edd_r.real();
                    res.edm_sparse[2 * nnz_u + eu] += eud_r.real();
                    res.edm_sparse[3 * nnz_u + eu] += eud_r.imag();
                    res.edm_sparse[4 * nnz_u + eu] += euu_r.imag();
                    res.edm_sparse[5 * nnz_u + eu] += edd_r.imag();
                }
            }
        }
    } else {
        for (int s = 0; s < nspin; ++s) {
            const std::size_t spin_off = static_cast<std::size_t>(s) * nnz_u;
            for (std::size_t ik = 0; ik < nk; ++ik) {
                const std::size_t blk = static_cast<std::size_t>(s) * nk + ik;
                const auto& st = states[blk];
                const auto& pk = prepared_[ik];
                const double wk = g_spin * pk.weight;
                res.eigenvalues.insert(res.eigenvalues.end(), st.evals.begin(), st.evals.end());

                for (int m = 0; m < n_st; ++m) {
                    const double fm = occ[blk][static_cast<std::size_t>(m)];
                    const double epsm = st.evals[static_cast<std::size_t>(m)];
                    res.total_electrons += wk * fm;
                    res.band_energy_ha += wk * fm * epsm;
                }
                if (frozen) {
                    res.band_energy_ha += wk * st.tr_core;
                    res.total_electrons += wk * static_cast<double>(n_cd);
                }

                if (st.is_real) {
                    std::vector<double> d_k;
                    std::vector<double> e_k;
                    weighted_density_real(n, n_st, st.c_real.data(), occ[blk], st.evals, wk, d_k,
                                          e_k, with_e);
                    if (frozen) {
                        add_frozen_core_density(n, core_idx_, wk, occ[blk], pk.fc_sinv_real.data(),
                                                st.wcc_real.data(), st.c_real, st.g_real, d_k, e_k,
                                                with_e);
                    }
                    const auto ph_k = bloch_phases(pk.k_frac, shifts_);
                    for (int mu = 0; mu < n; ++mu) {
                        const auto muu = static_cast<std::size_t>(mu);
                        for (std::int64_t e = pattern_.row_ptr[muu]; e < pattern_.row_ptr[muu + 1];
                             ++e) {
                            const auto eu = static_cast<std::size_t>(e);
                            const auto nu_i = static_cast<std::size_t>(pattern_.col_idx[eu]);
                            const double cph =
                                ph_k[static_cast<std::size_t>(edge_shift_[eu])].real();
                            res.dm_sparse[spin_off + eu] += cph * d_k[muu + nu_i * nu];
                            if (with_e) {
                                res.edm_sparse[spin_off + eu] += cph * e_k[muu + nu_i * nu];
                            }
                        }
                    }
                } else {
                    std::vector<std::complex<double>> d_k;
                    std::vector<std::complex<double>> e_k;
                    weighted_density_cplx(n, n_st, st.c_cplx.data(), occ[blk], st.evals, wk, d_k,
                                          e_k, with_e);
                    if (frozen) {
                        add_frozen_core_density(n, core_idx_, wk, occ[blk], pk.fc_sinv_cplx.data(),
                                                st.wcc_cplx.data(), st.c_cplx, st.g_cplx, d_k, e_k,
                                                with_e);
                    }
                    const auto ph_k = bloch_phases(pk.k_frac, shifts_);
                    for (int mu = 0; mu < n; ++mu) {
                        const auto muu = static_cast<std::size_t>(mu);
                        for (std::int64_t e = pattern_.row_ptr[muu]; e < pattern_.row_ptr[muu + 1];
                             ++e) {
                            const auto eu = static_cast<std::size_t>(e);
                            const auto nu_i = static_cast<std::size_t>(pattern_.col_idx[eu]);
                            const std::complex<double> ph =
                                std::conj(ph_k[static_cast<std::size_t>(edge_shift_[eu])]);
                            res.dm_sparse[spin_off + eu] += (ph * d_k[muu + nu_i * nu]).real();
                            if (with_e) {
                                res.edm_sparse[spin_off + eu] += (ph * e_k[muu + nu_i * nu]).real();
                            }
                        }
                    }
                }
            }
        }
    }

    // Mulliken atomic populations & magnetic moments: Q_I = sum_{mu in I} (D S)_{mu mu}
    const int n_atoms = structure_.n_atoms();
    res.mulliken_charges.assign(static_cast<std::size_t>(n_atoms), 0.0);
    res.magnetic_moments.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});
    if (is_nc) {
        for (int mu = 0; mu < n; ++mu) {
            const auto muu = static_cast<std::size_t>(mu);
            const auto ia = static_cast<std::size_t>(basis_.atom_of_orb[muu]);
            double qu = 0.0, qd = 0.0, qx = 0.0, qy = 0.0;
            for (std::int64_t e = pattern_.row_ptr[muu]; e < pattern_.row_ptr[muu + 1]; ++e) {
                const auto eu = static_cast<std::size_t>(e);
                const double se = s_sparse_[eu];
                qu += res.dm_sparse[0 * nnz_u + eu] * se;
                qd += res.dm_sparse[1 * nnz_u + eu] * se;
                qx += 2.0 * res.dm_sparse[2 * nnz_u + eu] * se;
                qy += -2.0 * res.dm_sparse[3 * nnz_u + eu] * se;
            }
            res.mulliken_charges[ia] += qu + qd;
            res.magnetic_moments[ia][0] += qx;
            res.magnetic_moments[ia][1] += qy;
            res.magnetic_moments[ia][2] += qu - qd;
        }
    } else {
        for (int s = 0; s < nspin; ++s) {
            const std::size_t spin_off = static_cast<std::size_t>(s) * nnz_u;
            for (int mu = 0; mu < n; ++mu) {
                const auto muu = static_cast<std::size_t>(mu);
                const auto ia = static_cast<std::size_t>(basis_.atom_of_orb[muu]);
                double q_mu = 0.0;
                for (std::int64_t e = pattern_.row_ptr[muu]; e < pattern_.row_ptr[muu + 1]; ++e) {
                    const auto eu = static_cast<std::size_t>(e);
                    q_mu += res.dm_sparse[spin_off + eu] * s_sparse_[eu];
                }
                res.mulliken_charges[ia] += q_mu;
                if (nspin == 2) {
                    res.magnetic_moments[ia][2] += (s == 0 ? 1.0 : -1.0) * q_mu;
                }
            }
        }
    }

    return res;
}

namespace {
/// Process-wide stage clocks of the dense eigen-decompositions (T-6), in seconds.
std::array<std::atomic<double>, 8> g_eigen_times{};
std::atomic<int> g_eigen_route{static_cast<int>(EigenRoute::Both)};
} // namespace

void detail::add_eigen_time(detail::EigenStage stage, double seconds) noexcept {
    auto& slot = g_eigen_times[static_cast<std::size_t>(stage)];
    double cur = slot.load(std::memory_order_relaxed);
    while (!slot.compare_exchange_weak(cur, cur + seconds, std::memory_order_relaxed)) {
    }
}

void set_default_eigen_route(EigenRoute route) noexcept {
    g_eigen_route.store(static_cast<int>(route));
}

EigenRoute default_eigen_route() noexcept {
    return static_cast<EigenRoute>(g_eigen_route.load());
}

EigenRoute parse_eigen_route(std::string_view name) {
    for (const EigenRoute r :
         {EigenRoute::Base, EigenRoute::Cpu, EigenRoute::Gpu, EigenRoute::Both}) {
        if (name == eigen_route_name(r)) {
            return r;
        }
    }
    throw std::invalid_argument("eigen route must be base, cpu, gpu or both (got \"" +
                                std::string(name) + "\").");
}

const char* eigen_route_name(EigenRoute route) noexcept {
    switch (route) {
    case EigenRoute::Base:
        return "base";
    case EigenRoute::Cpu:
        return "cpu";
    case EigenRoute::Gpu:
        return "gpu";
    case EigenRoute::Both:
        return "both";
    }
    return "both";
}

EigenStageTimes eigen_stage_times() noexcept {
    const auto get = [](detail::EigenStage s) {
        return g_eigen_times[static_cast<std::size_t>(s)].load(std::memory_order_relaxed);
    };
    EigenStageTimes t;
    t.dense_s = get(detail::EigenStage::Dense);
    t.device_alloc_s = get(detail::EigenStage::DeviceAlloc);
    t.device_h2d_s = get(detail::EigenStage::DeviceH2D);
    t.device_solve_s = get(detail::EigenStage::DeviceSolve);
    t.device_d2h_s = get(detail::EigenStage::DeviceD2H);
    t.assemble_s = get(detail::EigenStage::Assemble);
    t.reduce_s = get(detail::EigenStage::Reduce);
    t.prepare_s = get(detail::EigenStage::Prepare);
    return t;
}

} // namespace siesta_kokkos::scf
