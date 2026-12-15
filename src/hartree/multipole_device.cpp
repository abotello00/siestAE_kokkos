/**
 * @file multipole_device.cpp
 * @brief Device point loops of the multipole Hartree solver (OPEN_ISSUES C1/D1).
 *
 * One grid point per thread. Each thread sums the real-space contributions of every atom image
 * within the cut-off (cubic-spline near field, exterior multipoles far field, Gaussian Ewald
 * screening for periodic cells) and the reciprocal-space sum over half-space G vectors, with the
 * shared arithmetic of `multipole_kernels.hpp`. Reverse-mode spline/multipole adjoints are added
 * atomically; the reciprocal-space adjoint W_G is a separate kernel over (point block, G) with a
 * block-ordered, deterministic reduction.
 */

#include "multipole_kernels.hpp"

#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/math_utils.hpp"
#include "siesta_kokkos/hartree/multipole_hartree.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace siesta_kokkos::hartree::detail {

namespace {

using Exec = core::ExecSpace;
using Mem = core::DeviceMemSpace;
using HostUnmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;

struct DevSplineParams {
    int n_sp;
    int n_lm;
    double dr;
    double inv_dr;
    double dr2_6;
    double r0;
    double r_active;
    double alpha;
    std::int64_t off;
};

template <class T> Kokkos::View<T*, Mem> upload(const std::vector<T>& h, const char* label) {
    Kokkos::View<T*, Mem> d(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
                            h.size());
    if (!h.empty()) {
        Kokkos::View<const T*, Kokkos::HostSpace, HostUnmanaged> hv(h.data(), h.size());
        Kokkos::deep_copy(d, hv);
    }
    return d;
}

template <class T> void download(const Kokkos::View<T*, Mem>& d, std::vector<T>& h) {
    h.resize(d.extent(0));
    if (!h.empty()) {
        Kokkos::View<T*, Kokkos::HostSpace, HostUnmanaged> hv(h.data(), h.size());
        Kokkos::deep_copy(hv, d);
    }
}

template <int LC, bool Periodic, bool HasAdj, bool Forces> struct DvhPointFunctor {
    Kokkos::View<const double*, Mem> xyz; // [3 * P]
    Kokkos::View<const double*, Mem> ap;  // [P]: 0.5 * w_p * delta_rho_p
    Kokkos::View<const DevSplineParams*, Mem> sp;
    Kokkos::View<const double*, Mem> y;
    Kokkos::View<const double*, Mem> y2;
    Kokkos::View<const double*, Mem> v0; // [n_atoms * n_lm]
    Kokkos::View<const double*, Mem> q;  // [n_atoms * n_lm]
    Kokkos::View<const int*, Mem> img_atom;
    Kokkos::View<const double*, Mem> img_pos; // [3 * n_img]
    Kokkos::View<const int*, Mem> g_run;      // [4 * n_run]: m1, m2, first m3, count
    Kokkos::View<const double*, Mem> g_s;     // [2 * n_g]
    Kokkos::View<double*, Mem> out;           // [P]
    Kokkos::View<double*, Mem> wfrac;         // [3 * P], periodic only
    Kokkos::View<double*, Mem> bar_y;
    Kokkos::View<double*, Mem> bar_y2;
    Kokkos::View<double*, Mem> bar_v0;
    Kokkos::View<double*, Mem> bar_q;
    // Forces only: owning atom of each point, atom positions, point offsets from the owner
    // (periodic, for the reciprocal moments), atom forces and raw virial (atomic sums).
    Kokkos::View<const int*, Mem> owner;       // [P]
    Kokkos::View<const double*, Mem> atom_xyz; // [3 * n_atoms]
    Kokkos::View<double*, Mem> upt;            // [3 * P]
    Kokkos::View<double*, Mem> f_out;          // [3 * n_atoms]
    Kokkos::View<double*, Mem> st_out;         // [9], column-major
    int n_img = 0;
    int l_hart = 0;
    int n_lm = 0;
    int n_run = 0;
    double r_cut2 = 0.0;
    double eta = 0.0;
    double v_bg = 0.0;
    double omega = 1.0;
    Kokkos::Array<double, 9> cell{};
    Kokkos::Array<double, 9> rec{};

    KOKKOS_INLINE_FUNCTION void operator()(const std::int64_t p) const { eval(p, nullptr); }

    /// One point; with forces the raw virial goes to \p st_acc when given (reduction, T-10),
    /// else atomically to st_out.
    KOKKOS_INLINE_FUNCTION void eval(const std::int64_t p, double* st_acc) const {
        const double rx = xyz(3 * p + 0);
        const double ry = xyz(3 * p + 1);
        const double rz = xyz(3 * p + 2);
        double px = rx;
        double py = ry;
        double pz = rz;
        double w0 = 0.0;
        double w1 = 0.0;
        double w2 = 0.0;
        if constexpr (Periodic) {
            const double f0 = (px * rec[0] + py * rec[1] + pz * rec[2]) / (2.0 * core::kPi);
            const double f1 = (px * rec[3] + py * rec[4] + pz * rec[5]) / (2.0 * core::kPi);
            const double f2 = (px * rec[6] + py * rec[7] + pz * rec[8]) / (2.0 * core::kPi);
            w0 = f0 - Kokkos::round(f0);
            w1 = f1 - Kokkos::round(f1);
            w2 = f2 - Kokkos::round(f2);
            px = w0 * cell[0] + w1 * cell[3] + w2 * cell[6];
            py = w0 * cell[1] + w1 * cell[4] + w2 * cell[7];
            pz = w0 * cell[2] + w1 * cell[5] + w2 * cell[8];
            wfrac(3 * p + 0) = w0;
            wfrac(3 * p + 1) = w1;
            wfrac(3 * p + 2) = w2;
        }
        const double a_p = ap(p);

        int o = 0;
        double ux = 0.0;
        double uy = 0.0;
        double uz = 0.0;
        double fo[3] = {0.0, 0.0, 0.0};
        double st[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if constexpr (Forces) {
            o = owner(p);
            ux = rx - atom_xyz(3 * o + 0);
            uy = ry - atom_xyz(3 * o + 1);
            uz = rz - atom_xyz(3 * o + 2);
            if constexpr (Periodic) {
                upt(3 * p + 0) = ux;
                upt(3 * p + 1) = uy;
                upt(3 * p + 2) = uz;
            }
        }

        double vh = 0.0;
        for (int k = 0; k < n_img; ++k) {
            const double dx = px - img_pos(3 * k + 0);
            const double dy = py - img_pos(3 * k + 1);
            const double dz = pz - img_pos(3 * k + 2);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > r_cut2) {
                continue;
            }
            const int j = img_atom(k);
            const double r = Kokkos::sqrt(r2);
            const DevSplineParams s = sp(j);
            const auto jo = static_cast<std::size_t>(j) * static_cast<std::size_t>(n_lm);
            const SplineRef ref{
                s.n_sp,        s.n_lm,     s.dr,    s.inv_dr,         s.dr2_6,
                s.r0,          s.r_active, s.alpha, y.data() + s.off, y2.data() + s.off,
                v0.data() + jo};
            AdjRef aref{};
            if constexpr (HasAdj) {
                aref = AdjRef{bar_y.data() + s.off, bar_y2.data() + s.off, bar_v0.data() + jo,
                              bar_q.data() + jo};
            }
            if constexpr (Forces) {
                // Pair geometry term (host: evaluate_with_forces); the owner's own image is
                // excluded (rigid owner-point offset).
                const double vx = dx - ux;
                const double vy = dy - uy;
                const double vz = dz - uz;
                const bool is_self = (j == o) && ((vx * vx + vy * vy + vz * vz) < 1.0e-24);
                if (!is_self && r > 1.0e-12) {
                    constexpr int kL = core::kMaxHarmonicL + 1;
                    double gam[kL];
                    double dhl[kL];
                    if constexpr (Periodic) {
                        gaussian_multipole_gamma_and_deriv((LC >= 0) ? LC : l_hart, eta, r, gam,
                                                           dhl);
                    }
                    double gdx = 0.0;
                    double gdy = 0.0;
                    double gdz = 0.0;
                    vh += accum_atom_stream_grad<LC, Periodic, AtomicAdd>(
                        ref, q.data() + jo, l_hart, r, dx, dy, dz, a_p, gam, dhl, aref, gdx, gdy,
                        gdz);
                    const double g[3] = {a_p * gdx, a_p * gdy, a_p * gdz};
                    const double v[3] = {vx, vy, vz};
                    for (int c = 0; c < 3; ++c) {
                        fo[c] -= g[c];
                        Kokkos::atomic_add(&f_out(3 * j + c), g[c]);
                    }
                    for (int al = 0; al < 3; ++al) {
                        for (int be = 0; be < 3; ++be) {
                            st[al + 3 * be] += (g[al] * v[be]) / omega;
                        }
                    }
                    continue;
                }
            }
            vh += accum_atom_stream<LC, Periodic, HasAdj, AtomicAdd>(ref, q.data() + jo, l_hart,
                                                                     eta, r, dx, dy, dz, a_p, aref);
        }
        if constexpr (Forces) {
            for (int c = 0; c < 3; ++c) {
                Kokkos::atomic_add(&f_out(3 * o + c), fo[c]);
            }
            if (st_acc != nullptr) {
                for (int k = 0; k < 9; ++k) {
                    st_acc[k] += st[k];
                }
            } else {
                for (int k = 0; k < 9; ++k) {
                    Kokkos::atomic_add(&st_out(k), st[k]);
                }
            }
        }

        if constexpr (Periodic) {
            // G terms in runs of consecutive m3 at fixed (m1, m2): one direct phase per run,
            // then e^{i 2 pi m3 w2} advanced by one complex multiplication per G (no tables).
            const double p2 = 2.0 * core::kPi * w2;
            const double u_re = Kokkos::cos(p2);
            const double u_im = Kokkos::sin(p2);
            double vh_rec = 0.0;
            int gi = 0;
            for (int k = 0; k < n_run; ++k) {
                const int m1 = g_run(4 * k + 0);
                const int m2 = g_run(4 * k + 1);
                const int m3 = g_run(4 * k + 2);
                const int cnt = g_run(4 * k + 3);
                const double ph = 2.0 * core::kPi *
                                  (static_cast<double>(m1) * w0 + static_cast<double>(m2) * w1 +
                                   static_cast<double>(m3) * w2);
                double e_re = Kokkos::cos(ph);
                double e_im = Kokkos::sin(ph);
                for (int t = 0; t < cnt; ++t, ++gi) {
                    vh_rec += 2.0 * (e_re * g_s(2 * gi + 0) - e_im * g_s(2 * gi + 1));
                    const double n_re = e_re * u_re - e_im * u_im;
                    e_im = e_re * u_im + e_im * u_re;
                    e_re = n_re;
                }
            }
            out(p) = vh + vh_rec + v_bg;
        } else {
            out(p) = vh;
        }
    }
};

/**
 * Partial reciprocal-space sums over one block of points [blk_beg(b), blk_beg(b + 1)) for one G:
 * sum a_p e^{i 2 pi m.w_p} (2 doubles) and, with `Moments`, also sum a_p e^{...} u_p (6 more:
 * the owner-offset first moments of the force/stress path).
 */
template <bool Moments> struct WgPartialFunctor {
    static constexpr int kOut = Moments ? 8 : 2;
    Kokkos::View<const double*, Mem> wfrac;         // [3 * P]
    Kokkos::View<const double*, Mem> ap;            // [P]
    Kokkos::View<const double*, Mem> upt;           // [3 * P], Moments only
    Kokkos::View<const int*, Mem> g_m;              // [3 * n_g]
    Kokkos::View<const std::int64_t*, Mem> blk_beg; // [n_blk + 1]
    Kokkos::View<double*, Mem> partial;             // [kOut * n_blk * n_gt]
    int g0 = 0;                                     // first G of this tile (T-9)
    int n_gt = 0;                                   // G per tile
    int m_off1 = 0;
    int m_off2 = 0;

    KOKKOS_INLINE_FUNCTION void operator()(const std::int64_t b, const std::int64_t j) const {
        const std::int64_t gi = g0 + j;
        const double m1 = static_cast<double>(g_m(3 * gi + 0));
        const double m2 = static_cast<double>(g_m(3 * gi + 1) - m_off1);
        const double m3 = static_cast<double>(g_m(3 * gi + 2) - m_off2);
        double acc[kOut];
        for (int k = 0; k < kOut; ++k) {
            acc[k] = 0.0;
        }
        for (std::int64_t p = blk_beg(b); p < blk_beg(b + 1); ++p) {
            const double ph =
                2.0 * core::kPi *
                (m1 * wfrac(3 * p + 0) + m2 * wfrac(3 * p + 1) + m3 * wfrac(3 * p + 2));
            const double a = ap(p);
            const double re = a * Kokkos::cos(ph);
            const double im = a * Kokkos::sin(ph);
            acc[0] += re;
            acc[1] += im;
            if constexpr (Moments) {
                for (int c = 0; c < 3; ++c) {
                    const double u = upt(3 * p + c);
                    acc[2 + 2 * c] += re * u;
                    acc[3 + 2 * c] += im * u;
                }
            }
        }
        const std::int64_t o = kOut * (b * static_cast<std::int64_t>(n_gt) + j);
        for (int k = 0; k < kOut; ++k) {
            partial(o + k) = acc[k];
        }
    }
};

/**
 * W_G partials (no moments) for groups of up to W consecutive m3 at fixed (m1, m2) (review T-7):
 * per point one direct phase for the group's first G, then e^{i 2 pi w2} advanced by complex
 * multiplication; the point order per G is unchanged. W is a compile-time bound, so the
 * accumulators stay in registers (unrolled loop, static indices).
 */
template <int W> struct WgPartialGroupedFunctor {
    Kokkos::View<const double*, Mem> wfrac;         // [3 * P]
    Kokkos::View<const double*, Mem> ap;            // [P]
    Kokkos::View<const int*, Mem> g_m;              // [3 * n_g]
    Kokkos::View<const std::int64_t*, Mem> blk_beg; // [n_blk + 1]
    Kokkos::View<const int*, Mem> groups;           // [2 * n_groups]: first G, count <= W
    Kokkos::View<double*, Mem> partial;             // [2 * n_blk * n_gt]
    int g0 = 0;
    int n_gt = 0;
    int m_off1 = 0;
    int m_off2 = 0;

    KOKKOS_INLINE_FUNCTION void operator()(const std::int64_t b, const std::int64_t j) const {
        const int gi = groups(2 * j);
        const int cnt = groups(2 * j + 1);
        const double m1 = static_cast<double>(g_m(3 * gi + 0));
        const double m2 = static_cast<double>(g_m(3 * gi + 1) - m_off1);
        const double m3 = static_cast<double>(g_m(3 * gi + 2) - m_off2);
        double re[W];
        double im[W];
        for (int k = 0; k < W; ++k) {
            re[k] = 0.0;
            im[k] = 0.0;
        }
        for (std::int64_t p = blk_beg(b); p < blk_beg(b + 1); ++p) {
            const double w2 = wfrac(3 * p + 2);
            const double ph =
                2.0 * core::kPi * (m1 * wfrac(3 * p + 0) + m2 * wfrac(3 * p + 1) + m3 * w2);
            const double st = 2.0 * core::kPi * w2;
            const double c = Kokkos::cos(st);
            const double d = Kokkos::sin(st);
            double a = ap(p) * Kokkos::cos(ph);
            double h = ap(p) * Kokkos::sin(ph);
            for (int k = 0; k < W; ++k) {
                if (k < cnt) {
                    re[k] += a;
                    im[k] += h;
                    const double r = a * c - h * d;
                    h = a * d + h * c;
                    a = r;
                }
            }
        }
        for (int k = 0; k < W; ++k) {
            if (k < cnt) {
                const std::int64_t o = 2 * (b * static_cast<std::int64_t>(n_gt) + gi + k - g0);
                partial(o + 0) = re[k];
                partial(o + 1) = im[k];
            }
        }
    }
};

/// Block-ordered reduction of the W_G partial sums (deterministic).
struct WgReduceFunctor {
    Kokkos::View<const double*, Mem> partial;
    Kokkos::View<double*, Mem> w_tot; // [2 * n_g]
    std::int64_t n_blk = 0;
    int g0 = 0;
    int n_gt = 0;

    KOKKOS_INLINE_FUNCTION void operator()(const int j) const {
        const int gi = g0 + j;
        double re = 0.0;
        double im = 0.0;
        for (std::int64_t b = 0; b < n_blk; ++b) {
            const std::int64_t o = 2 * (b * static_cast<std::int64_t>(n_gt) + j);
            re += partial(o + 0);
            im += partial(o + 1);
        }
        w_tot(2 * gi + 0) = re;
        w_tot(2 * gi + 1) = im;
    }
};

/// Block-ordered reduction of the force-path partials: per G, the owner-resolved sums w_atom and
/// the total first moments u_beta (deterministic).
struct WgForceReduceFunctor {
    Kokkos::View<const double*, Mem> partial; // [8 * n_blk * n_gt]
    Kokkos::View<const int*, Mem> blk_atom;   // [n_blk]
    Kokkos::View<double*, Mem> w_atom;        // [2 * (g * n_atoms + a)]
    Kokkos::View<double*, Mem> u_beta;        // [2 * (g * 3 + beta)]
    std::int64_t n_blk = 0;
    int g0 = 0;
    int n_gt = 0;
    int n_atoms = 0;

    KOKKOS_INLINE_FUNCTION void operator()(const int j) const {
        const int gi = g0 + j;
        double u[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (std::int64_t b = 0; b < n_blk; ++b) {
            const std::int64_t o = 8 * (b * static_cast<std::int64_t>(n_gt) + j);
            const std::int64_t wa = 2 * (static_cast<std::int64_t>(gi) * n_atoms + blk_atom(b));
            w_atom(wa + 0) += partial(o + 0);
            w_atom(wa + 1) += partial(o + 1);
            for (int k = 0; k < 6; ++k) {
                u[k] += partial(o + 2 + k);
            }
        }
        for (int k = 0; k < 6; ++k) {
            u_beta(6 * static_cast<std::int64_t>(gi) + k) = u[k];
        }
    }
};

/// Force path with the raw virial summed by a Kokkos array reduction (9 entries) instead of nine
/// global atomics per point (review T-10).
template <class F> struct StressReduce {
    using value_type = double[];
    using size_type = unsigned;
    F f;
    unsigned value_count = 9;

    KOKKOS_INLINE_FUNCTION void operator()(const std::int64_t p, value_type st) const {
        f.eval(p, st);
    }
    KOKKOS_INLINE_FUNCTION void init(value_type st) const {
        for (unsigned k = 0; k < 9; ++k) {
            st[k] = 0.0;
        }
    }
    KOKKOS_INLINE_FUNCTION void join(value_type dst, const value_type src) const {
        for (unsigned k = 0; k < 9; ++k) {
            dst[k] += src[k];
        }
    }
};

/// Whether the force path reduces the virial (T-10 trial; SIESTA_KOKKOS_DVH_STRESS=atomic keeps
/// the per-point atomics).
bool stress_by_reduction() {
    static const bool reduce = [] {
        const char* v = std::getenv("SIESTA_KOKKOS_DVH_STRESS");
        return v == nullptr || std::string(v) != "atomic";
    }();
    return reduce;
}

template <int LC, bool Periodic, bool HasAdj, bool Forces>
void launch_points(const DvhPointFunctor<LC, Periodic, HasAdj, Forces>& f, std::int64_t n_points) {
    const auto policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::int64_t>>(0, n_points);
    if constexpr (Forces) {
        if (stress_by_reduction()) {
            Kokkos::View<double[9], Kokkos::HostSpace> st("skk_dvh_st_red");
            Kokkos::parallel_reduce(
                "siesta_kokkos_dvh_device", policy,
                StressReduce<DvhPointFunctor<LC, Periodic, HasAdj, Forces>>{f, 9}, st);
            Kokkos::fence();
            // st_out was zeroed before the launch; add the reduced virial.
            auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f.st_out);
            for (int k = 0; k < 9; ++k) {
                h(k) += st(k);
            }
            Kokkos::deep_copy(f.st_out, h);
            return;
        }
    }
    Kokkos::parallel_for("siesta_kokkos_dvh_device", policy, f);
}

/// Device bytes for the reciprocal-space W_G partial sums; the G vectors are tiled to stay within
/// it (review T-9). Settable for tests (set_device_wg_scratch_bytes).
std::atomic<std::size_t> g_wg_scratch_bytes{kDefaultDeviceWgScratchBytes};
/// G per W_G job (review T-7): 1, 2, 4 or 6 (set_device_wg_group_width).
std::atomic<int> g_wg_group_width{1};

using Clock = std::chrono::steady_clock;
double lap(Clock::time_point& t) {
    const auto now = Clock::now();
    const double s = std::chrono::duration<double>(now - t).count();
    t = now;
    return s;
}

} // namespace

std::array<double, 4> dvh_points_device(const DevicePointProblem& prob,
                                        std::vector<double>& delta_vh,
                                        std::vector<FlatSplineAdjoint>* adj,
                                        std::vector<double>* w_tot, DeviceForceOut* forces) {
    std::array<double, 4> times{0.0, 0.0, 0.0, 0.0};
    auto t = Clock::now();
    const auto& coords = *prob.coords;
    const auto& weights = *prob.weights;
    const auto& drho = *prob.delta_rho;
    const auto& splines = *prob.splines;
    const auto& q_lm = *prob.q_lm;
    const auto n_points = static_cast<std::int64_t>(coords.size());
    const int n_atoms = static_cast<int>(splines.size());
    const int n_lm = (prob.l_hart + 1) * (prob.l_hart + 1);
    const int n_g = static_cast<int>(prob.g_s.size() / 2);
    if (prob.l_hart > core::kMaxHarmonicL) {
        throw std::invalid_argument("dvh_points_device: l_hartree exceeds kMaxHarmonicL.");
    }
    const bool has_adj = prob.adjoint && adj != nullptr;
    const bool do_forces = forces != nullptr;
    if (do_forces && (!has_adj || prob.owner == nullptr ||
                      prob.atom_pos.size() != static_cast<std::size_t>(n_atoms))) {
        throw std::invalid_argument(
            "dvh_points_device: forces need the adjoint, point owners and atom positions.");
    }
    // Runs of consecutive m3 at fixed (m1, m2) in the G list (offsets removed).
    std::vector<int> h_run;
    for (int gi = 0; gi < n_g; ++gi) {
        const auto gu = static_cast<std::size_t>(gi);
        const int m1 = prob.g_m[3 * gu + 0];
        const int m2 = prob.g_m[3 * gu + 1] - prob.m_max[1];
        const int m3 = prob.g_m[3 * gu + 2] - prob.m_max[2];
        const std::size_t nr = h_run.size();
        if (nr > 0 && h_run[nr - 4] == m1 && h_run[nr - 3] == m2 &&
            h_run[nr - 2] + h_run[nr - 1] == m3) {
            ++h_run[nr - 1];
        } else {
            h_run.insert(h_run.end(), {m1, m2, m3, 1});
        }
    }

    // Host staging: flattened points, a_p, splines, multipoles, images.
    std::vector<double> h_xyz(static_cast<std::size_t>(3 * n_points));
    std::vector<double> h_ap(static_cast<std::size_t>(n_points));
    for (std::int64_t p = 0; p < n_points; ++p) {
        const auto pu = static_cast<std::size_t>(p);
        h_xyz[3 * pu + 0] = coords[pu][0];
        h_xyz[3 * pu + 1] = coords[pu][1];
        h_xyz[3 * pu + 2] = coords[pu][2];
        h_ap[pu] = 0.5 * weights[pu] * drho[pu];
    }
    std::vector<DevSplineParams> h_sp(static_cast<std::size_t>(n_atoms));
    std::int64_t total = 0;
    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto& a = splines[static_cast<std::size_t>(ia)];
        h_sp[static_cast<std::size_t>(ia)] = DevSplineParams{
            a.n_sp, a.n_lm, a.dr, a.inv_dr, a.dr2_6, a.r0, a.r_active, a.alpha, total};
        total += static_cast<std::int64_t>(a.y_flat.size());
    }
    std::vector<double> h_y(static_cast<std::size_t>(total));
    std::vector<double> h_y2(static_cast<std::size_t>(total));
    std::vector<double> h_v0(static_cast<std::size_t>(n_atoms * n_lm), 0.0);
    std::vector<double> h_q(static_cast<std::size_t>(n_atoms * n_lm), 0.0);
    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto iu = static_cast<std::size_t>(ia);
        const auto& a = splines[iu];
        const auto off = static_cast<std::size_t>(h_sp[iu].off);
        std::copy(a.y_flat.begin(), a.y_flat.end(), h_y.begin() + static_cast<std::ptrdiff_t>(off));
        std::copy(a.y2_flat.begin(), a.y2_flat.end(),
                  h_y2.begin() + static_cast<std::ptrdiff_t>(off));
        for (int lm = 0; lm < n_lm; ++lm) {
            const auto lmu = static_cast<std::size_t>(lm);
            h_v0[iu * static_cast<std::size_t>(n_lm) + lmu] = a.v_at_r0[lmu];
            h_q[iu * static_cast<std::size_t>(n_lm) + lmu] = q_lm[iu][lmu];
        }
    }
    const int n_img = static_cast<int>(prob.img_atom.size());
    std::vector<double> h_img_pos(static_cast<std::size_t>(3 * n_img));
    for (int k = 0; k < n_img; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        h_img_pos[3 * ku + 0] = prob.img_pos[ku][0];
        h_img_pos[3 * ku + 1] = prob.img_pos[ku][1];
        h_img_pos[3 * ku + 2] = prob.img_pos[ku][2];
    }
    std::vector<double> h_atom_xyz;
    if (do_forces) {
        h_atom_xyz.resize(static_cast<std::size_t>(3 * n_atoms));
        for (int ia = 0; ia < n_atoms; ++ia) {
            const auto iu = static_cast<std::size_t>(ia);
            for (int c = 0; c < 3; ++c) {
                h_atom_xyz[3 * iu + static_cast<std::size_t>(c)] =
                    prob.atom_pos[iu][static_cast<std::size_t>(c)];
            }
        }
    }

    if (std::getenv("SIESTA_KOKKOS_HARTREE_VERBOSE") != nullptr) {
        std::fprintf(stderr,
                     "dvh_points_device: points %lld atoms %d images %d r_cut %.3f eta %.4f "
                     "n_g %d runs %d m_max %d %d %d l %d adjoint %d forces %d\n",
                     static_cast<long long>(n_points), n_atoms, n_img, std::sqrt(prob.r_cut2),
                     prob.eta, n_g, static_cast<int>(h_run.size() / 4), prob.m_max[0],
                     prob.m_max[1], prob.m_max[2], prob.l_hart, has_adj ? 1 : 0, do_forces ? 1 : 0);
    }
    auto make = [&](auto& f) {
        f.xyz = upload(h_xyz, "skk_dvh_xyz");
        f.ap = upload(h_ap, "skk_dvh_ap");
        f.sp = upload(h_sp, "skk_dvh_sp");
        f.y = upload(h_y, "skk_dvh_y");
        f.y2 = upload(h_y2, "skk_dvh_y2");
        f.v0 = upload(h_v0, "skk_dvh_v0");
        f.q = upload(h_q, "skk_dvh_q");
        f.img_atom = upload(prob.img_atom, "skk_dvh_img_atom");
        f.img_pos = upload(h_img_pos, "skk_dvh_img_pos");
        f.g_run = upload(h_run, "skk_dvh_g_run");
        f.g_s = upload(prob.g_s, "skk_dvh_g_s");
        f.out = Kokkos::View<double*, Mem>("skk_dvh_out", static_cast<std::size_t>(n_points));
        f.wfrac = Kokkos::View<double*, Mem>(
            "skk_dvh_wfrac", prob.periodic ? static_cast<std::size_t>(3 * n_points) : 0);
        const std::size_t adj_flat = has_adj ? static_cast<std::size_t>(total) : 0;
        const std::size_t adj_lm = has_adj ? static_cast<std::size_t>(n_atoms * n_lm) : 0;
        f.bar_y = Kokkos::View<double*, Mem>("skk_dvh_bar_y", adj_flat);
        f.bar_y2 = Kokkos::View<double*, Mem>("skk_dvh_bar_y2", adj_flat);
        f.bar_v0 = Kokkos::View<double*, Mem>("skk_dvh_bar_v0", adj_lm);
        f.bar_q = Kokkos::View<double*, Mem>("skk_dvh_bar_q", adj_lm);
        if (do_forces) {
            f.owner = upload(*prob.owner, "skk_dvh_owner");
            f.atom_xyz = upload(h_atom_xyz, "skk_dvh_atom_xyz");
            f.upt = Kokkos::View<double*, Mem>(
                "skk_dvh_upt", prob.periodic ? static_cast<std::size_t>(3 * n_points) : 0);
            f.f_out =
                Kokkos::View<double*, Mem>("skk_dvh_f", static_cast<std::size_t>(3 * n_atoms));
            f.st_out = Kokkos::View<double*, Mem>("skk_dvh_st", 9);
        }
        f.n_img = n_img;
        f.l_hart = prob.l_hart;
        f.n_lm = n_lm;
        f.n_run = static_cast<int>(h_run.size() / 4);
        f.r_cut2 = prob.r_cut2;
        f.eta = prob.eta;
        f.v_bg = prob.v_bg;
        f.omega = prob.omega;
        for (int i = 0; i < 9; ++i) {
            f.cell[i] = prob.cell[static_cast<std::size_t>(i)];
            f.rec[i] = prob.rec_cell[static_cast<std::size_t>(i)];
        }
        Kokkos::fence();
        times[0] = lap(t);
        launch_points(f, n_points);
        Kokkos::fence();
        times[1] = lap(t);

        download(f.out, delta_vh);
        if (has_adj) {
            std::vector<double> by;
            std::vector<double> by2;
            std::vector<double> bv0;
            std::vector<double> bq;
            download(f.bar_y, by);
            download(f.bar_y2, by2);
            download(f.bar_v0, bv0);
            download(f.bar_q, bq);
            for (int ia = 0; ia < n_atoms; ++ia) {
                const auto iu = static_cast<std::size_t>(ia);
                auto& acc = (*adj)[iu];
                const auto off = static_cast<std::size_t>(h_sp[iu].off);
                for (std::size_t k = 0; k < acc.bar_y_flat.size(); ++k) {
                    acc.bar_y_flat[k] += by[off + k];
                    acc.bar_y2_flat[k] += by2[off + k];
                }
                for (int lm = 0; lm < n_lm; ++lm) {
                    const auto lmu = static_cast<std::size_t>(lm);
                    acc.bar_v_at_r0[lmu] += bv0[iu * static_cast<std::size_t>(n_lm) + lmu];
                    acc.bar_q_lm[lmu] += bq[iu * static_cast<std::size_t>(n_lm) + lmu];
                }
            }
        }
        if (do_forces) {
            std::vector<double> hf;
            std::vector<double> hs;
            download(f.f_out, hf);
            download(f.st_out, hs);
            forces->f.assign(static_cast<std::size_t>(n_atoms), {0.0, 0.0, 0.0});
            for (int ia = 0; ia < n_atoms; ++ia) {
                const auto iu = static_cast<std::size_t>(ia);
                for (std::size_t c = 0; c < 3; ++c) {
                    forces->f[iu][c] = hf[3 * iu + c];
                }
            }
            for (std::size_t k = 0; k < 9; ++k) {
                forces->raw_stress[k] = hs[k];
            }
        }
        times[3] = lap(t);

        const bool want_wg = prob.periodic && has_adj && n_g > 0 && (w_tot != nullptr || do_forces);
        if (want_wg) {
            // Blocks of points: fixed 256 for W_G; for the force moments, blocks never straddle
            // two owner atoms (w_atom is resolved by owner) and are sized to bound the partials.
            std::vector<std::int64_t> h_beg{0};
            std::vector<int> h_batom;
            std::int64_t blk = 256;
            if (do_forces) {
                const std::int64_t max_blocks =
                    std::max<std::int64_t>(1, 2000000 / std::max(1, n_g));
                blk = std::max<std::int64_t>(256, (n_points + max_blocks - 1) / max_blocks);
            }
            for (std::int64_t p = 0; p < n_points; ++p) {
                const bool owner_change = do_forces && p > h_beg.back() &&
                                          (*prob.owner)[static_cast<std::size_t>(p)] !=
                                              (*prob.owner)[static_cast<std::size_t>(h_beg.back())];
                if (p - h_beg.back() == blk || owner_change) {
                    if (do_forces) {
                        h_batom.push_back((*prob.owner)[static_cast<std::size_t>(h_beg.back())]);
                    }
                    h_beg.push_back(p);
                }
            }
            if (do_forces && n_points > 0) {
                h_batom.push_back((*prob.owner)[static_cast<std::size_t>(h_beg.back())]);
            }
            h_beg.push_back(n_points);
            const auto n_blk = static_cast<std::int64_t>(h_beg.size() - 1);
            const auto blk_beg = upload(h_beg, "skk_dvh_blk_beg");
            const auto g_m = upload(prob.g_m, "skk_dvh_g_m");
            // G in tiles so the partials stay within the scratch budget (T-9); per G the block
            // order of the reduction is unchanged, so results do not depend on the tiling.
            const int k_out = do_forces ? 8 : 2;
            const auto per_g =
                static_cast<std::size_t>(k_out) * sizeof(double) * static_cast<std::size_t>(n_blk);
            const int n_gt = static_cast<int>(
                std::clamp<std::size_t>(g_wg_scratch_bytes.load() / std::max<std::size_t>(per_g, 1),
                                        1, static_cast<std::size_t>(n_g)));
            Kokkos::View<double*, Mem> part(
                Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                   std::string(do_forces ? "skk_dvh_wf_part" : "skk_dvh_wg_part")),
                static_cast<std::size_t>(k_out) * static_cast<std::size_t>(n_blk) *
                    static_cast<std::size_t>(n_gt));
            Kokkos::View<double*, Mem> wg_tot;
            WgForceReduceFunctor fr;
            if (!do_forces) {
                wg_tot =
                    Kokkos::View<double*, Mem>("skk_dvh_wg", static_cast<std::size_t>(2 * n_g));
            } else {
                fr.blk_atom = upload(h_batom, "skk_dvh_blk_atom");
                fr.w_atom = Kokkos::View<double*, Mem>("skk_dvh_w_atom",
                                                       static_cast<std::size_t>(2 * n_g * n_atoms));
                fr.u_beta =
                    Kokkos::View<double*, Mem>("skk_dvh_u_beta", static_cast<std::size_t>(6 * n_g));
                fr.partial = part;
                fr.n_blk = n_blk;
                fr.n_atoms = n_atoms;
            }
            // T-7: W_G in groups of up to group_w consecutive m3 (1: one G per job).
            const int group_w = g_wg_group_width.load();
            std::vector<int> all_groups; // first G, count
            if (!do_forces && group_w > 1) {
                int first = 0;
                for (std::size_t q = 3; q < h_run.size(); q += 4) {
                    for (int left = h_run[q]; left > 0; left -= group_w) {
                        const int c = std::min(group_w, left);
                        all_groups.insert(all_groups.end(), {first, c});
                        first += c;
                    }
                }
            }
            for (int g0 = 0; g0 < n_g; g0 += n_gt) {
                const int cnt = std::min(n_gt, n_g - g0);
                const auto md =
                    Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>, Kokkos::IndexType<std::int64_t>>(
                        {0, 0}, {n_blk, static_cast<std::int64_t>(cnt)});
                if (!do_forces) {
                    if (group_w > 1) {
                        // Groups of consecutive m3 clipped to this tile (T-7).
                        std::vector<int> h_grp;
                        for (std::size_t q = 0; q < all_groups.size(); q += 2) {
                            const int lo = std::max(all_groups[q], g0);
                            const int hi = std::min(all_groups[q] + all_groups[q + 1], g0 + cnt);
                            if (lo < hi) {
                                h_grp.insert(h_grp.end(), {lo, hi - lo});
                            }
                        }
                        const auto mdg = Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>,
                                                               Kokkos::IndexType<std::int64_t>>(
                            {0, 0}, {n_blk, static_cast<std::int64_t>(h_grp.size() / 2)});
                        const auto grp = upload(h_grp, "skk_dvh_wg_groups");
                        const auto launch = [&](auto wc) {
                            WgPartialGroupedFunctor<decltype(wc)::value> wp;
                            wp.wfrac = f.wfrac;
                            wp.ap = f.ap;
                            wp.g_m = g_m;
                            wp.blk_beg = blk_beg;
                            wp.groups = grp;
                            wp.partial = part;
                            wp.g0 = g0;
                            wp.n_gt = cnt;
                            wp.m_off1 = prob.m_max[1];
                            wp.m_off2 = prob.m_max[2];
                            Kokkos::parallel_for("siesta_kokkos_wg_partial", mdg, wp);
                        };
                        if (group_w == 2) {
                            launch(std::integral_constant<int, 2>{});
                        } else if (group_w == 4) {
                            launch(std::integral_constant<int, 4>{});
                        } else {
                            launch(std::integral_constant<int, 6>{});
                        }
                    } else {
                        WgPartialFunctor<false> wp;
                        wp.wfrac = f.wfrac;
                        wp.ap = f.ap;
                        wp.g_m = g_m;
                        wp.blk_beg = blk_beg;
                        wp.partial = part;
                        wp.g0 = g0;
                        wp.n_gt = cnt;
                        wp.m_off1 = prob.m_max[1];
                        wp.m_off2 = prob.m_max[2];
                        Kokkos::parallel_for("siesta_kokkos_wg_partial", md, wp);
                    }
                    WgReduceFunctor wr;
                    wr.partial = part;
                    wr.w_tot = wg_tot;
                    wr.n_blk = n_blk;
                    wr.g0 = g0;
                    wr.n_gt = cnt;
                    Kokkos::parallel_for("siesta_kokkos_wg_reduce",
                                         Kokkos::RangePolicy<Exec>(0, cnt), wr);
                } else {
                    WgPartialFunctor<true> wp;
                    wp.wfrac = f.wfrac;
                    wp.ap = f.ap;
                    wp.upt = f.upt;
                    wp.g_m = g_m;
                    wp.blk_beg = blk_beg;
                    wp.partial = part;
                    wp.g0 = g0;
                    wp.n_gt = cnt;
                    wp.m_off1 = prob.m_max[1];
                    wp.m_off2 = prob.m_max[2];
                    Kokkos::parallel_for("siesta_kokkos_wf_partial", md, wp);
                    fr.g0 = g0;
                    fr.n_gt = cnt;
                    Kokkos::parallel_for("siesta_kokkos_wf_reduce",
                                         Kokkos::RangePolicy<Exec>(0, cnt), fr);
                }
            }
            Kokkos::fence();
            times[2] = lap(t);
            if (!do_forces) {
                download(wg_tot, *w_tot);
            } else {
                download(fr.w_atom, forces->w_atom);
                download(fr.u_beta, forces->u_beta);
            }
        }
        times[3] += lap(t);
    };

    // Compile-time l_hartree for the usual values (6: SCF default, 8: legacy) keeps the per-l
    // radial factors and harmonic normalisations in registers; other values use the runtime loop.
    auto dispatch = [&](auto lc) {
        constexpr int LC = decltype(lc)::value;
        if (do_forces) {
            if (prob.periodic) {
                DvhPointFunctor<LC, true, true, true> f;
                make(f);
            } else {
                DvhPointFunctor<LC, false, true, true> f;
                make(f);
            }
        } else if (prob.periodic) {
            if (has_adj) {
                DvhPointFunctor<LC, true, true, false> f;
                make(f);
            } else {
                DvhPointFunctor<LC, true, false, false> f;
                make(f);
            }
        } else {
            if (has_adj) {
                DvhPointFunctor<LC, false, true, false> f;
                make(f);
            } else {
                DvhPointFunctor<LC, false, false, false> f;
                make(f);
            }
        }
    };
    if (prob.l_hart == 6) {
        dispatch(std::integral_constant<int, 6>{});
    } else if (prob.l_hart == 8) {
        dispatch(std::integral_constant<int, 8>{});
    } else {
        dispatch(std::integral_constant<int, -1>{});
    }
    return times;
}

} // namespace siesta_kokkos::hartree::detail

namespace siesta_kokkos::hartree {

void set_device_wg_scratch_bytes(std::size_t bytes) noexcept {
    detail::g_wg_scratch_bytes.store(bytes > 0 ? bytes : kDefaultDeviceWgScratchBytes);
}

std::size_t device_wg_scratch_bytes() noexcept {
    return detail::g_wg_scratch_bytes.load();
}

void set_device_wg_group_width(int width) {
    if (width != 1 && width != 2 && width != 4 && width != 6) {
        throw std::invalid_argument("W_G group width must be 1, 2, 4 or 6.");
    }
    detail::g_wg_group_width.store(width);
}

int device_wg_group_width() noexcept {
    return detail::g_wg_group_width.load();
}

} // namespace siesta_kokkos::hartree
