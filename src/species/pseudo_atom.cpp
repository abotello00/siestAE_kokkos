/**
 * @file pseudo_atom.cpp
 * @brief Pseudo-atom with KB projectors and its PAO basis for SIESTA `.ion.nc` export (D-027).
 *
 * Two radial grids: the eigenproblems live on r_i = b (e^{a i} - 1), which starts at r = 0 so that
 * u(0) = 0 is exact (a pure logarithmic grid leaves y ~ r^{l+1/2} finite at its first point, which
 * distorts orbitals near the origin); densities, potentials and the operations shared with the
 * all-electron basis (taper, split norm, normalisation) use a fine pure logarithmic grid.
 */

#include "siesta_kokkos/species/pseudo_atom.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/math_utils.hpp"
#include "siesta_kokkos/species/radial_basis_tools.hpp"
#include "siesta_kokkos/species/radial_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/// @cond
extern "C" {
void dsyevr_(const char* jobz, const char* range, const char* uplo, const int* n, double* a,
             const int* lda, const double* vl, const double* vu, const int* il, const int* iu,
             const double* abstol, int* m, double* w, double* z, const int* ldz, int* isuppz,
             double* work, const int* lwork, int* iwork, const int* liwork, int* info);
void dgesv_(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,
            const int* ldb, int* info);
void dgbsv_(const int* n, const int* kl, const int* ku, const int* nrhs, double* ab,
            const int* ldab, int* ipiv, double* b, const int* ldb, int* info);
}
/// @endcond

namespace siesta_kokkos::species {

namespace {

/// Pure logarithmic grid r_i = r0 e^{i h} (Hartree, XC, taper, split norm, tables).
constexpr double kAuxR0 = 1.0e-6;
constexpr double kAuxH = 0.004;

struct LogGrid {
    double r0 = 0.0;
    double h = 0.0;
    std::vector<double> r;
};

LogGrid make_log_grid(double r_end) {
    LogGrid g;
    const double span = std::log(r_end / kAuxR0);
    const int n = static_cast<int>(std::ceil(span / kAuxH));
    g.r0 = kAuxR0;
    g.h = span / static_cast<double>(n);
    g.r.resize(static_cast<std::size_t>(n + 1));
    for (int i = 0; i <= n; ++i) {
        g.r[static_cast<std::size_t>(i)] = kAuxR0 * std::exp(g.h * static_cast<double>(i));
    }
    g.r.back() = r_end;
    return g;
}

/// Shifted exponential grid r_i = b (e^{a i} - 1), i = 0..N, r_0 = 0, wall at r_N; w = dr/di.
struct SolveGrid {
    double a = 0.0;
    double b = 0.0;
    std::vector<double> r;
    std::vector<double> w;
    /// Unknowns are the points 1..N-1.
    [[nodiscard]] std::size_t n_inner() const { return r.size() - 2; }
};

SolveGrid make_solve_grid(double b, double r_end, double a_target) {
    SolveGrid g;
    const double span = std::log(r_end / b + 1.0);
    const int n = std::max(24, static_cast<int>(std::ceil(span / a_target)));
    g.a = span / static_cast<double>(n);
    g.b = b;
    g.r.resize(static_cast<std::size_t>(n + 1));
    g.w.resize(static_cast<std::size_t>(n + 1));
    for (int i = 0; i <= n; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        g.r[iu] = b * (std::exp(g.a * static_cast<double>(i)) - 1.0);
        g.w[iu] = g.a * (g.r[iu] + b);
    }
    g.r.back() = r_end;
    return g;
}

/// 4-point Lagrange interpolation in a (fractional) index coordinate x of values v.
double lagrange4(const std::vector<double>& v, double x) {
    const auto n = static_cast<int>(v.size());
    int i0 = static_cast<int>(std::floor(x)) - 1;
    i0 = std::clamp(i0, 0, n - 4);
    double s = 0.0;
    for (int a = 0; a < 4; ++a) {
        double wgt = 1.0;
        for (int c = 0; c < 4; ++c) {
            if (c != a) {
                wgt *= (x - static_cast<double>(i0 + c)) / static_cast<double>(a - c);
            }
        }
        s += wgt * v[static_cast<std::size_t>(i0 + a)];
    }
    return s;
}

double interp_log(const LogGrid& g, const std::vector<double>& v, double r) {
    if (r <= g.r.front()) {
        return v.front();
    }
    if (r >= g.r.back()) {
        return v.back();
    }
    return lagrange4(v, std::log(r / g.r0) / g.h);
}

double interp_solve(const SolveGrid& g, const std::vector<double>& v, double r) {
    if (r >= g.r.back()) {
        return v.back();
    }
    return lagrange4(v, std::log(std::max(r, 0.0) / g.b + 1.0) / g.a);
}

/// Natural cubic spline of a SIESTA table (zero beyond its cutoff).
class TableSpline {
public:
    TableSpline() = default;
    explicit TableSpline(const UniformRadialTable& t) {
        if (!t.f.empty()) {
            if (t.delta <= 0.0 || t.f.size() < 4) {
                throw std::invalid_argument("UniformRadialTable needs delta > 0 and >= 4 points.");
            }
            const double r_max = t.delta * static_cast<double>(t.f.size() - 1);
            spline_.build(t.f.data(), static_cast<int>(t.f.size()), r_max, r_max * (1.0 + 1e-12));
            active_ = true;
        }
    }
    [[nodiscard]] double operator()(double r) const { return active_ ? spline_.eval(r) : 0.0; }

private:
    core::UniformCubicSpline spline_;
    bool active_ = false;
};

/// Projectors of one channel: (E_p in Ha, beta_p(r) = f_p r^{l+1} on the solve grid).
using ChannelProjectors = std::vector<std::pair<double, std::vector<double>>>;

ChannelProjectors channel_projectors(const std::vector<KbProjectorTable>& projs,
                                     const std::vector<TableSpline>& splines, int l,
                                     const SolveGrid& g) {
    ChannelProjectors out;
    for (std::size_t p = 0; p < projs.size(); ++p) {
        if (projs[p].l != l) {
            continue;
        }
        std::vector<double> beta(g.r.size(), 0.0);
        for (std::size_t i = 0; i < g.r.size(); ++i) {
            beta[i] = splines[p](g.r[i]) * std::pow(g.r[i], l + 1);
        }
        out.emplace_back(0.5 * projs[p].ekb_ry, std::move(beta));
    }
    return out;
}

/// Channel operator of A y = eps B y with u = w^{1/2} y on the solve grid (index step 1):
/// A = -d2/di2 + a^2/4 + w^2 (2V + l(l+1)/r^2) + sum_p 2E_p q_p q_p^T, q_p = w^{3/2} beta_p,
/// B = 2 w^2. Pentadiagonal part (5-point stencil) plus the rank-few projector terms. Ghosts:
/// y_{-1} = (-1)^{l+1} y_1 at the origin (u ~ r^{l+1}), y_{N+1} = -y_{N-1} at the wall.
struct ChannelOperator {
    std::vector<double> d0;
    std::vector<double> d1;
    std::vector<double> d2;
    std::vector<std::pair<double, std::vector<double>>> lowrank;
};

ChannelOperator channel_operator(const SolveGrid& g, int l, const std::vector<double>& v_ha,
                                 const ChannelProjectors& projs) {
    const std::size_t n = g.n_inner();
    const double c = 1.0 / 12.0;
    const double ll = static_cast<double>(l * (l + 1));
    ChannelOperator op;
    op.d0.resize(n);
    op.d1.assign(n, -16.0 * c);
    op.d2.assign(n, c);
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t i = k + 1;
        const double ri = g.r[i];
        const double wi = g.w[i];
        op.d0[k] = 30.0 * c + 0.25 * g.a * g.a + wi * wi * (2.0 * v_ha[i] + ll / (ri * ri));
    }
    op.d0[0] += c * ((l % 2 == 0) ? -1.0 : 1.0);
    op.d0[n - 1] -= c;
    for (const auto& [e_ha, beta] : projs) {
        std::vector<double> q(n);
        for (std::size_t k = 0; k < n; ++k) {
            q[k] = std::pow(g.w[k + 1], 1.5) * beta[k + 1];
        }
        op.lowrank.emplace_back(2.0 * e_ha, std::move(q));
    }
    return op;
}

std::vector<double> apply_operator(const ChannelOperator& op, const std::vector<double>& y) {
    const std::size_t n = op.d0.size();
    std::vector<double> out(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double s = op.d0[i] * y[i];
        if (i >= 1) {
            s += op.d1[i - 1] * y[i - 1];
        }
        if (i + 1 < n) {
            s += op.d1[i] * y[i + 1];
        }
        if (i >= 2) {
            s += op.d2[i - 2] * y[i - 2];
        }
        if (i + 2 < n) {
            s += op.d2[i] * y[i + 2];
        }
        out[i] = s;
    }
    for (const auto& [wt, q] : op.lowrank) {
        double dot = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            dot += q[i] * y[i];
        }
        for (std::size_t i = 0; i < n; ++i) {
            out[i] += wt * dot * q[i];
        }
    }
    return out;
}

/// B = 2 w^2 on the unknowns.
std::vector<double> b_diag(const SolveGrid& g) {
    std::vector<double> bd(g.n_inner());
    for (std::size_t k = 0; k < bd.size(); ++k) {
        bd[k] = 2.0 * g.w[k + 1] * g.w[k + 1];
    }
    return bd;
}

/// Solve (A - sigma B) x = rhs: banded LU (dgbsv) of the pentadiagonal part, projectors by
/// Woodbury. A - sigma B is well conditioned, unlike the standard form B^{-1/2} A B^{-1/2}.
std::vector<double> solve_shifted(const ChannelOperator& op, const std::vector<double>& bd,
                                  double sigma, const std::vector<double>& rhs_in) {
    const int n = static_cast<int>(op.d0.size());
    const auto nu = static_cast<std::size_t>(n);
    const int kl = 2;
    const int ku = 2;
    const int ldab = 2 * kl + ku + 1;
    std::vector<double> ab(static_cast<std::size_t>(ldab) * nu, 0.0);
    auto set = [&](std::size_t i, std::size_t j, double v) {
        ab[static_cast<std::size_t>(kl + ku) + i - j + j * static_cast<std::size_t>(ldab)] = v;
    };
    for (std::size_t i = 0; i < nu; ++i) {
        set(i, i, op.d0[i] - sigma * bd[i]);
        if (i + 1 < nu) {
            set(i, i + 1, op.d1[i]);
            set(i + 1, i, op.d1[i]);
        }
        if (i + 2 < nu) {
            set(i, i + 2, op.d2[i]);
            set(i + 2, i, op.d2[i]);
        }
    }
    std::vector<std::size_t> active;
    for (std::size_t p = 0; p < op.lowrank.size(); ++p) {
        if (op.lowrank[p].first != 0.0) {
            active.push_back(p);
        }
    }
    const int m = static_cast<int>(active.size());
    const int nrhs = 1 + m;
    std::vector<double> rhs(nu * static_cast<std::size_t>(nrhs));
    std::copy(rhs_in.begin(), rhs_in.end(), rhs.begin());
    for (int p = 0; p < m; ++p) {
        const auto& q = op.lowrank[active[static_cast<std::size_t>(p)]].second;
        std::copy(q.begin(), q.end(), rhs.begin() + static_cast<std::ptrdiff_t>(nu) * (p + 1));
    }
    std::vector<int> ipiv(nu);
    int info = 0;
    dgbsv_(&n, &kl, &ku, &nrhs, ab.data(), &ldab, ipiv.data(), rhs.data(), &n, &info);
    if (info != 0) {
        throw std::runtime_error("pseudo-atom: banded solve failed (info " + std::to_string(info) +
                                 ").");
    }
    std::vector<double> x(rhs.begin(), rhs.begin() + static_cast<std::ptrdiff_t>(nu));
    if (m == 0) {
        return x;
    }
    // Woodbury: x = P^-1 b - P^-1 Q (W^-1 + Q^T P^-1 Q)^-1 Q^T P^-1 b.
    std::vector<double> s(static_cast<std::size_t>(m * m), 0.0);
    std::vector<double> t(static_cast<std::size_t>(m), 0.0);
    for (int p = 0; p < m; ++p) {
        const auto& qa = op.lowrank[active[static_cast<std::size_t>(p)]].second;
        for (int c = 0; c < m; ++c) {
            const double* pc = rhs.data() + nu * static_cast<std::size_t>(c + 1);
            double dot = 0.0;
            for (std::size_t i = 0; i < nu; ++i) {
                dot += qa[i] * pc[i];
            }
            s[static_cast<std::size_t>(p + c * m)] = dot;
        }
        s[static_cast<std::size_t>(p + p * m)] +=
            1.0 / op.lowrank[active[static_cast<std::size_t>(p)]].first;
        double dot = 0.0;
        for (std::size_t i = 0; i < nu; ++i) {
            dot += qa[i] * x[i];
        }
        t[static_cast<std::size_t>(p)] = dot;
    }
    std::vector<int> ip(static_cast<std::size_t>(m));
    const int one = 1;
    dgesv_(&m, &one, s.data(), &m, ip.data(), t.data(), &m, &info);
    if (info != 0) {
        throw std::runtime_error("pseudo-atom: Woodbury solve failed.");
    }
    for (int c = 0; c < m; ++c) {
        const double* pc = rhs.data() + nu * static_cast<std::size_t>(c + 1);
        for (std::size_t i = 0; i < nu; ++i) {
            x[i] -= pc[i] * t[static_cast<std::size_t>(c)];
        }
    }
    return x;
}

/// R(r) on all solve-grid points from y on the unknowns (R(0) extrapolated for l = 0).
std::vector<double> radial_from_y(const SolveGrid& g, const std::vector<double>& y, int l) {
    std::vector<double> rad(g.r.size(), 0.0);
    for (std::size_t k = 0; k < y.size(); ++k) {
        const std::size_t i = k + 1;
        rad[i] = std::sqrt(g.w[i]) * y[k] / g.r[i];
    }
    if (l == 0) {
        // Quadratic in r through points 1..3.
        const double r1 = g.r[1];
        const double r2 = g.r[2];
        const double r3 = g.r[3];
        rad[0] = rad[1] * (r2 * r3) / ((r1 - r2) * (r1 - r3)) +
                 rad[2] * (r1 * r3) / ((r2 - r1) * (r2 - r3)) +
                 rad[3] * (r1 * r2) / ((r3 - r1) * (r3 - r2));
    }
    return rad;
}

/// Lowest k states of A y = eps B y: LAPACK dsyevr on B^{-1/2} A B^{-1/2} for the start (its
/// accuracy is limited by the norm of the scaled operator), then Rayleigh-quotient inverse
/// iteration on A - sigma B. Returns eigenvalues and R(r) on the solve grid (positive near the
/// origin).
std::vector<double> lowest_states(const SolveGrid& g, const ChannelOperator& op, int l, int k,
                                  std::vector<std::vector<double>>& rad) {
    const int n = static_cast<int>(g.n_inner());
    const auto nu = static_cast<std::size_t>(n);
    const auto bd = b_diag(g);
    std::vector<double> dinv(nu);
    for (std::size_t i = 0; i < nu; ++i) {
        dinv[i] = 1.0 / std::sqrt(bd[i]);
    }
    std::vector<double> a(nu * nu, 0.0);
    for (std::size_t i = 0; i < nu; ++i) {
        a[i + i * nu] = op.d0[i];
        if (i + 1 < nu) {
            a[i + (i + 1) * nu] = op.d1[i];
            a[(i + 1) + i * nu] = op.d1[i];
        }
        if (i + 2 < nu) {
            a[i + (i + 2) * nu] = op.d2[i];
            a[(i + 2) + i * nu] = op.d2[i];
        }
    }
    for (const auto& [wt, q] : op.lowrank) {
        for (std::size_t j = 0; j < nu; ++j) {
            for (std::size_t i = 0; i < nu; ++i) {
                a[i + j * nu] += wt * q[i] * q[j];
            }
        }
    }
    for (std::size_t j = 0; j < nu; ++j) {
        for (std::size_t i = 0; i < nu; ++i) {
            a[i + j * nu] *= dinv[i] * dinv[j];
        }
    }
    int m = 0;
    std::vector<double> ev(nu);
    std::vector<double> z(nu * static_cast<std::size_t>(k));
    std::vector<int> isuppz(2 * static_cast<std::size_t>(k));
    const double vl = 0.0;
    const double vu = 0.0;
    const int il = 1;
    const double abstol = 0.0;
    int info = 0;
    int lwork = -1;
    int liwork = -1;
    double wq = 0.0;
    int iwq = 0;
    dsyevr_("V", "I", "L", &n, a.data(), &n, &vl, &vu, &il, &k, &abstol, &m, ev.data(), z.data(),
            &n, isuppz.data(), &wq, &lwork, &iwq, &liwork, &info);
    lwork = static_cast<int>(wq) + 1;
    liwork = iwq;
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    dsyevr_("V", "I", "L", &n, a.data(), &n, &vl, &vu, &il, &k, &abstol, &m, ev.data(), z.data(),
            &n, isuppz.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0 || m < k) {
        throw std::runtime_error("pseudo-atom: dsyevr failed (info " + std::to_string(info) + ").");
    }
    std::vector<double> eps(static_cast<std::size_t>(k));
    rad.assign(static_cast<std::size_t>(k), {});
    for (int s = 0; s < k; ++s) {
        std::vector<double> y(nu);
        for (std::size_t i = 0; i < nu; ++i) {
            y[i] = z[i + static_cast<std::size_t>(s) * nu] * dinv[i];
        }
        double sigma = ev[static_cast<std::size_t>(s)];
        for (int it = 0; it < 8; ++it) {
            std::vector<double> by(nu);
            for (std::size_t i = 0; i < nu; ++i) {
                by[i] = bd[i] * y[i];
            }
            const auto x = solve_shifted(op, bd, sigma, by);
            double xbx = 0.0;
            double ybx = 0.0;
            for (std::size_t i = 0; i < nu; ++i) {
                xbx += bd[i] * x[i] * x[i];
                ybx += by[i] * x[i];
            }
            const double scale = (ybx < 0.0 ? -1.0 : 1.0) / std::sqrt(xbx);
            for (std::size_t i = 0; i < nu; ++i) {
                y[i] = x[i] * scale;
            }
            const auto ay = apply_operator(op, y);
            double yay = 0.0;
            for (std::size_t i = 0; i < nu; ++i) {
                yay += y[i] * ay[i];
            }
            const bool done = std::abs(yay - sigma) < 1e-13 * std::max(1.0, std::abs(sigma));
            sigma = yay; // y^T B y = 1
            if (done) {
                break;
            }
        }
        eps[static_cast<std::size_t>(s)] = sigma;
        double ref = 0.0;
        for (const double v : y) {
            if (std::abs(v) > 1e-8) {
                ref = v;
                break;
            }
        }
        if (ref < 0.0) {
            for (double& v : y) {
                v = -v;
            }
        }
        for (double& v : y) {
            v *= std::sqrt(2.0); // y^T B y = 1 with B = 2 w^2 means int u^2 dr = 1/2
        }
        rad[static_cast<std::size_t>(s)] = radial_from_y(g, y, l);
    }
    return eps;
}

/// Soft confinement V0 exp(-(rc - ri)/(r - ri)) / (rc - r) for ri < r < rc (Hartree).
double soft_confinement(double r, double rc, double ri, double v0) {
    if (v0 <= 0.0 || r <= ri || r >= rc) {
        return 0.0;
    }
    const double expo = -(rc - ri) / (r - ri);
    return expo > -500.0 ? v0 * std::exp(expo) / (rc - r) : 0.0;
}

/// R on a log grid from R on the solve grid (interpolating R/r^l, smooth at the origin).
std::vector<double> solve_to_log(const SolveGrid& gs, const std::vector<double>& rad_s, int l,
                                 const LogGrid& gl) {
    std::vector<double> red(rad_s.size(), 0.0);
    for (std::size_t i = 1; i < rad_s.size(); ++i) {
        red[i] = rad_s[i] / std::pow(gs.r[i], l);
    }
    // R/r^l at r = 0 from points 1..3 (quadratic in r).
    const double r1 = gs.r[1];
    const double r2 = gs.r[2];
    const double r3 = gs.r[3];
    red[0] = red[1] * (r2 * r3) / ((r1 - r2) * (r1 - r3)) +
             red[2] * (r1 * r3) / ((r2 - r1) * (r2 - r3)) +
             red[3] * (r1 * r2) / ((r3 - r1) * (r3 - r2));
    std::vector<double> out(gl.r.size(), 0.0);
    for (std::size_t i = 0; i < gl.r.size(); ++i) {
        const double r = gl.r[i];
        if (r < gs.r.back()) {
            out[i] = interp_solve(gs, red, r) * std::pow(r, l);
        }
    }
    return out;
}

/// Table f(r) = R(r)/r^l on n_table uniform points up to rc (last point 0).
UniformRadialTable tabulate(const LogGrid& g, const std::vector<double>& rad, int l, double rc,
                            int n_table) {
    std::vector<double> red(rad.size());
    for (std::size_t i = 0; i < rad.size(); ++i) {
        red[i] = rad[i] / std::pow(g.r[i], l);
    }
    UniformRadialTable t;
    t.cutoff = rc;
    t.delta = rc / static_cast<double>(n_table - 1);
    t.f.assign(static_cast<std::size_t>(n_table), 0.0);
    for (int i = 0; i + 1 < n_table; ++i) {
        t.f[static_cast<std::size_t>(i)] = interp_log(g, red, t.delta * static_cast<double>(i));
    }
    return t;
}

/// Radial function R(r) = f(r) r^l of a table on a log grid.
std::vector<double> untabulate(const UniformRadialTable& t, int l, const LogGrid& g) {
    const TableSpline s(t);
    std::vector<double> rad(g.r.size(), 0.0);
    for (std::size_t i = 0; i < g.r.size(); ++i) {
        rad[i] = s(g.r[i]) * std::pow(g.r[i], l);
    }
    return rad;
}

void normalise(const LogGrid& g, std::vector<double>& rad) {
    const double nrm = radial_l2_norm(g.r, g.h, rad);
    for (double& v : rad) {
        v /= nrm;
    }
}

/// One DIIS step on (input, residual) histories (weights r^3 h of the log grid).
std::vector<double> diis_step(const LogGrid& g, const std::vector<std::vector<double>>& hin,
                              const std::vector<std::vector<double>>& hres, double mix) {
    const auto m = static_cast<int>(hin.size());
    const std::size_t nf = g.r.size();
    std::vector<double> coef(static_cast<std::size_t>(m), 0.0);
    coef.back() = 1.0;
    if (m > 1) {
        const int dim = m + 1;
        std::vector<double> bmat(static_cast<std::size_t>(dim * dim), 0.0);
        std::vector<double> rhs(static_cast<std::size_t>(dim), 0.0);
        for (int a = 0; a < m; ++a) {
            for (int c = 0; c < m; ++c) {
                double dot = 0.0;
                for (std::size_t i = 0; i < nf; ++i) {
                    dot += g.r[i] * g.r[i] * g.r[i] * hres[static_cast<std::size_t>(a)][i] *
                           hres[static_cast<std::size_t>(c)][i];
                }
                bmat[static_cast<std::size_t>(a + c * dim)] = dot;
            }
            bmat[static_cast<std::size_t>(a + m * dim)] = 1.0;
            bmat[static_cast<std::size_t>(m + a * dim)] = 1.0;
        }
        rhs[static_cast<std::size_t>(m)] = 1.0;
        std::vector<int> ipiv(static_cast<std::size_t>(dim));
        const int one = 1;
        int info = 0;
        dgesv_(&dim, &one, bmat.data(), &dim, ipiv.data(), rhs.data(), &dim, &info);
        if (info == 0) {
            for (int a = 0; a < m; ++a) {
                coef[static_cast<std::size_t>(a)] = rhs[static_cast<std::size_t>(a)];
            }
        }
    }
    std::vector<double> v_new(nf, 0.0);
    for (int a = 0; a < m; ++a) {
        const double ca = coef[static_cast<std::size_t>(a)];
        for (std::size_t i = 0; i < nf; ++i) {
            v_new[i] += ca * (hin[static_cast<std::size_t>(a)][i] +
                              mix * hres[static_cast<std::size_t>(a)][i]);
        }
    }
    return v_new;
}

} // namespace

PseudoAtomResult generate_pseudo_basis(const PseudoAtomInput& input) {
    const PseudoAtomOptions& o = input.options;
    if (input.shells.empty()) {
        throw std::invalid_argument("pseudo-atom: no valence shells.");
    }
    if (o.grid_h <= 0.0 || o.r0 <= 0.0 || o.n_table < 8) {
        throw std::invalid_argument("pseudo-atom: invalid grid options.");
    }
    double pop_sum = 0.0;
    for (const auto& sh : input.shells) {
        if (sh.nzeta < 1 || sh.nzeta > 3 || sh.population < 0.0 || sh.l < 0) {
            throw std::invalid_argument("pseudo-atom: shell needs nzeta 1-3, l >= 0, pop >= 0.");
        }
        pop_sum += sh.population;
    }
    if (std::abs(pop_sum - input.z_valence) > 1e-6) {
        throw std::invalid_argument("pseudo-atom: shell populations must sum to z_valence.");
    }

    const TableSpline red_vloc(input.reduced_vlocal_ry);
    const TableSpline core_rho(input.core_density);
    std::vector<TableSpline> proj_splines;
    proj_splines.reserve(input.projectors.size());
    for (const auto& p : input.projectors) {
        proj_splines.emplace_back(p.table);
    }
    const double zv = input.z_valence;
    auto v_local_ha = [&](double r) { return r > 0.0 ? 0.5 * (red_vloc(r) - 2.0 * zv) / r : 0.0; };

    // Node index of each shell: shells of the same l with smaller n.
    std::vector<int> node_index(input.shells.size(), 0);
    for (std::size_t s = 0; s < input.shells.size(); ++s) {
        for (const auto& t : input.shells) {
            if (t.l == input.shells[s].l && t.n < input.shells[s].n) {
                ++node_index[s];
            }
        }
    }

    // ---- Free pseudo-atom, self-consistent (DIIS on the screening potential) ----
    const LogGrid ga = make_log_grid(o.r_max_free);
    const SolveGrid gs = make_solve_grid(o.r0, o.r_max_free, o.grid_h);
    const std::size_t na = ga.r.size();
    std::vector<double> v_loc_a(na);
    std::vector<double> rho_core_a(na, 0.0);
    for (std::size_t i = 0; i < na; ++i) {
        v_loc_a[i] = v_local_ha(ga.r[i]);
        rho_core_a[i] = core_rho(ga.r[i]);
    }
    std::map<int, ChannelProjectors> proj_free;
    std::map<int, int> states_per_l;
    for (std::size_t s = 0; s < input.shells.size(); ++s) {
        const int l = input.shells[s].l;
        states_per_l[l] = std::max(states_per_l[l], node_index[s] + 1);
        if (proj_free.find(l) == proj_free.end()) {
            proj_free[l] = channel_projectors(input.projectors, proj_splines, l, gs);
        }
    }
    std::vector<double> v_scr(na, 0.0);
    std::vector<std::vector<double>> hist_in;
    std::vector<std::vector<double>> hist_res;
    std::vector<double> eps_free(input.shells.size(), 0.0);
    PseudoAtomResult res;
    bool converged = false;
    for (int it = 1; it <= 200 && !converged; ++it) {
        std::vector<double> v_tot(gs.r.size(), 0.0);
        for (std::size_t i = 1; i < gs.r.size(); ++i) {
            v_tot[i] = v_local_ha(gs.r[i]) + interp_log(ga, v_scr, gs.r[i]);
        }
        std::vector<double> rho(na, 0.0);
        for (const auto& [l, k] : states_per_l) {
            std::vector<std::vector<double>> rad;
            const auto eps =
                lowest_states(gs, channel_operator(gs, l, v_tot, proj_free[l]), l, k, rad);
            for (std::size_t s = 0; s < input.shells.size(); ++s) {
                if (input.shells[s].l != l) {
                    continue;
                }
                const auto node = static_cast<std::size_t>(node_index[s]);
                eps_free[s] = eps[node];
                const auto rr = solve_to_log(gs, rad[node], l, ga);
                for (std::size_t i = 0; i < na; ++i) {
                    rho[i] += input.shells[s].population * rr[i] * rr[i] / (4.0 * core::kPi);
                }
            }
        }
        std::vector<double> rho_xc(na);
        for (std::size_t i = 0; i < na; ++i) {
            rho_xc[i] = rho[i] + rho_core_a[i];
        }
        const auto vh = radial_hartree_potential(ga.r, ga.h, rho);
        const auto vxc = radial_xc_potential(ga.r, ga.h, o.xc, rho_xc);
        std::vector<double> v_out(na);
        std::vector<double> resid(na);
        double max_dv = 0.0;
        for (std::size_t i = 0; i < na; ++i) {
            v_out[i] = vh[i] + vxc[i];
            resid[i] = v_out[i] - v_scr[i];
            max_dv = std::max(max_dv, std::min(1.0, ga.r[i]) * std::abs(resid[i]));
        }
        res.scf_iterations = it;
        if (max_dv < 1e-9) {
            converged = true;
            v_scr = v_out;
            break;
        }
        hist_in.push_back(v_scr);
        hist_res.push_back(resid);
        if (hist_in.size() > 6) {
            hist_in.erase(hist_in.begin());
            hist_res.erase(hist_res.begin());
        }
        v_scr = diis_step(ga, hist_in, hist_res, 0.3);
    }
    if (!converged) {
        throw std::runtime_error("pseudo-atom: free atom did not converge in 200 iterations.");
    }
    res.free_eigenvalues_ha = eps_free;

    // ---- Confined basis functions ----
    auto confined_potential = [&](const SolveGrid& g, double rc) {
        std::vector<double> v(g.r.size(), 0.0);
        const double ri = o.soft_ri_ratio * rc;
        for (std::size_t i = 1; i < g.r.size(); ++i) {
            const double r = g.r[i];
            v[i] = v_local_ha(r) + interp_log(ga, v_scr, r) +
                   (o.hard_confinement ? 0.0 : soft_confinement(r, rc, ri, o.soft_v0_ha));
        }
        return v;
    };
    auto confined_eigen = [&](int l, int node, double rc, std::vector<double>* rad_out,
                              SolveGrid* grid_out) {
        const SolveGrid g = make_solve_grid(o.r0, rc, o.grid_h);
        const auto projs = channel_projectors(input.projectors, proj_splines, l, g);
        std::vector<std::vector<double>> rad;
        const auto e = lowest_states(g, channel_operator(g, l, confined_potential(g, rc), projs), l,
                                     node + 1, rad);
        if (rad_out != nullptr) {
            *rad_out = rad[static_cast<std::size_t>(node)];
        }
        if (grid_out != nullptr) {
            *grid_out = g;
        }
        return e[static_cast<std::size_t>(node)];
    };

    const bool spectrum = o.spectrum_tier > 0 || !o.spectrum_per_l.empty();
    if (spectrum) {
        // Confined-spectrum basis (as the all-electron tiers): lowest N_l states in one sphere.
        std::map<int, int> n_val_l;
        int l_occ = 0;
        std::size_t outer = 0;
        for (std::size_t s = 0; s < input.shells.size(); ++s) {
            const auto& sh = input.shells[s];
            ++n_val_l[sh.l];
            l_occ = std::max(l_occ, sh.l);
            const auto& so = input.shells[outer];
            if (sh.n > so.n || (sh.n == so.n && sh.l > so.l)) {
                outer = s;
            }
        }
        std::vector<int> counts = o.spectrum_per_l;
        if (counts.empty()) {
            for (int l = 0; l <= std::min(4, o.spectrum_lmax); ++l) {
                const int nl =
                    l <= l_occ ? n_val_l[l] + o.spectrum_tier : o.spectrum_tier + 1 - (l - l_occ);
                if (nl <= 0) {
                    break;
                }
                counts.push_back(nl);
            }
        }
        for (const auto& [l, nl] : n_val_l) {
            if (static_cast<std::size_t>(l) >= counts.size() ||
                counts[static_cast<std::size_t>(l)] < nl) {
                throw std::invalid_argument("pseudo-atom: spectrum counts must cover the valence.");
            }
        }
        double rc_s = o.spectrum_rc_bohr;
        if (rc_s <= 0.0) {
            const auto& sh = input.shells[outer];
            double lo = 2.5;
            double hi = 14.0;
            const double target = eps_free[outer] + o.spectrum_shift_ha;
            for (int b = 0; b < 30; ++b) {
                const double mid = 0.5 * (lo + hi);
                const double e_mid = confined_eigen(sh.l, node_index[outer], mid, nullptr, nullptr);
                (e_mid > target ? lo : hi) = mid;
            }
            rc_s = 0.5 * (lo + hi);
        }
        rc_s = std::clamp(rc_s, 2.5, 14.0);
        res.rc_bohr.push_back(rc_s);
        const SolveGrid g = make_solve_grid(o.r0, rc_s, o.grid_h);
        const LogGrid gl = make_log_grid(rc_s);
        for (std::size_t lu = 0; lu < counts.size(); ++lu) {
            const int l = static_cast<int>(lu);
            const int nl = counts[lu];
            if (nl <= 0) {
                continue;
            }
            const auto projs = channel_projectors(input.projectors, proj_splines, l, g);
            std::vector<std::vector<double>> rad;
            const auto eps = lowest_states(
                g, channel_operator(g, l, confined_potential(g, rc_s), projs), l, nl, rad);
            // Label: the valence shell's n for occupied channels, l + 1 for empty ones.
            int n_lowest = 0;
            for (const auto& sh : input.shells) {
                if (sh.l == l) {
                    n_lowest = (n_lowest == 0) ? sh.n : std::min(n_lowest, sh.n);
                }
            }
            if (n_lowest == 0) {
                n_lowest = l + 1;
            }
            for (int k = 0; k < nl; ++k) {
                auto radk = solve_to_log(g, rad[static_cast<std::size_t>(k)], l, gl);
                if (!o.hard_confinement) {
                    apply_smooth_cutoff_taper(gl.r, gl.h, rc_s, o.taper_onset, radk);
                } else {
                    normalise(gl, radk);
                }
                PseudoBasisOrbital orb;
                orb.n = n_lowest + k;
                orb.l = l;
                orb.zeta = k + 1;
                orb.eigenvalue_ha = eps[static_cast<std::size_t>(k)];
                for (std::size_t s = 0; s < input.shells.size(); ++s) {
                    if (input.shells[s].l == l && node_index[s] == k) {
                        orb.population = input.shells[s].population;
                    }
                }
                orb.table = tabulate(gl, radk, l, rc_s, o.n_table);
                res.orbitals.push_back(orb);
            }
        }
    }
    std::vector<PseudoBasisOrbital> pol_orbitals;
    for (std::size_t s = 0; s < input.shells.size() && !spectrum; ++s) {
        const auto& sh = input.shells[s];
        double rc = sh.rc_bohr;
        if (rc <= 0.0) {
            // Energy shift, as the all-electron basis: bisection on the confined eigenvalue.
            double lo = 2.5;
            double hi = 14.0;
            const double target = eps_free[s] + o.energy_shift_ha;
            for (int b = 0; b < 30; ++b) {
                const double mid = 0.5 * (lo + hi);
                const double e_mid = confined_eigen(sh.l, node_index[s], mid, nullptr, nullptr);
                (e_mid > target ? lo : hi) = mid;
            }
            rc = 0.5 * (lo + hi);
        }
        res.rc_bohr.push_back(rc);
        std::vector<double> rad_s;
        SolveGrid gsc;
        const double eps1 = confined_eigen(sh.l, node_index[s], rc, &rad_s, &gsc);
        const LogGrid gl = make_log_grid(rc);
        auto rad1 = solve_to_log(gsc, rad_s, sh.l, gl);
        if (!o.hard_confinement) {
            apply_smooth_cutoff_taper(gl.r, gl.h, rc, o.taper_onset, rad1);
        } else {
            normalise(gl, rad1);
        }
        PseudoBasisOrbital first;
        first.n = sh.n;
        first.l = sh.l;
        first.zeta = 1;
        first.population = sh.population;
        first.eigenvalue_ha = eps1;
        first.table = tabulate(gl, rad1, sh.l, rc, o.n_table);
        res.orbitals.push_back(first);
        for (int z = 2; z <= sh.nzeta; ++z) {
            double rc_z = rc;
            const auto radz = split_parabola_zeta(gl.r, gl.h, rad1, sh.l,
                                                  z == 2 ? o.split_norm_2z : o.split_norm_3z, rc_z);
            PseudoBasisOrbital zo;
            zo.n = sh.n;
            zo.l = sh.l;
            zo.zeta = z;
            zo.table = tabulate(gl, radz, sh.l, rc_z, o.n_table);
            res.orbitals.push_back(zo);
        }
        if (sh.polarize) {
            // (H_{l+1} + V_c - eps) u_p = -r u  <=>  (A - eps B) y_p = -2 w^2 r y, u = w^{1/2} y.
            const int lp = sh.l + 1;
            const auto projs = channel_projectors(input.projectors, proj_splines, lp, gsc);
            const auto op = channel_operator(gsc, lp, confined_potential(gsc, rc), projs);
            const std::size_t nu = gsc.n_inner();
            std::vector<double> red1(gl.r.size());
            for (std::size_t i = 0; i < gl.r.size(); ++i) {
                red1[i] = rad1[i] / std::pow(gl.r[i], sh.l);
            }
            std::vector<double> rhs(nu);
            for (std::size_t k = 0; k < nu; ++k) {
                const double r = gsc.r[k + 1];
                const double wv = gsc.w[k + 1];
                const double u1 = r * interp_log(gl, red1, r) * std::pow(r, sh.l);
                rhs[k] = -2.0 * wv * std::sqrt(wv) * r * u1; // -2 w^2 r y1, y1 = u1 / w^{1/2}
                if (o.siesta_pol_b > 0.0) {
                    rhs[k] *= std::pow(r + o.siesta_pol_b, -1.5);
                }
            }
            auto yp = solve_shifted(op, b_diag(gsc), eps1, rhs);
            double ref = 0.0;
            for (const double v : yp) {
                if (std::abs(v) > 1e-12) {
                    ref = v;
                    break;
                }
            }
            if (ref < 0.0) { // positive near the origin, as the other orbitals (SIESTA convention)
                for (double& v : yp) {
                    v = -v;
                }
            }
            auto radp = solve_to_log(gsc, radial_from_y(gsc, yp, lp), lp, gl);
            if (!o.hard_confinement) {
                apply_smooth_cutoff_taper(gl.r, gl.h, rc, o.taper_onset, radp);
            } else {
                normalise(gl, radp);
            }
            PseudoBasisOrbital po;
            po.n = sh.n;
            po.l = lp;
            po.zeta = 1;
            po.polarization = true;
            po.table = tabulate(gl, radp, lp, rc, o.n_table);
            pol_orbitals.push_back(po);
        }
    }
    res.orbitals.insert(res.orbitals.end(), pol_orbitals.begin(), pol_orbitals.end());

    // ---- Neutral-atom potential: V_loc + V_H[first-zeta density scaled to Z_val] ----
    std::vector<double> rho_pao(na, 0.0);
    double r_occ = 0.0;
    for (const auto& orb : res.orbitals) {
        // Populations sit on the first zetas, or on the occupied states of a confined spectrum (Fe
        // 3s and 4s).
        if (orb.polarization || orb.population <= 0.0) {
            continue;
        }
        r_occ = std::max(r_occ, orb.table.cutoff);
        const auto rad = untabulate(orb.table, orb.l, ga);
        for (std::size_t i = 0; i < na; ++i) {
            rho_pao[i] += orb.population * rad[i] * rad[i] / (4.0 * core::kPi);
        }
    }
    const std::vector<double> ones(na, 1.0);
    res.basis_charge = 4.0 * core::kPi * radial_inner_product(ga.r, ga.h, rho_pao, ones);
    if (std::abs(res.basis_charge - zv) > 1e-4) {
        for (double& v : rho_pao) {
            v *= zv / res.basis_charge;
        }
    }
    const auto vh_pao = radial_hartree_potential(ga.r, ga.h, rho_pao);
    std::vector<double> vna(na);
    std::size_t n_vna = 0;
    for (std::size_t i = 0; i < na; ++i) {
        vna[i] = 2.0 * (v_loc_a[i] + vh_pao[i]); // Rydberg
    }
    for (std::size_t i = na; i-- > 0;) {
        if (std::abs(vna[i]) > 1e-5) {
            n_vna = std::min(i + 1, na - 1);
            break;
        }
    }
    const double r_vna = std::max(ga.r[n_vna], r_occ);
    res.vna_ry.cutoff = r_vna;
    res.vna_ry.delta = r_vna / static_cast<double>(o.n_table - 1);
    res.vna_ry.f.assign(static_cast<std::size_t>(o.n_table), 0.0);
    for (int i = 0; i + 1 < o.n_table; ++i) {
        res.vna_ry.f[static_cast<std::size_t>(i)] =
            interp_log(ga, vna, res.vna_ry.delta * static_cast<double>(i));
    }
    return res;
}

} // namespace siesta_kokkos::species
