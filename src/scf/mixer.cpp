/**
 * @file mixer.cpp
 * @brief Tikhonov-Pulay, Johnson Broyden, and ADIIS SCF mixers with deterministic SVD.
 */

#include "siesta_kokkos/scf/mixer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>
#include <vector>

/// @cond
extern "C" {
void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n, double* a,
             const int* lda, double* s, double* u, const int* ldu, double* vt, const int* ldvt,
             double* work, const int* lwork, int* info);
}
/// @endcond

namespace siesta_kokkos::scf {

namespace {

constexpr double kBroydenW0 = 0.01;
constexpr double kAdiisErrHi = 0.1;
constexpr double kAdiisErrLo = 1.0e-4;
constexpr int kAdiisPgIters = 300;

void to_charge_spin(int n_ch, int n_edges, const double* in, double* out) {
    const auto ne = static_cast<std::size_t>(n_edges);
    if (n_ch == 1) {
        std::copy(in, in + ne, out);
        return;
    }
    const double* up = in;
    const double* dn = in + ne;
    double* q = out;
    double* m = out + ne;
    for (std::size_t i = 0; i < ne; ++i) {
        q[i] = up[i] + dn[i];
        m[i] = up[i] - dn[i];
    }
    for (int c = 2; c < n_ch; ++c) {
        const auto off = static_cast<std::size_t>(c) * ne;
        std::copy(in + off, in + off + ne, out + off);
    }
}

void from_charge_spin(int n_ch, int n_edges, const double* in, double* out) {
    const auto ne = static_cast<std::size_t>(n_edges);
    if (n_ch == 1) {
        std::copy(in, in + ne, out);
        return;
    }
    const double* q = in;
    const double* m = in + ne;
    double* up = out;
    double* dn = out + ne;
    for (std::size_t i = 0; i < ne; ++i) {
        up[i] = 0.5 * (q[i] + m[i]);
        dn[i] = 0.5 * (q[i] - m[i]);
    }
    for (int c = 2; c < n_ch; ++c) {
        const auto off = static_cast<std::size_t>(c) * ne;
        std::copy(in + off, in + off + ne, out + off);
    }
}

std::vector<double> project_simplex(const std::vector<double>& v) {
    const int n = static_cast<int>(v.size());
    std::vector<double> u = v;
    std::sort(u.begin(), u.end(), std::greater<double>());
    double css = 0.0;
    int rho = 1;
    for (int k = 0; k < n; ++k) {
        css += u[static_cast<std::size_t>(k)];
        const double threshold = (css - 1.0) / static_cast<double>(k + 1);
        if (u[static_cast<std::size_t>(k)] - threshold > 0.0) {
            rho = k + 1;
        }
    }
    double sum_rho = 0.0;
    for (int k = 0; k < rho; ++k) {
        sum_rho += u[static_cast<std::size_t>(k)];
    }
    const double theta = (sum_rho - 1.0) / static_cast<double>(rho);
    std::vector<double> out(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        out[static_cast<std::size_t>(i)] = std::max(0.0, v[static_cast<std::size_t>(i)] - theta);
    }
    return out;
}

/// Hu-Yang ADIIS weights (J. Chem. Phys. 132, 054109 (2010)): minimise over the simplex
/// E(D_n) + 2 sum_i c_i <D_i - D_n | F_n> + sum_ij c_i c_j <D_i - D_n | F_j - F_n>, with D_i the
/// output density matrices, F_i = H[D_i] the Fock (output Hamiltonian) matrices and <A|B> = Tr(A B)
/// in the sparse spin layout: for spinors (6 channels) the off-diagonal ud channels 2, 3 count
/// twice, as in the driver's energy traces (OPEN_ISSUES R-A6; before, the residuals H_out - H_in
/// stood in for F and the spinor weights were missing).
std::vector<double> solve_adiis_weights(const std::vector<std::vector<double>>& hist_d,
                                        const std::vector<std::vector<double>>& hist_fock,
                                        const std::vector<double>& hist_e, int n_ch, int n_edges) {
    const int m = static_cast<int>(hist_d.size());
    const auto mu = static_cast<std::size_t>(m);
    const std::size_t last = mu - 1;
    const auto& dn = hist_d[last];
    const auto& fn = hist_fock[last];
    const auto ne = static_cast<std::size_t>(n_edges);
    auto trace = [&](auto&& term) {
        double t = 0.0;
        for (int c = 0; c < n_ch; ++c) {
            const double wc = (n_ch == 6 && (c == 2 || c == 3)) ? 2.0 : 1.0;
            const std::size_t off = static_cast<std::size_t>(c) * ne;
            double tc = 0.0;
            for (std::size_t k = off; k < off + ne; ++k) {
                tc += term(k);
            }
            t += wc * tc;
        }
        return t;
    };

    std::vector<double> b(mu, 0.0);
    std::vector<double> a_sym(mu * mu, 0.0);
    for (std::size_t i = 0; i < mu; ++i) {
        b[i] = trace([&](std::size_t k) { return (hist_d[i][k] - dn[k]) * fn[k]; });
        for (std::size_t j = 0; j <= i; ++j) {
            const double dot_a = trace(
                [&](std::size_t k) { return (hist_d[i][k] - dn[k]) * (hist_fock[j][k] - fn[k]); });
            // Symmetrized: the transposed term <D_j - D_n | F_i - F_n>.
            const double dot_a2 = trace(
                [&](std::size_t k) { return (hist_d[j][k] - dn[k]) * (hist_fock[i][k] - fn[k]); });
            const double sym = 0.5 * (dot_a + dot_a2);
            a_sym[i * mu + j] = sym;
            a_sym[j * mu + i] = sym;
        }
    }

    double norm_f = 0.0;
    for (double val : a_sym) {
        norm_f += val * val;
    }
    norm_f = std::sqrt(norm_f);
    const double step_sz = 1.0 / std::max(2.0 * norm_f, 1.0e-30);
    const double en = hist_e[last];

    auto eval_model = [&](const std::vector<double>& c) {
        double val = en;
        for (std::size_t i = 0; i < mu; ++i) {
            val += 2.0 * b[i] * c[i];
            double ac = 0.0;
            for (std::size_t j = 0; j < mu; ++j) {
                ac += a_sym[i * mu + j] * c[j];
            }
            val += c[i] * ac;
        }
        return val;
    };

    std::vector<double> c0(mu, 0.0);
    c0[last] = 1.0;
    std::vector<double> c = c0;
    std::vector<double> grad_step(mu, 0.0);

    for (int iter = 0; iter < kAdiisPgIters; ++iter) {
        for (std::size_t i = 0; i < mu; ++i) {
            double ac = 0.0;
            for (std::size_t j = 0; j < mu; ++j) {
                ac += a_sym[i * mu + j] * c[j];
            }
            const double gi = 2.0 * b[i] + 2.0 * ac;
            grad_step[i] = c[i] - step_sz * gi;
        }
        c = project_simplex(grad_step);
    }

    return (eval_model(c) < eval_model(c0)) ? c : c0;
}

} // namespace

DeterministicSvdResult deterministic_svd_pinv(int m, const std::vector<double>& gram,
                                              double svd_tol) {
    if (m < 1 || gram.size() != static_cast<std::size_t>(m * m)) {
        throw std::invalid_argument("deterministic_svd_pinv expects m >= 1 and gram size m*m.");
    }
    DeterministicSvdResult res;
    const auto mu = static_cast<std::size_t>(m);

    if (m == 1) {
        const double a0 = gram[0];
        if (!std::isfinite(a0)) {
            res.info = -1;
            res.rank = 0;
            res.inv = {0.0};
            res.singular_values = {0.0};
            return res;
        }
        const double s0 = std::abs(a0);
        res.info = 0;
        res.singular_values = {s0};
        if (s0 <= svd_tol) {
            res.rank = 0;
            res.inv = {0.0};
        } else {
            res.rank = 1;
            res.inv = {1.0 / a0};
        }
        return res;
    }

    std::vector<double> a_copy = gram;
    for (double val : a_copy) {
        if (!std::isfinite(val)) {
            res.info = -1;
            res.rank = 0;
            res.inv.assign(mu * mu, 0.0);
            res.singular_values.assign(mu, 0.0);
            return res;
        }
    }

    res.singular_values.assign(mu, 0.0);
    std::vector<double> u(mu * mu, 0.0);
    std::vector<double> vt(mu * mu, 0.0);
    int info = 0;
    int lwork = -1;
    double wk_opt = 0.0;
    dgesvd_("A", "A", &m, &m, a_copy.data(), &m, res.singular_values.data(), u.data(), &m,
            vt.data(), &m, &wk_opt, &lwork, &info);
    if (info != 0) {
        res.info = info;
        res.rank = 0;
        res.inv.assign(mu * mu, 0.0);
        return res;
    }

    lwork = std::max(1, static_cast<int>(wk_opt) + 1);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dgesvd_("A", "A", &m, &m, a_copy.data(), &m, res.singular_values.data(), u.data(), &m,
            vt.data(), &m, work.data(), &lwork, &info);
    res.info = info;
    res.inv.assign(mu * mu, 0.0);
    if (info != 0) {
        return res;
    }

    const double s_max = res.singular_values.front();
    const double cutoff = svd_tol * std::max(s_max, 1.0);
    int rank = 0;
    for (int k = 0; k < m; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        const double sk = res.singular_values[ku];
        if (sk > cutoff && sk > 1.0e-15) {
            ++rank;
            const double inv_s = 1.0 / sk;
            for (int j = 0; j < m; ++j) {
                for (int i = 0; i < m; ++i) {
                    res.inv[static_cast<std::size_t>(i + j * m)] +=
                        vt[static_cast<std::size_t>(k + i * m)] * inv_s *
                        u[static_cast<std::size_t>(j + k * m)];
                }
            }
        }
    }
    res.rank = rank;
    return res;
}

KrylovSCFMixer::KrylovSCFMixer(core::MixerKind kind, int nspin, int n_edges,
                               core::SpinMixingMode spin_mode, int max_hist, double tikhonov_reg,
                               double svd_tol)
    : kind_(kind), nspin_((nspin == 4 || nspin == 8) ? 6 : nspin), n_edges_(n_edges),
      spin_mode_(spin_mode), max_hist_(max_hist), tikhonov_reg_(tikhonov_reg), svd_tol_(svd_tol) {
    if (nspin != 1 && nspin != 2 && nspin != 4 && nspin != 8) {
        throw std::invalid_argument("KrylovSCFMixer supports nspin in {1, 2, 4, 8}.");
    }
    if (n_edges_ <= 0 || max_hist_ <= 0) {
        throw std::invalid_argument("KrylovSCFMixer requires n_edges > 0 and max_hist > 0.");
    }
}

void KrylovSCFMixer::reset() {
    hist_x_.clear();
    hist_f_.clear();
    hist_d_.clear();
    hist_fock_.clear();
    hist_e_.clear();
}

void KrylovSCFMixer::quarantine_to_recent(int keep) {
    const int k = std::max(1, keep);
    while (static_cast<int>(hist_x_.size()) > k) {
        hist_x_.erase(hist_x_.begin());
        hist_f_.erase(hist_f_.begin());
        if (!hist_d_.empty()) {
            hist_d_.erase(hist_d_.begin());
        }
        if (!hist_fock_.empty()) {
            hist_fock_.erase(hist_fock_.begin());
        }
        if (!hist_e_.empty()) {
            hist_e_.erase(hist_e_.begin());
        }
    }
}

std::vector<double> KrylovSCFMixer::step(const std::vector<double>& x_in,
                                         const std::vector<double>& x_out, double w_cur,
                                         const std::vector<double>* d_out, double energy_ha) {
    const std::size_t tot = static_cast<std::size_t>(nspin_ * n_edges_);
    if (x_in.size() != tot || x_out.size() != tot) {
        throw std::invalid_argument("KrylovSCFMixer step vectors must equal nspin * n_edges.");
    }

    std::vector<double> res(tot);
    for (std::size_t i = 0; i < tot; ++i) {
        res[i] = x_out[i] - x_in[i];
    }

    if (static_cast<int>(hist_x_.size()) >= max_hist_) {
        hist_x_.erase(hist_x_.begin());
        hist_f_.erase(hist_f_.begin());
        if (!hist_d_.empty()) {
            hist_d_.erase(hist_d_.begin());
        }
        if (!hist_fock_.empty()) {
            hist_fock_.erase(hist_fock_.begin());
        }
        if (!hist_e_.empty()) {
            hist_e_.erase(hist_e_.begin());
        }
    }
    hist_x_.push_back(x_in);
    hist_f_.push_back(res);
    if (d_out != nullptr && d_out->size() == tot) {
        hist_d_.push_back(*d_out);
        hist_fock_.push_back(x_out);
        hist_e_.push_back(energy_ha);
    }

    const int m = static_cast<int>(hist_x_.size());
    const auto mu = static_cast<std::size_t>(m);
    const bool decouple = (nspin_ >= 2 && spin_mode_ == core::SpinMixingMode::Decoupled);
    std::array<double, 6> w_chan = {w_cur, w_cur, w_cur, w_cur, w_cur, w_cur};
    if (decouple) {
        // Spin channels mix faster, but never past a full step (w_cur > 0.625 overshot, R-A6).
        const double w_spin = std::min(1.0, 1.6 * w_cur);
        w_chan[1] = w_spin;
        w_chan[2] = w_spin;
        w_chan[3] = w_spin;
    }

    std::vector<std::vector<double>> hx_cs(mu, std::vector<double>(tot));
    std::vector<std::vector<double>> hf_cs(mu, std::vector<double>(tot));
    for (std::size_t i = 0; i < mu; ++i) {
        if (decouple) {
            to_charge_spin(nspin_, n_edges_, hist_x_[i].data(), hx_cs[i].data());
            to_charge_spin(nspin_, n_edges_, hist_f_[i].data(), hf_cs[i].data());
        } else {
            hx_cs[i] = hist_x_[i];
            hf_cs[i] = hist_f_[i];
        }
    }

    std::vector<double> next_cs(tot, 0.0);
    const auto ne = static_cast<std::size_t>(n_edges_);

    if (m <= 1) {
        for (int s = 0; s < nspin_; ++s) {
            const std::size_t off = static_cast<std::size_t>(s) * ne;
            const double ws = w_chan[static_cast<std::size_t>(s)];
            for (std::size_t e = 0; e < ne; ++e) {
                next_cs[off + e] = hx_cs[0][off + e] + ws * hf_cs[0][off + e];
            }
        }
    } else if (kind_ == core::MixerKind::Broyden) {
        const std::size_t last = mu - 1;
        const int km = m - 1;
        const auto kmu = static_cast<std::size_t>(km);
        std::vector<std::vector<double>> df(kmu, std::vector<double>(tot, 0.0));
        std::vector<std::vector<double>> dx(kmu, std::vector<double>(tot, 0.0));
        std::vector<double> df_norms(kmu, 0.0);
        std::vector<std::size_t> active;
        active.reserve(kmu);

        for (int i = 0; i < km; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            double n2 = 0.0;
            for (std::size_t k = 0; k < tot; ++k) {
                const double d_fk = hf_cs[iu + 1][k] - hf_cs[iu][k];
                df[iu][k] = d_fk;
                dx[iu][k] = hx_cs[iu + 1][k] - hx_cs[iu][k];
                n2 += d_fk * d_fk;
            }
            df_norms[iu] = std::sqrt(n2);
            if (df_norms[iu] > 1.0e-15) {
                active.push_back(iu);
            }
        }

        std::vector<double> gamma(kmu, 0.0);
        if (!active.empty()) {
            const int ka = static_cast<int>(active.size());
            const auto kau = active.size();
            std::vector<double> gram(kau * kau, 0.0);
            std::vector<double> rhs(kau, 0.0);
            for (std::size_t a = 0; a < kau; ++a) {
                const std::size_t ia = active[a];
                const double inv_na = 1.0 / df_norms[ia];
                double dot_r = 0.0;
                for (std::size_t k = 0; k < tot; ++k) {
                    dot_r += df[ia][k] * hf_cs[last][k];
                }
                rhs[a] = dot_r * inv_na;
                for (std::size_t b = 0; b <= a; ++b) {
                    const std::size_t ib = active[b];
                    double dot_g = 0.0;
                    for (std::size_t k = 0; k < tot; ++k) {
                        dot_g += df[ia][k] * df[ib][k];
                    }
                    const double val = dot_g * (inv_na / df_norms[ib]);
                    gram[a * kau + b] = val;
                    gram[b * kau + a] = val;
                }
                gram[a * kau + a] += kBroydenW0 * kBroydenW0;
            }

            const auto svd = deterministic_svd_pinv(ka, gram, svd_tol_);
            if (svd.rank > 0) {
                for (std::size_t a = 0; a < kau; ++a) {
                    double ya = 0.0;
                    for (std::size_t b = 0; b < kau; ++b) {
                        ya += svd.inv[a * kau + b] * rhs[b];
                    }
                    gamma[active[a]] = ya / df_norms[active[a]];
                }
            }
        }

        for (int s = 0; s < nspin_; ++s) {
            const std::size_t off = static_cast<std::size_t>(s) * ne;
            const double ws = w_chan[static_cast<std::size_t>(s)];
            for (std::size_t e = 0; e < ne; ++e) {
                double corr = 0.0;
                for (std::size_t i = 0; i < kmu; ++i) {
                    corr += gamma[i] * (dx[i][off + e] + ws * df[i][off + e]);
                }
                next_cs[off + e] = hx_cs[last][off + e] + ws * hf_cs[last][off + e] - corr;
            }
        }
    } else {
        // Compute equilibrated Tikhonov-Pulay coefficients
        std::vector<double> f_norms(mu, 0.0);
        double f_min = std::numeric_limits<double>::max();
        for (std::size_t i = 0; i < mu; ++i) {
            double n2 = 0.0;
            for (double v : hf_cs[i]) {
                n2 += v * v;
            }
            f_norms[i] = std::sqrt(n2);
            f_min = std::min(f_min, f_norms[i]);
        }

        std::vector<double> coeffs(mu, 0.0);
        if (f_min <= 1.0e-15) {
            coeffs.back() = 1.0;
        } else {
            const double n_last = f_norms.back();
            const double lambda_eff =
                std::min(tikhonov_reg_, tikhonov_reg_ * std::min(1.0, n_last * n_last) + 1.0e-10);
            std::vector<double> gram(mu * mu, 0.0);
            std::vector<double> rhs(mu, 0.0);
            for (std::size_t i = 0; i < mu; ++i) {
                const double s_i = f_min / f_norms[i];
                rhs[i] = s_i;
                for (std::size_t j = 0; j <= i; ++j) {
                    double dot_ij = 0.0;
                    for (std::size_t k = 0; k < tot; ++k) {
                        dot_ij += hf_cs[i][k] * hf_cs[j][k];
                    }
                    const double val = dot_ij / (f_norms[i] * f_norms[j]);
                    gram[i * mu + j] = val;
                    gram[j * mu + i] = val;
                }
                gram[i * mu + i] += lambda_eff;
            }

            const auto svd = deterministic_svd_pinv(m, gram, svd_tol_);
            double c_sum = 0.0;
            for (std::size_t i = 0; i < mu; ++i) {
                double y_i = 0.0;
                for (std::size_t j = 0; j < mu; ++j) {
                    y_i += svd.inv[i * mu + j] * rhs[j];
                }
                coeffs[i] = y_i * rhs[i];
                c_sum += coeffs[i];
            }
            if (svd.rank > 0 && std::abs(c_sum) > 1.0e-14) {
                for (double& c : coeffs) {
                    c /= c_sum;
                }
            } else {
                std::fill(coeffs.begin(), coeffs.end(), 0.0);
                coeffs.back() = 1.0;
            }
        }

        if (kind_ == core::MixerKind::AdiisToPulay && hist_d_.size() == mu &&
            hist_fock_.size() == mu && hist_e_.size() == mu) {
            const auto c_adiis =
                solve_adiis_weights(hist_d_, hist_fock_, hist_e_, nspin_, n_edges_);
            double res_max = 0.0;
            for (double v : res) {
                res_max = std::max(res_max, std::abs(v));
            }
            const double s_blend =
                std::clamp((kAdiisErrHi - res_max) / (kAdiisErrHi - kAdiisErrLo), 0.0, 1.0);
            for (std::size_t i = 0; i < mu; ++i) {
                coeffs[i] = (1.0 - s_blend) * c_adiis[i] + s_blend * coeffs[i];
            }
        }

        for (int s = 0; s < nspin_; ++s) {
            const std::size_t off = static_cast<std::size_t>(s) * ne;
            const double ws = w_chan[static_cast<std::size_t>(s)];
            for (std::size_t e = 0; e < ne; ++e) {
                double xb = 0.0;
                double fb = 0.0;
                for (std::size_t i = 0; i < mu; ++i) {
                    xb += coeffs[i] * hx_cs[i][off + e];
                    fb += coeffs[i] * hf_cs[i][off + e];
                }
                next_cs[off + e] = xb + ws * fb;
            }
        }
    }

    std::vector<double> x_next(tot);
    if (decouple) {
        from_charge_spin(nspin_, n_edges_, next_cs.data(), x_next.data());
    } else {
        x_next = std::move(next_cs);
    }
    return x_next;
}

} // namespace siesta_kokkos::scf
