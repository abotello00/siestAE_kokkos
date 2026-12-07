/**
 * @file rvv10.cpp
 * @brief Auxiliary uniform-FFT-grid Sabatini rVV10 implementation via FFTW3.
 */

#include "siesta_kokkos/xc/rvv10.hpp"
#include "siesta_kokkos/core/constants.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#if SIESTA_KOKKOS_HAS_FFTW3
#include <fftw3.h>
#endif

namespace siesta_kokkos::xc {

namespace {

constexpr int kMcut = 12;
constexpr double kRhoEps = 1.0e-12;

const double kDefaultQMesh[20] = {
    1.0e-4,
    3.0e-4,
    5.893850845618885e-4,
    1.008103720396345e-3,
    1.613958359589310e-3,
    2.490584839564653e-3,
    3.758997979748929e-3,
    5.594297198907115e-3,
    8.249838297569416e-3,
    1.209220822453922e-2,
    1.765183095571029e-2,
    2.569619042667097e-2,
    3.733577865542191e-2,
    5.417739477463518e-2,
    7.854595729872216e-2,
    0.113805449932145,
    0.164823306218807,
    0.238642339497217,
    0.345452975434964,
    0.5,
};

std::vector<double> solve_dense_linear(std::vector<double> A, std::vector<double> B, int n,
                                       int nrhs) {
    // Gaussian elimination with partial pivoting (n <= 2048 small/moderate setup)
    for (int i = 0; i < n; ++i) {
        int piv = i;
        double max_val = std::abs(A[static_cast<std::size_t>(i * n + i)]);
        for (int r = i + 1; r < n; ++r) {
            const double val = std::abs(A[static_cast<std::size_t>(r * n + i)]);
            if (val > max_val) {
                max_val = val;
                piv = r;
            }
        }
        if (piv != i) {
            for (int c = i; c < n; ++c) {
                std::swap(A[static_cast<std::size_t>(i * n + c)],
                          A[static_cast<std::size_t>(piv * n + c)]);
            }
            for (int c = 0; c < nrhs; ++c) {
                std::swap(B[static_cast<std::size_t>(i * nrhs + c)],
                          B[static_cast<std::size_t>(piv * nrhs + c)]);
            }
        }
        const double diag = A[static_cast<std::size_t>(i * n + i)];
        for (int r = i + 1; r < n; ++r) {
            const double fac = A[static_cast<std::size_t>(r * n + i)] / diag;
            if (fac == 0.0) {
                continue;
            }
            for (int c = i; c < n; ++c) {
                A[static_cast<std::size_t>(r * n + c)] -=
                    fac * A[static_cast<std::size_t>(i * n + c)];
            }
            for (int c = 0; c < nrhs; ++c) {
                B[static_cast<std::size_t>(r * nrhs + c)] -=
                    fac * B[static_cast<std::size_t>(i * nrhs + c)];
            }
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        const double diag = A[static_cast<std::size_t>(i * n + i)];
        for (int c = 0; c < nrhs; ++c) {
            double sum = B[static_cast<std::size_t>(i * nrhs + c)];
            for (int j = i + 1; j < n; ++j) {
                sum -= A[static_cast<std::size_t>(i * n + j)] *
                       B[static_cast<std::size_t>(j * nrhs + c)];
            }
            B[static_cast<std::size_t>(i * nrhs + c)] = sum / diag;
        }
    }
    return B;
}

std::vector<double> compute_cardinal_y2(const std::vector<double>& x) {
    const int n = static_cast<int>(x.size());
    std::vector<double> mat(static_cast<std::size_t>(n * n), 0.0);
    std::vector<double> rhs(static_cast<std::size_t>(n * n), 0.0);
    mat[0] = 1.0;
    mat[static_cast<std::size_t>(n * n - 1)] = 1.0;
    for (int i = 1; i < n - 1; ++i) {
        const double hm = x[static_cast<std::size_t>(i)] - x[static_cast<std::size_t>(i - 1)];
        const double hp = x[static_cast<std::size_t>(i + 1)] - x[static_cast<std::size_t>(i)];
        mat[static_cast<std::size_t>(i * n + (i - 1))] = hm / 6.0;
        mat[static_cast<std::size_t>(i * n + i)] = (hm + hp) / 3.0;
        mat[static_cast<std::size_t>(i * n + (i + 1))] = hp / 6.0;
        rhs[static_cast<std::size_t>(i * n + (i + 1))] += 1.0 / hp;
        rhs[static_cast<std::size_t>(i * n + i)] -= 1.0 / hp + 1.0 / hm;
        rhs[static_cast<std::size_t>(i * n + (i - 1))] += 1.0 / hm;
    }
    return solve_dense_linear(std::move(mat), std::move(rhs), n, n);
}

std::vector<double> compute_uniform_y2(const std::vector<double>& table, int n, int ncols,
                                       double dx) {
    std::vector<double> y2(static_cast<std::size_t>(n * ncols), 0.0);
    std::vector<double> c_prime(static_cast<std::size_t>(n), 0.0);
    // Tridiagonal Thomas solve: dx/6 y2[i-1] + 2dx/3 y2[i] + dx/6 y2[i+1] = rhs[i]
    for (int col = 0; col < ncols; ++col) {
        std::vector<double> d_rhs(static_cast<std::size_t>(n), 0.0);
        for (int i = 1; i < n - 1; ++i) {
            const double f_m = table[static_cast<std::size_t>((i - 1) * ncols + col)];
            const double f_0 = table[static_cast<std::size_t>(i * ncols + col)];
            const double f_p = table[static_cast<std::size_t>((i + 1) * ncols + col)];
            d_rhs[static_cast<std::size_t>(i)] = 6.0 * (f_p - 2.0 * f_0 + f_m) / (dx * dx);
        }
        std::vector<double> u(static_cast<std::size_t>(n), 0.0);
        for (int i = 1; i < n - 1; ++i) {
            const double p = 0.5 * c_prime[static_cast<std::size_t>(i - 1)] + 2.0;
            c_prime[static_cast<std::size_t>(i)] = -0.5 / p;
            u[static_cast<std::size_t>(i)] = (0.5 * d_rhs[static_cast<std::size_t>(i)] -
                                              0.5 * u[static_cast<std::size_t>(i - 1)]) /
                                             p;
        }
        y2[static_cast<std::size_t>((n - 1) * ncols + col)] = 0.0;
        for (int i = n - 2; i >= 1; --i) {
            y2[static_cast<std::size_t>(i * ncols + col)] =
                c_prime[static_cast<std::size_t>(i)] *
                    y2[static_cast<std::size_t>((i + 1) * ncols + col)] +
                u[static_cast<std::size_t>(i)];
        }
        y2[static_cast<std::size_t>(col)] = 0.0;
    }
    return y2;
}

} // namespace

RVV10Evaluator::RVV10Evaluator(double b, double c_param, double r_max, int n_r)
    : b_(b), c_param_(c_param), beta_((1.0 / 32.0) * std::pow(3.0 / (b * b), 0.75)),
      dk_(2.0 * core::kPi / r_max), k_max_((2.0 * core::kPi / r_max) * static_cast<double>(n_r)),
      n_r_(n_r), n_q_(20), q_mesh_(kDefaultQMesh, kDefaultQMesh + 20) {
    if (b_ <= 0.0 || r_max <= 0.0 || n_r_ < 16) {
        throw std::invalid_argument("RVV10Evaluator parameters must be positive (n_r >= 16).");
    }
    q_y2_ = compute_cardinal_y2(q_mesh_);

    const double dr = r_max / static_cast<double>(n_r_);
    const int n_k = n_r_ + 1;
    const int nq2 = n_q_ * n_q_;
    k_vals_.assign(static_cast<std::size_t>(n_k * nq2), 0.0);

    std::vector<double> r_pts(static_cast<std::size_t>(n_k));
    std::vector<double> w_r(static_cast<std::size_t>(n_k), dr);
    w_r[0] = 0.5 * dr;
    w_r[static_cast<std::size_t>(n_r_)] = 0.5 * dr;
    for (int i = 0; i < n_k; ++i) {
        r_pts[static_cast<std::size_t>(i)] = dr * static_cast<double>(i);
    }

    for (int a = 0; a < n_q_; ++a) {
        for (int b_idx = a; b_idx < n_q_; ++b_idx) {
            const double q1 = q_mesh_[static_cast<std::size_t>(a)];
            const double q2 = q_mesh_[static_cast<std::size_t>(b_idx)];
            std::vector<double> phi_r(static_cast<std::size_t>(n_k));
            for (int ir = 0; ir < n_k; ++ir) {
                const double r = r_pts[static_cast<std::size_t>(ir)];
                const double r2 = r * r;
                const double d1 = q1 * r2;
                const double d2 = q2 * r2;
                phi_r[static_cast<std::size_t>(ir)] =
                    -1.5 / ((d1 + 1.0) * (d2 + 1.0) * (d1 + d2 + 2.0));
            }
            for (int ik = 0; ik < n_k; ++ik) {
                const double k = dk_ * static_cast<double>(ik);
                double sum = 0.0;
                for (int ir = 0; ir < n_k; ++ir) {
                    const double r = r_pts[static_cast<std::size_t>(ir)];
                    const double kr = k * r;
                    const double sinc = (kr > 0.0) ? (std::sin(kr) / kr) : 1.0;
                    sum += 4.0 * core::kPi * sinc * w_r[static_cast<std::size_t>(ir)] * r * r *
                           phi_r[static_cast<std::size_t>(ir)];
                }
                k_vals_[static_cast<std::size_t>(ik * nq2 + a * n_q_ + b_idx)] = sum;
                k_vals_[static_cast<std::size_t>(ik * nq2 + b_idx * n_q_ + a)] = sum;
            }
        }
    }
    k_y2_ = compute_uniform_y2(k_vals_, n_k, nq2, dk_);
}

double RVV10Evaluator::compute_energy(const std::vector<double>& rho, int n1, int n2, int n3,
                                      const std::array<double, 9>& cell) const {
#if !SIESTA_KOKKOS_HAS_FFTW3
    (void)rho;
    (void)n1;
    (void)n2;
    (void)n3;
    (void)cell;
    throw std::runtime_error("RVV10Evaluator requires SIESTA_KOKKOS_HAS_FFTW3=1.");
#else
    if (n1 <= 0 || n2 <= 0 || n3 <= 0 ||
        rho.size() != static_cast<std::size_t>(n1) * static_cast<std::size_t>(n2) *
                          static_cast<std::size_t>(n3)) {
        throw std::invalid_argument("RVV10Evaluator grid shape does not match rho size.");
    }

    const double a00 = cell[0], a10 = cell[1], a20 = cell[2];
    const double a01 = cell[3], a11 = cell[4], a21 = cell[5];
    const double a02 = cell[6], a12 = cell[7], a22 = cell[8];
    const double det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) +
                       a02 * (a10 * a21 - a11 * a20);
    const double vol = std::abs(det);
    if (vol <= 1.0e-12) {
        throw std::invalid_argument("RVV10Evaluator cell volume must be positive.");
    }
    const std::size_t n_pts = rho.size();
    const double dvol = vol / static_cast<double>(n_pts);

    // Reciprocal vectors B = 2*pi * A^{-T}, columns b1, b2, b3
    const double scale = 2.0 * core::kPi / det;
    const double b1[3] = {scale * (a11 * a22 - a21 * a12), scale * (a21 * a02 - a01 * a22),
                          scale * (a01 * a12 - a11 * a02)};
    const double b2[3] = {scale * (a12 * a20 - a22 * a10), scale * (a22 * a00 - a02 * a20),
                          scale * (a02 * a10 - a12 * a00)};
    const double b3[3] = {scale * (a10 * a21 - a20 * a11), scale * (a20 * a01 - a00 * a21),
                          scale * (a00 * a11 - a10 * a01)};

    const int n3h = n3 / 2 + 1;
    const std::size_t n_kpts =
        static_cast<std::size_t>(n1) * static_cast<std::size_t>(n2) * static_cast<std::size_t>(n3h);

    // 1. FFT density to compute grad(rho)
    std::vector<double> real_buf(rho.begin(), rho.end());
    std::vector<std::complex<double>> rho_k(n_kpts);
    fftw_plan p_r2c = fftw_plan_dft_r2c_3d(
        n1, n2, n3, real_buf.data(), reinterpret_cast<fftw_complex*>(rho_k.data()), FFTW_ESTIMATE);
    fftw_execute(p_r2c);

    std::vector<std::complex<double>> work_k(n_kpts);
    std::vector<double> grad_x(n_pts, 0.0), grad_y(n_pts, 0.0), grad_z(n_pts, 0.0);
    fftw_plan p_c2r = fftw_plan_dft_c2r_3d(
        n1, n2, n3, reinterpret_cast<fftw_complex*>(work_k.data()), real_buf.data(), FFTW_ESTIMATE);

    const double inv_npts = 1.0 / static_cast<double>(n_pts);
    auto fill_grad_axis = [&](int axis, std::vector<double>& out_g) {
        for (int i1 = 0; i1 < n1; ++i1) {
            const int m1 = (i1 <= n1 / 2) ? i1 : (i1 - n1);
            for (int i2 = 0; i2 < n2; ++i2) {
                const int m2 = (i2 <= n2 / 2) ? i2 : (i2 - n2);
                for (int i3 = 0; i3 < n3h; ++i3) {
                    const double g_axis = m1 * b1[axis] + m2 * b2[axis] + i3 * b3[axis];
                    const std::size_t idx =
                        (static_cast<std::size_t>(i1) * static_cast<std::size_t>(n2) +
                         static_cast<std::size_t>(i2)) *
                            static_cast<std::size_t>(n3h) +
                        static_cast<std::size_t>(i3);
                    const double re = rho_k[idx].real();
                    const double im = rho_k[idx].imag();
                    // i * g * (re + i * im) = (-g * im) + i * (g * re)
                    work_k[idx] =
                        std::complex<double>(-g_axis * im * inv_npts, g_axis * re * inv_npts);
                }
            }
        }
        fftw_execute(p_c2r);
        std::copy(real_buf.begin(), real_buf.end(), out_g.begin());
    };
    fill_grad_axis(0, grad_x);
    fill_grad_axis(1, grad_y);
    fill_grad_axis(2, grad_z);

    // 2. Build theta_alpha(r) on the real-space grid
    const double q_min = q_mesh_.front();
    const double q_cut = q_mesh_.back();
    std::vector<double> theta_a(static_cast<std::size_t>(n_q_) * n_pts, 0.0);
    double rho_sum = 0.0;
    for (std::size_t p = 0; p < n_pts; ++p) {
        const double n_val = rho[p];
        rho_sum += n_val;
        if (n_val <= kRhoEps) {
            continue;
        }
        const double g2 = grad_x[p] * grad_x[p] + grad_y[p] * grad_y[p] + grad_z[p] * grad_z[p];
        const double wp2 = 4.0 * core::kPi * n_val;
        const double n_inv2 = 1.0 / (n_val * n_val);
        const double ratio_g = g2 * n_inv2;
        const double wg2 = c_param_ * ratio_g * ratio_g;
        const double omega0 = std::sqrt(wg2 + wp2 / 3.0);
        const double kappa = b_ * 1.5 * core::kPi * std::pow(n_val / (9.0 * core::kPi), 1.0 / 6.0);
        const double q = omega0 / kappa;
        const double r_qc = q / q_cut;
        double expo = 0.0;
        double rp = r_qc;
        for (int m = 1; m <= kMcut; ++m) {
            expo += rp / static_cast<double>(m);
            rp *= r_qc;
        }
        double q0 = q_cut * (1.0 - std::exp(-expo));
        if (q0 < q_min) {
            q0 = q_min;
        }
        const double theta = n_val / std::pow(kappa, 1.5);

        // Locate interval j in q_mesh_
        int j = 0;
        while (j + 1 < n_q_ - 1 && q_mesh_[static_cast<std::size_t>(j + 1)] <= q0) {
            ++j;
        }
        const double h =
            q_mesh_[static_cast<std::size_t>(j + 1)] - q_mesh_[static_cast<std::size_t>(j)];
        const double a = (q_mesh_[static_cast<std::size_t>(j + 1)] - q0) / h;
        const double bb = 1.0 - a;
        const double h2_6 = (h * h) / 6.0;
        const double ca = (a * a * a - a) * h2_6;
        const double cb = (bb * bb * bb - bb) * h2_6;
        for (int alpha = 0; alpha < n_q_; ++alpha) {
            double w = ca * q_y2_[static_cast<std::size_t>(j * n_q_ + alpha)] +
                       cb * q_y2_[static_cast<std::size_t>((j + 1) * n_q_ + alpha)];
            if (alpha == j) {
                w += a;
            }
            if (alpha == j + 1) {
                w += bb;
            }
            theta_a[static_cast<std::size_t>(alpha) * n_pts + p] = theta * w;
        }
    }

    // 3. r2c FFT of each theta_alpha(r) -> theta_k(alpha, k)
    std::vector<std::complex<double>> theta_k(static_cast<std::size_t>(n_q_) * n_kpts);
    for (int alpha = 0; alpha < n_q_; ++alpha) {
        std::copy(theta_a.begin() +
                      static_cast<std::ptrdiff_t>(alpha) * static_cast<std::ptrdiff_t>(n_pts),
                  theta_a.begin() +
                      static_cast<std::ptrdiff_t>(alpha + 1) * static_cast<std::ptrdiff_t>(n_pts),
                  real_buf.begin());
        fftw_execute(p_r2c);
        for (std::size_t k = 0; k < n_kpts; ++k) {
            theta_k[static_cast<std::size_t>(alpha) * n_kpts + k] = rho_k[k] * dvol;
        }
    }
    fftw_destroy_plan(p_r2c);
    fftw_destroy_plan(p_c2r);

    // 4. Contract E_nl = (0.5 / vol) * sum_G mult(G) Re(sum_{a,b} conj(theta_a) * phi_ab(|G|) *
    // theta_b)
    double e_nl = 0.0;
    const int nq2 = n_q_ * n_q_;
    const double dk2_6 = (dk_ * dk_) / 6.0;
    const int end_k = (n3 % 2 == 0) ? (n3 / 2) : (n3 / 2 + 1);

    for (int i1 = 0; i1 < n1; ++i1) {
        const int m1 = (i1 <= n1 / 2) ? i1 : (i1 - n1);
        for (int i2 = 0; i2 < n2; ++i2) {
            const int m2 = (i2 <= n2 / 2) ? i2 : (i2 - n2);
            for (int i3 = 0; i3 < n3h; ++i3) {
                const double gx = m1 * b1[0] + m2 * b2[0] + i3 * b3[0];
                const double gy = m1 * b1[1] + m2 * b2[1] + i3 * b3[1];
                const double gz = m1 * b1[2] + m2 * b2[2] + i3 * b3[2];
                const double gmod = std::sqrt(gx * gx + gy * gy + gz * gz);
                if (gmod > k_max_) {
                    continue;
                }
                const double mult = (n3 > 1 && i3 >= 1 && i3 < end_k) ? 2.0 : 1.0;
                const double u = gmod / dk_;
                const int ik = std::min(std::max(static_cast<int>(std::floor(u)), 0), n_r_ - 1);
                const double a = static_cast<double>(ik + 1) - u;
                const double bb = 1.0 - a;
                const double ca = (a * a * a - a) * dk2_6;
                const double cb = (bb * bb * bb - bb) * dk2_6;

                const std::size_t kidx =
                    (static_cast<std::size_t>(i1) * static_cast<std::size_t>(n2) +
                     static_cast<std::size_t>(i2)) *
                        static_cast<std::size_t>(n3h) +
                    static_cast<std::size_t>(i3);

                double k_sum = 0.0;
                for (int alpha = 0; alpha < n_q_; ++alpha) {
                    const auto ta = theta_k[static_cast<std::size_t>(alpha) * n_kpts + kidx];
                    std::complex<double> u_a(0.0, 0.0);
                    for (int beta_i = 0; beta_i < n_q_; ++beta_i) {
                        const std::size_t o0 =
                            static_cast<std::size_t>(ik * nq2 + alpha * n_q_ + beta_i);
                        const std::size_t o1 =
                            static_cast<std::size_t>((ik + 1) * nq2 + alpha * n_q_ + beta_i);
                        const double phi_ab =
                            a * k_vals_[o0] + bb * k_vals_[o1] + ca * k_y2_[o0] + cb * k_y2_[o1];
                        u_a += phi_ab * theta_k[static_cast<std::size_t>(beta_i) * n_kpts + kidx];
                    }
                    k_sum += std::real(std::conj(ta) * u_a);
                }
                e_nl += mult * k_sum;
            }
        }
    }
    e_nl *= (0.5 / vol);
    return e_nl + beta_ * dvol * rho_sum;
#endif
}

} // namespace siesta_kokkos::xc
