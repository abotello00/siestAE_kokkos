/**
 * @file math_utils.cpp
 * @brief Implementation of uniform and logarithmic-grid cubic splines.
 */

#include "siesta_kokkos/core/math_utils.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace siesta_kokkos::core {

void UniformCubicSpline::build(const double* vals, int n, double r_max, double r_cut) {
    y.assign(vals, vals + n);
    y2.assign(static_cast<std::size_t>(n), 0.0);
    rcut = r_cut;
    if (n < 3 || r_max <= 0.0) {
        dr = 1.0;
        return;
    }
    dr = r_max / static_cast<double>(n - 1);
    std::vector<double> u(static_cast<std::size_t>(n), 0.0);
    for (int i = 1; i < n - 1; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        const double p = 0.5 * y2[idx - 1] + 2.0;
        y2[idx] = -0.5 / p;
        const double rhs = (y[idx + 1] - 2.0 * y[idx] + y[idx - 1]) / (dr * dr);
        u[idx] = (3.0 * rhs - 0.5 * u[idx - 1]) / p;
    }
    for (int k = n - 2; k >= 0; --k) {
        const auto idx = static_cast<std::size_t>(k);
        y2[idx] = y2[idx] * y2[idx + 1] + u[idx];
    }
}

double UniformCubicSpline::eval(double r, double* dfdr, double* d2fdr2) const {
    if (r >= rcut || y.size() < 2) {
        if (dfdr != nullptr) {
            *dfdr = 0.0;
        }
        if (d2fdr2 != nullptr) {
            *d2fdr2 = 0.0;
        }
        return 0.0;
    }
    const int n = static_cast<int>(y.size());
    const double pos = std::max(0.0, r) / dr;
    const int klo = static_cast<int>(pos);
    if (klo >= n - 1) {
        if (dfdr != nullptr) {
            *dfdr = 0.0;
        }
        if (d2fdr2 != nullptr) {
            *d2fdr2 = 0.0;
        }
        return 0.0;
    }
    const auto i0 = static_cast<std::size_t>(klo);
    const auto i1 = i0 + 1;
    const double b = pos - static_cast<double>(klo);
    const double a = 1.0 - b;
    const double dr2_6 = (dr * dr) / 6.0;
    const double val =
        a * y[i0] + b * y[i1] + ((a * a * a - a) * y2[i0] + (b * b * b - b) * y2[i1]) * dr2_6;
    if (dfdr != nullptr) {
        *dfdr = (y[i1] - y[i0]) / dr +
                (-(3.0 * a * a - 1.0) * y2[i0] + (3.0 * b * b - 1.0) * y2[i1]) * (dr / 6.0);
    }
    if (d2fdr2 != nullptr) {
        *d2fdr2 = a * y2[i0] + b * y2[i1];
    }
    return val;
}

void build_log_cubic_spline(RadialTable& table) {
    table.validate();
    const int n = table.n_pts;
    table.c1.assign(static_cast<std::size_t>(n), 0.0);
    table.c2.assign(static_cast<std::size_t>(n), 0.0);
    table.c3.assign(static_cast<std::size_t>(n), 0.0);
    if (n < 2) {
        return;
    }
    if (n == 2) {
        table.c1[0] = table.values[1] - table.values[0];
        return;
    }
    int i_cut = n - 1;
    bool clamp_right_zero = false;
    if (table.r_cut > table.r0) {
        const double t_cut = std::log(table.r_cut / table.r0) / table.h;
        const int idx_near = std::clamp(static_cast<int>(std::lround(t_cut)), 1, n - 1);
        const double r_near = table.r0 * std::exp(static_cast<double>(idx_near) * table.h);
        if (std::abs(r_near - table.r_cut) <= 1.0e-9 * table.r_cut &&
            table.values[static_cast<std::size_t>(idx_near)] == 0.0 && idx_near >= 2) {
            i_cut = idx_near;
            clamp_right_zero = true;
        }
    }
    const int m = i_cut;

    // Solve cubic spline second derivatives y2 in unit-spaced coordinate t on [0, m]
    std::vector<double> y2(static_cast<std::size_t>(n), 0.0);
    std::vector<double> u(static_cast<std::size_t>(n), 0.0);
    for (int i = 1; i < m; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        const double p = 0.5 * y2[idx - 1] + 2.0;
        y2[idx] = -0.5 / p;
        const double rhs = table.values[idx + 1] - 2.0 * table.values[idx] + table.values[idx - 1];
        u[idx] = (3.0 * rhs - 0.5 * u[idx - 1]) / p;
    }
    if (clamp_right_zero) {
        const auto mu = static_cast<std::size_t>(m);
        const double p_end = 0.5 * y2[mu - 1] + 1.0;
        y2[mu] = (3.0 * (table.values[mu - 1] - table.values[mu]) - 0.5 * u[mu - 1]) / p_end;
    }
    for (int k = m - 1; k >= 0; --k) {
        const auto idx = static_cast<std::size_t>(k);
        y2[idx] = y2[idx] * y2[idx + 1] + u[idx];
    }
    for (int i = 0; i < m; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        const double dy = table.values[idx + 1] - table.values[idx];
        table.c1[idx] = dy - (2.0 * y2[idx] + y2[idx + 1]) / 6.0;
        table.c2[idx] = 0.5 * y2[idx];
        table.c3[idx] = (y2[idx + 1] - y2[idx]) / 6.0;
    }
}

double eval_radial_table(const RadialTable& table, double r, double* dfdr, double* d2fdr2) {
    if (r >= table.r_cut || table.n_pts < 2 || table.values.empty()) {
        if (dfdr != nullptr) {
            *dfdr = 0.0;
        }
        if (d2fdr2 != nullptr) {
            *d2fdr2 = 0.0;
        }
        return 0.0;
    }
    if (r <= table.r0) {
        // Reduced R(r)/r^l approaches finite value smoothly at r -> 0
        if (dfdr != nullptr) {
            *dfdr = 0.0;
        }
        if (d2fdr2 != nullptr) {
            *d2fdr2 = 0.0;
        }
        return table.values[0];
    }
    const double t = std::log(r / table.r0) / table.h;
    const int i = std::clamp(static_cast<int>(t), 0, table.n_pts - 2);
    const auto idx = static_cast<std::size_t>(i);
    const double u = t - static_cast<double>(i);
    if (table.c1.size() != table.values.size()) {
        throw std::invalid_argument("RadialTable spline coefficients have not been built.");
    }
    const double val =
        table.values[idx] + u * (table.c1[idx] + u * (table.c2[idx] + u * table.c3[idx]));
    if (dfdr != nullptr || d2fdr2 != nullptr) {
        const double dfdt = table.c1[idx] + u * (2.0 * table.c2[idx] + 3.0 * u * table.c3[idx]);
        if (dfdr != nullptr) {
            *dfdr = dfdt / (table.h * r);
        }
        if (d2fdr2 != nullptr) {
            const double d2fdt2 = 2.0 * table.c2[idx] + 6.0 * u * table.c3[idx];
            *d2fdr2 = (d2fdt2 / (table.h * table.h) - dfdt / table.h) / (r * r);
        }
    }
    return val;
}

} // namespace siesta_kokkos::core
