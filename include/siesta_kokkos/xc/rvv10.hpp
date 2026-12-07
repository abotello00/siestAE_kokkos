/**
 * @file rvv10.hpp
 * @brief Auxiliary uniform-FFT-grid Sabatini rVV10 non-local correlation evaluator (D-004).
 *
 * @par Theory
 * Implements the revised Vydrov–van Voorhis functional (Sabatini, Gorni, de Gironcoli,
 * Phys. Rev. B 87, 041108(R) 2013):
 * \f[
 * E_c^{\mathrm{nl}} = \int n(\mathbf{r})\Big[\beta + \frac{1}{2}\int n(\mathbf{r}')
 * \Phi(\mathbf{r}, \mathbf{r}')\,d\mathbf{r}'\Big] d\mathbf{r}, \qquad
 * \beta = \frac{1}{32}\left(\frac{3}{b^2}\right)^{3/4},
 * \f]
 * using Roman-Perez–Soler cubic-spline factorization over the 20-point logarithmic \f$q\f$-mesh
 * matching Quantum ESPRESSO's \c xc_rVV10 parameters (\f$b=6.3, C=0.0093\f$).
 *
 * @par Algorithm
 * Computes \f$\nabla n(\mathbf{r})\f$ via 3D real-to-complex FFTs (\c FFTW3), saturates \f$q_0\f$,
 * projects \f$\theta_\alpha(\mathbf{r}) = (n/\kappa^{3/2}) p_\alpha(q_0)\f$, transforms to
 * reciprocal space, contracts with cubic-spline interpolated kernel tables
 * \f$\hat\phi_{\alpha\beta}(|\mathbf{G}|)\f$, and returns \f$E_c^{\mathrm{nl}}\f$ in Hartree.
 *
 * @par Invariants
 * - Matches Quantum ESPRESSO \c pw.x non-local energy on \c tests/fixtures/qe_rvv10/ to \f$\le
 * 10^{-10}\text{ Ry}\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c libgridxc nonlocal vdW path with \c jsiesta D-015 auxiliary-grid \c rVV10.
 */

#pragma once

#include <array>
#include <vector>

namespace siesta_kokkos::xc {

/**
 * @brief Auxiliary-grid FFT Sabatini \c rVV10 non-local correlation evaluator.
 *
 * @par Theory
 * Precomputes Roman-Perez–Soler cardinal spline coefficients and radial Fourier kernel tables
 * matching Quantum ESPRESSO's \c xc_rVV10 numerical discretization.
 *
 * @par Algorithm
 * Precomputes \f$(n_r+1, N_q, N_q)\f$ Hankel kernel tables on construction and evaluates
 * \f$E_c^{\mathrm{nl}}\f$ using \c FFTW3 3D r2c/c2r transforms.
 *
 * @par Invariants
 * - Thread-safe read-only kernel tables after construction.
 *
 * @par SIESTA/AE Mapping
 * C++20 equivalent of \c jax_siesta.xc.dispersion.RVV10Dispersion.
 */
class RVV10Evaluator {
public:
    /**
     * @brief Construct and precompute \c rVV10 kernel tables.
     *
     * @par Theory
     * Initializes \f$\beta = \frac{1}{32}(3/b^2)^{3/4}\f$, the 20-point \f$q\f$-mesh cardinal
     * second derivatives, and the Hankel-transformed kernel spline \f$\hat\phi_{\alpha\beta}(k)\f$.
     *
     * @par Algorithm
     * Evaluates \f$4\pi \int_0^{r_{\max}} R^2 \phi_{\alpha\beta}(R) \frac{\sin kR}{kR} dR\f$ by
     * trapezoidal quadrature on \f$n_r\f$ uniform intervals and solves tridiagonal spline
     * equations.
     *
     * @param b Short-range attenuation parameter (default 6.3).
     * @param c_param Gradient parameter \f$C\f$ (default 0.0093).
     * @param r_max Radial truncation radius in Bohr (default 100.0).
     * @param n_r Number of radial intervals (default 1024).
     *
     * @par Invariants
     * - \p b > 0, \p r_max > 0, \p n_r >= 16.
     *
     * @par SIESTA/AE Mapping
     * Matches \c jsiesta \c RVV10Dispersion.__init__.
     */
    explicit RVV10Evaluator(double b = 6.3, double c_param = 0.0093, double r_max = 100.0,
                            int n_r = 1024);

    /**
     * @brief Compute non-local \c rVV10 energy \f$E_c^{\mathrm{nl}}\f$ (including \f$\beta\int
     * n\f$) in Hartree.
     *
     * @par Theory
     * Evaluates \f$E_{\mathrm{nl}} = \frac{1}{2\Omega}\sum_{\mathbf{G},\alpha,\beta}
     * \tilde\theta_\alpha^*
     * \hat\phi_{\alpha\beta}(|\mathbf{G}|) \tilde\theta_\beta + \beta\int_\Omega n(\mathbf{r})
     * d\mathbf{r}\f$.
     *
     * @par Algorithm
     * Uses \c FFTW3 3D r2c/c2r for \f$\nabla n\f$ and \f$\tilde\theta_\alpha(\mathbf{G})\f$.
     *
     * @param rho Total (or smooth valence) electron density on a row-major \c (n1, n2, n3) grid
     * (e/Bohr^3).
     * @param n1 Grid dimension along \f$\mathbf{a}_1\f$.
     * @param n2 Grid dimension along \f$\mathbf{a}_2\f$.
     * @param n3 Grid dimension along \f$\mathbf{a}_3\f$.
     * @param cell Column-major \f$3\times 3\f$ lattice vectors in Bohr.
     * @return Non-local correlation energy in Hartree.
     *
     * @par Invariants
     * - \c rho.size() == \c n1 * n2 * n3 and \c abs(det(cell)) > 0.
     *
     * @par SIESTA/AE Mapping
     * Matches QE \c xc_rVV10 and \c jsiesta \c RVV10Dispersion.energy_from_density.
     */
    [[nodiscard]] double compute_energy(const std::vector<double>& rho, int n1, int n2, int n3,
                                        const std::array<double, 9>& cell) const;

private:
    double b_;
    double c_param_;
    double beta_;
    double dk_;
    double k_max_;
    int n_r_;
    int n_q_;
    std::vector<double> q_mesh_;
    std::vector<double> q_y2_;   // (n_q, n_q)
    std::vector<double> k_vals_; // (n_r + 1, n_q, n_q)
    std::vector<double> k_y2_;   // (n_r + 1, n_q, n_q)
};

} // namespace siesta_kokkos::xc
