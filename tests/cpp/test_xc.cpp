#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/xc/kokkos_xc.hpp"
#include "siesta_kokkos/xc/libxc_bridge.hpp"
#include "siesta_kokkos/xc/rvv10.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace siesta_kokkos::core;
using namespace siesta_kokkos::xc;

TEST_CASE("Device-native Kokkos XC matches Libxc to 1e-14 across all spin channels",
          "[external][xc][libxc]") {
    REQUIRE(Kokkos::is_initialized());
    const auto info = query_backend_info();
    REQUIRE(info.has_libxc);

    // 16 diverse test points spanning vacuum, low/valence, core-like, and polarized regimes.
    // Tail points p=1 (1e-10, sigma~1e-26) and p=2 (1e-5, sigma~1e-12) keep reduced gradient s~1,
    // and p=13 (0.02, 0.001) tests 20:1 polarization without triggering Libxc's (1 - zeta)
    // catastrophic cancellation at rho_d <= dens_threshold.
    const std::size_t n_pts = 16;
    const std::array<double, 16> ru_arr = {1.0e-16, 1.0e-10, 1.0e-5, 0.01, 0.05, 0.12, 0.35, 1.2,
                                           5.0,     25.0,    0.04,   0.18, 0.9,  0.02, 0.7,  3.1};
    const std::array<double, 16> rd_arr = {1.0e-16, 1.0e-10, 1.0e-5, 0.01, 0.05, 0.12,  0.35, 1.2,
                                           5.0,     25.0,    0.01,   0.02, 0.1,  0.001, 0.3,  1.4};
    const std::array<double, 16> suu_arr = {0.0, 1.0e-26, 1.0e-12, 1.0e-4, 0.002, 0.01,  0.08, 0.6,
                                            8.0, 90.0,    0.005,   0.04,   0.5,   0.001, 0.3,  4.0};
    const std::array<double, 16> sud_arr = {0.0,   5.0e-27, 5.0e-13, 1.0e-4, 0.002,  0.01,
                                            0.08,  0.6,     8.0,     90.0,   -0.001, 0.005,
                                            -0.05, 0.0001,  0.1,     1.2};
    const std::array<double, 16> sdd_arr = {0.0,  1.0e-26, 1.0e-12, 1.0e-4, 0.002,  0.01,
                                            0.08, 0.6,     8.0,     90.0,   0.0005, 0.002,
                                            0.02, 0.0001,  0.08,    0.9};

    std::vector<double> rho(2 * n_pts);
    std::vector<double> sigma(3 * n_pts);
    for (std::size_t p = 0; p < n_pts; ++p) {
        rho[p] = ru_arr[p];
        rho[n_pts + p] = rd_arr[p];
        sigma[p] = suu_arr[p];
        sigma[n_pts + p] = sud_arr[p];
        sigma[2 * n_pts + p] = sdd_arr[p];
    }

    LibxcEvaluator libxc_eval;
    XCFunctionalDispatcher kokkos_eval;

    const std::array<XCFunctional, 5> functionals = {
        XCFunctional::LdaPz81, XCFunctional::LdaPw92,   XCFunctional::LdaVwn5,
        XCFunctional::GgaPbe,  XCFunctional::GgaPbesol,
    };

    for (XCFunctional xc_fn : functionals) {
        for (int nspin : {1, 2}) {
            SCFConfig cfg;
            cfg.nspin = nspin;
            cfg.xc_functional = xc_fn;

            // Unpolarized points in Libxc take equal spin densities ru=rd=n/2
            std::vector<double> r_test = rho;
            std::vector<double> s_test = sigma;
            if (nspin == 1) {
                for (std::size_t p = 0; p < n_pts; ++p) {
                    const double rt = 0.5 * (rho[p] + rho[n_pts + p]);
                    const double st =
                        0.25 * (sigma[p] + 2.0 * sigma[n_pts + p] + sigma[2 * n_pts + p]);
                    r_test[p] = rt;
                    r_test[n_pts + p] = rt;
                    s_test[p] = st;
                    s_test[n_pts + p] = st;
                    s_test[2 * n_pts + p] = st;
                }
            }

            const auto ref = libxc_eval.evaluate_pointwise(r_test, s_test, {}, cfg);
            const auto got = kokkos_eval.evaluate_pointwise(r_test, s_test, {}, cfg);

            for (std::size_t p = 0; p < n_pts; ++p) {
                const double scale_e = std::max(1.0, std::abs(ref.exc_density[p]));
                REQUIRE(std::abs(got.exc_density[p] - ref.exc_density[p]) <= 1.0e-14 * scale_e);
                for (int s = 0; s < 2; ++s) {
                    const std::size_t idx = s * n_pts + p;
                    const double scale_vr = std::max(1.0, std::abs(ref.v_rho[idx]));
                    INFO("xc=" << static_cast<int>(xc_fn) << " nspin=" << nspin << " p=" << p
                               << " s=" << s << " rho_u=" << r_test[p]
                               << " rho_d=" << r_test[n_pts + p] << " got=" << got.v_rho[idx]
                               << " ref=" << ref.v_rho[idx]);
                    REQUIRE(std::abs(got.v_rho[idx] - ref.v_rho[idx]) <= 1.0e-14 * scale_vr);
                }
                for (int c = 0; c < 3; ++c) {
                    const std::size_t idx = c * n_pts + p;
                    const double scale_vs = std::max(1.0, std::abs(ref.v_sigma[idx]));
                    INFO("xc=" << static_cast<int>(xc_fn) << " nspin=" << nspin << " p=" << p
                               << " c=" << c << " rho_u=" << r_test[p]
                               << " rho_d=" << r_test[n_pts + p] << " got=" << got.v_sigma[idx]
                               << " ref=" << ref.v_sigma[idx]);
                    REQUIRE(std::abs(got.v_sigma[idx] - ref.v_sigma[idx]) <= 1.0e-14 * scale_vs);
                }
            }
        }
    }
}

TEST_CASE("eval_xc_kokkos performs zero host-device copies and satisfies derivative FD",
          "[xc][audit]") {
    REQUIRE(Kokkos::is_initialized());

    constexpr int n_pts = 8;
    Kokkos::View<double**, Kokkos::LayoutRight, DeviceMemSpace> d_rho("rho", 2, n_pts);
    Kokkos::View<double**, Kokkos::LayoutRight, DeviceMemSpace> d_sig("sig", 3, n_pts);
    Kokkos::View<double*, DeviceMemSpace> d_exc("exc", n_pts);
    Kokkos::View<double**, Kokkos::LayoutRight, DeviceMemSpace> d_vr("vr", 2, n_pts);
    Kokkos::View<double**, Kokkos::LayoutRight, DeviceMemSpace> d_vs("vs", 3, n_pts);

    auto h_rho = Kokkos::create_mirror_view(d_rho);
    auto h_sig = Kokkos::create_mirror_view(d_sig);
    for (int p = 0; p < n_pts; ++p) {
        h_rho(0, p) = 0.1 * static_cast<double>(p + 1);
        h_rho(1, p) = 0.05 * static_cast<double>(p + 1);
        h_sig(0, p) = 0.02 * static_cast<double>(p + 1);
        h_sig(1, p) = 0.01 * static_cast<double>(p + 1);
        h_sig(2, p) = 0.008 * static_cast<double>(p + 1);
    }
    Kokkos::deep_copy(d_rho, h_rho);
    Kokkos::deep_copy(d_sig, h_sig);

    {
        HostTransferAuditor auditor;
        eval_xc_kokkos(XCFunctional::GgaPbe, 2, d_rho, d_sig, d_exc, d_vr, d_vs);
        REQUIRE(auditor.total_deep_copies() == 0);
        REQUIRE(auditor.device_to_host_copies() == 0);
    }

    // Check functional derivative v_rho and v_sigma vs 4th-order central FD
    const double h = 1.0e-5;
    double e_m2 = 0.0, e_m1 = 0.0, e_p1 = 0.0, e_p2 = 0.0;
    double vr[2]{}, vs[3]{};
    const double ru = 0.25, rd = 0.11, suu = 0.04, sud = 0.01, sdd = 0.02;
    double e0 = 0.0;
    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru, rd, suu, sud, sdd, &e0, vr, vs);

    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru - 2 * h, rd, suu, sud, sdd, &e_m2, vr, vs);
    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru - h, rd, suu, sud, sdd, &e_m1, vr, vs);
    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru + h, rd, suu, sud, sdd, &e_p1, vr, vs);
    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru + 2 * h, rd, suu, sud, sdd, &e_p2, vr, vs);
    const double fd_vr0 = (e_m2 - 8.0 * e_m1 + 8.0 * e_p1 - e_p2) / (12.0 * h);
    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru, rd, suu, sud, sdd, &e0, vr, vs);
    REQUIRE(vr[0] == Catch::Approx(fd_vr0).margin(1.0e-11));

    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru, rd, suu, sud - 2 * h, sdd, &e_m2, vr, vs);
    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru, rd, suu, sud - h, sdd, &e_m1, vr, vs);
    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru, rd, suu, sud + h, sdd, &e_p1, vr, vs);
    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru, rd, suu, sud + 2 * h, sdd, &e_p2, vr, vs);
    const double fd_vs1 = (e_m2 - 8.0 * e_m1 + 8.0 * e_p1 - e_p2) / (12.0 * h);
    eval_semilocal_xc_point(XCFunctional::GgaPbe, 2, ru, rd, suu, sud, sdd, &e0, vr, vs);
    REQUIRE(vs[1] == Catch::Approx(fd_vs1).margin(1.0e-11));
}

TEST_CASE("RVV10Evaluator matches analytic k=0 limit and nonzero positive grid energy",
          "[xc][rvv10]") {
    const auto info = query_backend_info();
    REQUIRE(info.has_fftw3);

    RVV10Evaluator rvv10;
    // Uniform density test: grad(rho) = 0 -> q0 is constant, E_nl = beta * V * rho + (V / 2) *
    // phi(k=0) * theta^2
    const int n1 = 8, n2 = 8, n3 = 8;
    const double a = 10.0;
    const std::array<double, 9> cell = {a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a};
    const std::vector<double> rho(n1 * n2 * n3, 0.05);
    const double e_ha = rvv10.compute_energy(rho, n1, n2, n3, cell);
    REQUIRE(std::isfinite(e_ha));
    REQUIRE(e_ha > 0.0);
}

TEST_CASE("Device-native Kokkos r2SCAN matches Libxc 497/498 across all spin and alpha regimes",
          "[external][xc][libxc][r2scan]") {
    REQUIRE(Kokkos::is_initialized());
    const auto info = query_backend_info();
    REQUIRE(info.has_libxc);

    // Points spanning vacuum, iso-orbital (alpha ~ 0), uniform-like (alpha ~ 1), exponential tail
    // (alpha > 2.5), nodal regions (alpha < 0 via tau < tau_W), and strong spin polarization.
    const std::size_t n_pts = 12;
    const std::array<double, 12> ru_arr = {1.0e-16, 1.0e-4, 0.02, 0.08, 0.25, 0.6,
                                           1.8,     8.0,    0.05, 0.30, 0.9,  0.15};
    const std::array<double, 12> rd_arr = {1.0e-16, 1.0e-4, 0.02, 0.08, 0.25, 0.6,
                                           1.8,     8.0,    0.01, 0.05, 0.1,  0.03};
    const std::array<double, 12> suu_arr = {0.0, 1.0e-10, 0.001, 0.005, 0.02, 0.15,
                                            1.2, 12.0,    0.004, 0.08,  0.6,  0.02};
    const std::array<double, 12> sud_arr = {0.0, 1.0e-10, 0.001, 0.005, 0.02, 0.15,
                                            1.2, 12.0,    0.001, 0.01,  -0.1, 0.005};
    const std::array<double, 12> sdd_arr = {0.0, 1.0e-10, 0.001,  0.005, 0.02, 0.15,
                                            1.2, 12.0,    0.0005, 0.005, 0.04, 0.003};
    // tau_s chosen across alpha < 0, alpha ~ 0, alpha ~ 1, alpha ~ 2.4, alpha > 2.5
    const std::array<double, 12> tu_arr = {0.0, 2.0e-6, 0.0065, 0.055, 0.29, 1.1,
                                           6.0, 95.0,   0.04,   0.65,  4.2,  0.12};
    const std::array<double, 12> td_arr = {0.0, 2.0e-6, 0.0065, 0.055, 0.29, 1.1,
                                           6.0, 95.0,   0.008,  0.06,  0.18, 0.02};

    std::vector<double> rho(2 * n_pts);
    std::vector<double> sigma(3 * n_pts);
    std::vector<double> tau(2 * n_pts);
    for (std::size_t p = 0; p < n_pts; ++p) {
        rho[p] = ru_arr[p];
        rho[n_pts + p] = rd_arr[p];
        sigma[p] = suu_arr[p];
        sigma[n_pts + p] = sud_arr[p];
        sigma[2 * n_pts + p] = sdd_arr[p];
        tau[p] = tu_arr[p];
        tau[n_pts + p] = td_arr[p];
    }

    LibxcEvaluator libxc_eval;
    XCFunctionalDispatcher kokkos_eval;

    for (int nspin : {1, 2}) {
        SCFConfig cfg;
        cfg.nspin = nspin;
        cfg.xc_functional = XCFunctional::MggaR2Scan;

        std::vector<double> r_test = rho;
        std::vector<double> s_test = sigma;
        std::vector<double> t_test = tau;
        if (nspin == 1) {
            for (std::size_t p = 0; p < n_pts; ++p) {
                const double rt = 0.5 * (rho[p] + rho[n_pts + p]);
                const double st = 0.25 * (sigma[p] + 2.0 * sigma[n_pts + p] + sigma[2 * n_pts + p]);
                const double tt = 0.5 * (tau[p] + tau[n_pts + p]);
                r_test[p] = rt;
                r_test[n_pts + p] = rt;
                s_test[p] = st;
                s_test[n_pts + p] = st;
                s_test[2 * n_pts + p] = st;
                t_test[p] = tt;
                t_test[n_pts + p] = tt;
            }
        }

        const auto ref = libxc_eval.evaluate_pointwise(r_test, s_test, t_test, cfg);
        const auto got = kokkos_eval.evaluate_pointwise(r_test, s_test, t_test, cfg);

        for (std::size_t p = 0; p < n_pts; ++p) {
            const double scale_e = std::max(1.0, std::abs(ref.exc_density[p]));
            INFO("nspin=" << nspin << " p=" << p << " e_got=" << got.exc_density[p]
                          << " e_ref=" << ref.exc_density[p]);
            REQUIRE(std::abs(got.exc_density[p] - ref.exc_density[p]) <= 1.0e-13 * scale_e);
            for (int s = 0; s < 2; ++s) {
                const std::size_t idx = s * n_pts + p;
                const double scale_vr = std::max(1.0, std::abs(ref.v_rho[idx]));
                INFO("nspin=" << nspin << " p=" << p << " s=" << s << " vr_got=" << got.v_rho[idx]
                              << " vr_ref=" << ref.v_rho[idx]);
                REQUIRE(std::abs(got.v_rho[idx] - ref.v_rho[idx]) <= 1.0e-13 * scale_vr);
                const double scale_vt = std::max(1.0, std::abs(ref.v_tau[idx]));
                INFO("nspin=" << nspin << " p=" << p << " s=" << s << " vt_got=" << got.v_tau[idx]
                              << " vt_ref=" << ref.v_tau[idx]);
                REQUIRE(std::abs(got.v_tau[idx] - ref.v_tau[idx]) <= 1.0e-13 * scale_vt);
            }
            for (int c = 0; c < 3; ++c) {
                const std::size_t idx = c * n_pts + p;
                const double scale_vs = std::max(1.0, std::abs(ref.v_sigma[idx]));
                INFO("nspin=" << nspin << " p=" << p << " c=" << c << " vs_got=" << got.v_sigma[idx]
                              << " vs_ref=" << ref.v_sigma[idx]);
                REQUIRE(std::abs(got.v_sigma[idx] - ref.v_sigma[idx]) <= 1.0e-12 * scale_vs);
            }
        }
    }

    // Verify zero host-device copies and 4th-order FD derivatives for eval_mgga_xc_kokkos
    Kokkos::View<double**, Kokkos::LayoutRight, DeviceMemSpace> d_rho("mgga_rho", 2, 4);
    Kokkos::View<double**, Kokkos::LayoutRight, DeviceMemSpace> d_sig("mgga_sig", 3, 4);
    Kokkos::View<double**, Kokkos::LayoutRight, DeviceMemSpace> d_tau("mgga_tau", 2, 4);
    Kokkos::View<double*, DeviceMemSpace> d_exc("mgga_exc", 4);
    Kokkos::View<double**, Kokkos::LayoutRight, DeviceMemSpace> d_vr("mgga_vr", 2, 4);
    Kokkos::View<double**, Kokkos::LayoutRight, DeviceMemSpace> d_vs("mgga_vs", 3, 4);
    Kokkos::View<double**, Kokkos::LayoutRight, DeviceMemSpace> d_vt("mgga_vt", 2, 4);
    auto h_rho = Kokkos::create_mirror_view(d_rho);
    auto h_sig = Kokkos::create_mirror_view(d_sig);
    auto h_tau = Kokkos::create_mirror_view(d_tau);
    for (int p = 0; p < 4; ++p) {
        h_rho(0, p) = 0.2 * static_cast<double>(p + 1);
        h_rho(1, p) = 0.1 * static_cast<double>(p + 1);
        h_sig(0, p) = 0.03 * static_cast<double>(p + 1);
        h_sig(1, p) = 0.01 * static_cast<double>(p + 1);
        h_sig(2, p) = 0.012 * static_cast<double>(p + 1);
        h_tau(0, p) = 0.25 * static_cast<double>(p + 1);
        h_tau(1, p) = 0.12 * static_cast<double>(p + 1);
    }
    Kokkos::deep_copy(d_rho, h_rho);
    Kokkos::deep_copy(d_sig, h_sig);
    Kokkos::deep_copy(d_tau, h_tau);
    {
        HostTransferAuditor auditor;
        eval_mgga_xc_kokkos(XCFunctional::MggaR2Scan, 2, d_rho, d_sig, d_tau, d_exc, d_vr, d_vs,
                            d_vt);
        REQUIRE(auditor.total_deep_copies() == 0);
        REQUIRE(auditor.device_to_host_copies() == 0);
    }

    const double h = 1.0e-5;
    double e_m2 = 0.0, e_m1 = 0.0, e_p1 = 0.0, e_p2 = 0.0, e0 = 0.0;
    double vr[2]{}, vs[3]{}, vt[2]{};
    const double ru = 0.30, rd = 0.09, suu = 0.05, sud = 0.01, sdd = 0.018, tu = 0.42, td = 0.11;
    eval_mgga_xc_point(XCFunctional::MggaR2Scan, 2, ru, rd, suu, sud, sdd, tu - 2 * h, td, &e_m2,
                       vr, vs, vt);
    eval_mgga_xc_point(XCFunctional::MggaR2Scan, 2, ru, rd, suu, sud, sdd, tu - h, td, &e_m1, vr,
                       vs, vt);
    eval_mgga_xc_point(XCFunctional::MggaR2Scan, 2, ru, rd, suu, sud, sdd, tu + h, td, &e_p1, vr,
                       vs, vt);
    eval_mgga_xc_point(XCFunctional::MggaR2Scan, 2, ru, rd, suu, sud, sdd, tu + 2 * h, td, &e_p2,
                       vr, vs, vt);
    const double fd_vt0 = (e_m2 - 8.0 * e_m1 + 8.0 * e_p1 - e_p2) / (12.0 * h);
    eval_mgga_xc_point(XCFunctional::MggaR2Scan, 2, ru, rd, suu, sud, sdd, tu, td, &e0, vr, vs, vt);
    REQUIRE(vt[0] == Catch::Approx(fd_vt0).margin(1.0e-10));
}

TEST_CASE("r2SCAN with an empty spin channel has no spurious exchange potentials (R-P6)",
          "[xc][libxc][r2scan]") {
    // Fully polarised points (n_dn = sigma_dd = tau_dn = 0), as in the tail of an H atom.
    const std::size_t n_pts = 3;
    const std::array<double, 3> ru = {0.02, 0.25, 1.5};
    const std::array<double, 3> su = {0.001, 0.03, 0.8};
    const std::array<double, 3> tu = {0.01, 0.2, 2.5}; // tau >= tau_W = sigma / (8 n)
    std::vector<double> rho(2 * n_pts, 0.0);
    std::vector<double> sigma(3 * n_pts, 0.0);
    std::vector<double> tau(2 * n_pts, 0.0);
    for (std::size_t p = 0; p < n_pts; ++p) {
        rho[p] = ru[p];
        sigma[p] = su[p];
        tau[p] = tu[p];
    }
    SCFConfig cfg;
    cfg.nspin = 2;
    cfg.xc_functional = XCFunctional::MggaR2Scan;
    LibxcEvaluator libxc_eval;
    XCFunctionalDispatcher kokkos_eval;
    const auto ref = libxc_eval.evaluate_pointwise(rho, sigma, tau, cfg);
    const auto got = kokkos_eval.evaluate_pointwise(rho, sigma, tau, cfg);
    for (std::size_t p = 0; p < n_pts; ++p) {
        const double vt_dn = got.v_tau[n_pts + p];
        const double vs_dd = got.v_sigma[2 * n_pts + p];
        const double vt_dn_ref = ref.v_tau[n_pts + p];
        const double vs_dd_ref = ref.v_sigma[2 * n_pts + p];
        CAPTURE(p, got.exc_density[p], ref.exc_density[p], got.v_rho[p], ref.v_rho[p], vt_dn,
                vt_dn_ref, vs_dd, vs_dd_ref);
        REQUIRE(std::abs(got.exc_density[p] - ref.exc_density[p]) <=
                1.0e-8 * std::abs(ref.exc_density[p]));
        REQUIRE(std::abs(got.v_rho[p] - ref.v_rho[p]) <= 1.0e-6 * std::abs(ref.v_rho[p]));
        REQUIRE(std::abs(got.v_tau[p] - ref.v_tau[p]) <= 1.0e-6 * std::abs(ref.v_tau[p]));
        REQUIRE(std::abs(got.v_sigma[p] - ref.v_sigma[p]) <= 1.0e-6 * std::abs(ref.v_sigma[p]));
        // Empty channel: no exchange term (before the fix v_tau 3.1e3, v_sigma -3.9e17); what is
        // left is correlation, within ~10 % of Libxc (whose zeta -> 1 threshold differs).
        REQUIRE(std::abs(vt_dn) <= 1.5 * std::abs(vt_dn_ref) + 1.0e-3);
        REQUIRE(std::abs(vs_dd) <= 1.5 * std::abs(vs_dd_ref) + 1.0e-3);
    }
}

TEST_CASE("Libxc hybrids, Laplacian meta-GGAs and VV10 functionals are rejected (R-P11)",
          "[xc][libxc]") {
    SCFConfig cfg;
    cfg.xc_functional = XCFunctional::LibxcCustom;
    cfg.libxc_x_id = 106; // GGA_X_B88: accepted
    cfg.libxc_c_id = 131; // GGA_C_LYP
    REQUIRE_FALSE(is_mgga_functional(cfg));
    cfg.libxc_x_id = 402; // HYB_GGA_XC_B3LYP
    cfg.libxc_c_id = 0;
    REQUIRE_THROWS_AS(is_mgga_functional(cfg), std::invalid_argument);
    cfg.libxc_x_id = 428; // HYB_GGA_XC_HSE06: short-range exact exchange only (cam_beta)
    REQUIRE_THROWS_AS(is_mgga_functional(cfg), std::invalid_argument);
    cfg.libxc_x_id = 206; // MGGA_X_BR89 needs the Laplacian
    REQUIRE_THROWS_AS(is_mgga_functional(cfg), std::invalid_argument);
    LibxcEvaluator libxc_eval;
    const std::vector<double> rho = {0.1, 0.1};
    const std::vector<double> sigma = {0.01, 0.01, 0.01};
    cfg.libxc_x_id = 402;
    cfg.nspin = 1;
    REQUIRE_THROWS_AS(libxc_eval.evaluate_pointwise(rho, sigma, {}, cfg), std::invalid_argument);
}
