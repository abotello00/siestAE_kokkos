/**
 * @file libxc_bridge.cpp
 * @brief Linked Libxc evaluator and unified Kokkos/Libxc XC dispatcher.
 */

#include "siesta_kokkos/xc/libxc_bridge.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"
#include "siesta_kokkos/xc/kokkos_xc.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if SIESTA_KOKKOS_HAS_LIBXC
#include <xc.h>
#endif

namespace siesta_kokkos::xc {

namespace {

std::pair<int, int> resolve_libxc_ids(const core::SCFConfig& config) {
    switch (config.xc_functional) {
    case core::XCFunctional::LdaPz81:
        return {1, 9}; // XC_LDA_X, XC_LDA_C_PZ
    case core::XCFunctional::LdaPw92:
        return {1, 12}; // XC_LDA_X, XC_LDA_C_PW
    case core::XCFunctional::LdaVwn5:
        return {1, 7}; // XC_LDA_X, XC_LDA_C_VWN
    case core::XCFunctional::GgaPbe:
        return {101, 130}; // XC_GGA_X_PBE, XC_GGA_C_PBE
    case core::XCFunctional::GgaPbesol:
        return {116, 133}; // XC_GGA_X_PBE_SOL, XC_GGA_C_PBE_SOL
    case core::XCFunctional::MggaR2Scan:
        return {497, 498}; // XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN
    case core::XCFunctional::LibxcCustom:
        return {config.libxc_x_id, config.libxc_c_id};
    }
    return {101, 130};
}

#if SIESTA_KOKKOS_HAS_LIBXC
/// Reject Libxc functionals this engine would evaluate incompletely (OPEN_ISSUES R-P11): hybrids
/// (no exact exchange here; only their semi-local part would be applied), functionals that need
/// the density Laplacian (not provided) and VV10 functionals (no non-local correlation). Ends
/// \p func before throwing.
void reject_unsupported_libxc(xc_func_type& func, int fid) {
    const char* why = nullptr;
    // Libxc 5 to 7.0 report the hybrid type (xc_hyb_type, XC_HYB_NONE); 7.1 dropped it and keeps
    // the exact-exchange fractions cam_alpha (global, long range) and cam_beta (short range, as in
    // HSE) in xc_func_type; before 5 hybrids are their own families.
#if defined(XC_HYB_NONE)
    const bool hybrid = (xc_hyb_type(&func) != XC_HYB_NONE);
#elif XC_MAJOR_VERSION >= 7
    const bool hybrid = (func.cam_alpha != 0.0 || func.cam_beta != 0.0);
#else
    const int family = func.info->family;
    const bool hybrid = (family == XC_FAMILY_HYB_GGA || family == XC_FAMILY_HYB_MGGA);
#endif
    if (hybrid) {
        why = "is a hybrid (exact exchange is not implemented)";
    }
    if (why == nullptr && (func.info->flags & XC_FLAGS_NEEDS_LAPLACIAN) != 0) {
        why = "needs the density Laplacian (not implemented)";
    }
#ifdef XC_FLAGS_VV10
    if (why == nullptr && (func.info->flags & XC_FLAGS_VV10) != 0) {
        why = "has VV10 non-local correlation (not implemented)";
    }
#endif
    if (why != nullptr) {
        xc_func_end(&func);
        throw std::invalid_argument("Libxc functional " + std::to_string(fid) + " " + why + ".");
    }
}
#endif

} // namespace

core::XCPointwiseResult LibxcEvaluator::evaluate_pointwise(const std::vector<double>& rho,
                                                           const std::vector<double>& sigma,
                                                           const std::vector<double>& tau,
                                                           const core::SCFConfig& config) const {
#if !SIESTA_KOKKOS_HAS_LIBXC
    (void)rho;
    (void)sigma;
    (void)tau;
    (void)config;
    throw std::runtime_error("LibxcEvaluator requires SIESTA_KOKKOS_HAS_LIBXC=1.");
#else
    if (rho.size() % 2 != 0) {
        throw std::invalid_argument("LibxcEvaluator expects rho length 2 * n_pts.");
    }
    const std::size_t n_pts = rho.size() / 2;
    if (sigma.size() != 3 * n_pts) {
        throw std::invalid_argument("LibxcEvaluator expects sigma length 3 * n_pts.");
    }

    const int n_spin_pol = (config.nspin > 1) ? 2 : 1;
    const auto [x_id, c_id] = resolve_libxc_ids(config);
    if (x_id <= 0 && c_id <= 0) {
        throw std::invalid_argument("At least one positive Libxc functional ID is required.");
    }

    core::XCPointwiseResult out;
    out.exc_density.assign(n_pts, 0.0);
    out.v_rho.assign(2 * n_pts, 0.0);
    out.v_sigma.assign(3 * n_pts, 0.0);
    out.v_tau.assign(2 * n_pts, 0.0);
    if (n_pts == 0) {
        return out;
    }

    const int spin_mode = (n_spin_pol == 2) ? XC_POLARIZED : XC_UNPOLARIZED;
    std::vector<double> r_in(n_spin_pol == 2 ? 2 * n_pts : n_pts, 0.0);
    std::vector<double> s_in(n_spin_pol == 2 ? 3 * n_pts : n_pts, 0.0);
    std::vector<double> t_in(n_spin_pol == 2 ? 2 * n_pts : n_pts, 0.0);
    std::vector<double> r_tot(n_pts, 0.0);

    for (std::size_t p = 0; p < n_pts; ++p) {
        const double ru = rho[p];
        const double rd = rho[n_pts + p];
        r_tot[p] = ru + rd;
        if (n_spin_pol == 2) {
            r_in[2 * p] = ru;
            r_in[2 * p + 1] = rd;
            s_in[3 * p] = sigma[p];
            s_in[3 * p + 1] = sigma[n_pts + p];
            s_in[3 * p + 2] = sigma[2 * n_pts + p];
            if (tau.size() == 2 * n_pts) {
                t_in[2 * p] = tau[p];
                t_in[2 * p + 1] = tau[n_pts + p];
            }
        } else {
            r_in[p] = r_tot[p];
            s_in[p] = sigma[p] + 2.0 * sigma[n_pts + p] + sigma[2 * n_pts + p];
            if (tau.size() == 2 * n_pts) {
                t_in[p] = tau[p] + tau[n_pts + p];
            }
        }
    }

    std::vector<double> eps(n_pts, 0.0);
    std::vector<double> vr_tmp(n_spin_pol == 2 ? 2 * n_pts : n_pts, 0.0);
    std::vector<double> vs_tmp(n_spin_pol == 2 ? 3 * n_pts : n_pts, 0.0);
    std::vector<double> vl_tmp(n_spin_pol == 2 ? 2 * n_pts : n_pts, 0.0);
    std::vector<double> vt_tmp(n_spin_pol == 2 ? 2 * n_pts : n_pts, 0.0);

    auto accum_func = [&](int fid) {
        if (fid <= 0) {
            return;
        }
        xc_func_type func{};
        if (xc_func_init(&func, fid, spin_mode) != 0) {
            throw std::runtime_error("xc_func_init failed for Libxc functional ID.");
        }
        reject_unsupported_libxc(func, fid);
        std::fill(eps.begin(), eps.end(), 0.0);
        std::fill(vr_tmp.begin(), vr_tmp.end(), 0.0);
        std::fill(vs_tmp.begin(), vs_tmp.end(), 0.0);
        std::fill(vt_tmp.begin(), vt_tmp.end(), 0.0);

        const int family = func.info->family;
        const int n_int = static_cast<int>(n_pts);
        if (family == XC_FAMILY_LDA) {
            xc_lda_exc_vxc(&func, n_int, r_in.data(), eps.data(), vr_tmp.data());
        } else if (family == XC_FAMILY_GGA
#ifdef XC_FAMILY_HYB_GGA
                   || family == XC_FAMILY_HYB_GGA
#endif
        ) {
            xc_gga_exc_vxc(&func, n_int, r_in.data(), s_in.data(), eps.data(), vr_tmp.data(),
                           vs_tmp.data());
        } else if (family == XC_FAMILY_MGGA
#ifdef XC_FAMILY_HYB_MGGA
                   || family == XC_FAMILY_HYB_MGGA
#endif
        ) {
            if (tau.size() != 2 * n_pts) {
                xc_func_end(&func);
                throw std::invalid_argument("Meta-GGA requires tau array of length 2 * n_pts.");
            }
            xc_mgga_exc_vxc(&func, n_int, r_in.data(), s_in.data(), nullptr, t_in.data(),
                            eps.data(), vr_tmp.data(), vs_tmp.data(), vl_tmp.data(), vt_tmp.data());
        } else {
            xc_func_end(&func);
            throw std::runtime_error("Unsupported Libxc functional family.");
        }
        xc_func_end(&func);

        for (std::size_t p = 0; p < n_pts; ++p) {
            if (r_tot[p] <= 1.0e-14) {
                continue;
            }
            out.exc_density[p] += r_tot[p] * eps[p];
            if (n_spin_pol == 2) {
                out.v_rho[p] += vr_tmp[2 * p];
                out.v_rho[n_pts + p] += vr_tmp[2 * p + 1];
                out.v_sigma[p] += vs_tmp[3 * p];
                out.v_sigma[n_pts + p] += vs_tmp[3 * p + 1];
                out.v_sigma[2 * n_pts + p] += vs_tmp[3 * p + 2];
                out.v_tau[p] += vt_tmp[2 * p];
                out.v_tau[n_pts + p] += vt_tmp[2 * p + 1];
            } else {
                out.v_rho[p] += vr_tmp[p];
                out.v_rho[n_pts + p] += vr_tmp[p];
                out.v_sigma[p] += vs_tmp[p];
                out.v_sigma[n_pts + p] += 2.0 * vs_tmp[p];
                out.v_sigma[2 * n_pts + p] += vs_tmp[p];
                out.v_tau[p] += vt_tmp[p];
                out.v_tau[n_pts + p] += vt_tmp[p];
            }
        }
    };

    accum_func(x_id);
    accum_func(c_id);
    return out;
#endif
}

bool is_mgga_functional(const core::SCFConfig& config) {
    if (config.xc_functional == core::XCFunctional::MggaR2Scan) {
        return true;
    }
    if (config.xc_functional != core::XCFunctional::LibxcCustom) {
        return false;
    }
#if !SIESTA_KOKKOS_HAS_LIBXC
    throw std::runtime_error("LibxcCustom requires SIESTA_KOKKOS_HAS_LIBXC=1.");
#else
    auto is_fid_mgga = [](int fid) {
        if (fid <= 0) {
            return false;
        }
        xc_func_type func{};
        if (xc_func_init(&func, fid, XC_UNPOLARIZED) != 0) {
            throw std::runtime_error("xc_func_init failed for Libxc functional ID.");
        }
        reject_unsupported_libxc(func, fid);
        const int family = func.info->family;
        xc_func_end(&func);
        bool mgga = (family == XC_FAMILY_MGGA);
#ifdef XC_FAMILY_HYB_MGGA
        mgga = mgga || (family == XC_FAMILY_HYB_MGGA);
#endif
        return mgga;
    };
    return is_fid_mgga(config.libxc_x_id) || is_fid_mgga(config.libxc_c_id);
#endif
}

core::XCPointwiseResult XCFunctionalDispatcher::evaluate_pointwise(
    const std::vector<double>& rho, const std::vector<double>& sigma,
    const std::vector<double>& tau, const core::SCFConfig& config) const {
    if (config.xc_functional == core::XCFunctional::LibxcCustom) {
        LibxcEvaluator libxc;
        return libxc.evaluate_pointwise(rho, sigma, tau, config);
    }
    if (rho.size() % 2 != 0) {
        throw std::invalid_argument("XCFunctionalDispatcher expects rho length 2 * n_pts.");
    }
    const std::size_t n_pts = rho.size() / 2;
    if (sigma.size() != 3 * n_pts) {
        throw std::invalid_argument("XCFunctionalDispatcher expects sigma length 3 * n_pts.");
    }
    const bool is_mgga = (config.xc_functional == core::XCFunctional::MggaR2Scan);
    if (is_mgga && tau.size() != 2 * n_pts) {
        throw std::invalid_argument("MggaR2Scan expects tau length 2 * n_pts.");
    }

    core::DualView2D<double> d_rho("xc_rho", 2, n_pts);
    core::DualView2D<double> d_sig("xc_sigma", 3, n_pts);
    core::DualView1D<double> d_exc("xc_exc", n_pts);
    core::DualView2D<double> d_vr("xc_vr", 2, n_pts);
    core::DualView2D<double> d_vs("xc_vs", 3, n_pts);

    auto h_rho = d_rho.view_host();
    auto h_sig = d_sig.view_host();
    for (std::size_t p = 0; p < n_pts; ++p) {
        h_rho(0, p) = rho[p];
        h_rho(1, p) = rho[n_pts + p];
        h_sig(0, p) = sigma[p];
        h_sig(1, p) = sigma[n_pts + p];
        h_sig(2, p) = sigma[2 * n_pts + p];
    }
    d_rho.modify_host();
    d_sig.modify_host();
    d_rho.sync_device();
    d_sig.sync_device();

    const int n_spin_pol = (config.nspin > 1) ? 2 : 1;
    core::XCPointwiseResult out;
    out.exc_density.resize(n_pts);
    out.v_rho.resize(2 * n_pts);
    out.v_sigma.resize(3 * n_pts);
    out.v_tau.assign(2 * n_pts, 0.0);

    if (is_mgga) {
        core::DualView2D<double> d_tau("xc_tau", 2, n_pts);
        core::DualView2D<double> d_vt("xc_vt", 2, n_pts);
        auto h_tau = d_tau.view_host();
        for (std::size_t p = 0; p < n_pts; ++p) {
            h_tau(0, p) = tau[p];
            h_tau(1, p) = tau[n_pts + p];
        }
        d_tau.modify_host();
        d_tau.sync_device();

        eval_mgga_xc_kokkos(config.xc_functional, n_spin_pol, d_rho.view_device(),
                            d_sig.view_device(), d_tau.view_device(), d_exc.view_device(),
                            d_vr.view_device(), d_vs.view_device(), d_vt.view_device());

        d_vt.modify_device();
        d_vt.sync_host();
        auto h_vt = d_vt.view_host();
        for (std::size_t p = 0; p < n_pts; ++p) {
            out.v_tau[p] = h_vt(0, p);
            out.v_tau[n_pts + p] = h_vt(1, p);
        }
    } else {
        eval_xc_kokkos(config.xc_functional, n_spin_pol, d_rho.view_device(), d_sig.view_device(),
                       d_exc.view_device(), d_vr.view_device(), d_vs.view_device());
    }

    d_exc.modify_device();
    d_vr.modify_device();
    d_vs.modify_device();
    d_exc.sync_host();
    d_vr.sync_host();
    d_vs.sync_host();

    auto h_exc = d_exc.view_host();
    auto h_vr = d_vr.view_host();
    auto h_vs = d_vs.view_host();
    for (std::size_t p = 0; p < n_pts; ++p) {
        out.exc_density[p] = h_exc(p);
        out.v_rho[p] = h_vr(0, p);
        out.v_rho[n_pts + p] = h_vr(1, p);
        out.v_sigma[p] = h_vs(0, p);
        out.v_sigma[n_pts + p] = h_vs(1, p);
        out.v_sigma[2 * n_pts + p] = h_vs(2, p);
    }
    return out;
}

} // namespace siesta_kokkos::xc
