/**
 * @file becke_grid.cpp
 * @brief Octahedral Lebedev angular rules, Mura-Knowles radial shells, SSF weights, and spatial
 * batching.
 */

#include "siesta_kokkos/grid/becke_grid.hpp"
#include "lebedev_tables.hpp"
#include "siesta_kokkos/core/constants.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace siesta_kokkos::grid {

namespace {

constexpr double kSsfA = 0.64;

template <std::size_t N>
LebedevRule expand_lebedev_orbits(const std::array<detail::LebedevOrbit, N>& orbits) {
    LebedevRule rule;
    constexpr std::array<std::array<int, 3>, 6> perms = {{
        {0, 1, 2},
        {0, 2, 1},
        {1, 0, 2},
        {1, 2, 0},
        {2, 0, 1},
        {2, 1, 0},
    }};

    for (const auto& orb : orbits) {
        const std::array<double, 3> base = {orb.x, orb.y, orb.z};
        const double w = orb.weight_4pi * 4.0 * core::kPi;
        std::vector<std::array<double, 3>> orb_pts;

        for (const auto& p : perms) {
            const double px = base[static_cast<std::size_t>(p[0])];
            const double py = base[static_cast<std::size_t>(p[1])];
            const double pz = base[static_cast<std::size_t>(p[2])];
            const int nx = (std::abs(px) > 1.0e-13) ? 2 : 1;
            const int ny = (std::abs(py) > 1.0e-13) ? 2 : 1;
            const int nz = (std::abs(pz) > 1.0e-13) ? 2 : 1;
            for (int ix = 0; ix < nx; ++ix) {
                const double sx = (ix == 0) ? px : -px;
                for (int iy = 0; iy < ny; ++iy) {
                    const double sy = (iy == 0) ? py : -py;
                    for (int iz = 0; iz < nz; ++iz) {
                        const double sz = (iz == 0) ? pz : -pz;
                        bool dup = false;
                        for (const auto& q : orb_pts) {
                            const double dx = sx - q[0];
                            const double dy = sy - q[1];
                            const double dz = sz - q[2];
                            if (dx * dx + dy * dy + dz * dz < 1.0e-22) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            orb_pts.push_back({sx, sy, sz});
                        }
                    }
                }
            }
        }
        for (const auto& pt : orb_pts) {
            rule.coords.push_back(pt);
            rule.weights.push_back(w);
        }
    }
    rule.order = static_cast<int>(rule.coords.size());
    return rule;
}

double ssf_g(double mu) noexcept {
    if (mu <= -kSsfA) {
        return 0.0;
    }
    if (mu >= kSsfA) {
        return 1.0;
    }
    const double u = mu / kSsfA;
    const double u2 = u * u;
    const double poly = u * (35.0 + u2 * (-35.0 + u2 * (21.0 - 5.0 * u2))) / 16.0;
    return 0.5 * (1.0 + poly);
}

// Screening factor s(mu) = 1 - g(mu) = g(-mu) and derivative ds/dmu
double ssf_s_and_deriv(double mu, double& ds_dmu) noexcept {
    if (mu <= -kSsfA) {
        ds_dmu = 0.0;
        return 1.0;
    }
    if (mu >= kSsfA) {
        ds_dmu = 0.0;
        return 0.0;
    }
    const double u = mu / kSsfA;
    const double omt2 = 1.0 - u * u;
    ds_dmu = -(35.0 / (32.0 * kSsfA)) * omt2 * omt2 * omt2;
    return 1.0 - ssf_g(mu);
}

// Standard Becke (1988) Bragg-Slater radii in Angstrom for Z = 1..118 (fallback 1.50 A)
double bragg_slater_radius(int z) noexcept {
    static constexpr std::array<double, 119> kRadiiAng = {
        1.50, 0.35, 0.35, 1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 0.38, 1.80, 1.50, 1.25, 1.10,
        1.00, 1.00, 1.00, 0.71, 2.20, 1.80, 1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35,
        1.35, 1.30, 1.25, 1.15, 1.15, 1.15, 0.88, 2.35, 2.00, 1.80, 1.55, 1.45, 1.45, 1.35, 1.30,
        1.35, 1.40, 1.60, 1.55, 1.55, 1.45, 1.45, 1.40, 1.40, 1.08, 2.60, 2.15, 1.95, 1.85, 1.85,
        1.85, 1.85, 1.85, 1.85, 1.80, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.55, 1.45, 1.35,
        1.35, 1.30, 1.35, 1.35, 1.35, 1.50, 1.90, 1.80, 1.60, 1.90, 1.45, 1.20, 2.60, 2.15, 1.95,
        1.80, 1.80, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.50,
        1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50};
    if (z >= 1 && z < static_cast<int>(kRadiiAng.size())) {
        return kRadiiAng[static_cast<std::size_t>(z)];
    }
    return 1.50;
}

double becke_radius_shift_a(int zc, int zd) noexcept {
    if (zc == zd) {
        return 0.0;
    }
    const double rc = bragg_slater_radius(zc);
    const double rd = bragg_slater_radius(zd);
    const double u = (rc - rd) / (rc + rd);
    return std::clamp(u / (u * u - 1.0), -0.5, 0.5);
}

struct SSFPrecomp {
    bool is_periodic = false;
    std::array<double, 9> cell{};
    std::array<double, 9> rec{};
    std::array<double, 3> b_norms{0.0, 0.0, 0.0};
    std::array<bool, 3> pbc{false, false, false};
    int n_atoms = 0;
    std::vector<int> atomic_numbers;
    std::vector<std::array<double, 3>> positions;
    std::vector<double> a_shift; // [i * n_atoms + j]

    /// One neighbour image of an owner atom, sorted by distance R from it.
    struct Neighbour {
        double R = 0.0;
        int atom = 0;
        std::array<int, 3> n = {0, 0, 0}; // lattice shift of the image
        std::array<double, 3> pos = {0.0, 0.0, 0.0};
    };
    /// Per owner atom: all other centres (molecules) or all images within kNeighbourRadius
    /// (periodic), ascending in R; used to certify w == 1 (ssf_core_unit) and to gather the
    /// centres near a point without enumerating all lattice shifts.
    std::vector<std::vector<Neighbour>> neighbours;
    bool neighbours_complete = false; // molecules: the lists hold every other centre
    static constexpr double kNeighbourRadius = 40.0;

    explicit SSFPrecomp(const core::Structure& st)
        : is_periodic(st.is_periodic()), cell(st.cell),
          rec(is_periodic ? st.reciprocal_cell() : std::array<double, 9>{}), pbc(st.pbc),
          n_atoms(st.n_atoms()), atomic_numbers(st.atomic_numbers), positions(st.positions) {
        if (is_periodic) {
            for (int alpha = 0; alpha < 3; ++alpha) {
                if (!pbc[static_cast<std::size_t>(alpha)]) {
                    continue;
                }
                const double bx = rec[static_cast<std::size_t>(3 * alpha + 0)];
                const double by = rec[static_cast<std::size_t>(3 * alpha + 1)];
                const double bz = rec[static_cast<std::size_t>(3 * alpha + 2)];
                b_norms[static_cast<std::size_t>(alpha)] = std::sqrt(bx * bx + by * by + bz * bz);
            }
        }
        a_shift.assign(static_cast<std::size_t>(n_atoms * n_atoms), 0.0);
        for (int i = 0; i < n_atoms; ++i) {
            for (int j = 0; j < n_atoms; ++j) {
                a_shift[static_cast<std::size_t>(i * n_atoms + j)] =
                    becke_radius_shift_a(atomic_numbers[static_cast<std::size_t>(i)],
                                         atomic_numbers[static_cast<std::size_t>(j)]);
            }
        }
        build_neighbours();
    }

private:
    void build_neighbours() {
        neighbours.assign(static_cast<std::size_t>(n_atoms), {});
        std::array<int, 3> n_half{0, 0, 0};
        if (is_periodic) {
            for (int alpha = 0; alpha < 3; ++alpha) {
                if (pbc[static_cast<std::size_t>(alpha)]) {
                    n_half[static_cast<std::size_t>(alpha)] =
                        static_cast<int>(
                            std::ceil(kNeighbourRadius * b_norms[static_cast<std::size_t>(alpha)] /
                                      (2.0 * core::kPi))) +
                        1;
                }
            }
        } else {
            neighbours_complete = true;
        }
        const auto& A = cell;
        for (int o = 0; o < n_atoms; ++o) {
            const auto& ro = positions[static_cast<std::size_t>(o)];
            auto& list = neighbours[static_cast<std::size_t>(o)];
            for (int k = 0; k < n_atoms; ++k) {
                const auto& rk = positions[static_cast<std::size_t>(k)];
                for (int n1 = -n_half[0]; n1 <= n_half[0]; ++n1) {
                    for (int n2 = -n_half[1]; n2 <= n_half[1]; ++n2) {
                        for (int n3 = -n_half[2]; n3 <= n_half[2]; ++n3) {
                            if (k == o && n1 == 0 && n2 == 0 && n3 == 0) {
                                continue;
                            }
                            const std::array<double, 3> p = {
                                rk[0] + n1 * A[0] + n2 * A[3] + n3 * A[6],
                                rk[1] + n1 * A[1] + n2 * A[4] + n3 * A[7],
                                rk[2] + n1 * A[2] + n2 * A[5] + n3 * A[8]};
                            const double dx = p[0] - ro[0];
                            const double dy = p[1] - ro[1];
                            const double dz = p[2] - ro[2];
                            const double R = std::sqrt(dx * dx + dy * dy + dz * dz);
                            if (R < 1.0e-14 || (is_periodic && R > kNeighbourRadius)) {
                                continue;
                            }
                            list.push_back({R, k, {n1, n2, n3}, p});
                        }
                    }
                }
            }
            std::sort(list.begin(), list.end(),
                      [](const Neighbour& a, const Neighbour& b) { return a.R < b.R; });
        }
    }
};

// True only if every pair factor of the owner is exactly 1 (nu(owner, d) <= -a for all centres
// d), so that w_owner == 1 with vanishing derivatives. Since |mu| <= 1, |a_shift| <= 0.5 and nu is
// increasing in mu, a centre at distance R from the owner has nu <= -a whenever
// R >= 2 r_self / 0.189 (mu <= 2 r_self / R - 1 <= -0.811); only nearer centres are tested. A
// false return means "not certified" and the caller takes the general path.
bool ssf_core_unit(const SSFPrecomp& pre, int owner_atom, const std::array<double, 3>& r_point) {
    const auto& ro = pre.positions[static_cast<std::size_t>(owner_atom)];
    const double dx0 = r_point[0] - ro[0];
    const double dy0 = r_point[1] - ro[1];
    const double dz0 = r_point[2] - ro[2];
    const double r_self = std::sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
    const double r_safe = 10.6 * r_self + 1.0e-9;
    for (const auto& nb : pre.neighbours[static_cast<std::size_t>(owner_atom)]) {
        if (nb.R > r_safe) {
            return true;
        }
        const double dx = r_point[0] - nb.pos[0];
        const double dy = r_point[1] - nb.pos[1];
        const double dz = r_point[2] - nb.pos[2];
        const double d_r = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double mu = (r_self - d_r) / nb.R;
        const double a_sd =
            pre.a_shift[static_cast<std::size_t>(owner_atom * pre.n_atoms + nb.atom)];
        const double nu = mu + a_sd * (1.0 - mu * mu);
        if (nu > -kSsfA) {
            return false;
        }
    }
    return pre.neighbours_complete;
}

struct SSFCenter {
    int orig_atom = 0;
    std::array<double, 3> pos = {0.0, 0.0, 0.0};
};

std::vector<SSFCenter> gather_ssf_centers_fast(const SSFPrecomp& pre, int owner_atom,
                                               const std::array<double, 3>& r_point,
                                               int& self_idx) {
    std::vector<SSFCenter> centers;
    const int n_atoms = pre.n_atoms;
    if (!pre.is_periodic) {
        centers.reserve(static_cast<std::size_t>(n_atoms));
        for (int k = 0; k < n_atoms; ++k) {
            centers.push_back({k, pre.positions[static_cast<std::size_t>(k)]});
        }
        self_idx = owner_atom;
        return centers;
    }

    const auto& ro = pre.positions[static_cast<std::size_t>(owner_atom)];
    const double dx0 = r_point[0] - ro[0];
    const double dy0 = r_point[1] - ro[1];
    const double dz0 = r_point[2] - ro[2];
    const double r_self = std::sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);

    // From the owner's sorted neighbour list: the nearest centre lies within 2 r_self of the
    // owner, and the centres within r_cut of the point within r_self + r_cut. The selection is
    // put in the order of the lattice enumeration below (atom, then shifts ascending), so the
    // products over centres are formed in the same order.
    {
        const auto& list = pre.neighbours[static_cast<std::size_t>(owner_atom)];
        double r_min = r_self;
        for (const auto& nb : list) {
            if (nb.R > 2.0 * r_self) {
                break;
            }
            const double dx = r_point[0] - nb.pos[0];
            const double dy = r_point[1] - nb.pos[1];
            const double dz = r_point[2] - nb.pos[2];
            r_min = std::min(r_min, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        const double r_cut = std::max(14.0, 3.5 * r_min + 12.0);
        if (r_self + r_cut < SSFPrecomp::kNeighbourRadius) {
            struct Sel {
                int atom;
                std::array<int, 3> n;
                std::array<double, 3> pos;
            };
            std::vector<Sel> sel;
            sel.push_back({owner_atom, {0, 0, 0}, ro});
            const double r_cut2 = r_cut * r_cut;
            const double r_reach = r_self + r_cut;
            for (const auto& nb : list) {
                if (nb.R > r_reach) {
                    break;
                }
                const double dx = r_point[0] - nb.pos[0];
                const double dy = r_point[1] - nb.pos[1];
                const double dz = r_point[2] - nb.pos[2];
                if ((dx * dx + dy * dy + dz * dz) <= r_cut2) {
                    sel.push_back({nb.atom, nb.n, nb.pos});
                }
            }
            std::sort(sel.begin(), sel.end(), [](const Sel& a, const Sel& b) {
                return std::tie(a.atom, a.n[0], a.n[1], a.n[2]) <
                       std::tie(b.atom, b.n[0], b.n[1], b.n[2]);
            });
            centers.reserve(sel.size());
            self_idx = -1;
            for (const auto& c : sel) {
                if (c.atom == owner_atom && c.n[0] == 0 && c.n[1] == 0 && c.n[2] == 0) {
                    self_idx = static_cast<int>(centers.size());
                }
                centers.push_back({c.atom, c.pos});
            }
            return centers;
        }
    }

    const auto& rec = pre.rec;
    const auto& A = pre.cell;
    std::array<int, 3> n_center{0, 0, 0};
    for (int alpha = 0; alpha < 3; ++alpha) {
        if (!pre.pbc[static_cast<std::size_t>(alpha)]) {
            continue;
        }
        const double bx = rec[static_cast<std::size_t>(3 * alpha + 0)];
        const double by = rec[static_cast<std::size_t>(3 * alpha + 1)];
        const double bz = rec[static_cast<std::size_t>(3 * alpha + 2)];
        const double frac =
            (bx * r_point[0] + by * r_point[1] + bz * r_point[2]) / (2.0 * core::kPi);
        n_center[static_cast<std::size_t>(alpha)] = static_cast<int>(std::llround(frac));
    }

    double r_min = r_self;
    const int h0 = pre.pbc[0] ? 2 : 0;
    const int h1 = pre.pbc[1] ? 2 : 0;
    const int h2 = pre.pbc[2] ? 2 : 0;
    for (int k = 0; k < n_atoms; ++k) {
        const auto& rk = pre.positions[static_cast<std::size_t>(k)];
        for (int n1 = n_center[0] - h0; n1 <= n_center[0] + h0; ++n1) {
            for (int n2 = n_center[1] - h1; n2 <= n_center[1] + h1; ++n2) {
                for (int n3 = n_center[2] - h2; n3 <= n_center[2] + h2; ++n3) {
                    const double dx = r_point[0] - (rk[0] + n1 * A[0] + n2 * A[3] + n3 * A[6]);
                    const double dy = r_point[1] - (rk[1] + n1 * A[1] + n2 * A[4] + n3 * A[7]);
                    const double dz = r_point[2] - (rk[2] + n1 * A[2] + n2 * A[5] + n3 * A[8]);
                    r_min = std::min(r_min, std::sqrt(dx * dx + dy * dy + dz * dz));
                }
            }
        }
    }

    const double r_cut = std::max(14.0, 3.5 * r_min + 12.0);
    std::array<int, 3> n_half{0, 0, 0};
    for (int alpha = 0; alpha < 3; ++alpha) {
        if (pre.pbc[static_cast<std::size_t>(alpha)]) {
            n_half[static_cast<std::size_t>(alpha)] =
                static_cast<int>(
                    std::ceil((r_cut + 5.0) * pre.b_norms[static_cast<std::size_t>(alpha)] /
                              (2.0 * core::kPi))) +
                1;
        }
    }

    self_idx = -1;
    const double r_cut2 = r_cut * r_cut;
    for (int k = 0; k < n_atoms; ++k) {
        const auto& rk = pre.positions[static_cast<std::size_t>(k)];
        for (int n1 = n_center[0] - n_half[0]; n1 <= n_center[0] + n_half[0]; ++n1) {
            for (int n2 = n_center[1] - n_half[1]; n2 <= n_center[1] + n_half[1]; ++n2) {
                for (int n3 = n_center[2] - n_half[2]; n3 <= n_center[2] + n_half[2]; ++n3) {
                    const double px = rk[0] + n1 * A[0] + n2 * A[3] + n3 * A[6];
                    const double py = rk[1] + n1 * A[1] + n2 * A[4] + n3 * A[7];
                    const double pz = rk[2] + n1 * A[2] + n2 * A[5] + n3 * A[8];
                    const double dx = r_point[0] - px;
                    const double dy = r_point[1] - py;
                    const double dz = r_point[2] - pz;
                    const bool is_self = (k == owner_atom && n1 == 0 && n2 == 0 && n3 == 0);
                    if (is_self || (dx * dx + dy * dy + dz * dz) <= r_cut2) {
                        if (is_self) {
                            self_idx = static_cast<int>(centers.size());
                        }
                        centers.push_back({k, {px, py, pz}});
                    }
                }
            }
        }
    }
    if (self_idx < 0) {
        self_idx = static_cast<int>(centers.size());
        centers.push_back({owner_atom, ro});
    }
    return centers;
}

double eval_ssf_weight_fast(const SSFPrecomp& pre, int owner_atom,
                            const std::array<double, 3>& r_point) {
    if (ssf_core_unit(pre, owner_atom, r_point)) {
        return 1.0;
    }
    if (pre.is_periodic) {
        const int n_atoms = pre.n_atoms;
        const auto& ro = pre.positions[static_cast<std::size_t>(owner_atom)];
        const double dx0 = r_point[0] - ro[0];
        const double dy0 = r_point[1] - ro[1];
        const double dz0 = r_point[2] - ro[2];
        const double r_self = std::sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);

        const auto& rec = pre.rec;
        const auto& A = pre.cell;
        std::array<int, 3> n_center{0, 0, 0};
        for (int alpha = 0; alpha < 3; ++alpha) {
            if (pre.pbc[static_cast<std::size_t>(alpha)]) {
                const double bx = rec[static_cast<std::size_t>(3 * alpha + 0)];
                const double by = rec[static_cast<std::size_t>(3 * alpha + 1)];
                const double bz = rec[static_cast<std::size_t>(3 * alpha + 2)];
                const double frac =
                    (bx * r_point[0] + by * r_point[1] + bz * r_point[2]) / (2.0 * core::kPi);
                n_center[static_cast<std::size_t>(alpha)] = static_cast<int>(std::llround(frac));
            }
        }
        const int h0 = pre.pbc[0] ? 2 : 0;
        const int h1 = pre.pbc[1] ? 2 : 0;
        const int h2 = pre.pbc[2] ? 2 : 0;
        const int a_row_off = owner_atom * n_atoms;
        double p_self_loc = 1.0;
        for (int k = 0; k < n_atoms; ++k) {
            const auto& rk = pre.positions[static_cast<std::size_t>(k)];
            const double a_sd = pre.a_shift[static_cast<std::size_t>(a_row_off + k)];
            for (int n1 = n_center[0] - h0; n1 <= n_center[0] + h0; ++n1) {
                for (int n2 = n_center[1] - h1; n2 <= n_center[1] + h1; ++n2) {
                    for (int n3 = n_center[2] - h2; n3 <= n_center[2] + h2; ++n3) {
                        if (k == owner_atom && n1 == 0 && n2 == 0 && n3 == 0) {
                            continue;
                        }
                        const double px = rk[0] + n1 * A[0] + n2 * A[3] + n3 * A[6];
                        const double py = rk[1] + n1 * A[1] + n2 * A[4] + n3 * A[7];
                        const double pz = rk[2] + n1 * A[2] + n2 * A[5] + n3 * A[8];
                        const double dx = r_point[0] - px;
                        const double dy = r_point[1] - py;
                        const double dz = r_point[2] - pz;
                        const double d_r = std::sqrt(dx * dx + dy * dy + dz * dz);
                        const double ux = ro[0] - px;
                        const double uy = ro[1] - py;
                        const double uz = ro[2] - pz;
                        const double Rcd = std::sqrt(ux * ux + uy * uy + uz * uz);
                        if (Rcd < 1.0e-14) {
                            continue;
                        }
                        const double mu = (r_self - d_r) / Rcd;
                        const double nu = mu + a_sd * (1.0 - mu * mu);
                        p_self_loc *= (1.0 - ssf_g(nu));
                        if (p_self_loc < 1.0e-15) {
                            return 0.0;
                        }
                    }
                }
            }
        }
    }

    int self_idx = 0;
    const auto centers = gather_ssf_centers_fast(pre, owner_atom, r_point, self_idx);
    const std::size_t m = centers.size();
    if (m <= 1) {
        return 1.0;
    }

    std::vector<double> dist_r(m, 0.0);
    std::size_t closest_u = 0;
    double d_min = std::numeric_limits<double>::max();
    for (std::size_t c = 0; c < m; ++c) {
        const double dx = r_point[0] - centers[c].pos[0];
        const double dy = r_point[1] - centers[c].pos[1];
        const double dz = r_point[2] - centers[c].pos[2];
        const double dc = std::sqrt(dx * dx + dy * dy + dz * dz);
        dist_r[c] = dc;
        if (dc < d_min) {
            d_min = dc;
            closest_u = c;
        }
    }

    auto pair_factor = [&](std::size_t c, std::size_t d) -> double {
        const double ux = centers[c].pos[0] - centers[d].pos[0];
        const double uy = centers[c].pos[1] - centers[d].pos[1];
        const double uz = centers[c].pos[2] - centers[d].pos[2];
        const double Rcd = std::sqrt(ux * ux + uy * uy + uz * uz);
        if (Rcd < 1.0e-14) {
            return 1.0;
        }
        const double mu = (dist_r[c] - dist_r[d]) / Rcd;
        const double a_cd = pre.a_shift[static_cast<std::size_t>(
            centers[c].orig_atom * pre.n_atoms + centers[d].orig_atom)];
        const double nu = mu + a_cd * (1.0 - mu * mu);
        return 1.0 - ssf_g(nu);
    };

    const std::size_t self_u = static_cast<std::size_t>(self_idx);
    double p_self = 1.0;
    if (closest_u != self_u) {
        p_self *= pair_factor(self_u, closest_u);
        if (p_self < 1.0e-15) {
            return 0.0;
        }
    }
    for (std::size_t d = 0; d < m; ++d) {
        if (d == self_u || d == closest_u) {
            continue;
        }
        p_self *= pair_factor(self_u, d);
        if (p_self < 1.0e-15) {
            return 0.0;
        }
    }

    double sum_P = p_self;
    for (std::size_t c = 0; c < m; ++c) {
        if (c == self_u) {
            continue;
        }
        double pc = 1.0;
        if (closest_u != c) {
            pc *= pair_factor(c, closest_u);
            if (pc < 1.0e-16) {
                continue;
            }
        }
        for (std::size_t d = 0; d < m; ++d) {
            if (d == c || d == closest_u) {
                continue;
            }
            pc *= pair_factor(c, d);
            if (pc < 1.0e-16) {
                break;
            }
        }
        sum_P += pc;
    }
    return (sum_P > 0.0) ? (p_self / sum_P) : 0.0;
}

} // namespace

LebedevRule lebedev_rule(int n_ang) {
    if (n_ang <= 0 || n_ang > 590) {
        throw std::invalid_argument("Lebedev rule supports n_ang in [1, 590].");
    }
    if (n_ang <= 50) {
        static const LebedevRule r50 = expand_lebedev_orbits(detail::kLebedev50Orbits);
        return r50;
    }
    if (n_ang <= 110) {
        static const LebedevRule r110 = expand_lebedev_orbits(detail::kLebedev110Orbits);
        return r110;
    }
    if (n_ang <= 194) {
        static const LebedevRule r194 = expand_lebedev_orbits(detail::kLebedev194Orbits);
        return r194;
    }
    if (n_ang <= 302) {
        static const LebedevRule r302 = expand_lebedev_orbits(detail::kLebedev302Orbits);
        return r302;
    }
    if (n_ang <= 434) {
        static const LebedevRule r434 = expand_lebedev_orbits(detail::kLebedev434Orbits);
        return r434;
    }
    static const LebedevRule r590 = expand_lebedev_orbits(detail::kLebedev590Orbits);
    return r590;
}

std::pair<int, int> default_grid_counts(core::GridTier tier) noexcept {
    switch (tier) {
    case core::GridTier::Light:
        return {45, 110};
    case core::GridTier::Intermediate:
        return {65, 194};
    case core::GridTier::Tight:
        return {90, 434};
    case core::GridTier::ReallyTight:
        return {110, 590};
    }
    return {65, 194};
}

double eval_ssf_weight(const core::Structure& structure, int owner_atom,
                       const std::array<double, 3>& r_point) {
    const SSFPrecomp pre(structure);
    return eval_ssf_weight_fast(pre, owner_atom, r_point);
}

namespace {

// Quantities of one centre pair in canonical order (lo < hi): screening factor of lo against hi
// and d s_lohi / d mu (the factor of hi against lo is 1 - s_lohi).
struct SSFPairTerm {
    bool valid = false;
    double R = 0.0;
    double mu = 0.0;
    double nu = 0.0;
    double s_lohi = 1.0;
    double ds_dmu = 0.0;
    std::array<double, 3> u = {0.0, 0.0, 0.0};
};

SSFPairTerm ssf_pair_term(const SSFPrecomp& pre, const std::vector<SSFCenter>& centers,
                          const std::vector<double>& dist_r, std::size_t lo, std::size_t hi) {
    SSFPairTerm t;
    t.u = {centers[lo].pos[0] - centers[hi].pos[0], centers[lo].pos[1] - centers[hi].pos[1],
           centers[lo].pos[2] - centers[hi].pos[2]};
    t.R = std::sqrt(t.u[0] * t.u[0] + t.u[1] * t.u[1] + t.u[2] * t.u[2]);
    if (t.R < 1.0e-14) {
        return t;
    }
    t.valid = true;
    t.mu = (dist_r[lo] - dist_r[hi]) / t.R;
    const double a_cd = pre.a_shift[static_cast<std::size_t>(centers[lo].orig_atom * pre.n_atoms +
                                                             centers[hi].orig_atom)];
    t.nu = t.mu + a_cd * (1.0 - t.mu * t.mu);
    double ds_dnu = 0.0;
    t.s_lohi = ssf_s_and_deriv(t.nu, ds_dnu);
    t.ds_dmu = ds_dnu * (1.0 - 2.0 * a_cd * t.mu);
    return t;
}

// SSF weight of owner_atom at r_point; adds c_w * d w / d R_K to d_pos_acc[K] and
// c_w * d w / d eps_{al,be} to strain_acc[3 al + be].
//
// Only centres with a non-zero cell function P_c, and the pairs in the switching region that touch
// them, contribute: a centre with an exactly zero factor (nu >= a) has P_c = 0 and no derivative.
// Each P_c is the product over partners in ascending order, as in the dense formulation.
double ssf_weight_grad_accumulate(const SSFPrecomp& pre, int owner_atom,
                                  const std::array<double, 3>& r_point, double c_w,
                                  std::array<double, 3>* d_pos_acc, double* strain_acc) {
    if (ssf_core_unit(pre, owner_atom, r_point)) {
        return 1.0;
    }
    int self_idx = 0;
    const auto centers = gather_ssf_centers_fast(pre, owner_atom, r_point, self_idx);
    const std::size_t m = centers.size();
    if (m <= 1) {
        return 1.0;
    }

    std::vector<std::array<double, 3>> rp_diff(m);
    std::vector<double> dist_r(m, 0.0);
    std::size_t closest = 0;
    for (std::size_t c = 0; c < m; ++c) {
        rp_diff[c] = {r_point[0] - centers[c].pos[0], r_point[1] - centers[c].pos[1],
                      r_point[2] - centers[c].pos[2]};
        dist_r[c] = std::sqrt(rp_diff[c][0] * rp_diff[c][0] + rp_diff[c][1] * rp_diff[c][1] +
                              rp_diff[c][2] * rp_diff[c][2]);
        if (dist_r[c] < dist_r[closest]) {
            closest = c;
        }
    }
    const auto self_u = static_cast<std::size_t>(self_idx);

    // Exact core-sphere exit: nu(self, d) <= -a for every neighbour d gives w_self == 1 with
    // vanishing derivatives.
    {
        bool core_unit = true;
        for (std::size_t d = 0; d < m; ++d) {
            if (d == self_u) {
                continue;
            }
            const double ux = centers[self_u].pos[0] - centers[d].pos[0];
            const double uy = centers[self_u].pos[1] - centers[d].pos[1];
            const double uz = centers[self_u].pos[2] - centers[d].pos[2];
            const double Rcd = std::sqrt(ux * ux + uy * uy + uz * uz);
            if (Rcd < 1.0e-14) {
                continue;
            }
            const double mu = (dist_r[self_u] - dist_r[d]) / Rcd;
            const double a_sd = pre.a_shift[static_cast<std::size_t>(owner_atom * pre.n_atoms +
                                                                     centers[d].orig_atom)];
            const double nu = mu + a_sd * (1.0 - mu * mu);
            if (nu > -kSsfA) {
                core_unit = false;
                break;
            }
        }
        if (core_unit) {
            return 1.0;
        }
    }

    auto factor_of = [](std::size_t c, std::size_t lo, const SSFPairTerm& t) {
        return (c == lo) ? t.s_lohi : 1.0 - t.s_lohi;
    };

    // Cell functions. A centre whose factor against the closest centre is exactly zero has
    // P_c == 0 (screened); the others get the full product, stopping at an exact zero.
    std::vector<double> P(m, 0.0);
    std::vector<char> active(m, 0); // P_c computed without a factor <= 1e-30
    for (std::size_t c = 0; c < m; ++c) {
        if (c != closest) {
            const std::size_t lo = std::min(c, closest);
            const std::size_t hi = std::max(c, closest);
            const SSFPairTerm t = ssf_pair_term(pre, centers, dist_r, lo, hi);
            if (t.valid && factor_of(c, lo, t) == 0.0) {
                continue;
            }
        }
        double p = 1.0;
        int zero_cnt = 0;
        for (std::size_t d = 0; d < m; ++d) {
            if (d == c) {
                continue;
            }
            const std::size_t lo = std::min(c, d);
            const std::size_t hi = std::max(c, d);
            const SSFPairTerm t = ssf_pair_term(pre, centers, dist_r, lo, hi);
            if (!t.valid) {
                continue;
            }
            const double f = factor_of(c, lo, t);
            p *= f;
            if (!(f > 1.0e-30)) {
                ++zero_cnt;
                if (f == 0.0) {
                    break;
                }
            }
        }
        P[c] = p;
        active[c] = static_cast<char>(zero_cnt == 0);
    }

    double sum_P = 0.0;
    for (double val : P) {
        sum_P += val;
    }
    if (sum_P <= 0.0) {
        return 0.0;
    }
    const double w_self = P[self_u] / sum_P;
    if (d_pos_acc == nullptr && strain_acc == nullptr) {
        return w_self;
    }

    auto bar_P = [&](std::size_t c) { return ((c == self_u) ? 1.0 - w_self : -w_self) / sum_P; };
    // P_c without its factor s against one partner (zero unless c is active)
    auto prod_without = [&](std::size_t c, double s_val) {
        return (active[c] != 0 && s_val > 1.0e-12) ? (P[c] / s_val) : 0.0;
    };

    std::vector<double> bar_r(m, 0.0);
    const auto& r_owner = centers[self_u].pos;
    const auto ao = static_cast<std::size_t>(owner_atom);

    for (std::size_t a = 0; a < m; ++a) {
        if (active[a] == 0) {
            continue;
        }
        for (std::size_t d = 0; d < m; ++d) {
            if (d == a || (active[d] != 0 && d < a)) {
                continue; // pairs of two active centres once, from the smaller index
            }
            const std::size_t lo = std::min(a, d);
            const std::size_t hi = std::max(a, d);
            const SSFPairTerm t = ssf_pair_term(pre, centers, dist_r, lo, hi);
            if (!t.valid || std::abs(t.nu) >= kSsfA) {
                continue;
            }
            const double s_lohi = t.s_lohi;
            const double s_hilo = 1.0 - s_lohi;
            const double bar_mu =
                (bar_P(lo) * prod_without(lo, s_lohi) - bar_P(hi) * prod_without(hi, s_hilo)) *
                t.ds_dmu;
            bar_r[lo] += bar_mu / t.R;
            bar_r[hi] -= bar_mu / t.R;
            const double h_coeff = c_w * (-bar_mu * t.mu / t.R) / t.R;
            const std::array<double, 3> hvec = {h_coeff * t.u[0], h_coeff * t.u[1],
                                                h_coeff * t.u[2]};
            if (d_pos_acc != nullptr) {
                const auto al = static_cast<std::size_t>(centers[lo].orig_atom);
                const auto ah = static_cast<std::size_t>(centers[hi].orig_atom);
                for (std::size_t k = 0; k < 3; ++k) {
                    d_pos_acc[al][k] += hvec[k];
                    d_pos_acc[ah][k] -= hvec[k];
                }
            }
            if (strain_acc != nullptr) {
                for (std::size_t al = 0; al < 3; ++al) {
                    for (std::size_t be = 0; be < 3; ++be) {
                        strain_acc[3 * al + be] += hvec[al] * t.u[be];
                    }
                }
            }
        }
    }

    for (std::size_t c = 0; c < m; ++c) {
        if (dist_r[c] < 1.0e-14 || bar_r[c] == 0.0) {
            continue;
        }
        const double g_coeff = c_w * bar_r[c] / dist_r[c];
        const std::array<double, 3> gvec = {g_coeff * rp_diff[c][0], g_coeff * rp_diff[c][1],
                                            g_coeff * rp_diff[c][2]};
        if (d_pos_acc != nullptr) {
            const auto ac = static_cast<std::size_t>(centers[c].orig_atom);
            for (std::size_t k = 0; k < 3; ++k) {
                d_pos_acc[ao][k] += gvec[k];
                d_pos_acc[ac][k] -= gvec[k];
            }
        }
        if (strain_acc != nullptr) {
            // Under strain (I+eps): r_p - R_c = u_p + (I+eps)(R_owner - R_c)
            const std::array<double, 3> oc = {r_owner[0] - centers[c].pos[0],
                                              r_owner[1] - centers[c].pos[1],
                                              r_owner[2] - centers[c].pos[2]};
            for (std::size_t al = 0; al < 3; ++al) {
                for (std::size_t be = 0; be < 3; ++be) {
                    strain_acc[3 * al + be] += gvec[al] * oc[be];
                }
            }
        }
    }
    return w_self;
}

} // namespace

SSFDerivativeResult eval_ssf_weight_and_grad(const core::Structure& structure, int owner_atom,
                                             const std::array<double, 3>& r_point) {
    SSFDerivativeResult out;
    out.d_pos.assign(static_cast<std::size_t>(structure.n_atoms()), {0.0, 0.0, 0.0});
    const SSFPrecomp pre(structure);
    out.weight = ssf_weight_grad_accumulate(pre, owner_atom, r_point, 1.0, out.d_pos.data(),
                                            out.d_strain.data());
    return out;
}

SSFGradientSum contract_ssf_weight_gradients(const core::Structure& structure,
                                             const BeckeGrid& grid,
                                             const std::vector<double>& coeff) {
    if (coeff.size() != static_cast<std::size_t>(grid.n_points)) {
        throw std::invalid_argument("contract_ssf_weight_gradients: coeff length != n_points.");
    }
    const auto nat_u = static_cast<std::size_t>(structure.n_atoms());
    const SSFPrecomp pre(structure);
    const std::int64_t n_chunks =
        std::min<std::int64_t>(std::max<std::int64_t>(1, grid.n_points), 256);
    struct Chunk {
        std::vector<std::array<double, 3>> d_pos;
        std::array<double, 9> d_strain{};
    };
    std::vector<Chunk> chunks(static_cast<std::size_t>(n_chunks));
    for (auto& ch : chunks) {
        ch.d_pos.assign(nat_u, {0.0, 0.0, 0.0});
    }
    Kokkos::parallel_for(
        "siesta_kokkos_ssf_gradient_sum",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_chunks),
        [&](const std::int64_t cid) {
            auto& ch = chunks[static_cast<std::size_t>(cid)];
            const std::int64_t p_beg = (cid * grid.n_points) / n_chunks;
            const std::int64_t p_end = ((cid + 1) * grid.n_points) / n_chunks;
            for (std::int64_t p = p_beg; p < p_end; ++p) {
                const auto pu = static_cast<std::size_t>(p);
                if (std::abs(coeff[pu]) < 1.0e-18) {
                    continue;
                }
                (void)ssf_weight_grad_accumulate(pre, grid.atom_of_point[pu], grid.coords[pu],
                                                 coeff[pu], ch.d_pos.data(), ch.d_strain.data());
            }
        });
    Kokkos::fence();

    SSFGradientSum out;
    out.d_pos.assign(nat_u, {0.0, 0.0, 0.0});
    for (const auto& ch : chunks) {
        for (std::size_t k = 0; k < nat_u; ++k) {
            for (std::size_t x = 0; x < 3; ++x) {
                out.d_pos[k][x] += ch.d_pos[k][x];
            }
        }
        for (std::size_t x = 0; x < 9; ++x) {
            out.d_strain[x] += ch.d_strain[x];
        }
    }
    return out;
}

BeckeGridGenerator::BeckeGridGenerator(int n_rad_override, int n_ang_override, int max_batch_size)
    : n_rad_override_(n_rad_override), n_ang_override_(n_ang_override),
      max_batch_size_(max_batch_size) {
    if (n_rad_override_ < 0 || n_ang_override_ < 0 || max_batch_size_ <= 0) {
        throw std::invalid_argument(
            "BeckeGridGenerator requires non-negative overrides and max_batch_size > 0.");
    }
}

namespace {

BeckeGrid build_becke_grid_impl(const core::Structure& structure, const core::BasisData& basis,
                                const core::SCFConfig& config, int n_rad_override,
                                int n_ang_override, int max_batch_size, bool is_irreducible,
                                const std::vector<int>& active_atoms,
                                const std::vector<double>& atom_weight_scale) {
    structure.validate();
    basis.validate();
    config.validate();

    const auto [def_rad, def_ang] = default_grid_counts(config.grid_tier);
    const int n_rad = (n_rad_override > 0) ? n_rad_override : def_rad;
    const int n_ang = (n_ang_override > 0) ? n_ang_override : def_ang;
    const LebedevRule leb = lebedev_rule(n_ang);
    const int n_ang_actual = leb.order;

    const int n_atoms = structure.n_atoms();
    BeckeGrid grid;
    grid.is_irreducible = is_irreducible;
    grid.active_atoms = active_atoms;
    grid.atom_weight_scale = atom_weight_scale;
    grid.atom_r.resize(static_cast<std::size_t>(n_atoms));
    grid.atom_w_rad.resize(static_cast<std::size_t>(n_atoms));
    grid.atom_alpha.resize(static_cast<std::size_t>(n_atoms), 5.0);
    grid.atom_n_rad.assign(static_cast<std::size_t>(n_atoms), n_rad);
    grid.atom_n_ang.assign(static_cast<std::size_t>(n_atoms), n_ang_actual);
    grid.atom_shell_point_idx.resize(static_cast<std::size_t>(n_atoms));

    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto iu = static_cast<std::size_t>(ia);
        const int z = structure.atomic_numbers[iu];
        const double alpha = (z <= 10) ? 5.0 : 7.0;
        grid.atom_alpha[iu] = alpha;
        grid.atom_r[iu].resize(static_cast<std::size_t>(n_rad));
        grid.atom_w_rad[iu].resize(static_cast<std::size_t>(n_rad));
        for (int ir = 0; ir < n_rad; ++ir) {
            const double x = static_cast<double>(ir + 1) / static_cast<double>(n_rad + 1);
            const double x2 = x * x;
            const double x3 = x2 * x;
            const double omx3 = 1.0 - x3;
            const double r = -alpha * std::log(omx3);
            const double dr_dx = 3.0 * alpha * x2 / omx3;
            const double dx = 1.0 / static_cast<double>(n_rad + 1);
            grid.atom_r[iu][static_cast<std::size_t>(ir)] = r;
            grid.atom_w_rad[iu][static_cast<std::size_t>(ir)] = r * r * dr_dx * dx;
        }
        grid.atom_shell_point_idx[iu].assign(static_cast<std::size_t>(n_rad * n_ang_actual), -1);
    }

    // Generate raw points per (active atom, radial shell) in parallel, then merge deterministically
    struct RawShellPoints {
        std::vector<std::array<double, 3>> coords;
        std::vector<double> weights;
        std::vector<double> ssf_weights;
        std::vector<int> ir_idx;
        std::vector<int> ia_idx;
        std::vector<std::int64_t> local_map;
    };
    const int n_act = static_cast<int>(active_atoms.size());
    const std::int64_t n_shells =
        static_cast<std::int64_t>(n_act) * static_cast<std::int64_t>(n_rad);
    std::vector<RawShellPoints> per_shell(static_cast<std::size_t>(n_shells));
    const SSFPrecomp ssf_pre(structure);

    Kokkos::parallel_for(
        "siesta_kokkos_becke_atoms",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_shells),
        [&](const std::int64_t sid) {
            const int act_idx = static_cast<int>(sid / n_rad);
            const int ia = active_atoms[static_cast<std::size_t>(act_idx)];
            const int ir = static_cast<int>(sid % n_rad);
            const auto iu = static_cast<std::size_t>(ia);
            const auto iru = static_cast<std::size_t>(ir);
            const auto& r_atom = structure.positions[iu];
            auto& out = per_shell[static_cast<std::size_t>(sid)];
            out.local_map.assign(static_cast<std::size_t>(n_ang_actual), -1);
            out.coords.reserve(static_cast<std::size_t>(n_ang_actual));
            out.weights.reserve(static_cast<std::size_t>(n_ang_actual));
            out.ssf_weights.reserve(static_cast<std::size_t>(n_ang_actual));
            out.ir_idx.reserve(static_cast<std::size_t>(n_ang_actual));
            out.ia_idx.reserve(static_cast<std::size_t>(n_ang_actual));

            const double r = grid.atom_r[iu][iru];
            const double w_rad = grid.atom_w_rad[iu][iru];
            const double scale = atom_weight_scale[iu];
            for (int kang = 0; kang < n_ang_actual; ++kang) {
                const auto ku = static_cast<std::size_t>(kang);
                const std::array<double, 3> pt = {r_atom[0] + r * leb.coords[ku][0],
                                                  r_atom[1] + r * leb.coords[ku][1],
                                                  r_atom[2] + r * leb.coords[ku][2]};
                const double w_ssf = eval_ssf_weight_fast(ssf_pre, ia, pt);
                if (w_ssf < 1.0e-14) {
                    continue;
                }
                const double w_tot = scale * w_rad * leb.weights[ku] * w_ssf;
                const auto local_id = static_cast<std::int64_t>(out.coords.size());
                out.local_map[ku] = local_id;
                out.coords.push_back(pt);
                out.weights.push_back(w_tot);
                out.ssf_weights.push_back(w_ssf);
                out.ir_idx.push_back(ir);
                out.ia_idx.push_back(kang);
            }
        });
    Kokkos::fence();

    std::vector<std::int64_t> act_offsets(static_cast<std::size_t>(n_act + 1), 0);
    for (int a = 0; a < n_act; ++a) {
        std::int64_t cnt = 0;
        for (int ir = 0; ir < n_rad; ++ir) {
            const auto sid = static_cast<std::size_t>(a * n_rad + ir);
            cnt += static_cast<std::int64_t>(per_shell[sid].coords.size());
        }
        act_offsets[static_cast<std::size_t>(a + 1)] =
            act_offsets[static_cast<std::size_t>(a)] + cnt;
    }
    grid.n_points = act_offsets.back();
    const auto n_tot_u = static_cast<std::size_t>(grid.n_points);
    grid.coords.reserve(n_tot_u);
    grid.weights.reserve(n_tot_u);
    grid.ssf_weights.reserve(n_tot_u);
    grid.atom_of_point.reserve(n_tot_u);
    grid.rad_idx_of_point.reserve(n_tot_u);
    grid.ang_idx_of_point.reserve(n_tot_u);

    for (int a = 0; a < n_act; ++a) {
        const int ia = active_atoms[static_cast<std::size_t>(a)];
        const auto iu = static_cast<std::size_t>(ia);
        for (int ir = 0; ir < n_rad; ++ir) {
            const std::int64_t base_off = static_cast<std::int64_t>(grid.coords.size());
            const auto& src = per_shell[static_cast<std::size_t>(a * n_rad + ir)];
            grid.coords.insert(grid.coords.end(), src.coords.begin(), src.coords.end());
            grid.weights.insert(grid.weights.end(), src.weights.begin(), src.weights.end());
            grid.ssf_weights.insert(grid.ssf_weights.end(), src.ssf_weights.begin(),
                                    src.ssf_weights.end());
            grid.atom_of_point.insert(grid.atom_of_point.end(), src.coords.size(), ia);
            grid.rad_idx_of_point.insert(grid.rad_idx_of_point.end(), src.ir_idx.begin(),
                                         src.ir_idx.end());
            grid.ang_idx_of_point.insert(grid.ang_idx_of_point.end(), src.ia_idx.begin(),
                                         src.ia_idx.end());
            for (int kang = 0; kang < n_ang_actual; ++kang) {
                const auto lid = src.local_map[static_cast<std::size_t>(kang)];
                if (lid >= 0) {
                    grid.atom_shell_point_idx[iu][static_cast<std::size_t>(ir * n_ang_actual +
                                                                           kang)] = base_off + lid;
                }
            }
        }
    }

    // Group surviving points per active atom into contiguous spatial batches <= max_batch_size
    std::vector<std::int64_t> batch_beg;
    std::vector<std::int64_t> batch_end;
    for (int a = 0; a < n_act; ++a) {
        const std::int64_t beg = act_offsets[static_cast<std::size_t>(a)];
        const std::int64_t end = act_offsets[static_cast<std::size_t>(a + 1)];
        for (std::int64_t p = beg; p < end; p += max_batch_size) {
            batch_beg.push_back(p);
            batch_end.push_back(std::min(end, p + static_cast<std::int64_t>(max_batch_size)));
        }
    }

    const std::int64_t n_batches = static_cast<std::int64_t>(batch_beg.size());
    double max_rcut = 0.0;
    for (double rc : basis.rcut_of_orb) {
        max_rcut = std::max(max_rcut, rc);
    }
    double max_batch_rad = 0.0;
    std::vector<std::array<double, 3>> b_center(static_cast<std::size_t>(n_batches));
    std::vector<double> b_rad(static_cast<std::size_t>(n_batches), 0.0);
    for (std::int64_t b = 0; b < n_batches; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        double cx = 0.0, cy = 0.0, cz = 0.0;
        const std::int64_t cnt = batch_end[bu] - batch_beg[bu];
        for (std::int64_t p = batch_beg[bu]; p < batch_end[bu]; ++p) {
            const auto& pt = grid.coords[static_cast<std::size_t>(p)];
            cx += pt[0];
            cy += pt[1];
            cz += pt[2];
        }
        const double inv = 1.0 / static_cast<double>(cnt);
        cx *= inv;
        cy *= inv;
        cz *= inv;
        b_center[bu] = {cx, cy, cz};
        double r2_max = 0.0;
        for (std::int64_t p = batch_beg[bu]; p < batch_end[bu]; ++p) {
            const auto& pt = grid.coords[static_cast<std::size_t>(p)];
            const double dx = pt[0] - cx;
            const double dy = pt[1] - cy;
            const double dz = pt[2] - cz;
            r2_max = std::max(r2_max, dx * dx + dy * dy + dz * dz);
        }
        b_rad[bu] = std::sqrt(r2_max);
        max_batch_rad = std::max(max_batch_rad, b_rad[bu]);
    }

    double max_atom_norm = 0.0;
    for (const auto& rp : structure.positions) {
        max_atom_norm =
            std::max(max_atom_norm, std::sqrt(rp[0] * rp[0] + rp[1] * rp[1] + rp[2] * rp[2]));
    }
    const auto rec =
        structure.is_periodic() ? structure.reciprocal_cell() : std::array<double, 9>{};
    const auto& A = structure.cell;

    std::vector<std::vector<ActiveOrbEntry>> batch_orbs(static_cast<std::size_t>(n_batches));
    Kokkos::parallel_for(
        "siesta_kokkos_batch_orbs",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_batches),
        [&](const std::int64_t b) {
            const auto bu = static_cast<std::size_t>(b);
            const auto& c = b_center[bu];
            const double br = b_rad[bu];
            auto& active = batch_orbs[bu];

            std::array<int, 3> n_center{0, 0, 0};
            std::array<int, 3> n_half{0, 0, 0};
            if (structure.is_periodic()) {
                const double rad_search = max_rcut + br + max_atom_norm + 2.0;
                for (int alpha = 0; alpha < 3; ++alpha) {
                    if (!structure.pbc[static_cast<std::size_t>(alpha)]) {
                        continue;
                    }
                    const double bx = rec[static_cast<std::size_t>(3 * alpha + 0)];
                    const double by = rec[static_cast<std::size_t>(3 * alpha + 1)];
                    const double bz = rec[static_cast<std::size_t>(3 * alpha + 2)];
                    const double b_norm = std::sqrt(bx * bx + by * by + bz * bz);
                    const double frac = (bx * c[0] + by * c[1] + bz * c[2]) / (2.0 * core::kPi);
                    n_center[static_cast<std::size_t>(alpha)] =
                        static_cast<int>(std::llround(frac));
                    n_half[static_cast<std::size_t>(alpha)] =
                        static_cast<int>(std::ceil(rad_search * b_norm / (2.0 * core::kPi))) + 1;
                }
            }

            for (int n1 = n_center[0] - n_half[0]; n1 <= n_center[0] + n_half[0]; ++n1) {
                for (int n2 = n_center[1] - n_half[1]; n2 <= n_center[1] + n_half[1]; ++n2) {
                    for (int n3 = n_center[2] - n_half[2]; n3 <= n_center[2] + n_half[2]; ++n3) {
                        const double tx = n1 * A[0] + n2 * A[3] + n3 * A[6];
                        const double ty = n1 * A[1] + n2 * A[4] + n3 * A[7];
                        const double tz = n1 * A[2] + n2 * A[5] + n3 * A[8];
                        for (int mu = 0; mu < basis.n_orb; ++mu) {
                            const auto muu = static_cast<std::size_t>(mu);
                            const int ia = basis.atom_of_orb[muu];
                            const auto& ra = structure.positions[static_cast<std::size_t>(ia)];
                            const double dx = (ra[0] + tx) - c[0];
                            const double dy = (ra[1] + ty) - c[1];
                            const double dz = (ra[2] + tz) - c[2];
                            const double lim = br + basis.rcut_of_orb[muu];
                            if (dx * dx + dy * dy + dz * dz <= lim * lim) {
                                active.push_back({mu, {n1, n2, n3}});
                            }
                        }
                    }
                }
            }
            std::sort(active.begin(), active.end(),
                      [&](const ActiveOrbEntry& lhs, const ActiveOrbEntry& rhs) {
                          const auto lu = static_cast<std::size_t>(lhs.orb_idx);
                          const auto ru = static_cast<std::size_t>(rhs.orb_idx);
                          return std::tie(lhs.shift[0], lhs.shift[1], lhs.shift[2],
                                          basis.atom_of_orb[lu], basis.l_of_orb[lu], lhs.orb_idx) <
                                 std::tie(rhs.shift[0], rhs.shift[1], rhs.shift[2],
                                          basis.atom_of_orb[ru], basis.l_of_orb[ru], rhs.orb_idx);
                      });
        });
    Kokkos::fence();

    grid.batch_plan.n_batches = n_batches;
    grid.batch_plan.n_points_total = grid.n_points;
    grid.batch_plan.max_batch_size = max_batch_size;
    grid.batch_plan.batch_point_offsets.resize(static_cast<std::size_t>(n_batches + 1), 0);
    grid.batch_plan.batch_orb_offsets.resize(static_cast<std::size_t>(n_batches + 1), 0);
    for (std::int64_t b = 0; b < n_batches; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        grid.batch_plan.batch_point_offsets[bu + 1] = batch_end[bu];
        grid.batch_plan.batch_orb_offsets[bu + 1] =
            grid.batch_plan.batch_orb_offsets[bu] +
            static_cast<std::int64_t>(batch_orbs[bu].size());
    }
    const auto n_act_tot = static_cast<std::size_t>(grid.batch_plan.batch_orb_offsets.back());
    grid.batch_plan.active_orbs.reserve(n_act_tot);
    grid.batch_active_orbs.reserve(n_act_tot);
    for (std::int64_t b = 0; b < n_batches; ++b) {
        for (const auto& entry : batch_orbs[static_cast<std::size_t>(b)]) {
            grid.batch_plan.active_orbs.push_back(entry.orb_idx);
            grid.batch_active_orbs.push_back(entry);
        }
    }
    grid.batch_plan.sync_to_device();
    return grid;
}

} // namespace

BeckeGrid BeckeGridGenerator::build_becke_grid(const core::Structure& structure,
                                               const core::BasisData& basis,
                                               const core::SCFConfig& config) const {
    const int n_atoms = structure.n_atoms();
    std::vector<int> act(static_cast<std::size_t>(n_atoms));
    for (int ia = 0; ia < n_atoms; ++ia) {
        act[static_cast<std::size_t>(ia)] = ia;
    }
    const std::vector<double> scale(static_cast<std::size_t>(n_atoms), 1.0);
    return build_becke_grid_impl(structure, basis, config, n_rad_override_, n_ang_override_,
                                 max_batch_size_, false, act, scale);
}

BeckeGrid BeckeGridGenerator::build_irreducible_becke_grid(
    const core::Structure& structure, const core::BasisData& basis, const core::SCFConfig& config,
    const std::vector<int>& irred_atoms, const std::vector<int>& irred_multiplicity) const {
    structure.validate();
    if (irred_atoms.size() != irred_multiplicity.size() || irred_atoms.empty()) {
        throw std::invalid_argument("build_irreducible_becke_grid requires non-empty matching "
                                    "irred_atoms and multiplicity.");
    }
    const int n_atoms = structure.n_atoms();
    std::vector<double> scale(static_cast<std::size_t>(n_atoms), 0.0);
    for (std::size_t u = 0; u < irred_atoms.size(); ++u) {
        const int ia = irred_atoms[u];
        const int mult = irred_multiplicity[u];
        if (ia < 0 || ia >= n_atoms || mult < 1) {
            throw std::invalid_argument("Invalid atom index or multiplicity in irreducible grid.");
        }
        scale[static_cast<std::size_t>(ia)] = static_cast<double>(mult);
    }
    return build_becke_grid_impl(structure, basis, config, n_rad_override_, n_ang_override_,
                                 max_batch_size_, true, irred_atoms, scale);
}

core::GridBatchPlan BeckeGridGenerator::build_batch_plan(const core::Structure& structure,
                                                         const core::BasisData& basis,
                                                         const core::SCFConfig& config) const {
    return build_becke_grid(structure, basis, config).batch_plan;
}

} // namespace siesta_kokkos::grid
