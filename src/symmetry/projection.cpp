/**
 * @file projection.cpp
 * @brief Implementation of Fibonacci Wigner-D, Shepperd SU(2), CSR closure, and ELL projection.
 */

#include "siesta_kokkos/symmetry/projection.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/math_utils.hpp"
#include "siesta_kokkos/integrals/neighbor_list.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <vector>

/// @cond
extern "C" {
void dgels_(const char* trans, const int* m, const int* n, const int* nrhs, double* a,
            const int* lda, double* b, const int* ldb, double* work, const int* lwork, int* info);
}
/// @endcond

namespace siesta_kokkos::symmetry {

namespace {

using Triplet = std::tuple<std::int64_t, std::int64_t, double>;

struct BlockKey {
    int sh1 = 0;
    int sh2 = 0;
    int n1 = 0;
    int n2 = 0;
    int n3 = 0;

    bool operator<(const BlockKey& o) const noexcept {
        return std::tie(sh1, sh2, n1, n2, n3) < std::tie(o.sh1, o.sh2, o.n1, o.n2, o.n3);
    }
    bool operator==(const BlockKey& o) const noexcept {
        return std::tie(sh1, sh2, n1, n2, n3) == std::tie(o.sh1, o.sh2, o.n1, o.n2, o.n3);
    }
};

/// Hash functor for \c BlockKey used by the orbit-wise CSR closure.
struct BlockKeyHash {
    std::size_t operator()(const BlockKey& k) const noexcept {
        std::uint64_t h = 1469598103934665603ULL;
        for (const int v : {k.sh1, k.sh2, k.n1, k.n2, k.n3}) {
            h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(v));
            h *= 1099511628211ULL;
            h ^= h >> 29U;
        }
        return static_cast<std::size_t>(h);
    }
};

struct EdgeSortKey {
    int mu = 0;
    std::int64_t nu = 0;
    int n1 = 0;
    int n2 = 0;
    int n3 = 0;

    bool operator<(const EdgeSortKey& o) const noexcept {
        return std::tie(mu, nu, n1, n2, n3) < std::tie(o.mu, o.nu, o.n1, o.n2, o.n3);
    }
    bool operator==(const EdgeSortKey& o) const noexcept {
        return std::tie(mu, nu, n1, n2, n3) == std::tie(o.mu, o.nu, o.n1, o.n2, o.n3);
    }
};

std::array<int, 3> transform_shift(const SpaceGroupData& sg, int s, int ia1, int ia2, int t1,
                                   int t2, int t3) noexcept {
    const auto su = static_cast<std::size_t>(s);
    const auto nat_u = static_cast<std::size_t>(sg.n_atoms);
    const auto& w = sg.rotations_frac[su];
    const auto& tr1 = sg.atom_translation[su * nat_u + static_cast<std::size_t>(ia1)];
    const auto& tr2 = sg.atom_translation[su * nat_u + static_cast<std::size_t>(ia2)];
    return {w[0] * t1 + w[1] * t2 + w[2] * t3 + tr2[0] - tr1[0],
            w[3] * t1 + w[4] * t2 + w[5] * t3 + tr2[1] - tr1[1],
            w[6] * t1 + w[7] * t2 + w[8] * t3 + tr2[2] - tr1[2]};
}

} // namespace

const double* WignerDTable::block(int l, int op) const noexcept {
    const int dim = 2 * l + 1;
    return &mats[static_cast<std::size_t>(l)][static_cast<std::size_t>(op * dim * dim)];
}

BasisShellLayout extract_basis_shells(const core::BasisData& basis, const SpaceGroupData* sg) {
    basis.validate();
    BasisShellLayout layout;
    layout.orb_to_shell.assign(static_cast<std::size_t>(basis.n_orb), -1);

    int max_atom = -1;
    for (int ia : basis.atom_of_orb) {
        max_atom = std::max(max_atom, ia);
    }
    if (sg != nullptr) {
        sg->validate();
        max_atom = std::max(max_atom, sg->n_atoms - 1);
    }
    layout.atom_shells.resize(static_cast<std::size_t>(std::max(0, max_atom + 1)));

    int mu = 0;
    while (mu < basis.n_orb) {
        const auto muu = static_cast<std::size_t>(mu);
        const int ia = basis.atom_of_orb[muu];
        const int l = basis.l_of_orb[muu];
        const int zeta = basis.zeta_of_orb[muu];
        const int is_core = basis.is_core_orb[muu];
        const int dim = 2 * l + 1;
        if (mu + dim > basis.n_orb) {
            throw std::invalid_argument("Truncated orbital angular shell in BasisData.");
        }
        for (int off = 0; off < dim; ++off) {
            const auto ou = static_cast<std::size_t>(mu + off);
            if (basis.atom_of_orb[ou] != ia || basis.l_of_orb[ou] != l ||
                basis.zeta_of_orb[ou] != zeta || basis.is_core_orb[ou] != is_core ||
                basis.m_of_orb[ou] != (-l + off)) {
                throw std::invalid_argument(
                    "BasisData orbitals are not ordered sequentially as m = -l .. +l per shell.");
            }
        }
        const int sh_idx = static_cast<int>(layout.shells.size());
        auto& atom_vec = layout.atom_shells[static_cast<std::size_t>(ia)];
        const int local_idx = static_cast<int>(atom_vec.size());
        atom_vec.push_back(sh_idx);
        layout.shells.push_back({ia, l, zeta, is_core, mu, local_idx});
        for (int off = 0; off < dim; ++off) {
            layout.orb_to_shell[static_cast<std::size_t>(mu + off)] = sh_idx;
        }
        mu += dim;
    }

    if (sg != nullptr) {
        const auto nat_u = static_cast<std::size_t>(sg->n_atoms);
        for (int s = 0; s < sg->n_ops; ++s) {
            const auto su = static_cast<std::size_t>(s);
            for (int ia = 0; ia < sg->n_atoms; ++ia) {
                const int ja = sg->atom_map[su * nat_u + static_cast<std::size_t>(ia)];
                const auto& sh_i = layout.atom_shells[static_cast<std::size_t>(ia)];
                const auto& sh_j = layout.atom_shells[static_cast<std::size_t>(ja)];
                if (sh_i.size() != sh_j.size()) {
                    throw std::invalid_argument(
                        "Symmetry-mapped atoms have differing basis shell counts.");
                }
                for (std::size_t k = 0; k < sh_i.size(); ++k) {
                    const auto& a = layout.shells[static_cast<std::size_t>(sh_i[k])];
                    const auto& b = layout.shells[static_cast<std::size_t>(sh_j[k])];
                    if (a.l != b.l || a.zeta != b.zeta || a.is_core != b.is_core) {
                        throw std::invalid_argument(
                            "Symmetry-mapped atoms have incompatible basis shell metadata.");
                    }
                }
            }
        }
    }
    return layout;
}

WignerDTable compute_wigner_d_matrices(const SpaceGroupData& sg, int l_max, int n_fib_pts,
                                       double orth_tol) {
    sg.validate();
    if (l_max < 0 || l_max > core::kMaxHarmonicL) {
        throw std::invalid_argument("compute_wigner_d_matrices requires 0 <= l_max <= 10.");
    }
    if (n_fib_pts <= 0) {
        const int min_need = (2 * l_max + 1) * (2 * l_max + 1);
        n_fib_pts = std::max(16, min_need);
    }

    const double golden = core::kPi * (3.0 - std::sqrt(5.0));
    std::vector<std::array<double, 3>> pts(static_cast<std::size_t>(n_fib_pts));
    for (int i = 0; i < n_fib_pts; ++i) {
        const double idx = static_cast<double>(i) + 0.5;
        const double z = 1.0 - 2.0 * idx / static_cast<double>(n_fib_pts);
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        const double phi = golden * idx;
        pts[static_cast<std::size_t>(i)] = {r * std::cos(phi), r * std::sin(phi), z};
    }

    const int n_lm_tot = (l_max + 1) * (l_max + 1);
    std::vector<double> y_src_all(static_cast<std::size_t>(n_fib_pts * n_lm_tot), 0.0);
    std::vector<double> c_buf(static_cast<std::size_t>(n_lm_tot), 0.0);
    for (int p = 0; p < n_fib_pts; ++p) {
        const auto pu = static_cast<std::size_t>(p);
        core::real_solid_harmonics_and_grad(pts[pu][0], pts[pu][1], pts[pu][2], l_max, c_buf.data(),
                                            nullptr);
        for (int lm = 0; lm < n_lm_tot; ++lm) {
            y_src_all[pu * static_cast<std::size_t>(n_lm_tot) + static_cast<std::size_t>(lm)] =
                c_buf[static_cast<std::size_t>(lm)];
        }
    }

    WignerDTable tbl;
    tbl.n_ops = sg.n_ops;
    tbl.l_max = l_max;
    tbl.mats.resize(static_cast<std::size_t>(l_max + 1));

    std::vector<double> y_rot_all(static_cast<std::size_t>(n_fib_pts * n_lm_tot), 0.0);
    for (int l = 0; l <= l_max; ++l) {
        const int dim = 2 * l + 1;
        tbl.mats[static_cast<std::size_t>(l)].assign(static_cast<std::size_t>(sg.n_ops * dim * dim),
                                                     0.0);
    }

    for (int s = 0; s < sg.n_ops; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const auto& C = sg.rotations_cart[su];
        if (s == 0) {
            for (int l = 0; l <= l_max; ++l) {
                const int dim = 2 * l + 1;
                double* d_dst = &tbl.mats[static_cast<std::size_t>(l)][0];
                for (int i = 0; i < dim; ++i) {
                    d_dst[static_cast<std::size_t>(i * dim + i)] = 1.0;
                }
            }
            continue;
        }

        for (int p = 0; p < n_fib_pts; ++p) {
            const auto pu = static_cast<std::size_t>(p);
            // Active transform argument: u_rot = C^T u (pts @ C row-wise)
            const double rx = pts[pu][0] * C[0] + pts[pu][1] * C[3] + pts[pu][2] * C[6];
            const double ry = pts[pu][0] * C[1] + pts[pu][1] * C[4] + pts[pu][2] * C[7];
            const double rz = pts[pu][0] * C[2] + pts[pu][1] * C[5] + pts[pu][2] * C[8];
            core::real_solid_harmonics_and_grad(rx, ry, rz, l_max, c_buf.data(), nullptr);
            for (int lm = 0; lm < n_lm_tot; ++lm) {
                y_rot_all[pu * static_cast<std::size_t>(n_lm_tot) + static_cast<std::size_t>(lm)] =
                    c_buf[static_cast<std::size_t>(lm)];
            }
        }

        for (int l = 0; l <= l_max; ++l) {
            const int dim = 2 * l + 1;
            const int lm0 = l * l;
            std::vector<double> a_col(static_cast<std::size_t>(n_fib_pts * dim));
            std::vector<double> b_col(static_cast<std::size_t>(n_fib_pts * dim));
            for (int c = 0; c < dim; ++c) {
                for (int p = 0; p < n_fib_pts; ++p) {
                    const std::size_t src_off = static_cast<std::size_t>(p * n_lm_tot + lm0 + c);
                    const std::size_t dst_off = static_cast<std::size_t>(p + n_fib_pts * c);
                    a_col[dst_off] = y_src_all[src_off];
                    b_col[dst_off] = y_rot_all[src_off];
                }
            }

            int info = 0;
            int lwork = -1;
            double wk_opt = 0.0;
            dgels_("N", &n_fib_pts, &dim, &dim, a_col.data(), &n_fib_pts, b_col.data(), &n_fib_pts,
                   &wk_opt, &lwork, &info);
            if (info != 0) {
                throw std::runtime_error("LAPACK dgels workspace query failed in Wigner-D solve.");
            }
            lwork = std::max(1, static_cast<int>(wk_opt) + 1);
            std::vector<double> work(static_cast<std::size_t>(lwork));
            dgels_("N", &n_fib_pts, &dim, &dim, a_col.data(), &n_fib_pts, b_col.data(), &n_fib_pts,
                   work.data(), &lwork, &info);
            if (info != 0) {
                throw std::runtime_error("LAPACK dgels failed in Wigner-D solve.");
            }

            double* d_dst =
                &tbl.mats[static_cast<std::size_t>(l)][static_cast<std::size_t>(s * dim * dim)];
            for (int r = 0; r < dim; ++r) {
                for (int c = 0; c < dim; ++c) {
                    d_dst[static_cast<std::size_t>(r * dim + c)] =
                        b_col[static_cast<std::size_t>(r + n_fib_pts * c)];
                }
            }

            double max_err = 0.0;
            for (int i = 0; i < dim; ++i) {
                for (int j = 0; j < dim; ++j) {
                    double dot = 0.0;
                    for (int k = 0; k < dim; ++k) {
                        dot += d_dst[static_cast<std::size_t>(i * dim + k)] *
                               d_dst[static_cast<std::size_t>(j * dim + k)];
                    }
                    const double target = (i == j) ? 1.0 : 0.0;
                    max_err = std::max(max_err, std::abs(dot - target));
                }
            }
            if (max_err > orth_tol) {
                throw std::runtime_error("Wigner-D orthogonality check failed.");
            }
        }
    }

    return tbl;
}

std::array<std::complex<double>, 4> su2_spinor_matrix(const std::array<double, 9>& rot_cart,
                                                      bool time_reversal) {
    const double det = rot_cart[0] * (rot_cart[4] * rot_cart[8] - rot_cart[5] * rot_cart[7]) -
                       rot_cart[1] * (rot_cart[3] * rot_cart[8] - rot_cart[5] * rot_cart[6]) +
                       rot_cart[2] * (rot_cart[3] * rot_cart[7] - rot_cart[4] * rot_cart[6]);
    const double sgn = (det >= 0.0) ? 1.0 : -1.0;
    const double r00 = sgn * rot_cart[0], r01 = sgn * rot_cart[1], r02 = sgn * rot_cart[2];
    const double r10 = sgn * rot_cart[3], r11 = sgn * rot_cart[4], r12 = sgn * rot_cart[5];
    const double r20 = sgn * rot_cart[6], r21 = sgn * rot_cart[7], r22 = sgn * rot_cart[8];

    const double tr = r00 + r11 + r22;
    double w = 1.0, x = 0.0, y = 0.0, z = 0.0;
    if (tr > 0.0) {
        const double s = 2.0 * std::sqrt(std::max(1.0e-16, 1.0 + tr));
        w = 0.25 * s;
        x = (r21 - r12) / s;
        y = (r02 - r20) / s;
        z = (r10 - r01) / s;
    } else if (r00 >= r11 && r00 >= r22) {
        const double s = 2.0 * std::sqrt(std::max(1.0e-16, 1.0 + r00 - r11 - r22));
        w = (r21 - r12) / s;
        x = 0.25 * s;
        y = (r01 + r10) / s;
        z = (r02 + r20) / s;
    } else if (r11 >= r22) {
        const double s = 2.0 * std::sqrt(std::max(1.0e-16, 1.0 + r11 - r00 - r22));
        w = (r02 - r20) / s;
        x = (r01 + r10) / s;
        y = 0.25 * s;
        z = (r12 + r21) / s;
    } else {
        const double s = 2.0 * std::sqrt(std::max(1.0e-16, 1.0 + r22 - r00 - r11));
        w = (r10 - r01) / s;
        x = (r02 + r20) / s;
        y = (r12 + r21) / s;
        z = 0.25 * s;
    }

    // U = w*I - i*(x*sx + y*sy + z*sz)
    std::array<std::complex<double>, 4> u{
        std::complex<double>(w, -z),
        std::complex<double>(-y, -x),
        std::complex<double>(y, -x),
        std::complex<double>(w, z),
    };
    if (time_reversal) {
        // Right-multiply by i * sigma_y = [[0, 1], [-1, 0]]
        u = {-u[1], u[0], -u[3], u[2]};
    }
    return u;
}

core::SparsePattern build_symmetry_closed_pattern(const core::Structure& structure,
                                                  const core::BasisData& basis,
                                                  const SpaceGroupData& sg,
                                                  const core::SparsePattern* base) {
    structure.validate();
    basis.validate();
    sg.validate();

    const BasisShellLayout layout = extract_basis_shells(basis, &sg);
    core::SparsePattern seed =
        (base != nullptr) ? *base : integrals::build_neighbor_pattern(structure, basis);
    seed.validate();

    if (sg.n_ops <= 1) {
        seed.is_symmetry_closed = true;
        return seed;
    }

    std::vector<BlockKey> seed_blocks;
    seed_blocks.reserve(static_cast<std::size_t>(seed.nnz) * 2U);
    for (int mu = 0; mu < basis.n_orb; ++mu) {
        const auto muu = static_cast<std::size_t>(mu);
        const int sh1 = layout.orb_to_shell[muu];
        for (std::int64_t e = seed.row_ptr[muu]; e < seed.row_ptr[muu + 1]; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const int nu = static_cast<int>(seed.col_idx[eu]);
            const int sh2 = layout.orb_to_shell[static_cast<std::size_t>(nu)];
            const int t1 = seed.cell_shifts[3 * eu + 0];
            const int t2 = seed.cell_shifts[3 * eu + 1];
            const int t3 = seed.cell_shifts[3 * eu + 2];
            seed_blocks.push_back({sh1, sh2, t1, t2, t3});
            seed_blocks.push_back({sh2, sh1, -t1, -t2, -t3});
        }
    }
    std::sort(seed_blocks.begin(), seed_blocks.end());
    seed_blocks.erase(std::unique(seed_blocks.begin(), seed_blocks.end()), seed_blocks.end());

    // Orbit-wise closure: a seed already reached as an image (or transposed image) of an earlier
    // seed has its full orbit in the set, so only orbit leaders expand |G| images. Work scales as
    // O(n_orbits * |G|) instead of O(n_seeds * |G|) followed by a global sort.
    const auto nat_u = static_cast<std::size_t>(sg.n_atoms);
    std::unordered_set<BlockKey, BlockKeyHash> closed_set;
    closed_set.reserve(seed_blocks.size() * 2U);
    for (const auto& b : seed_blocks) {
        if (closed_set.count(b) != 0U) {
            continue;
        }
        const auto& s1 = layout.shells[static_cast<std::size_t>(b.sh1)];
        const auto& s2 = layout.shells[static_cast<std::size_t>(b.sh2)];
        for (int s = 0; s < sg.n_ops; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const int ja1 = sg.atom_map[su * nat_u + static_cast<std::size_t>(s1.atom)];
            const int ja2 = sg.atom_map[su * nat_u + static_cast<std::size_t>(s2.atom)];
            const int sh1_p = layout.atom_shells[static_cast<std::size_t>(ja1)]
                                                [static_cast<std::size_t>(s1.local_index)];
            const int sh2_p = layout.atom_shells[static_cast<std::size_t>(ja2)]
                                                [static_cast<std::size_t>(s2.local_index)];
            const auto tp = transform_shift(sg, s, s1.atom, s2.atom, b.n1, b.n2, b.n3);
            closed_set.insert({sh1_p, sh2_p, tp[0], tp[1], tp[2]});
            closed_set.insert({sh2_p, sh1_p, -tp[0], -tp[1], -tp[2]});
        }
    }
    std::vector<BlockKey> closed_blocks(closed_set.begin(), closed_set.end());
    std::sort(closed_blocks.begin(), closed_blocks.end());

    std::vector<EdgeSortKey> edges;
    edges.reserve(closed_blocks.size() * 9U);
    for (const auto& b : closed_blocks) {
        const auto& s1 = layout.shells[static_cast<std::size_t>(b.sh1)];
        const auto& s2 = layout.shells[static_cast<std::size_t>(b.sh2)];
        const int d1 = 2 * s1.l + 1;
        const int d2 = 2 * s2.l + 1;
        for (int o1 = 0; o1 < d1; ++o1) {
            for (int o2 = 0; o2 < d2; ++o2) {
                edges.push_back({s1.mu_start + o1, static_cast<std::int64_t>(s2.mu_start + o2),
                                 b.n1, b.n2, b.n3});
            }
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    core::SparsePattern pat;
    pat.n_orb = static_cast<std::int64_t>(basis.n_orb);
    pat.nnz = static_cast<std::int64_t>(edges.size());
    pat.is_symmetry_closed = true;
    pat.row_ptr.assign(static_cast<std::size_t>(basis.n_orb + 1), 0);
    for (const auto& e : edges) {
        pat.row_ptr[static_cast<std::size_t>(e.mu + 1)] += 1;
    }
    for (int mu = 0; mu < basis.n_orb; ++mu) {
        pat.row_ptr[static_cast<std::size_t>(mu + 1)] += pat.row_ptr[static_cast<std::size_t>(mu)];
    }
    pat.col_idx.reserve(edges.size());
    pat.cell_shifts.reserve(edges.size() * 3U);
    for (const auto& e : edges) {
        pat.col_idx.push_back(e.nu);
        pat.cell_shifts.push_back(e.n1);
        pat.cell_shifts.push_back(e.n2);
        pat.cell_shifts.push_back(e.n3);
    }
    pat.sync_to_device();
    pat.validate();
    return pat;
}

std::vector<std::int64_t> build_transpose_edge_map(const core::SparsePattern& pattern) {
    pattern.validate();
    const auto nnz_u = static_cast<std::size_t>(pattern.nnz);
    std::vector<std::int64_t> trans(nnz_u, -1);

    for (std::int64_t mu = 0; mu < pattern.n_orb; ++mu) {
        const auto muu = static_cast<std::size_t>(mu);
        for (std::int64_t e = pattern.row_ptr[muu]; e < pattern.row_ptr[muu + 1]; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const std::int64_t nu = pattern.col_idx[eu];
            const int n1 = -pattern.cell_shifts[3 * eu + 0];
            const int n2 = -pattern.cell_shifts[3 * eu + 1];
            const int n3 = -pattern.cell_shifts[3 * eu + 2];

            const auto nuu = static_cast<std::size_t>(nu);
            std::int64_t lo = pattern.row_ptr[nuu];
            std::int64_t hi = pattern.row_ptr[nuu + 1];
            const auto target = std::tie(mu, n1, n2, n3);
            std::int64_t found = -1;
            while (lo < hi) {
                const std::int64_t mid = lo + (hi - lo) / 2;
                const auto midu = static_cast<std::size_t>(mid);
                const auto cur =
                    std::tie(pattern.col_idx[midu], pattern.cell_shifts[3 * midu + 0],
                             pattern.cell_shifts[3 * midu + 1], pattern.cell_shifts[3 * midu + 2]);
                if (cur < target) {
                    lo = mid + 1;
                } else if (cur > target) {
                    hi = mid;
                } else {
                    found = mid;
                    break;
                }
            }
            if (found < 0) {
                throw std::invalid_argument("SparsePattern is missing Hermitian transpose edge in "
                                            "build_transpose_edge_map.");
            }
            trans[eu] = found;
        }
    }
    return trans;
}

ProjectionTable compile_projection_table(const core::BasisData& basis,
                                         const core::SparsePattern& pattern,
                                         const SpaceGroupData& sg, const WignerDTable& wigner_d,
                                         int nspin, bool factor_translations) {
    basis.validate();
    pattern.validate();
    sg.validate();
    if (nspin != 1 && nspin != 2 && nspin != 4 && nspin != 8) {
        throw std::invalid_argument("compile_projection_table requires nspin in {1, 2, 4, 8}.");
    }
    if (!pattern.is_symmetry_closed && sg.n_ops > 1) {
        throw std::invalid_argument(
            "compile_projection_table requires a symmetry_closed SparsePattern.");
    }

    const int n_ch = (nspin == 1) ? 1 : ((nspin == 2) ? 2 : 6);
    const std::int64_t n_edges = pattern.nnz;
    const std::int64_t n_segments = static_cast<std::int64_t>(n_ch) * n_edges;

    ProjectionTable tbl;
    tbl.nspin = nspin;
    tbl.n_channels = n_ch;
    tbl.n_edges = n_edges;
    tbl.n_segments = n_segments;

    auto finalize_identity_orbits = [&tbl](std::int64_t n_e) {
        tbl.n_translations = 1;
        tbl.n_rep_edges = n_e;
        tbl.n_rep_segments = static_cast<std::int64_t>(tbl.n_channels) * n_e;
        tbl.trans_orbit =
            core::DualView2D<std::int64_t>("sym_trans_orbit", static_cast<std::size_t>(n_e), 1);
        tbl.rep_of_edge =
            core::DualView1D<std::int64_t>("sym_rep_of_edge", static_cast<std::size_t>(n_e));
        for (std::int64_t e = 0; e < n_e; ++e) {
            tbl.trans_orbit.h_view(e, 0) = e;
            tbl.rep_of_edge.h_view(e) = e;
        }
    };

    if (sg.n_ops == 1 || n_edges == 0) {
        finalize_identity_orbits(n_edges);
        tbl.n_coset_ops = 1;
        tbl.row_width = 1;
        tbl.src_idx =
            core::DualView2D<std::int64_t>("sym_src_idx", static_cast<std::size_t>(n_segments), 1);
        tbl.weights =
            core::DualView2D<double>("sym_weights", static_cast<std::size_t>(n_segments), 1);
        auto h_s = tbl.src_idx.h_view;
        auto h_w = tbl.weights.h_view;
        for (std::int64_t i = 0; i < n_segments; ++i) {
            h_s(i, 0) = i;
            h_w(i, 0) = 1.0;
        }
        for (auto* dv : {&tbl.trans_orbit, &tbl.src_idx}) {
            dv->modify_host();
            dv->sync_device();
        }
        tbl.rep_of_edge.modify_host();
        tbl.rep_of_edge.sync_device();
        tbl.weights.modify_host();
        tbl.weights.sync_device();
        return tbl;
    }

    const BasisShellLayout layout = extract_basis_shells(basis, &sg);
    for (const auto& sh : layout.shells) {
        if (sh.l > wigner_d.l_max) {
            throw std::invalid_argument(
                "WignerDTable l_max is smaller than orbital angular momentum.");
        }
    }

    // Group edges into shell-pair blocks (sh1, sh2, n1, n2, n3)
    struct ShellBlock {
        BlockKey key;
        int l1 = 0;
        int l2 = 0;
        std::vector<std::int64_t> edges; // (2*l1+1)*(2*l2+1) row-major
    };
    std::map<BlockKey, std::size_t> blk_lookup;
    std::vector<ShellBlock> blocks;
    for (int mu = 0; mu < basis.n_orb; ++mu) {
        const auto muu = static_cast<std::size_t>(mu);
        const int sh1 = layout.orb_to_shell[muu];
        const auto& s1 = layout.shells[static_cast<std::size_t>(sh1)];
        const int o1 = mu - s1.mu_start;
        for (std::int64_t e = pattern.row_ptr[muu]; e < pattern.row_ptr[muu + 1]; ++e) {
            const auto eu = static_cast<std::size_t>(e);
            const int nu = static_cast<int>(pattern.col_idx[eu]);
            const int sh2 = layout.orb_to_shell[static_cast<std::size_t>(nu)];
            const auto& s2 = layout.shells[static_cast<std::size_t>(sh2)];
            const int o2 = nu - s2.mu_start;
            const BlockKey bk{sh1, sh2, pattern.cell_shifts[3 * eu + 0],
                              pattern.cell_shifts[3 * eu + 1], pattern.cell_shifts[3 * eu + 2]};
            auto it = blk_lookup.find(bk);
            if (it == blk_lookup.end()) {
                ShellBlock sb;
                sb.key = bk;
                sb.l1 = s1.l;
                sb.l2 = s2.l;
                sb.edges.assign(static_cast<std::size_t>((2 * s1.l + 1) * (2 * s2.l + 1)), -1);
                it = blk_lookup.emplace(bk, blocks.size()).first;
                blocks.push_back(std::move(sb));
            }
            auto& blk = blocks[it->second];
            blk.edges[static_cast<std::size_t>(o1 * (2 * s2.l + 1) + o2)] = e;
        }
    }
    for (const auto& blk : blocks) {
        for (std::int64_t e : blk.edges) {
            if (e < 0) {
                throw std::invalid_argument(
                    "Incomplete orbital shell block in symmetry_closed SparsePattern.");
            }
        }
    }

    const auto nat_u = static_cast<std::size_t>(sg.n_atoms);
    auto image_block = [&](int s, const ShellBlock& sb) -> std::size_t {
        const auto su = static_cast<std::size_t>(s);
        const auto& s1 = layout.shells[static_cast<std::size_t>(sb.key.sh1)];
        const auto& s2 = layout.shells[static_cast<std::size_t>(sb.key.sh2)];
        const int ja1 = sg.atom_map[su * nat_u + static_cast<std::size_t>(s1.atom)];
        const int ja2 = sg.atom_map[su * nat_u + static_cast<std::size_t>(s2.atom)];
        const int sh1_p = layout.atom_shells[static_cast<std::size_t>(ja1)]
                                            [static_cast<std::size_t>(s1.local_index)];
        const int sh2_p = layout.atom_shells[static_cast<std::size_t>(ja2)]
                                            [static_cast<std::size_t>(s2.local_index)];
        const auto tp = transform_shift(sg, s, s1.atom, s2.atom, sb.key.n1, sb.key.n2, sb.key.n3);
        const auto it = blk_lookup.find(BlockKey{sh1_p, sh2_p, tp[0], tp[1], tp[2]});
        if (it == blk_lookup.end()) {
            throw std::runtime_error(
                "Missing symmetry partner orbital block in symmetry_closed SparsePattern.");
        }
        return it->second;
    };

    // Partition G into the pure-translation subgroup T (identity rotation, no time reversal) and
    // one coset representative per distinct (rotation, time-reversal) pair. Without
    // factorization, T = {identity} and every operation is its own coset representative.
    constexpr std::array<int, 9> kIdentityRot{1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::vector<int> trans_ops;
    std::vector<int> coset_ops;
    if (factor_translations) {
        std::map<std::pair<std::array<int, 9>, bool>, int> coset_seen;
        for (int s = 0; s < sg.n_ops; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const bool tr = sg.time_reversals[su];
            if (!tr && sg.rotations_frac[su] == kIdentityRot) {
                trans_ops.push_back(s);
            }
            if (coset_seen.emplace(std::make_pair(sg.rotations_frac[su], tr), s).second) {
                coset_ops.push_back(s);
            }
        }
        if (trans_ops.size() * coset_ops.size() != static_cast<std::size_t>(sg.n_ops)) {
            throw std::runtime_error("Pure-translation subgroup order does not divide |G| in "
                                     "compile_projection_table.");
        }
    } else {
        coset_ops.resize(static_cast<std::size_t>(sg.n_ops));
        std::iota(coset_ops.begin(), coset_ops.end(), 0);
    }
    if (trans_ops.empty()) {
        // Locate the identity operation (identity rotation, no time reversal, trivial atom map).
        for (int s = 0; s < sg.n_ops && trans_ops.empty(); ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (sg.time_reversals[su] || sg.rotations_frac[su] != kIdentityRot) {
                continue;
            }
            bool trivial = true;
            for (std::size_t ia = 0; ia < nat_u && trivial; ++ia) {
                trivial = (sg.atom_map[su * nat_u + ia] == static_cast<int>(ia));
            }
            if (trivial) {
                trans_ops.push_back(s);
            }
        }
        if (trans_ops.empty()) {
            throw std::runtime_error("SpaceGroupData lacks an identity operation.");
        }
    }
    const std::size_t n_trans = trans_ops.size();

    // Translation orbits of shell-pair blocks. Translations act with D = I, so slot k of a block
    // corresponds to slot k of every translated image.
    std::vector<std::int64_t> blk_rep_offset(blocks.size(), -1);
    std::vector<std::size_t> rep_blocks;
    std::vector<std::int64_t> rep_offsets;
    std::vector<std::size_t> orbit_blocks; // (rep block, j) -> block index, row-major
    std::int64_t n_rep_edges = 0;
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        if (blk_rep_offset[b] >= 0) {
            continue;
        }
        rep_blocks.push_back(b);
        rep_offsets.push_back(n_rep_edges);
        for (const int t : trans_ops) {
            const std::size_t ib = image_block(t, blocks[b]);
            if (blk_rep_offset[ib] >= 0 && blk_rep_offset[ib] != n_rep_edges) {
                throw std::runtime_error(
                    "Inconsistent pure-translation orbit in compile_projection_table.");
            }
            blk_rep_offset[ib] = n_rep_edges;
            orbit_blocks.push_back(ib);
        }
        n_rep_edges += static_cast<std::int64_t>(blocks[b].edges.size());
    }

    tbl.n_translations = static_cast<std::int64_t>(n_trans);
    tbl.n_coset_ops = static_cast<std::int64_t>(coset_ops.size());
    tbl.n_rep_edges = n_rep_edges;
    tbl.n_rep_segments = static_cast<std::int64_t>(n_ch) * n_rep_edges;
    tbl.trans_orbit = core::DualView2D<std::int64_t>(
        "sym_trans_orbit", static_cast<std::size_t>(n_rep_edges), n_trans);
    tbl.rep_of_edge =
        core::DualView1D<std::int64_t>("sym_rep_of_edge", static_cast<std::size_t>(n_edges));
    for (std::size_t r = 0; r < rep_blocks.size(); ++r) {
        const auto n_slots = blocks[rep_blocks[r]].edges.size();
        for (std::size_t j = 0; j < n_trans; ++j) {
            const auto& img = blocks[orbit_blocks[r * n_trans + j]];
            for (std::size_t k = 0; k < n_slots; ++k) {
                const std::int64_t re = rep_offsets[r] + static_cast<std::int64_t>(k);
                tbl.trans_orbit.h_view(re, j) = img.edges[k];
                tbl.rep_of_edge.h_view(img.edges[k]) = re;
            }
        }
    }
    const auto& rep_of_edge = tbl.rep_of_edge.h_view;

    std::vector<std::int64_t> trans_edges;
    if (nspin == 4 || nspin == 8) {
        trans_edges = build_transpose_edge_map(pattern);
    }

    struct SpinRule {
        int dst_ch = 0;
        int src_ch = 0;
        bool use_transpose = false;
        double weight = 0.0;
    };
    std::vector<std::vector<SpinRule>> spin_rules(static_cast<std::size_t>(sg.n_ops));
    if (nspin == 4 || nspin == 8) {
        const std::array<std::tuple<int, int, int, bool, double, int, bool, double>, 4> src_specs =
            {{
                {0, 0, 0, false, 1.0, 4, false, 1.0},
                {1, 1, 1, false, 1.0, 5, false, 1.0},
                {0, 1, 2, false, 1.0, 3, false, 1.0},
                {1, 0, 2, true, 1.0, 3, true, -1.0},
            }};
        const std::array<std::array<int, 4>, 3> dst_pairs = {{
            {{0, 0, 0, 4}},
            {{1, 1, 1, 5}},
            {{0, 1, 2, 3}},
        }};
        for (const int s : coset_ops) {
            const auto su = static_cast<std::size_t>(s);
            const bool tr = sg.time_reversals[su];
            const double eta = tr ? -1.0 : 1.0;
            const auto a_mat = su2_spinor_matrix(sg.rotations_cart[su], tr);
            auto& rules_s = spin_rules[su];
            for (const auto& dp : dst_pairs) {
                const int a = dp[0], b = dp[1], ch_r = dp[2], ch_i = dp[3];
                for (const auto& sp : src_specs) {
                    const int c = std::get<0>(sp), d = std::get<1>(sp);
                    const int sr = std::get<2>(sp);
                    const bool sr_t = std::get<3>(sp);
                    const double wr = std::get<4>(sp);
                    const int si = std::get<5>(sp);
                    const bool si_t = std::get<6>(sp);
                    const double wi = std::get<7>(sp) * eta;
                    const std::complex<double> t_c =
                        a_mat[static_cast<std::size_t>(2 * a + c)] *
                        std::conj(a_mat[static_cast<std::size_t>(2 * b + d)]);
                    const double tr_val = t_c.real();
                    const double ti_val = t_c.imag();
                    if (std::abs(tr_val * wr) > 1.0e-14) {
                        rules_s.push_back({ch_r, sr, sr_t, tr_val * wr});
                    }
                    if (std::abs(ti_val * wi) > 1.0e-14) {
                        rules_s.push_back({ch_r, si, si_t, -ti_val * wi});
                    }
                    if (std::abs(ti_val * wr) > 1.0e-14) {
                        rules_s.push_back({ch_i, sr, sr_t, ti_val * wr});
                    }
                    if (std::abs(tr_val * wi) > 1.0e-14) {
                        rules_s.push_back({ch_i, si, si_t, tr_val * wi});
                    }
                }
            }
        }
    }

    // Coset stage on representatives: y(p . r) += (1/|G/T|) D(p) x(r) D(p)^T for every
    // representative source block r and coset representative p; the destination is mapped back
    // to its translation representative since P_G(M) is T-invariant.
    std::vector<Triplet> triplets;
    const double inv_g = 1.0 / static_cast<double>(coset_ops.size());
    const std::int64_t n_rep = n_rep_edges;

    for (const std::size_t rb : rep_blocks) {
        const auto& sb = blocks[rb];
        const int d1 = 2 * sb.l1 + 1;
        const int d2 = 2 * sb.l2 + 1;

        for (const int s : coset_ops) {
            const auto su = static_cast<std::size_t>(s);
            const auto& dst_blk = blocks[image_block(s, sb)];
            const double* dm1 = wigner_d.block(sb.l1, s);
            const double* dm2 = wigner_d.block(sb.l2, s);
            const bool tr = sg.time_reversals[su];

            for (int a = 0; a < d1; ++a) {
                for (int b = 0; b < d2; ++b) {
                    const std::int64_t de =
                        rep_of_edge(dst_blk.edges[static_cast<std::size_t>(a * d2 + b)]);
                    for (int m = 0; m < d1; ++m) {
                        const double w1 = inv_g * dm1[static_cast<std::size_t>(a * d1 + m)];
                        if (std::abs(w1) <= 1.0e-13) {
                            continue;
                        }
                        for (int n = 0; n < d2; ++n) {
                            const double w = w1 * dm2[static_cast<std::size_t>(b * d2 + n)];
                            if (std::abs(w) <= 1.0e-13) {
                                continue;
                            }
                            const std::int64_t se_full =
                                sb.edges[static_cast<std::size_t>(m * d2 + n)];
                            const std::int64_t se = rep_of_edge(se_full);
                            if (nspin == 1) {
                                triplets.emplace_back(de, se, w);
                            } else if (nspin == 2) {
                                for (int ch_s = 0; ch_s < 2; ++ch_s) {
                                    const int ch_d = tr ? (1 - ch_s) : ch_s;
                                    triplets.emplace_back(
                                        static_cast<std::int64_t>(ch_d) * n_rep + de,
                                        static_cast<std::int64_t>(ch_s) * n_rep + se, w);
                                }
                            } else {
                                const std::int64_t se_t =
                                    rep_of_edge(trans_edges[static_cast<std::size_t>(se_full)]);
                                for (const auto& rule : spin_rules[su]) {
                                    const double w_tot = rule.weight * w;
                                    if (std::abs(w_tot) <= 1.0e-13) {
                                        continue;
                                    }
                                    triplets.emplace_back(
                                        static_cast<std::int64_t>(rule.dst_ch) * n_rep + de,
                                        static_cast<std::int64_t>(rule.src_ch) * n_rep +
                                            (rule.use_transpose ? se_t : se),
                                        w_tot);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    std::sort(triplets.begin(), triplets.end(), [](const Triplet& x, const Triplet& y) {
        return std::tie(std::get<0>(x), std::get<1>(x)) < std::tie(std::get<0>(y), std::get<1>(y));
    });

    const std::int64_t n_rep_seg = tbl.n_rep_segments;
    std::vector<std::vector<std::pair<std::int64_t, double>>> rows(
        static_cast<std::size_t>(n_rep_seg));
    std::size_t idx = 0;
    while (idx < triplets.size()) {
        const std::int64_t d_seg = std::get<0>(triplets[idx]);
        const std::int64_t s_seg = std::get<1>(triplets[idx]);
        double w_sum = 0.0;
        while (idx < triplets.size() && std::get<0>(triplets[idx]) == d_seg &&
               std::get<1>(triplets[idx]) == s_seg) {
            w_sum += std::get<2>(triplets[idx]);
            ++idx;
        }
        if (std::abs(w_sum) > 1.0e-13) {
            rows[static_cast<std::size_t>(d_seg)].emplace_back(s_seg, w_sum);
        }
    }

    std::int64_t max_w = 1;
    for (const auto& r : rows) {
        max_w = std::max(max_w, static_cast<std::int64_t>(r.size()));
    }

    tbl.row_width = max_w;
    tbl.src_idx = core::DualView2D<std::int64_t>("sym_src_idx", static_cast<std::size_t>(n_rep_seg),
                                                 static_cast<std::size_t>(max_w));
    tbl.weights = core::DualView2D<double>("sym_weights", static_cast<std::size_t>(n_rep_seg),
                                           static_cast<std::size_t>(max_w));
    auto h_s = tbl.src_idx.h_view;
    auto h_w = tbl.weights.h_view;
    for (std::int64_t d = 0; d < n_rep_seg; ++d) {
        const auto& r = rows[static_cast<std::size_t>(d)];
        for (std::int64_t c = 0; c < max_w; ++c) {
            if (c < static_cast<std::int64_t>(r.size())) {
                h_s(d, c) = r[static_cast<std::size_t>(c)].first;
                h_w(d, c) = r[static_cast<std::size_t>(c)].second;
            } else {
                h_s(d, c) = 0;
                h_w(d, c) = 0.0;
            }
        }
    }
    for (auto* dv : {&tbl.trans_orbit, &tbl.src_idx}) {
        dv->modify_host();
        dv->sync_device();
    }
    tbl.rep_of_edge.modify_host();
    tbl.rep_of_edge.sync_device();
    tbl.weights.modify_host();
    tbl.weights.sync_device();
    return tbl;
}

std::vector<double> apply_projection_table(const std::vector<double>& matrix_edges,
                                           const ProjectionTable& table) {
    if (static_cast<std::int64_t>(matrix_edges.size()) != table.n_segments) {
        throw std::invalid_argument(
            "apply_projection_table matrix_edges length mismatches ProjectionTable::n_segments.");
    }
    std::vector<double> out(static_cast<std::size_t>(table.n_segments), 0.0);
    if (table.n_segments == 0) {
        return out;
    }

    const auto h_orb = table.trans_orbit.h_view;
    const auto h_rep = table.rep_of_edge.h_view;
    const auto h_s = table.src_idx.h_view;
    const auto h_w = table.weights.h_view;
    const std::int64_t width = table.row_width;
    const std::int64_t n_t = table.n_translations;
    const std::int64_t n_e = table.n_edges;
    const std::int64_t n_rep = table.n_rep_edges;
    const double inv_t = 1.0 / static_cast<double>(n_t);
    const double* in_ptr = matrix_edges.data();
    double* out_ptr = out.data();

    std::vector<double> x(static_cast<std::size_t>(table.n_rep_segments), 0.0);
    std::vector<double> y(static_cast<std::size_t>(table.n_rep_segments), 0.0);
    double* x_ptr = x.data();
    double* y_ptr = y.data();

    // Stage 1: average each translation orbit onto its representative edge.
    Kokkos::parallel_for("siesta_kokkos_apply_psym_translations",
                         Kokkos::RangePolicy<core::HostExecSpace>(0, table.n_rep_segments),
                         [=](const std::int64_t rs) {
                             const std::int64_t ch = rs / n_rep;
                             const std::int64_t r = rs - ch * n_rep;
                             const double* in_ch = in_ptr + ch * n_e;
                             double acc = 0.0;
                             for (std::int64_t j = 0; j < n_t; ++j) {
                                 acc += in_ch[h_orb(r, j)];
                             }
                             x_ptr[rs] = inv_t * acc;
                         });
    // Stage 2: coset-representative ELL gather over representative segments.
    Kokkos::parallel_for("siesta_kokkos_apply_psym_cosets",
                         Kokkos::RangePolicy<core::HostExecSpace>(0, table.n_rep_segments),
                         [=](const std::int64_t row) {
                             double acc = 0.0;
                             for (std::int64_t c = 0; c < width; ++c) {
                                 const double w = h_w(row, c);
                                 if (w != 0.0) {
                                     acc += w * x_ptr[h_s(row, c)];
                                 }
                             }
                             y_ptr[row] = acc;
                         });
    // Stage 3: broadcast translation-invariant result to every edge.
    Kokkos::parallel_for("siesta_kokkos_apply_psym_broadcast",
                         Kokkos::RangePolicy<core::HostExecSpace>(0, table.n_segments),
                         [=](const std::int64_t seg) {
                             const std::int64_t ch = seg / n_e;
                             const std::int64_t e = seg - ch * n_e;
                             out_ptr[seg] = y_ptr[ch * n_rep + h_rep(e)];
                         });
    Kokkos::fence();
    return out;
}

} // namespace siesta_kokkos::symmetry
