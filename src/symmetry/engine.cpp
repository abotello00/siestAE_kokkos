/**
 * @file engine.cpp
 * @brief Implementation of NativeSymmetryEngine matrix/force/stress projection and orbit integrals.
 */

#include "siesta_kokkos/symmetry/engine.hpp"
#include "siesta_kokkos/core/math_utils.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace siesta_kokkos::symmetry {

namespace {

struct OrbitBlockKey {
    int sh1 = 0;
    int sh2 = 0;
    int n1 = 0;
    int n2 = 0;
    int n3 = 0;

    bool operator<(const OrbitBlockKey& o) const noexcept {
        return std::tie(sh1, sh2, n1, n2, n3) < std::tie(o.sh1, o.sh2, o.n1, o.n2, o.n3);
    }
    bool operator==(const OrbitBlockKey& o) const noexcept {
        return std::tie(sh1, sh2, n1, n2, n3) == std::tie(o.sh1, o.sh2, o.n1, o.n2, o.n3);
    }
};

struct RepEdgeItem {
    int mu = 0;
    std::int64_t nu = 0;
    int n1 = 0;
    int n2 = 0;
    int n3 = 0;
    std::size_t rep_idx = 0;
    int slot = 0;

    bool operator<(const RepEdgeItem& o) const noexcept {
        return std::tie(mu, nu, n1, n2, n3) < std::tie(o.mu, o.nu, o.n1, o.n2, o.n3);
    }
};

} // namespace

NativeSymmetryEngine::NativeSymmetryEngine(const core::Structure& structure,
                                           const core::BasisData& basis,
                                           const core::SparsePattern& pattern, SpaceGroupData sg,
                                           const core::SCFConfig& config)
    : sg_(std::move(sg)) {
    structure.validate();
    basis.validate();
    pattern.validate();
    sg_.validate();
    config.validate();

    int max_basis_l = 0;
    for (int l : basis.l_of_orb) {
        max_basis_l = std::max(max_basis_l, l);
    }
    const int l_max_all =
        std::min(core::kMaxHarmonicL, std::max({max_basis_l, config.l_hartree, config.ewald_lmax}));

    (void)extract_basis_shells(basis, &sg_);
    wigner_d_ = compute_wigner_d_matrices(sg_, l_max_all);
    proj_nspin1_ = compile_projection_table(basis, pattern, sg_, wigner_d_, 1);
    if (config.nspin != 1) {
        proj_primary_ = compile_projection_table(basis, pattern, sg_, wigner_d_, config.nspin);
        has_primary_proj_ = true;
    } else {
        has_primary_proj_ = false;
    }
}

int NativeSymmetryEngine::n_irreducible_atoms(const core::Structure& structure,
                                              const core::SCFConfig& config) const {
    if (sg_.n_atoms == structure.n_atoms() && sg_.n_irred_atoms > 0) {
        return sg_.n_irred_atoms;
    }
    return extract_space_group(structure, config).n_irred_atoms;
}

std::vector<double> NativeSymmetryEngine::project_matrix(const std::vector<double>& matrix_edges,
                                                         int nspin) const {
    if (sg_.n_ops <= 1) {
        return matrix_edges;
    }
    if (nspin == 1) {
        return apply_projection_table(matrix_edges, proj_nspin1_);
    }
    if (has_primary_proj_ && nspin == proj_primary_.nspin) {
        return apply_projection_table(matrix_edges, proj_primary_);
    }
    throw std::invalid_argument(
        "Unsupported spin channel count in NativeSymmetryEngine::project_matrix.");
}

std::vector<std::array<double, 3>>
NativeSymmetryEngine::project_forces(const std::vector<std::array<double, 3>>& forces) const {
    if (static_cast<int>(forces.size()) != sg_.n_atoms) {
        throw std::invalid_argument(
            "project_forces input size mismatches SpaceGroupData::n_atoms.");
    }
    if (sg_.n_ops <= 1) {
        return forces;
    }
    const int n_atoms = sg_.n_atoms;
    const auto nat_u = static_cast<std::size_t>(n_atoms);
    const double inv_g = 1.0 / static_cast<double>(sg_.n_ops);
    std::vector<std::array<double, 3>> out(nat_u, {0.0, 0.0, 0.0});
    for (int s = 0; s < sg_.n_ops; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const auto& c = sg_.rotations_cart[su];
        for (int ia = 0; ia < n_atoms; ++ia) {
            const auto iu = static_cast<std::size_t>(ia);
            const int ja = sg_.atom_map[su * nat_u + iu];
            const auto& fj = forces[static_cast<std::size_t>(ja)];
            // C_S^T * F_J
            out[iu][0] += inv_g * (c[0] * fj[0] + c[3] * fj[1] + c[6] * fj[2]);
            out[iu][1] += inv_g * (c[1] * fj[0] + c[4] * fj[1] + c[7] * fj[2]);
            out[iu][2] += inv_g * (c[2] * fj[0] + c[5] * fj[1] + c[8] * fj[2]);
        }
    }
    return out;
}

std::array<double, 9>
NativeSymmetryEngine::project_stress(const std::array<double, 9>& stress) const {
    auto sym_tens = [](const std::array<double, 9>& t) noexcept {
        std::array<double, 9> s{};
        for (int al = 0; al < 3; ++al) {
            for (int be = 0; be < 3; ++be) {
                s[static_cast<std::size_t>(al + 3 * be)] =
                    0.5 * (t[static_cast<std::size_t>(al + 3 * be)] +
                           t[static_cast<std::size_t>(be + 3 * al)]);
            }
        }
        return s;
    };

    if (sg_.n_ops <= 1) {
        return sym_tens(stress);
    }

    const double inv_g = 1.0 / static_cast<double>(sg_.n_ops);
    std::array<double, 9> avg{};
    for (int s = 0; s < sg_.n_ops; ++s) {
        const auto& c = sg_.rotations_cart[static_cast<std::size_t>(s)];
        // M = C * sigma (C row-major, sigma col-major)
        double cs[9]{};
        for (int al = 0; al < 3; ++al) {
            for (int d = 0; d < 3; ++d) {
                cs[3 * al + d] = c[static_cast<std::size_t>(3 * al + 0)] *
                                     stress[static_cast<std::size_t>(0 + 3 * d)] +
                                 c[static_cast<std::size_t>(3 * al + 1)] *
                                     stress[static_cast<std::size_t>(1 + 3 * d)] +
                                 c[static_cast<std::size_t>(3 * al + 2)] *
                                     stress[static_cast<std::size_t>(2 + 3 * d)];
            }
        }
        // avg += (1/|G|) * (C * sigma * C^T), written in column-major [al + 3*be]
        for (int al = 0; al < 3; ++al) {
            for (int be = 0; be < 3; ++be) {
                const double val = cs[3 * al + 0] * c[static_cast<std::size_t>(3 * be + 0)] +
                                   cs[3 * al + 1] * c[static_cast<std::size_t>(3 * be + 1)] +
                                   cs[3 * al + 2] * c[static_cast<std::size_t>(3 * be + 2)];
                avg[static_cast<std::size_t>(al + 3 * be)] += inv_g * val;
            }
        }
    }
    return sym_tens(avg);
}

hartree::MultipoleSymmetryMap NativeSymmetryEngine::make_multipole_symmetry_map(int l_max) const {
    if (l_max > wigner_d_.l_max) {
        throw std::invalid_argument(
            "Requested l_max exceeds NativeSymmetryEngine WignerDTable l_max.");
    }
    hartree::MultipoleSymmetryMap m;
    m.n_atoms = sg_.n_atoms;
    m.n_ops = sg_.n_ops;
    m.l_max = l_max;
    m.irred_atoms = sg_.irred_atoms;
    m.atom_to_irred_idx = sg_.atom_to_irred_idx;
    m.atom_from_irred_op = sg_.atom_from_irred_op;
    m.irred_site_ops = sg_.irred_site_ops;
    m.wigner_d_mats.assign(wigner_d_.mats.begin(), wigner_d_.mats.begin() + l_max + 1);
    return m;
}

integrals::TwoCenterDerivativeResult NativeSymmetryEngine::evaluate_irreducible_two_center(
    const integrals::TwoCenterEngine& tc_engine, const core::Structure& structure,
    const core::BasisData& basis, const core::SparsePattern& pattern, std::size_t* out_irred_blocks,
    std::size_t* out_total_blocks, bool with_derivatives) const {
    structure.validate();
    basis.validate();
    pattern.validate();

    if (sg_.n_ops <= 1) {
        const BasisShellLayout layout = extract_basis_shells(basis, &sg_);
        std::vector<OrbitBlockKey> bkeys;
        for (int mu = 0; mu < basis.n_orb; ++mu) {
            const auto muu = static_cast<std::size_t>(mu);
            const int sh1 = layout.orb_to_shell[muu];
            for (std::int64_t e = pattern.row_ptr[muu]; e < pattern.row_ptr[muu + 1]; ++e) {
                const auto eu = static_cast<std::size_t>(e);
                const int sh2 = layout.orb_to_shell[static_cast<std::size_t>(pattern.col_idx[eu])];
                bkeys.push_back({sh1, sh2, pattern.cell_shifts[3 * eu + 0],
                                 pattern.cell_shifts[3 * eu + 1], pattern.cell_shifts[3 * eu + 2]});
            }
        }
        std::sort(bkeys.begin(), bkeys.end());
        bkeys.erase(std::unique(bkeys.begin(), bkeys.end()), bkeys.end());
        if (out_total_blocks != nullptr) {
            *out_total_blocks = bkeys.size();
        }
        if (out_irred_blocks != nullptr) {
            *out_irred_blocks = bkeys.size();
        }
        return tc_engine.evaluate_with_derivatives(structure, basis, pattern);
    }

    const BasisShellLayout layout = extract_basis_shells(basis, &sg_);
    struct ShellBlock {
        OrbitBlockKey key;
        int l1 = 0;
        int l2 = 0;
        std::vector<std::int64_t> edges;
    };
    std::map<OrbitBlockKey, std::size_t> blk_lookup;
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
            const OrbitBlockKey bk{sh1, sh2, pattern.cell_shifts[3 * eu + 0],
                                   pattern.cell_shifts[3 * eu + 1],
                                   pattern.cell_shifts[3 * eu + 2]};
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
            blocks[it->second].edges[static_cast<std::size_t>(o1 * (2 * s2.l + 1) + o2)] = e;
        }
    }

    const std::size_t n_blk = blocks.size();
    if (out_total_blocks != nullptr) {
        *out_total_blocks = n_blk;
    }

    std::vector<bool> visited(n_blk, false);
    std::vector<std::size_t> rep_blks;
    std::vector<std::vector<std::pair<std::size_t, int>>> orbit_members;
    const auto nat_u = static_cast<std::size_t>(sg_.n_atoms);

    for (std::size_t b = 0; b < n_blk; ++b) {
        if (visited[b]) {
            continue;
        }
        const auto& sb = blocks[b];
        const auto& s1 = layout.shells[static_cast<std::size_t>(sb.key.sh1)];
        const auto& s2 = layout.shells[static_cast<std::size_t>(sb.key.sh2)];
        rep_blks.push_back(b);
        std::vector<std::pair<std::size_t, int>> members;
        for (int s = 0; s < sg_.n_ops; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const auto& w = sg_.rotations_frac[su];
            const int ja1 = sg_.atom_map[su * nat_u + static_cast<std::size_t>(s1.atom)];
            const int ja2 = sg_.atom_map[su * nat_u + static_cast<std::size_t>(s2.atom)];
            const int sh1_p = layout.atom_shells[static_cast<std::size_t>(ja1)]
                                                [static_cast<std::size_t>(s1.local_index)];
            const int sh2_p = layout.atom_shells[static_cast<std::size_t>(ja2)]
                                                [static_cast<std::size_t>(s2.local_index)];
            const auto& tr1 = sg_.atom_translation[su * nat_u + static_cast<std::size_t>(s1.atom)];
            const auto& tr2 = sg_.atom_translation[su * nat_u + static_cast<std::size_t>(s2.atom)];
            const OrbitBlockKey dst_key{
                sh1_p,
                sh2_p,
                w[0] * sb.key.n1 + w[1] * sb.key.n2 + w[2] * sb.key.n3 + tr2[0] - tr1[0],
                w[3] * sb.key.n1 + w[4] * sb.key.n2 + w[5] * sb.key.n3 + tr2[1] - tr1[1],
                w[6] * sb.key.n1 + w[7] * sb.key.n2 + w[8] * sb.key.n3 + tr2[2] - tr1[2],
            };
            const auto it = blk_lookup.find(dst_key);
            if (it == blk_lookup.end()) {
                throw std::runtime_error(
                    "Missing symmetry partner block in evaluate_irreducible_two_center.");
            }
            if (!visited[it->second]) {
                visited[it->second] = true;
                members.emplace_back(it->second, s);
            }
        }
        orbit_members.push_back(std::move(members));
    }

    const std::size_t n_rep = rep_blks.size();
    if (out_irred_blocks != nullptr) {
        *out_irred_blocks = n_rep;
    }

    // Build compact CSR SparsePattern over representative blocks only
    std::vector<RepEdgeItem> rep_items;
    for (std::size_t r = 0; r < n_rep; ++r) {
        const auto& sb = blocks[rep_blks[r]];
        const auto& s1 = layout.shells[static_cast<std::size_t>(sb.key.sh1)];
        const auto& s2 = layout.shells[static_cast<std::size_t>(sb.key.sh2)];
        const int d1 = 2 * sb.l1 + 1;
        const int d2 = 2 * sb.l2 + 1;
        for (int o1 = 0; o1 < d1; ++o1) {
            for (int o2 = 0; o2 < d2; ++o2) {
                rep_items.push_back({s1.mu_start + o1, static_cast<std::int64_t>(s2.mu_start + o2),
                                     sb.key.n1, sb.key.n2, sb.key.n3, r, o1 * d2 + o2});
            }
        }
    }
    std::sort(rep_items.begin(), rep_items.end());

    core::SparsePattern rep_pat;
    rep_pat.n_orb = pattern.n_orb;
    rep_pat.nnz = static_cast<std::int64_t>(rep_items.size());
    rep_pat.is_symmetry_closed = false;
    rep_pat.row_ptr.assign(static_cast<std::size_t>(basis.n_orb + 1), 0);
    for (const auto& it : rep_items) {
        rep_pat.row_ptr[static_cast<std::size_t>(it.mu + 1)] += 1;
    }
    for (int mu = 0; mu < basis.n_orb; ++mu) {
        rep_pat.row_ptr[static_cast<std::size_t>(mu + 1)] +=
            rep_pat.row_ptr[static_cast<std::size_t>(mu)];
    }
    rep_pat.col_idx.reserve(rep_items.size());
    rep_pat.cell_shifts.reserve(rep_items.size() * 3U);

    std::vector<std::vector<std::int64_t>> rep_blk_edges(n_rep);
    for (std::size_t r = 0; r < n_rep; ++r) {
        rep_blk_edges[r].resize(blocks[rep_blks[r]].edges.size(), -1);
    }
    for (std::size_t re = 0; re < rep_items.size(); ++re) {
        const auto& it = rep_items[re];
        rep_pat.col_idx.push_back(it.nu);
        rep_pat.cell_shifts.push_back(it.n1);
        rep_pat.cell_shifts.push_back(it.n2);
        rep_pat.cell_shifts.push_back(it.n3);
        rep_blk_edges[it.rep_idx][static_cast<std::size_t>(it.slot)] =
            static_cast<std::int64_t>(re);
    }
    rep_pat.sync_to_device();
    rep_pat.validate();

    const integrals::TwoCenterDerivativeResult rep_res =
        tc_engine.evaluate_matrices(structure, basis, rep_pat, with_derivatives);

    integrals::TwoCenterDerivativeResult out;
    const auto nnz_u = static_cast<std::size_t>(pattern.nnz);
    out.overlap.assign(nnz_u, 0.0);
    out.kinetic.assign(nnz_u, 0.0);
    if (with_derivatives) {
        out.d_overlap.assign(nnz_u, {0.0, 0.0, 0.0});
        out.d_kinetic.assign(nnz_u, {0.0, 0.0, 0.0});
    }

    Kokkos::parallel_for(
        "siesta_kokkos_unfold_tc", Kokkos::RangePolicy<core::HostExecSpace>(0, n_rep),
        [&](const std::size_t r) {
            const auto& rep_sb = blocks[rep_blks[r]];
            const int l1 = rep_sb.l1;
            const int l2 = rep_sb.l2;
            const int d1 = 2 * l1 + 1;
            const int d2 = 2 * l2 + 1;
            const auto& re_idx = rep_blk_edges[r];

            for (const auto& [dst_blk_idx, s] : orbit_members[r]) {
                const auto& dst_sb = blocks[dst_blk_idx];
                if (s == 0) {
                    for (int k = 0; k < d1 * d2; ++k) {
                        const auto de =
                            static_cast<std::size_t>(dst_sb.edges[static_cast<std::size_t>(k)]);
                        const auto se =
                            static_cast<std::size_t>(re_idx[static_cast<std::size_t>(k)]);
                        out.overlap[de] = rep_res.overlap[se];
                        out.kinetic[de] = rep_res.kinetic[se];
                        if (with_derivatives) {
                            out.d_overlap[de] = rep_res.d_overlap[se];
                            out.d_kinetic[de] = rep_res.d_kinetic[se];
                        }
                    }
                    continue;
                }
                const double* dm1 = wigner_d_.block(l1, s);
                const double* dm2 = wigner_d_.block(l2, s);
                const auto& C = sg_.rotations_cart[static_cast<std::size_t>(s)];

                for (int a = 0; a < d1; ++a) {
                    for (int b = 0; b < d2; ++b) {
                        double sv = 0.0, tv = 0.0;
                        double vds[3]{0.0, 0.0, 0.0};
                        double vdt[3]{0.0, 0.0, 0.0};
                        for (int m = 0; m < d1; ++m) {
                            const double w1 = dm1[static_cast<std::size_t>(a * d1 + m)];
                            if (w1 == 0.0) {
                                continue;
                            }
                            for (int n = 0; n < d2; ++n) {
                                const double w = w1 * dm2[static_cast<std::size_t>(b * d2 + n)];
                                if (w == 0.0) {
                                    continue;
                                }
                                const auto se = static_cast<std::size_t>(
                                    re_idx[static_cast<std::size_t>(m * d2 + n)]);
                                sv += w * rep_res.overlap[se];
                                tv += w * rep_res.kinetic[se];
                                if (!with_derivatives) {
                                    continue;
                                }
                                for (int d = 0; d < 3; ++d) {
                                    vds[d] +=
                                        w * rep_res.d_overlap[se][static_cast<std::size_t>(d)];
                                    vdt[d] +=
                                        w * rep_res.d_kinetic[se][static_cast<std::size_t>(d)];
                                }
                            }
                        }
                        const auto de = static_cast<std::size_t>(
                            dst_sb.edges[static_cast<std::size_t>(a * d2 + b)]);
                        out.overlap[de] = sv;
                        out.kinetic[de] = tv;
                        if (!with_derivatives) {
                            continue;
                        }
                        for (int c = 0; c < 3; ++c) {
                            out.d_overlap[de][static_cast<std::size_t>(c)] =
                                C[static_cast<std::size_t>(3 * c + 0)] * vds[0] +
                                C[static_cast<std::size_t>(3 * c + 1)] * vds[1] +
                                C[static_cast<std::size_t>(3 * c + 2)] * vds[2];
                            out.d_kinetic[de][static_cast<std::size_t>(c)] =
                                C[static_cast<std::size_t>(3 * c + 0)] * vdt[0] +
                                C[static_cast<std::size_t>(3 * c + 1)] * vdt[1] +
                                C[static_cast<std::size_t>(3 * c + 2)] * vdt[2];
                        }
                    }
                }
            }
        });
    Kokkos::fence();
    return out;
}

} // namespace siesta_kokkos::symmetry
