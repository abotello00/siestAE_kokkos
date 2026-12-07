/**
 * @file neighbor_list.cpp
 * @brief Native C++20/Kokkos periodic int64 CSR neighbor list builder.
 */

#include "siesta_kokkos/integrals/neighbor_list.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>
#include <vector>

namespace siesta_kokkos::integrals {

core::SparsePattern build_neighbor_pattern(const core::Structure& structure,
                                           const core::BasisData& basis, double padding_bohr) {
    structure.validate();
    basis.validate();

    const int n_orb = basis.n_orb;
    double rcut_max = 0.0;
    for (double rc : basis.rcut_of_orb) {
        rcut_max = std::max(rcut_max, rc);
    }
    double max_atom_sep = 0.0;
    const int n_atoms = structure.n_atoms();
    for (int i = 0; i < n_atoms; ++i) {
        const auto& ri = structure.positions[static_cast<std::size_t>(i)];
        for (int j = i + 1; j < n_atoms; ++j) {
            const auto& rj = structure.positions[static_cast<std::size_t>(j)];
            const double dx = rj[0] - ri[0];
            const double dy = rj[1] - ri[1];
            const double dz = rj[2] - ri[2];
            max_atom_sep = std::max(max_atom_sep, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
    }
    const double r_pair_max = 2.0 * rcut_max + std::max(0.0, padding_bohr) + max_atom_sep;

    // Compute lattice search bounds along each periodic axis via reciprocal cell lengths
    std::array<int, 3> n_max{0, 0, 0};
    if (structure.is_periodic()) {
        const auto rec = structure.reciprocal_cell();
        for (int alpha = 0; alpha < 3; ++alpha) {
            if (!structure.pbc[static_cast<std::size_t>(alpha)]) {
                n_max[static_cast<std::size_t>(alpha)] = 0;
                continue;
            }
            const double bx = rec[static_cast<std::size_t>(3 * alpha + 0)];
            const double by = rec[static_cast<std::size_t>(3 * alpha + 1)];
            const double bz = rec[static_cast<std::size_t>(3 * alpha + 2)];
            const double b_norm = std::sqrt(bx * bx + by * by + bz * bz);
            n_max[static_cast<std::size_t>(alpha)] =
                static_cast<int>(std::ceil(r_pair_max * b_norm / (2.0 * core::kPi))) + 1;
        }
    }

    struct Edge {
        std::int64_t col;
        int n1;
        int n2;
        int n3;
    };

    std::vector<std::vector<Edge>> rows(static_cast<std::size_t>(n_orb));

    // Orbitals of each atom, and the largest cut-off per atom, so that the distance of an atom pair
    // and lattice shift is computed once and pruned before the orbital loop (OPEN_ISSUES C2).
    std::vector<std::vector<int>> orbs_of_atom(static_cast<std::size_t>(n_atoms));
    std::vector<double> rc_atom_max(static_cast<std::size_t>(n_atoms), 0.0);
    for (int nu = 0; nu < n_orb; ++nu) {
        const auto jb = static_cast<std::size_t>(basis.atom_of_orb[static_cast<std::size_t>(nu)]);
        orbs_of_atom[jb].push_back(nu);
        rc_atom_max[jb] =
            std::max(rc_atom_max[jb], basis.rcut_of_orb[static_cast<std::size_t>(nu)]);
    }
    const double pad = std::max(0.0, padding_bohr);

    const auto& A = structure.cell;
    // Rows are independent: each thread fills and sorts its own rows (deterministic result).
    Kokkos::parallel_for(
        "siesta_kokkos_neighbor_rows",
        Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_orb),
        [&](const int mu) {
            const int ia = basis.atom_of_orb[static_cast<std::size_t>(mu)];
            const auto& ra = structure.positions[static_cast<std::size_t>(ia)];
            const double rc_mu = basis.rcut_of_orb[static_cast<std::size_t>(mu)];
            auto& row_edges = rows[static_cast<std::size_t>(mu)];

            for (int jb = 0; jb < n_atoms; ++jb) {
                const auto jbu = static_cast<std::size_t>(jb);
                const auto& rb = structure.positions[jbu];
                const double atom_cut = rc_mu + rc_atom_max[jbu] + pad;
                const double atom_cut2 = atom_cut * atom_cut;
                for (int n1 = -n_max[0]; n1 <= n_max[0]; ++n1) {
                    for (int n2 = -n_max[1]; n2 <= n_max[1]; ++n2) {
                        for (int n3 = -n_max[2]; n3 <= n_max[2]; ++n3) {
                            const double tx = n1 * A[0] + n2 * A[3] + n3 * A[6];
                            const double ty = n1 * A[1] + n2 * A[4] + n3 * A[7];
                            const double tz = n1 * A[2] + n2 * A[5] + n3 * A[8];
                            const double dx = (rb[0] + tx) - ra[0];
                            const double dy = (rb[1] + ty) - ra[1];
                            const double dz = (rb[2] + tz) - ra[2];
                            const double d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 >= atom_cut2) {
                                continue;
                            }
                            for (const int nu : orbs_of_atom[jbu]) {
                                const double cutoff =
                                    rc_mu + basis.rcut_of_orb[static_cast<std::size_t>(nu)] + pad;
                                if (d2 < cutoff * cutoff) {
                                    row_edges.push_back(
                                        {static_cast<std::int64_t>(nu), n1, n2, n3});
                                }
                            }
                        }
                    }
                }
            }
            std::sort(row_edges.begin(), row_edges.end(), [](const Edge& a, const Edge& b) {
                return std::tie(a.col, a.n1, a.n2, a.n3) < std::tie(b.col, b.n1, b.n2, b.n3);
            });
        });
    Kokkos::fence();

    core::SparsePattern pat;
    pat.n_orb = static_cast<std::int64_t>(n_orb);
    pat.row_ptr.resize(static_cast<std::size_t>(n_orb + 1), 0);
    std::int64_t total_nnz = 0;
    for (int mu = 0; mu < n_orb; ++mu) {
        total_nnz += static_cast<std::int64_t>(rows[static_cast<std::size_t>(mu)].size());
        pat.row_ptr[static_cast<std::size_t>(mu + 1)] = total_nnz;
    }
    pat.nnz = total_nnz;
    pat.col_idx.reserve(static_cast<std::size_t>(total_nnz));
    pat.cell_shifts.reserve(static_cast<std::size_t>(3 * total_nnz));

    for (int mu = 0; mu < n_orb; ++mu) {
        for (const auto& e : rows[static_cast<std::size_t>(mu)]) {
            pat.col_idx.push_back(e.col);
            pat.cell_shifts.push_back(e.n1);
            pat.cell_shifts.push_back(e.n2);
            pat.cell_shifts.push_back(e.n3);
        }
    }
    pat.sync_to_device();
    return pat;
}

} // namespace siesta_kokkos::integrals
