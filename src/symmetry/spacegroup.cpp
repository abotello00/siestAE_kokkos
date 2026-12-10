/**
 * @file spacegroup.cpp
 * @brief Implementation of spglib crystal/magnetic space-group detection and IBZ k-mesh reduction.
 */

#include "siesta_kokkos/symmetry/spacegroup.hpp"
#include "siesta_kokkos/core/constants.hpp"
#include "siesta_kokkos/core/kokkos_ctx.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#if SIESTA_KOKKOS_HAS_SPGLIB
extern "C" {
#include <spglib.h>
}
#endif

namespace siesta_kokkos::symmetry {

namespace {

using OpKey = std::tuple<std::array<int, 9>, std::array<int, 3>, bool>;

struct RawOp {
    std::array<int, 9> w{};
    std::array<double, 3> t{};
    bool tr = false;
};

double wrap_unit(double v) noexcept {
    double w = v - std::floor(v + 1.0e-9);
    if (std::abs(w - 1.0) < 1.0e-9) {
        w = 0.0;
    }
    return w;
}

std::array<double, 3> wrap_vec(const std::array<double, 3>& t) noexcept {
    return {wrap_unit(t[0]), wrap_unit(t[1]), wrap_unit(t[2])};
}

bool is_rational_denom_le12(double val, double tol = 1.0e-5) noexcept {
    const double v = val - std::floor(val);
    if (v < tol || 1.0 - v < tol) {
        return true;
    }
    for (int q = 2; q <= 12; ++q) {
        const double pv = v * static_cast<double>(q);
        const double rem = std::abs(pv - std::round(pv));
        if (rem <= tol * static_cast<double>(q)) {
            return true;
        }
    }
    return false;
}

OpKey make_op_key(const std::array<int, 9>& w, const std::array<double, 3>& t, bool tr) noexcept {
    const auto tw = wrap_vec(t);
    std::array<int, 3> tq{};
    for (int i = 0; i < 3; ++i) {
        int q = static_cast<int>(std::llround(tw[static_cast<std::size_t>(i)] * 1440.0)) % 1440;
        if (q < 0) {
            q += 1440;
        }
        tq[static_cast<std::size_t>(i)] = q;
    }
    return {w, tq, tr};
}

std::array<int, 9> mul_mat3_i(const std::array<int, 9>& a, const std::array<int, 9>& b) noexcept {
    std::array<int, 9> c{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            c[static_cast<std::size_t>(3 * i + j)] =
                a[static_cast<std::size_t>(3 * i + 0)] * b[static_cast<std::size_t>(3 * 0 + j)] +
                a[static_cast<std::size_t>(3 * i + 1)] * b[static_cast<std::size_t>(3 * 1 + j)] +
                a[static_cast<std::size_t>(3 * i + 2)] * b[static_cast<std::size_t>(3 * 2 + j)];
        }
    }
    return c;
}

std::array<double, 3> mul_mat3_id_vec(const std::array<int, 9>& w,
                                      const std::array<double, 3>& v) noexcept {
    return {
        static_cast<double>(w[0]) * v[0] + static_cast<double>(w[1]) * v[1] +
            static_cast<double>(w[2]) * v[2],
        static_cast<double>(w[3]) * v[0] + static_cast<double>(w[4]) * v[1] +
            static_cast<double>(w[5]) * v[2],
        static_cast<double>(w[6]) * v[0] + static_cast<double>(w[7]) * v[1] +
            static_cast<double>(w[8]) * v[2],
    };
}

bool invert_3x3(const std::array<double, 9>& m_col, std::array<double, 9>& inv_col) noexcept {
    // m_col is column-major A[i + 3*j]
    const double a = m_col[0], b = m_col[3], c = m_col[6];
    const double d = m_col[1], e = m_col[4], f = m_col[7];
    const double g = m_col[2], h = m_col[5], k = m_col[8];
    const double c00 = e * k - f * h;
    const double c01 = -(d * k - f * g);
    const double c02 = d * h - e * g;
    const double c10 = -(b * k - c * h);
    const double c11 = a * k - c * g;
    const double c12 = -(a * h - b * g);
    const double c20 = b * f - c * e;
    const double c21 = -(a * f - c * d);
    const double c22 = a * e - b * d;
    const double det = a * c00 + b * c01 + c * c02;
    if (std::abs(det) <= 1.0e-14) {
        return false;
    }
    const double idet = 1.0 / det;
    // Entry (i, j) at inv_col[i + 3*j] = cof(j, i) / det
    inv_col[0] = c00 * idet;
    inv_col[1] = c01 * idet;
    inv_col[2] = c02 * idet;
    inv_col[3] = c10 * idet;
    inv_col[4] = c11 * idet;
    inv_col[5] = c12 * idet;
    inv_col[6] = c20 * idet;
    inv_col[7] = c21 * idet;
    inv_col[8] = c22 * idet;
    return true;
}

std::array<int, 9> invert_unimodular_rowmajor(const std::array<int, 9>& w) {
    const int a = w[0], b = w[1], c = w[2];
    const int d = w[3], e = w[4], f = w[5];
    const int g = w[6], h = w[7], k = w[8];
    const int c00 = e * k - f * h;
    const int c01 = -(d * k - f * g);
    const int c02 = d * h - e * g;
    const int c10 = -(b * k - c * h);
    const int c11 = a * k - c * g;
    const int c12 = -(a * h - b * g);
    const int c20 = b * f - c * e;
    const int c21 = -(a * f - c * d);
    const int c22 = a * e - b * d;
    const int det = a * c00 + b * c01 + c * c02;
    if (det != 1 && det != -1) {
        throw std::runtime_error("Non-unimodular integer rotation matrix in space group.");
    }
    return {c00 * det, c10 * det, c20 * det, c01 * det, c11 * det,
            c21 * det, c02 * det, c12 * det, c22 * det};
}

// Compute Cartesian rotation C_S (row-major) = A * W_S * A^{-1}, where A and invA are col-major
std::array<double, 9> compute_cart_rot(const std::array<double, 9>& a_col,
                                       const std::array<double, 9>& inv_a_col,
                                       const std::array<int, 9>& w_row) noexcept {
    // M = A * W
    double aw[9]{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) {
                s += a_col[static_cast<std::size_t>(i + 3 * k)] *
                     static_cast<double>(w_row[static_cast<std::size_t>(3 * k + j)]);
            }
            aw[3 * i + j] = s;
        }
    }
    std::array<double, 9> c_row{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) {
                s += aw[3 * i + k] * inv_a_col[static_cast<std::size_t>(k + 3 * j)];
            }
            c_row[static_cast<std::size_t>(3 * i + j)] = s;
        }
    }
    return c_row;
}

double det_row3(const std::array<double, 9>& c) noexcept {
    return c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
           c[2] * (c[3] * c[7] - c[4] * c[6]);
}

bool compute_atom_map_for_op(const std::array<int, 9>& w, const std::array<double, 3>& t,
                             const std::vector<std::array<double, 3>>& frac_raw,
                             const std::vector<int>& species_idx, const std::array<bool, 3>& pbc,
                             std::vector<int>& out_amap,
                             std::vector<std::array<int, 3>>& out_atrans,
                             double symprec_frac = 1.0e-4) {
    const std::size_t n_at = frac_raw.size();
    out_amap.resize(n_at);
    out_atrans.resize(n_at);

    for (std::size_t ia = 0; ia < n_at; ++ia) {
        const auto mf = mul_mat3_id_vec(w, frac_raw[ia]);
        const double mx = mf[0] + t[0];
        const double my = mf[1] + t[1];
        const double mz = mf[2] + t[2];

        int found = -1;
        std::array<int, 3> best_shift{0, 0, 0};
        for (std::size_t ja = 0; ja < n_at; ++ja) {
            if (species_idx[ja] != species_idx[ia]) {
                continue;
            }
            const double dx = mx - frac_raw[ja][0];
            const double dy = my - frac_raw[ja][1];
            const double dz = mz - frac_raw[ja][2];
            const int sx = static_cast<int>(std::llround(dx));
            const int sy = static_cast<int>(std::llround(dy));
            const int sz = static_cast<int>(std::llround(dz));
            const double rx = std::abs(dx - static_cast<double>(sx));
            const double ry = std::abs(dy - static_cast<double>(sy));
            const double rz = std::abs(dz - static_cast<double>(sz));
            if (std::max({rx, ry, rz}) <= symprec_frac) {
                found = static_cast<int>(ja);
                best_shift = {sx, sy, sz};
                break;
            }
        }
        if (found < 0) {
            return false;
        }
        out_amap[ia] = found;
        out_atrans[ia] = best_shift;
    }

    for (int ax = 0; ax < 3; ++ax) {
        if (!pbc[static_cast<std::size_t>(ax)] && n_at > 1) {
            const int ref = out_atrans[0][static_cast<std::size_t>(ax)];
            for (std::size_t ia = 1; ia < n_at; ++ia) {
                if (out_atrans[ia][static_cast<std::size_t>(ax)] != ref) {
                    return false;
                }
            }
        }
    }
    return true;
}

std::vector<RawOp> close_group(const std::vector<RawOp>& ops) {
    constexpr std::array<int, 9> kEye{1, 0, 0, 0, 1, 0, 0, 0, 1};
    constexpr std::array<double, 3> kZero{0.0, 0.0, 0.0};

    std::vector<RawOp> ordered;
    std::map<OpKey, std::size_t> key_idx;
    auto insert_op = [&](const RawOp& op) {
        const RawOp clean{op.w, wrap_vec(op.t), op.tr};
        const OpKey k = make_op_key(clean.w, clean.t, clean.tr);
        if (key_idx.find(k) == key_idx.end()) {
            key_idx.emplace(k, ordered.size());
            ordered.push_back(clean);
        }
    };

    insert_op({kEye, kZero, false});
    for (const auto& op : ops) {
        insert_op(op);
    }

    std::size_t idx = 0;
    while (idx < ordered.size() && ordered.size() <= 384) {
        const std::size_t cur_n = ordered.size();
        for (std::size_t j = 0; j < cur_n; ++j) {
            const RawOp& o1 = ordered[idx];
            const RawOp& o2 = ordered[j];
            const auto wc = mul_mat3_i(o1.w, o2.w);
            const auto wt2 = mul_mat3_id_vec(o1.w, o2.t);
            const std::array<double, 3> tc = {wt2[0] + o1.t[0], wt2[1] + o1.t[1], wt2[2] + o1.t[2]};
            insert_op({wc, tc, o1.tr != o2.tr});
            if (ordered.size() > 384) {
                break;
            }
        }
        ++idx;
    }
    return ordered;
}

SpaceGroupData make_trivial_p1(const core::Structure& structure, const core::SCFConfig& config,
                               std::string label) {
    SpaceGroupData sg;
    const int n_at = structure.n_atoms();
    sg.n_ops = 1;
    sg.subgroup_label = std::move(label);
    sg.msg_type = (config.nspin >= 2) ? 2 : 1;
    sg.spacegroup_number = 1;
    sg.is_magnetic = false;
    // k <-> -k folding is exact for collinear spin (H_s(-k) = H_s(k)^*). For spinors it assumes
    // time reversal is a symmetry of the state, which a run without symmetry must not impose
    // (OPEN_ISSUES R-P1).
    sg.has_time_reversal_k = (config.nspin <= 2);
    sg.n_atoms = n_at;
    sg.n_irred_atoms = n_at;

    sg.rotations_frac = {{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    sg.translations_frac = {{0.0, 0.0, 0.0}};
    sg.rotations_cart = {{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
    sg.translations_cart = {{0.0, 0.0, 0.0}};
    sg.det_cart = {1.0};
    sg.time_reversals = {false};
    sg.inv_op = {0};

    sg.atom_map.resize(static_cast<std::size_t>(n_at));
    std::iota(sg.atom_map.begin(), sg.atom_map.end(), 0);
    sg.atom_translation.assign(static_cast<std::size_t>(n_at), {0, 0, 0});
    sg.inv_atom_map = sg.atom_map;
    sg.inv_atom_translation = sg.atom_translation;

    sg.irred_atoms = sg.atom_map;
    sg.irred_multiplicity.assign(static_cast<std::size_t>(n_at), 1);
    sg.atom_to_irred_idx = sg.atom_map;
    sg.atom_from_irred_op.assign(static_cast<std::size_t>(n_at), 0);
    sg.irred_site_ops.assign(static_cast<std::size_t>(n_at), {0});
    return sg;
}

} // namespace

void SpaceGroupData::validate() const {
    if (n_ops < 1) {
        throw std::invalid_argument("SpaceGroupData::n_ops must be >= 1.");
    }
    const auto n_ops_u = static_cast<std::size_t>(n_ops);
    const auto nat_u = static_cast<std::size_t>(n_atoms);
    if (rotations_frac.size() != n_ops_u || translations_frac.size() != n_ops_u ||
        rotations_cart.size() != n_ops_u || translations_cart.size() != n_ops_u ||
        det_cart.size() != n_ops_u || time_reversals.size() != n_ops_u ||
        inv_op.size() != n_ops_u) {
        throw std::invalid_argument("SpaceGroupData operation vector sizes mismatch n_ops.");
    }
    if (atom_map.size() != n_ops_u * nat_u || atom_translation.size() != n_ops_u * nat_u ||
        inv_atom_map.size() != n_ops_u * nat_u || inv_atom_translation.size() != n_ops_u * nat_u) {
        throw std::invalid_argument("SpaceGroupData atom permutation sizes mismatch.");
    }
    constexpr std::array<int, 9> kEye{1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (rotations_frac[0] != kEye || time_reversals[0]) {
        throw std::invalid_argument("SpaceGroupData operation 0 must be identity.");
    }
    for (int s = 0; s < n_ops; ++s) {
        const int inv = inv_op[static_cast<std::size_t>(s)];
        if (inv < 0 || inv >= n_ops || inv_op[static_cast<std::size_t>(inv)] != s) {
            throw std::invalid_argument("SpaceGroupData::inv_op is not an involution.");
        }
    }
    const auto nir_u = static_cast<std::size_t>(n_irred_atoms);
    if (irred_atoms.size() != nir_u || irred_multiplicity.size() != nir_u ||
        irred_site_ops.size() != nir_u || atom_to_irred_idx.size() != nat_u ||
        atom_from_irred_op.size() != nat_u) {
        throw std::invalid_argument("SpaceGroupData irreducible-atom table sizes mismatch.");
    }
    int mult_sum = 0;
    for (int m : irred_multiplicity) {
        if (m < 1) {
            throw std::invalid_argument("SpaceGroupData multiplicity must be >= 1.");
        }
        mult_sum += m;
    }
    if (mult_sum != n_atoms) {
        throw std::invalid_argument(
            "SpaceGroupData irreducible multiplicities do not sum to n_atoms.");
    }
}

SpaceGroupData extract_space_group(const core::Structure& structure, const core::SCFConfig& config,
                                   double symprec, double mag_symprec) {
    structure.validate();
    config.validate();

    if (!config.enable_symmetry || !SIESTA_KOKKOS_HAS_SPGLIB) {
        return make_trivial_p1(structure, config,
                               config.enable_symmetry ? "Type-I (P1, no spglib)"
                                                      : "Type-I (P1, symmetry disabled)");
    }

#if SIESTA_KOKKOS_HAS_SPGLIB
    const int n_atoms = structure.n_atoms();
    const auto nat_u = static_cast<std::size_t>(n_atoms);
    const auto& A_col = structure.cell;
    std::array<double, 9> inv_a_col{};
    if (!invert_3x3(A_col, inv_a_col)) {
        throw std::invalid_argument("Structure cell matrix is singular in extract_space_group.");
    }

    // Column lattice vectors for C spglib: lattice[i][j] = A_col[i + 3*j]
    double lattice[3][3]{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            lattice[i][j] = A_col[static_cast<std::size_t>(i + 3 * j)];
        }
    }

    std::vector<std::array<double, 3>> frac_raw(nat_u);
    std::vector<std::array<double, 3>> frac_wrap(nat_u);
    std::vector<int> sp_types(nat_u);
    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto iu = static_cast<std::size_t>(ia);
        const auto& r = structure.positions[iu];
        for (int ax = 0; ax < 3; ++ax) {
            frac_raw[iu][static_cast<std::size_t>(ax)] =
                inv_a_col[static_cast<std::size_t>(ax + 0)] * r[0] +
                inv_a_col[static_cast<std::size_t>(ax + 3)] * r[1] +
                inv_a_col[static_cast<std::size_t>(ax + 6)] * r[2];
        }
        frac_wrap[iu] = wrap_vec(frac_raw[iu]);
        // Key by species_indices + 1 so distinct species with same Z are kept distinct
        sp_types[iu] = structure.species_indices[iu] + 1;
    }

    bool has_nonzero_mom = false;
    bool is_collinear_z = true;
    double max_mom = 0.0;
    if (config.nspin >= 2 && structure.initial_moments.size() == nat_u) {
        for (const auto& mm : structure.initial_moments) {
            max_mom = std::max({max_mom, std::abs(mm[0]), std::abs(mm[1]), std::abs(mm[2])});
            if (std::abs(mm[0]) > 1.0e-8 || std::abs(mm[1]) > 1.0e-8) {
                is_collinear_z = false;
            }
        }
        has_nonzero_mom = (max_mom > 1.0e-8);
    }

    std::vector<RawOp> raw_ops;
    int msg_type = 1;
    int sg_num = 1;
    std::string label;
    bool has_tr_k = true;

    if (has_nonzero_mom) {
        // Collinear spin keeps k <-> -k (H_s(-k) = H_s(k)^*, the density matrix takes the real
        // part); spinor moments break time reversal unless a primed operation restores it.
        has_tr_k = (config.nspin == 2);
        std::vector<double> tensors;
        int tensor_rank = 0;
        int is_axial = 0;
        if (config.nspin == 2 && is_collinear_z) {
            tensor_rank = 0;
            is_axial = 0;
            tensors.resize(nat_u);
            for (std::size_t ia = 0; ia < nat_u; ++ia) {
                tensors[ia] = structure.initial_moments[ia][2];
            }
        } else {
            tensor_rank = 1;
            is_axial = 1;
            tensors.resize(3 * nat_u);
            for (std::size_t ia = 0; ia < nat_u; ++ia) {
                tensors[3 * ia + 0] = structure.initial_moments[ia][0];
                tensors[3 * ia + 1] = structure.initial_moments[ia][1];
                tensors[3 * ia + 2] = structure.initial_moments[ia][2];
            }
        }
        const double mtol = std::max(1.0e-4, mag_symprec);
        SpglibMagneticDataset* mds = spgms_get_magnetic_dataset(
            lattice, reinterpret_cast<const double (*)[3]>(frac_wrap.data()), sp_types.data(),
            tensors.data(), tensor_rank, n_atoms, is_axial, symprec, -1.0, mtol);
        if (mds == nullptr) {
            raw_ops.push_back({{1, 0, 0, 0, 1, 0, 0, 0, 1}, {0.0, 0.0, 0.0}, false});
            msg_type = 1;
            sg_num = 1;
            label = "Type-I (P1 fallback)";
        } else {
            raw_ops.reserve(static_cast<std::size_t>(mds->n_operations));
            for (int s = 0; s < mds->n_operations; ++s) {
                RawOp op;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        op.w[static_cast<std::size_t>(3 * r + c)] = mds->rotations[s][r][c];
                    }
                    op.t[static_cast<std::size_t>(r)] = mds->translations[s][r];
                }
                op.tr = (mds->time_reversals[s] != 0);
                raw_ops.push_back(op);
            }
            msg_type = mds->msg_type;
            sg_num = mds->uni_number;
            const char* tname = "Magnetic";
            if (msg_type == 1) {
                tname = "Type-I";
            } else if (msg_type == 2) {
                tname = "Type-II";
            } else if (msg_type == 3) {
                tname = "Type-III";
            } else if (msg_type == 4) {
                tname = "Type-IV";
            }
            std::ostringstream oss;
            oss << tname << " (UNI " << sg_num << ")";
            label = oss.str();
            spg_free_magnetic_dataset(mds);
        }
    } else {
        has_tr_k = true;
        SpglibDataset* ds =
            spg_get_dataset(lattice, reinterpret_cast<const double (*)[3]>(frac_wrap.data()),
                            sp_types.data(), n_atoms, symprec);
        std::string intl = "P1";
        if (ds == nullptr) {
            raw_ops.push_back({{1, 0, 0, 0, 1, 0, 0, 0, 1}, {0.0, 0.0, 0.0}, false});
            sg_num = 1;
        } else {
            raw_ops.reserve(static_cast<std::size_t>(ds->n_operations));
            for (int s = 0; s < ds->n_operations; ++s) {
                RawOp op;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        op.w[static_cast<std::size_t>(3 * r + c)] = ds->rotations[s][r][c];
                    }
                    op.t[static_cast<std::size_t>(r)] = ds->translations[s][r];
                }
                op.tr = false;
                raw_ops.push_back(op);
            }
            sg_num = ds->spacegroup_number;
            intl = ds->international_symbol;
            spg_free_dataset(ds);
        }
        msg_type = (config.nspin >= 2) ? 2 : 1;
        std::ostringstream oss;
        oss << (config.nspin >= 2 ? "Type-II (Grey)" : "Type-I") << " (" << intl << ", #" << sg_num
            << ")";
        label = oss.str();
    }

    auto op_is_valid = [&](const RawOp& op, std::vector<int>& amap,
                           std::vector<std::array<int, 3>>& atrans) -> bool {
        // 1. Cartesian orthogonality C^T C == I_3
        const auto c_mat = compute_cart_rot(A_col, inv_a_col, op.w);
        double max_orth_err = 0.0;
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                double dot = 0.0;
                for (int r = 0; r < 3; ++r) {
                    dot += c_mat[static_cast<std::size_t>(3 * r + a)] *
                           c_mat[static_cast<std::size_t>(3 * r + b)];
                }
                const double target = (a == b) ? 1.0 : 0.0;
                max_orth_err = std::max(max_orth_err, std::abs(dot - target));
            }
        }
        if (max_orth_err > 1.0e-6) {
            return false;
        }
        // 2. PBC-axis decoupling
        for (int ax = 0; ax < 3; ++ax) {
            if (!structure.pbc[static_cast<std::size_t>(ax)]) {
                for (int other = 0; other < 3; ++other) {
                    if (structure.pbc[static_cast<std::size_t>(other)] &&
                        (op.w[static_cast<std::size_t>(3 * ax + other)] != 0 ||
                         op.w[static_cast<std::size_t>(3 * other + ax)] != 0)) {
                        return false;
                    }
                }
            }
        }
        // 3. Rational fractional translations (denominator <= 12)
        const auto tw = wrap_vec(op.t);
        for (int ax = 0; ax < 3; ++ax) {
            if (!is_rational_denom_le12(tw[static_cast<std::size_t>(ax)])) {
                return false;
            }
        }
        // 4. Valid atom permutation preserving non-PBC uniform cell wrap
        return compute_atom_map_for_op(op.w, tw, frac_raw, structure.species_indices, structure.pbc,
                                       amap, atrans);
    };

    // Operations are checked independently in parallel and kept in their original order
    // (O(n_ops * n_atoms^2) atom matching dominated large supercells; OPEN_ISSUES C5).
    std::vector<RawOp> kept_raw;
    {
        const auto n_raw = static_cast<int>(raw_ops.size());
        std::vector<char> ok(raw_ops.size(), 0);
        Kokkos::parallel_for(
            "siesta_kokkos_sym_raw_ops",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n_raw),
            [&](const int k) {
                const auto& op = raw_ops[static_cast<std::size_t>(k)];
                const RawOp clean{op.w, wrap_vec(op.t), op.tr};
                std::vector<int> am;
                std::vector<std::array<int, 3>> at;
                ok[static_cast<std::size_t>(k)] = op_is_valid(clean, am, at) ? 1 : 0;
            });
        Kokkos::fence();
        for (std::size_t k = 0; k < raw_ops.size(); ++k) {
            if (ok[k] != 0) {
                kept_raw.push_back({raw_ops[k].w, wrap_vec(raw_ops[k].t), raw_ops[k].tr});
            }
        }
    }

    auto filter_valid = [&](const std::vector<RawOp>& ops) {
        struct ValidOp {
            RawOp op;
            std::vector<int> amap;
            std::vector<std::array<int, 3>> atrans;
        };
        std::vector<ValidOp> all(ops.size());
        std::vector<char> ok(ops.size(), 0);
        Kokkos::parallel_for(
            "siesta_kokkos_sym_filter_ops",
            Kokkos::RangePolicy<core::HostExecSpace, Kokkos::Schedule<Kokkos::Dynamic>>(
                0, static_cast<int>(ops.size())),
            [&](const int k) {
                const auto ku = static_cast<std::size_t>(k);
                all[ku].op = ops[ku];
                ok[ku] = op_is_valid(ops[ku], all[ku].amap, all[ku].atrans) ? 1 : 0;
            });
        Kokkos::fence();
        std::vector<ValidOp> out;
        for (std::size_t k = 0; k < ops.size(); ++k) {
            if (ok[k] != 0) {
                out.push_back(std::move(all[k]));
            }
        }
        return out;
    };

    std::vector<RawOp> closed_ops = close_group(kept_raw);
    auto valid_list = filter_valid(closed_ops);
    if (valid_list.size() < closed_ops.size()) {
        std::vector<RawOp> sub{{{1, 0, 0, 0, 1, 0, 0, 0, 1}, {0.0, 0.0, 0.0}, false}};
        for (const auto& v : valid_list) {
            std::vector<RawOp> cand = sub;
            cand.push_back(v.op);
            const auto cr = close_group(cand);
            if (filter_valid(cr).size() == cr.size()) {
                sub = cr;
            }
        }
        valid_list = filter_valid(sub);
    }
    if (valid_list.empty()) {
        return make_trivial_p1(structure, config, "Type-I (P1 fallback)");
    }

    SpaceGroupData sg;
    sg.n_ops = static_cast<int>(valid_list.size());
    sg.subgroup_label =
        (sg.n_ops == 1 && raw_ops.size() > 1) ? (label + " -> P1 (commensurate)") : label;
    sg.msg_type = msg_type;
    sg.spacegroup_number = sg_num;
    sg.is_magnetic = has_nonzero_mom;
    sg.has_time_reversal_k = has_tr_k;
    sg.n_atoms = n_atoms;

    const auto n_ops_u = static_cast<std::size_t>(sg.n_ops);
    sg.rotations_frac.resize(n_ops_u);
    sg.translations_frac.resize(n_ops_u);
    sg.rotations_cart.resize(n_ops_u);
    sg.translations_cart.resize(n_ops_u);
    sg.det_cart.resize(n_ops_u);
    sg.time_reversals.resize(n_ops_u);
    sg.inv_op.resize(n_ops_u);
    sg.atom_map.resize(n_ops_u * nat_u);
    sg.atom_translation.resize(n_ops_u * nat_u);

    std::map<OpKey, int> key_to_idx;
    for (int s = 0; s < sg.n_ops; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const auto& v = valid_list[su];
        sg.rotations_frac[su] = v.op.w;
        sg.translations_frac[su] = v.op.t;
        sg.rotations_cart[su] = compute_cart_rot(A_col, inv_a_col, v.op.w);
        for (int ax = 0; ax < 3; ++ax) {
            sg.translations_cart[su][static_cast<std::size_t>(ax)] =
                A_col[static_cast<std::size_t>(ax + 0)] * v.op.t[0] +
                A_col[static_cast<std::size_t>(ax + 3)] * v.op.t[1] +
                A_col[static_cast<std::size_t>(ax + 6)] * v.op.t[2];
        }
        sg.det_cart[su] = det_row3(sg.rotations_cart[su]);
        sg.time_reversals[su] = v.op.tr;
        key_to_idx[make_op_key(v.op.w, v.op.t, v.op.tr)] = s;
        for (std::size_t ia = 0; ia < nat_u; ++ia) {
            sg.atom_map[su * nat_u + ia] = v.amap[ia];
            sg.atom_translation[su * nat_u + ia] = v.atrans[ia];
        }
    }

    for (int s = 0; s < sg.n_ops; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const auto w_inv = invert_unimodular_rowmajor(sg.rotations_frac[su]);
        const auto wt = mul_mat3_id_vec(w_inv, sg.translations_frac[su]);
        const std::array<double, 3> t_inv = wrap_vec({-wt[0], -wt[1], -wt[2]});
        const auto it = key_to_idx.find(make_op_key(w_inv, t_inv, sg.time_reversals[su]));
        if (it == key_to_idx.end()) {
            throw std::runtime_error("Space group is not closed under inversion.");
        }
        sg.inv_op[su] = it->second;
    }

    sg.inv_atom_map.resize(n_ops_u * nat_u);
    sg.inv_atom_translation.resize(n_ops_u * nat_u);
    for (int s = 0; s < sg.n_ops; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const auto is_u = static_cast<std::size_t>(sg.inv_op[su]);
        for (std::size_t ia = 0; ia < nat_u; ++ia) {
            sg.inv_atom_map[su * nat_u + ia] = sg.atom_map[is_u * nat_u + ia];
            sg.inv_atom_translation[su * nat_u + ia] = sg.atom_translation[is_u * nat_u + ia];
        }
    }

    // Build irreducible-atom orbits in ascending representative index order
    sg.atom_to_irred_idx.assign(nat_u, -1);
    sg.atom_from_irred_op.assign(nat_u, -1);
    for (int ia = 0; ia < n_atoms; ++ia) {
        const auto iu = static_cast<std::size_t>(ia);
        if (sg.atom_to_irred_idx[iu] >= 0) {
            continue;
        }
        const int u = sg.n_irred_atoms++;
        sg.irred_atoms.push_back(ia);
        std::vector<int> site_ops;
        int mult = 0;
        for (int s = 0; s < sg.n_ops; ++s) {
            const int ja = sg.atom_map[static_cast<std::size_t>(s) * nat_u + iu];
            const auto ju = static_cast<std::size_t>(ja);
            if (ja == ia) {
                site_ops.push_back(s);
            }
            if (sg.atom_to_irred_idx[ju] < 0) {
                sg.atom_to_irred_idx[ju] = u;
                // Identity op s == 0 must stay recorded for representative ia
                sg.atom_from_irred_op[ju] = s;
                ++mult;
            }
        }
        sg.atom_from_irred_op[iu] = 0;
        sg.irred_multiplicity.push_back(mult);
        sg.irred_site_ops.push_back(std::move(site_ops));
    }

    sg.validate();
    return sg;
#endif
}

scf::KPointGrid build_ibz_kpoint_mesh(const core::Structure& structure, const SpaceGroupData& sg,
                                      std::array<int, 3> mesh, std::array<double, 3> shift,
                                      bool gamma_centered) {
    structure.validate();
    sg.validate();

    std::array<int, 3> nk{1, 1, 1};
    std::array<double, 3> eff_shift{0.0, 0.0, 0.0};
    for (int ax = 0; ax < 3; ++ax) {
        const auto axu = static_cast<std::size_t>(ax);
        if (!structure.pbc[axu]) {
            nk[axu] = 1;
            eff_shift[axu] = 0.0;
            continue;
        }
        if (mesh[axu] < 1) {
            throw std::invalid_argument("kmesh subdivisions along periodic axes must be >= 1.");
        }
        nk[axu] = mesh[axu];
        const double mp_extra = (!gamma_centered && (nk[axu] % 2 == 0)) ? 0.5 : 0.0;
        eff_shift[axu] = shift[axu] + mp_extra;
        eff_shift[axu] -= std::floor(eff_shift[axu]);
    }

    if (!structure.is_periodic() ||
        (nk[0] == 1 && nk[1] == 1 && nk[2] == 1 && std::abs(eff_shift[0]) < 1.0e-12 &&
         std::abs(eff_shift[1]) < 1.0e-12 && std::abs(eff_shift[2]) < 1.0e-12)) {
        scf::KPointGrid g;
        g.k_frac = {{0.0, 0.0, 0.0}};
        g.weights = {1.0};
        return g;
    }

    auto wrap_k = [](double x) noexcept -> double {
        double w = x - std::round(x);
        if (w >= 0.5 - 1.0e-12) {
            w -= 1.0;
        }
        return w;
    };

#if SIESTA_KOKKOS_HAS_SPGLIB
    int is_shift[3]{0, 0, 0};
    bool is_half_step = true;
    for (int ax = 0; ax < 3; ++ax) {
        const double twice = 2.0 * eff_shift[static_cast<std::size_t>(ax)];
        const double rounded = std::round(twice);
        if (std::abs(twice - rounded) > 1.0e-8) {
            is_half_step = false;
            break;
        }
        is_shift[ax] = (static_cast<int>(std::llround(rounded)) % 2 + 2) % 2;
    }

    if (is_half_step) {
        const std::size_t n_tot = static_cast<std::size_t>(nk[0]) *
                                  static_cast<std::size_t>(nk[1]) * static_cast<std::size_t>(nk[2]);
        std::vector<std::array<int, 3>> grid_address(n_tot);
        std::vector<int> ir_map(n_tot, -1);

        // Pass k_rot = -W_S when time_reversals[s] is active
        std::vector<int> k_rots_buf(static_cast<std::size_t>(sg.n_ops) * 9);
        for (int s = 0; s < sg.n_ops; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const int sign = sg.time_reversals[su] ? -1 : 1;
            for (int k = 0; k < 9; ++k) {
                k_rots_buf[su * 9 + static_cast<std::size_t>(k)] =
                    sign * sg.rotations_frac[su][static_cast<std::size_t>(k)];
            }
        }
        const int spg_mesh[3] = {nk[0], nk[1], nk[2]};
        const double q0[1][3] = {{0.0, 0.0, 0.0}};
        const int n_ir = spg_get_stabilized_reciprocal_mesh(
            reinterpret_cast<int (*)[3]>(grid_address.data()), ir_map.data(), spg_mesh, is_shift,
            sg.has_time_reversal_k ? 1 : 0, sg.n_ops,
            reinterpret_cast<const int (*)[3][3]>(k_rots_buf.data()), 1, q0);
        if (n_ir > 0) {
            std::map<int, int> rep_counts;
            std::vector<int> rep_order;
            for (std::size_t i = 0; i < n_tot; ++i) {
                const int rep = ir_map[i];
                if (rep_counts.find(rep) == rep_counts.end()) {
                    rep_counts[rep] = 0;
                    rep_order.push_back(rep);
                }
                rep_counts[rep] += 1;
            }
            scf::KPointGrid out;
            out.k_frac.reserve(rep_order.size());
            out.weights.reserve(rep_order.size());
            const double inv_ntot = 1.0 / static_cast<double>(n_tot);
            for (int rep : rep_order) {
                const auto& ga = grid_address[static_cast<std::size_t>(rep)];
                std::array<double, 3> kf{};
                for (int ax = 0; ax < 3; ++ax) {
                    const double num =
                        static_cast<double>(ga[static_cast<std::size_t>(ax)]) + 0.5 * is_shift[ax];
                    kf[static_cast<std::size_t>(ax)] =
                        wrap_k(num / static_cast<double>(nk[static_cast<std::size_t>(ax)]));
                }
                out.k_frac.push_back(kf);
                out.weights.push_back(static_cast<double>(rep_counts[rep]) * inv_ntot);
            }
            out.time_reversal_folded = sg.has_time_reversal_k;
            return out;
        }
    }
#endif

    // General fractional shift fallback: generate full mesh and reduce by dual W_S^T orbits
    const scf::KPointGrid full = scf::make_kpoint_grid(structure, mesh, shift, gamma_centered);
    const std::size_t n_all = full.k_frac.size();
    std::vector<std::array<double, 9>> dual_ops;
    dual_ops.reserve(static_cast<std::size_t>(sg.n_ops) * (sg.has_time_reversal_k ? 2U : 1U));
    for (int s = 0; s < sg.n_ops; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const double sign = sg.time_reversals[su] ? -1.0 : 1.0;
        const auto& w = sg.rotations_frac[su];
        // Dual k' = +/- W^T k (row-major transpose of w)
        std::array<double, 9> wt{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                wt[static_cast<std::size_t>(3 * r + c)] =
                    sign * static_cast<double>(w[static_cast<std::size_t>(3 * c + r)]);
            }
        }
        dual_ops.push_back(wt);
        if (sg.has_time_reversal_k) {
            std::array<double, 9> nwt{};
            for (std::size_t k = 0; k < 9; ++k) {
                nwt[k] = -wt[k];
            }
            dual_ops.push_back(nwt);
        }
    }

    std::vector<bool> visited(n_all, false);
    scf::KPointGrid out;
    for (std::size_t i = 0; i < n_all; ++i) {
        if (visited[i]) {
            continue;
        }
        visited[i] = true;
        double w_sum = full.weights[i];
        const auto& ki = full.k_frac[i];
        for (const auto& mat : dual_ops) {
            std::array<double, 3> ko{};
            for (int r = 0; r < 3; ++r) {
                ko[static_cast<std::size_t>(r)] = mat[static_cast<std::size_t>(3 * r + 0)] * ki[0] +
                                                  mat[static_cast<std::size_t>(3 * r + 1)] * ki[1] +
                                                  mat[static_cast<std::size_t>(3 * r + 2)] * ki[2];
            }
            for (std::size_t j = 0; j < n_all; ++j) {
                if (visited[j]) {
                    continue;
                }
                bool match = true;
                for (int ax = 0; ax < 3; ++ax) {
                    const double d = ko[static_cast<std::size_t>(ax)] -
                                     full.k_frac[j][static_cast<std::size_t>(ax)];
                    if (std::abs(d - std::round(d)) > 1.0e-6) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    visited[j] = true;
                    w_sum += full.weights[j];
                }
            }
        }
        out.k_frac.push_back({wrap_k(ki[0]), wrap_k(ki[1]), wrap_k(ki[2])});
        out.weights.push_back(w_sum);
    }
    out.time_reversal_folded = sg.has_time_reversal_k;
    return out;
}

void symmetrize_atomic_moments(const SpaceGroupData& sg, int nspin,
                               std::vector<std::array<double, 3>>& moments) {
    const auto nat_u = moments.size();
    if (nspin < 2 || sg.n_ops <= 1 ||
        sg.atom_map.size() != nat_u * static_cast<std::size_t>(sg.n_ops)) {
        return;
    }
    const double inv_g = 1.0 / static_cast<double>(sg.n_ops);
    std::vector<std::array<double, 3>> m_sym(nat_u, {0.0, 0.0, 0.0});
    for (int s = 0; s < sg.n_ops; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const double tr_sgn = sg.time_reversals[su] ? -1.0 : 1.0;
        const auto& r = sg.rotations_cart[su]; // row-major C_S
        const double det = r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) +
                           r[2] * (r[3] * r[7] - r[4] * r[6]);
        const double axial_pref = inv_g * tr_sgn * det;
        for (std::size_t iu = 0; iu < nat_u; ++iu) {
            const auto ju = static_cast<std::size_t>(sg.atom_map[su * nat_u + iu]);
            const auto& mj = moments[ju];
            if (nspin == 2) {
                m_sym[iu][2] += inv_g * tr_sgn * mj[2];
                continue;
            }
            for (std::size_t a = 0; a < 3; ++a) { // (C_S^T m_J)_a = sum_b C_ba m_b
                m_sym[iu][a] += axial_pref * (r[0 * 3 + a] * mj[0] + r[1 * 3 + a] * mj[1] +
                                              r[2 * 3 + a] * mj[2]);
            }
        }
    }
    moments = std::move(m_sym);
}

} // namespace siesta_kokkos::symmetry
