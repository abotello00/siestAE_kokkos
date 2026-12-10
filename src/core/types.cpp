/**
 * @file types.cpp
 * @brief Validation and Kokkos DualView synchronization for immutable state structures.
 */

#include "siesta_kokkos/core/types.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace siesta_kokkos::core {

int Structure::n_atoms() const noexcept {
    return static_cast<int>(species_indices.size());
}

double Structure::signed_volume() const noexcept {
    // Column-major: col j at offset 3*j
    const double a00 = cell[0], a10 = cell[1], a20 = cell[2];
    const double a01 = cell[3], a11 = cell[4], a21 = cell[5];
    const double a02 = cell[6], a12 = cell[7], a22 = cell[8];
    return a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) +
           a02 * (a10 * a21 - a11 * a20);
}

double Structure::volume() const noexcept {
    return std::abs(signed_volume());
}

std::array<double, 9> Structure::reciprocal_cell() const {
    const double det = signed_volume();
    if (std::abs(det) <= 1.0e-12) {
        throw std::invalid_argument(
            "Structure cell is singular; cannot compute reciprocal lattice.");
    }
    // A = [a1, a2, a3], B = 2*pi * A^{-T}. Columns of B are b1, b2, b3.
    // b_j = (2*pi / det) * (a_{j+1} x a_{j+2}) cyclically.
    const double scale = 2.0 * kPi / det;
    const double a00 = cell[0], a10 = cell[1], a20 = cell[2];
    const double a01 = cell[3], a11 = cell[4], a21 = cell[5];
    const double a02 = cell[6], a12 = cell[7], a22 = cell[8];

    std::array<double, 9> b{};
    // b1 = scale * (a2 x a3)
    b[0] = scale * (a11 * a22 - a21 * a12);
    b[1] = scale * (a21 * a02 - a01 * a22);
    b[2] = scale * (a01 * a12 - a11 * a02);
    // b2 = scale * (a3 x a1)
    b[3] = scale * (a12 * a20 - a22 * a10);
    b[4] = scale * (a22 * a00 - a02 * a20);
    b[5] = scale * (a02 * a10 - a12 * a00);
    // b3 = scale * (a1 x a2)
    b[6] = scale * (a10 * a21 - a20 * a11);
    b[7] = scale * (a20 * a01 - a00 * a21);
    b[8] = scale * (a00 * a11 - a10 * a01);
    return b;
}

bool Structure::is_periodic() const noexcept {
    return pbc[0] || pbc[1] || pbc[2];
}

void Structure::validate() const {
    if (volume() <= 1.0e-12) {
        throw std::invalid_argument("Structure cell volume must be strictly positive.");
    }
    if (pbc[0] != pbc[1] || pbc[1] != pbc[2]) {
        throw std::invalid_argument("Structure pbc must be all true (crystal) or all false "
                                    "(molecule): slabs and wires need "
                                    "a 2D/1D Coulomb treatment that is not implemented.");
    }
    const std::size_t nat = positions.size();
    if (nat == 0) {
        throw std::invalid_argument("Structure must contain at least one atom.");
    }
    if (species_indices.size() != nat || atomic_numbers.size() != nat) {
        throw std::invalid_argument(
            "Structure positions, species_indices, and atomic_numbers must match in length.");
    }
    if (!initial_moments.empty() && initial_moments.size() != nat) {
        throw std::invalid_argument("Structure initial_moments must be empty or match n_atoms.");
    }
    const int n_sp = static_cast<int>(species_labels.size());
    for (std::size_t i = 0; i < nat; ++i) {
        if (species_indices[i] < 0 || species_indices[i] >= n_sp) {
            throw std::invalid_argument("Structure species_indices out of bounds.");
        }
        if (atomic_numbers[i] < 1) {
            throw std::invalid_argument("Structure atomic_numbers must be >= 1.");
        }
    }
}

void RadialTable::validate() const {
    if (r0 <= 0.0 || h <= 0.0 || r_cut <= 0.0) {
        throw std::invalid_argument("RadialTable r0, h, and r_cut must be positive.");
    }
    if (l < 0) {
        throw std::invalid_argument("RadialTable angular momentum l must be >= 0.");
    }
    if (n_pts <= 0 || values.size() != static_cast<std::size_t>(n_pts)) {
        throw std::invalid_argument("RadialTable values size must match n_pts > 0.");
    }
    if (!c1.empty() &&
        (c1.size() != values.size() || c2.size() != values.size() || c3.size() != values.size())) {
        throw std::invalid_argument(
            "RadialTable spline coefficient vectors must match values size.");
    }
}

void SpeciesData::validate() const {
    if (symbol.empty() || atomic_number < 1) {
        throw std::invalid_argument(
            "SpeciesData requires non-empty symbol and atomic_number >= 1.");
    }
    free_atom_density.validate();
    free_atom_potential.validate();
    if (core_density.n_pts > 0) {
        core_density.validate();
    }
    if (!core_eigenvalues_ha.empty() && core_eigenvalues_ha.size() != core_orbitals.size()) {
        throw std::invalid_argument(
            "SpeciesData core_eigenvalues_ha must be empty or match core_orbitals size.");
    }
    if (!core_shell_frozen.empty() && core_shell_frozen.size() != core_orbitals.size()) {
        throw std::invalid_argument(
            "SpeciesData core_shell_frozen must be empty or match core_orbitals size.");
    }
    for (const auto& orb : valence_orbitals) {
        orb.validate();
    }
    for (const auto& orb : core_orbitals) {
        orb.validate();
    }
}

void BasisData::sync_to_device() {
    validate();
    d_atom_of_orb = DualView1D<int>("basis_atom_of_orb", n_orb);
    d_rcut_of_orb = DualView1D<double>("basis_rcut_of_orb", n_orb);
    auto h_atom = d_atom_of_orb.view_host();
    auto h_rcut = d_rcut_of_orb.view_host();
    for (int i = 0; i < n_orb; ++i) {
        h_atom(i) = atom_of_orb[static_cast<std::size_t>(i)];
        h_rcut(i) = rcut_of_orb[static_cast<std::size_t>(i)];
    }
    d_atom_of_orb.modify_host();
    d_rcut_of_orb.modify_host();
    d_atom_of_orb.sync_device();
    d_rcut_of_orb.sync_device();
}

void BasisData::validate() const {
    if (n_orb <= 0) {
        throw std::invalid_argument("BasisData n_orb must be > 0.");
    }
    const auto n = static_cast<std::size_t>(n_orb);
    if (atom_of_orb.size() != n || species_of_orb.size() != n || l_of_orb.size() != n ||
        m_of_orb.size() != n || zeta_of_orb.size() != n || is_core_orb.size() != n ||
        rcut_of_orb.size() != n) {
        throw std::invalid_argument("BasisData metadata vectors must all have length n_orb.");
    }
    if (!is_frozen_orb.empty() && is_frozen_orb.size() != n) {
        throw std::invalid_argument("BasisData is_frozen_orb must be empty or of length n_orb.");
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (l_of_orb[i] < 0 || std::abs(m_of_orb[i]) > l_of_orb[i]) {
            throw std::invalid_argument("BasisData invalid (l, m) quantum numbers.");
        }
        if (rcut_of_orb[i] <= 0.0) {
            throw std::invalid_argument("BasisData orbital cutoff radii must be > 0.");
        }
    }
}

void SparsePattern::sync_to_device() {
    validate();
    d_row_ptr = DualView1D<std::int64_t>("sparse_row_ptr", static_cast<std::size_t>(n_orb + 1));
    d_col_idx = DualView1D<std::int64_t>("sparse_col_idx", static_cast<std::size_t>(nnz));
    d_cell_shifts = DualView2D<int>("sparse_cell_shifts", static_cast<std::size_t>(nnz), 3);

    auto h_row = d_row_ptr.view_host();
    for (std::int64_t i = 0; i <= n_orb; ++i) {
        h_row(i) = row_ptr[static_cast<std::size_t>(i)];
    }
    auto h_col = d_col_idx.view_host();
    auto h_sh = d_cell_shifts.view_host();
    for (std::int64_t e = 0; e < nnz; ++e) {
        const auto idx = static_cast<std::size_t>(e);
        h_col(e) = col_idx[idx];
        h_sh(e, 0) = cell_shifts[3 * idx];
        h_sh(e, 1) = cell_shifts[3 * idx + 1];
        h_sh(e, 2) = cell_shifts[3 * idx + 2];
    }
    d_row_ptr.modify_host();
    d_col_idx.modify_host();
    d_cell_shifts.modify_host();
    d_row_ptr.sync_device();
    d_col_idx.sync_device();
    d_cell_shifts.sync_device();
}

void SparsePattern::validate() const {
    if (n_orb < 0 || nnz < 0) {
        throw std::invalid_argument("SparsePattern n_orb and nnz must be non-negative.");
    }
    if (row_ptr.size() != static_cast<std::size_t>(n_orb + 1)) {
        throw std::invalid_argument("SparsePattern row_ptr size must equal n_orb + 1.");
    }
    if (row_ptr.front() != 0 || row_ptr.back() != nnz) {
        throw std::invalid_argument("SparsePattern row_ptr endpoints must be [0, nnz].");
    }
    for (std::int64_t i = 0; i < n_orb; ++i) {
        if (row_ptr[static_cast<std::size_t>(i)] > row_ptr[static_cast<std::size_t>(i + 1)]) {
            throw std::invalid_argument("SparsePattern row_ptr must be non-decreasing.");
        }
    }
    if (col_idx.size() != static_cast<std::size_t>(nnz)) {
        throw std::invalid_argument("SparsePattern col_idx size must equal nnz.");
    }
    if (cell_shifts.size() != static_cast<std::size_t>(3 * nnz)) {
        throw std::invalid_argument("SparsePattern cell_shifts size must equal 3 * nnz.");
    }
    for (std::int64_t c : col_idx) {
        if (c < 0 || c >= n_orb) {
            throw std::invalid_argument("SparsePattern col_idx out of orbital bounds.");
        }
    }
}

void GridBatchPlan::sync_to_device() {
    validate();
    d_batch_point_offsets = DualView1D<std::int64_t>("grid_batch_point_offsets",
                                                     static_cast<std::size_t>(n_batches + 1));
    d_batch_orb_offsets =
        DualView1D<std::int64_t>("grid_batch_orb_offsets", static_cast<std::size_t>(n_batches + 1));
    auto h_pt = d_batch_point_offsets.view_host();
    auto h_orb = d_batch_orb_offsets.view_host();
    for (std::int64_t b = 0; b <= n_batches; ++b) {
        const auto idx = static_cast<std::size_t>(b);
        h_pt(b) = batch_point_offsets[idx];
        h_orb(b) = batch_orb_offsets[idx];
    }
    d_batch_point_offsets.modify_host();
    d_batch_orb_offsets.modify_host();
    d_batch_point_offsets.sync_device();
    d_batch_orb_offsets.sync_device();
}

void GridBatchPlan::validate() const {
    if (n_batches < 0 || n_points_total < 0 || max_batch_size <= 0) {
        throw std::invalid_argument("GridBatchPlan sizes must be valid.");
    }
    const auto expected_len = static_cast<std::size_t>(n_batches + 1);
    if (batch_point_offsets.size() != expected_len || batch_orb_offsets.size() != expected_len) {
        throw std::invalid_argument("GridBatchPlan offset arrays must have length n_batches + 1.");
    }
    if (batch_point_offsets.front() != 0 || batch_point_offsets.back() != n_points_total) {
        throw std::invalid_argument(
            "GridBatchPlan batch_point_offsets must span [0, n_points_total].");
    }
    if (batch_orb_offsets.front() != 0 ||
        std::cmp_not_equal(batch_orb_offsets.back(), active_orbs.size())) {
        throw std::invalid_argument("GridBatchPlan batch_orb_offsets must match active_orbs size.");
    }
}

void SCFConfig::validate() const {
    if (nspin != 1 && nspin != 2 && nspin != 4 && nspin != 8) {
        throw std::invalid_argument("SCFConfig nspin must be one of {1, 2, 4, 8}.");
    }
    if (electronic_temperature_k < 0.0) {
        throw std::invalid_argument("SCFConfig electronic_temperature_k must be >= 0.");
    }
    if (w_base <= 0.0 || w_base > 1.0) {
        throw std::invalid_argument("SCFConfig w_base must lie in (0, 1].");
    }
    if (n_hist < 1 || max_scf_iter < 1) {
        throw std::invalid_argument("SCFConfig n_hist and max_scf_iter must be >= 1.");
    }
    if (dm_tol <= 0.0 || h_tol <= 0.0) {
        throw std::invalid_argument("SCFConfig tolerances must be strictly positive.");
    }
    if (l_hartree < 0 || ewald_lmax < 0) {
        throw std::invalid_argument("SCFConfig multipole lmax values must be >= 0.");
    }
    if (!(ewald_eta >= 0.0)) {
        throw std::invalid_argument("SCFConfig ewald_eta must be >= 0 (0 = automatic).");
    }
    if (relativistic_mode == RelativisticMode::ZoraSoc && nspin != 8) {
        throw std::invalid_argument("SCFConfig ZoraSoc requires nspin == 8.");
    }
    if (nspin == 8 && relativistic_mode != RelativisticMode::ZoraSoc) {
        throw std::invalid_argument(
            "SCFConfig nspin == 8 (spin-orbit spinors) requires relativistic_mode ZoraSoc; use "
            "nspin == 4 for non-collinear spin without spin-orbit coupling.");
    }
}

void Observables::validate(int expected_n_atoms) const {
    if (expected_n_atoms <= 0) {
        throw std::invalid_argument("Observables expected_n_atoms must be > 0.");
    }
    if (outcome == SCFOutcome::Converged && !dm_out_recomputed) {
        throw std::invalid_argument(
            "Observables invariant violated: Converged run must set dm_out_recomputed = true.");
    }
    if (!forces.empty() && forces.size() != static_cast<std::size_t>(expected_n_atoms)) {
        throw std::invalid_argument("Observables forces size must match expected_n_atoms.");
    }
    if (!mulliken_charges.empty() &&
        mulliken_charges.size() != static_cast<std::size_t>(expected_n_atoms)) {
        throw std::invalid_argument(
            "Observables mulliken_charges size must match expected_n_atoms.");
    }
    if (!magnetic_moments.empty() &&
        magnetic_moments.size() != static_cast<std::size_t>(expected_n_atoms)) {
        throw std::invalid_argument(
            "Observables magnetic_moments size must match expected_n_atoms.");
    }
}

} // namespace siesta_kokkos::core
