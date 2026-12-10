/**
 * @file spacegroup.hpp
 * @brief Native \c spglib crystallographic and Shubnikov magnetic space-group engine and IBZ mesh
 * (Phase 2).
 *
 * @par Theory
 * Extracts closed space-time symmetry groups \f$G = \{S = (W_S, \mathbf{t}_S, \theta_S)\}\f$ from
 * \c spglib (\c spg_get_dataset and \c spgms_get_magnetic_dataset), covering Shubnikov Type I-IV
 * magnetic groups. Computes atom permutation tables, irreducible-atom orbits, and symmetry-reduced
 * irreducible Brillouin-zone (IBZ) \f$\mathbf{k}\f$-point meshes aware of magnetic time-reversal
 * breaking.
 *
 * @par Algorithm
 * Filters operations from \c spglib by Cartesian orthogonality, open-boundary compatibility, and
 * rational translation commensurability (denominators \f$\le 12\f$), enforces finite-group closure
 * (rebuilding the largest valid subgroup if needed so \f$(1/|G|)\sum_S\f$ is strictly idempotent),
 * and partitions unit-cell atoms into symmetry-unique orbits.
 *
 * @par Invariants
 * - Operation index \c 0 is always the identity \f$(I_3, \mathbf{0}, \text{false})\f$.
 * - \c inv_op[inv_op[s]] == s and all \c rotations_cart[s] are orthogonal \f$O(3)\f$ matrices.
 * - \c irred_multiplicity sums to \c n_atoms.
 *
 * @par SIESTA/AE Mapping
 * Replaces \c m_symmetry.F90, \c kpoint_scf.F90, and mirrors \c jax_siesta.symmetry.spacegroup.
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"
#include "siesta_kokkos/scf/eigensolver.hpp"

#include <array>
#include <string>
#include <vector>

namespace siesta_kokkos::symmetry {

/**
 * @brief Closed crystal or Shubnikov magnetic space-group descriptor and atom-orbit partition.
 *
 * @par Theory
 * Stores fractional operations \f$(W_S, \mathbf{t}_S, \theta_S)\f$, Cartesian rotations
 * \f$\mathbf{C}_S = \mathbf{A} W_S \mathbf{A}^{-1}\f$, inverse maps, atomic site permutations
 * \f$\mathbf{C}_S \mathbf{R}_I + \mathbf{A}\mathbf{t}_S = \mathbf{R}_J +
 * \mathbf{A}\mathbf{n}_{S,I}\f$, and symmetry-irreducible atom representatives.
 *
 * @par Algorithm
 * Constructed once per atomic geometry by \c extract_space_group().
 *
 * @par Invariants
 * - \c n_ops >= 1, \c inv_op.size() == \c n_ops, and \c atom_map.size() == \c n_ops * n_atoms.
 * - \c irred_atoms.size() == \c n_irred_atoms <= \c n_atoms.
 *
 * @par SIESTA/AE Mapping
 * Direct C++20 counterpart to \c jax_siesta.symmetry.spacegroup.SpaceGroupData.
 */
struct SpaceGroupData {
    /// Number of operations in the closed finite symmetry group.
    int n_ops = 1;
    /// Human-readable crystallographic or Shubnikov magnetic group description.
    std::string subgroup_label = "Type-I (P1, #1)";
    /// Shubnikov magnetic space group classification (`1`=Type I, `2`=Type II, `3`=Type III,
    /// `4`=Type IV).
    int msg_type = 1;
    /// International space-group number or UNI magnetic space-group number.
    int spacegroup_number = 1;
    /// True when explicit atomic magnetic moments break paramagnetic symmetry.
    bool is_magnetic = false;
    /// True when \f$\mathbf{k}\to -\mathbf{k}\f$ time-reversal symmetry may reduce IBZ separately.
    bool has_time_reversal_k = true;
    /// Number of atoms in the unit cell.
    int n_atoms = 0;
    /// Number of symmetry-irreducible atoms in the unit cell.
    int n_irred_atoms = 0;

    /// Row-major integer unimodular fractional rotations \f$W_S\f$ (length \c n_ops).
    std::vector<std::array<int, 9>> rotations_frac;
    /// Fractional translations \f$\mathbf{t}_S \in [0, 1)^3\f$ (length \c n_ops).
    std::vector<std::array<double, 3>> translations_frac;
    /// Row-major orthogonal Cartesian rotations \f$\mathbf{C}_S \in O(3)\f$ (length \c n_ops).
    std::vector<std::array<double, 9>> rotations_cart;
    /// Cartesian translations \f$\mathbf{A}\mathbf{t}_S\f$ in Bohr (length \c n_ops).
    std::vector<std::array<double, 3>> translations_cart;
    /// Orthogonal determinants \f$\det(\mathbf{C}_S) \in \{+1, -1\}\f$ (length \c n_ops).
    std::vector<double> det_cart;
    /// Anti-unitary time-reversal flag \f$\theta_S\f$ per operation (length \c n_ops).
    std::vector<bool> time_reversals;
    /// Index of inverse group element \f$S^{-1}\f$ (length \c n_ops).
    std::vector<int> inv_op;

    /// Mapped atom index \f$J\f$ stored as `[s * n_atoms + I]` (length \c n_ops * n_atoms).
    std::vector<int> atom_map;
    /// Integer cell wrap \f$\mathbf{n}_{S,I}\f$ stored as `[s * n_atoms + I]`.
    std::vector<std::array<int, 3>> atom_translation;
    /// Inverse atom permutation `atom_map[inv_op[s], I]`.
    std::vector<int> inv_atom_map;
    /// Inverse cell wrap associated with `inv_op[s]`.
    std::vector<std::array<int, 3>> inv_atom_translation;

    /// Unit-cell indices of irreducible representative atoms (length \c n_irred_atoms).
    std::vector<int> irred_atoms;
    /// Orbit multiplicity of each irreducible representative atom (sums to \c n_atoms).
    std::vector<int> irred_multiplicity;
    /// Maps each unit-cell atom `I` to index `u` in `irred_atoms` (length \c n_atoms).
    std::vector<int> atom_to_irred_idx;
    /// Operation index `s` mapping `irred_atoms[atom_to_irred_idx[I]]` onto `I` (`0` for reps).
    std::vector<int> atom_from_irred_op;
    /// Site-stabilizer operation indices leaving `irred_atoms[u]` mapped onto itself.
    std::vector<std::vector<int>> irred_site_ops;

    /// Validate sizes, identity element, inverse closure, and atom-orbit partition.
    void validate() const;
};

/**
 * @brief Extract crystal or Shubnikov Type I-IV magnetic space group from \p structure via \c
 * spglib.
 *
 * @par Theory
 * Inspects atomic positions, species indices, and (when \c config.nspin >= 2 with non-zero initial
 * magnetic moments) site magnetic vectors/scalars to construct the closed finite symmetry group
 * preserving lattice periodicity and boundary conditions.
 *
 * @par Algorithm
 * Calls \c spg_get_dataset or \c spgms_get_magnetic_dataset, filters incompatible/irrational
 * operations, enforces finite-group closure with greedy subgroup fallback, and computes inverse
 * maps and irreducible-atom orbits. Returns trivial P1 when \c !config.enable_symmetry.
 *
 * @param structure Validated unit-cell \c core::Structure.
 * @param config Validated \c core::SCFConfig (`nspin`, `enable_symmetry`).
 * @param symprec Cartesian tolerance in Bohr (default `1.0e-5`).
 * @param mag_symprec Magnetic moment tolerance in \f$\mu_B\f$ (default `1.0e-4`).
 * @return Validated closed \c SpaceGroupData.
 *
 * @par Invariants
 * - Identity operation is at index `0`.
 * - Distinct \c species_indices are never conflated even if atomic numbers match.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c m_symmetry.F90 and mirrors \c
 * jax_siesta.symmetry.spacegroup.extract_space_group.
 */
[[nodiscard]] SpaceGroupData extract_space_group(const core::Structure& structure,
                                                 const core::SCFConfig& config,
                                                 double symprec = 1.0e-5,
                                                 double mag_symprec = 1.0e-4);

/**
 * @brief Reduce a uniform Brillouin-zone mesh to its symmetry-irreducible wedge (IBZ).
 *
 * @par Theory
 * Maps uniform Bloch wavevectors under \f$\mathbf{k} \mapsto W_S^T \mathbf{k}\f$ (or
 * \f$-W_S^T \mathbf{k}\f$ for primed time-reversal magnetic operations \f$\theta_S =
 * \text{true}\f$), plus \f$\mathbf{k} \mapsto -\mathbf{k}\f$ when \c sg.has_time_reversal_k is
 * true.
 *
 * @par Algorithm
 * Uses \c spg_get_stabilized_reciprocal_mesh directly for half-integer centered/shifted grids and
 * performs exact orbit reduction for general fractional shifts.
 *
 * @param structure Validated unit-cell \c core::Structure (supplies \c pbc).
 * @param sg Validated \c SpaceGroupData.
 * @param mesh Uniform subdivisions `[nk1, nk2, nk3]`.
 * @param shift Fractional shift `[s1, s2, s3]`.
 * @param gamma_centered Match PySCF `make_kpts` convention (`true` shifts even grids by `0` instead
 *        of Monkhorst-Pack `0.5`).
 * @return Reduced \c scf::KPointGrid with weights summing to `1.0`.
 *
 * @par Invariants
 * - \c k_frac.size() >= 1 and sum of weights equals `1.0` to machine precision.
 * - Non-periodic directions always collapse to `nk = 1`, `k = 0.0`.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c kpoint_scf.F90 and mirrors \c
 * jax_siesta.symmetry.spacegroup.build_ibz_kpoint_mesh.
 */
[[nodiscard]] scf::KPointGrid build_ibz_kpoint_mesh(const core::Structure& structure,
                                                    const SpaceGroupData& sg,
                                                    std::array<int, 3> mesh = {1, 1, 1},
                                                    std::array<double, 3> shift = {0.0, 0.0, 0.0},
                                                    bool gamma_centered = true);

/**
 * @brief Symmetrize per-atom magnetic moments over the group (reported moments only).
 *
 * @par Theory
 * Operation \f$S\f$ maps atom \f$I\f$ to \f$J = \pi_S(I)\f$, so an invariant axial moment obeys
 * \f$\mathbf{m}_J = \pm\det(C_S)\, C_S \mathbf{m}_I\f$ (minus for primed operations). The
 * projection is \f$\mathbf{m}_I \leftarrow |G|^{-1} \sum_S \pm\det(C_S)\, C_S^T
 * \mathbf{m}_{\pi_S(I)}\f$; for collinear spin only the sign acts on \f$m_z\f$. (Before
 * OPEN_ISSUES R-P2 the product used \f$C_S\f$, wrong for 3-, 4- and 6-fold operations permuting
 * atoms.)
 *
 * @param sg Validated \c SpaceGroupData.
 * @param nspin Spin dimension; nothing is done for \c nspin == 1.
 * @param moments Per-atom moments \f$(m_x, m_y, m_z)\f$, symmetrized in place.
 */
void symmetrize_atomic_moments(const SpaceGroupData& sg, int nspin,
                               std::vector<std::array<double, 3>>& moments);

} // namespace siesta_kokkos::symmetry
