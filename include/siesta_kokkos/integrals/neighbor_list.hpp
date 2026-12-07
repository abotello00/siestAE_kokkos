/**
 * @file neighbor_list.hpp
 * @brief Periodic \c int64_t CSR orbital-pair neighbor list builder (D-005).
 *
 * @par Theory
 * Enumerates all unit-cell to supercell orbital pairs \f$(\mu, \nu, \mathbf{T})\f$ with
 * lattice shift \f$\mathbf{T} = n_1\mathbf{a}_1 + n_2\mathbf{a}_2 + n_3\mathbf{a}_3\f$
 * satisfying the strict localization cutoff \f$|\mathbf{r}_{\mu 0} - (\mathbf{r}_\nu + \mathbf{T})|
 * < r_{c,\mu} + r_{c,\nu}\f$.
 *
 * @par Algorithm
 * Computes the bounding integer lattice cell box from the maximum orbital cutoff radius and the
 * reciprocal-lattice cell heights, enumerates valid periodic pairs per row in parallel, and builds
 * a sorted \c int64_t CSR \c SparsePattern synced to Kokkos device \c DualView s.
 *
 * @par Invariants
 * - Emitted \c SparsePattern uses 64-bit offsets and passes \c SparsePattern::validate().
 * - Non-periodic axes enforce \f$n_\alpha = 0\f$.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c neighb.f / \c m_handle_sparse and \c jsiesta NumPy neighbor builders.
 */

#pragma once

#include "siesta_kokkos/core/types.hpp"

namespace siesta_kokkos::integrals {

/**
 * @brief Build a sorted \c int64_t CSR \c SparsePattern of overlapping orbital pairs.
 *
 * @par Theory
 * Includes every pair \f$(\mu, \nu, \mathbf{T})\f$ whose inter-orbital separation is strictly
 * below \f$r_{c,\mu} + r_{c,\nu}\f$ (plus optional safety margin \p padding_bohr).
 *
 * @par Algorithm
 * Determines periodic search bounds \f$|n_\alpha| \le \lceil R_{\max} |\mathbf{b}_\alpha| / (2\pi)
 * \rceil\f$, scans candidate supercell shifts, sorts edges lexicographically by \f$(\nu, n_1, n_2,
 * n_3)\f$, and populates \c SparsePattern with device synchronization.
 *
 * @param structure Validated unit-cell \c Structure.
 * @param basis Validated \c BasisData containing orbital positions and cutoffs.
 * @param padding_bohr Optional extra cutoff margin in Bohr (default 0.0).
 * @return Validated and device-synced \c core::SparsePattern.
 *
 * @par Invariants
 * - Symmetric closure: if \f$(\mu, \nu, \mathbf{T})\f$ is present, then \f$(\nu, \mu,
 * -\mathbf{T})\f$ is also present.
 *
 * @par SIESTA/AE Mapping
 * Replaces SIESTA \c ranger / \c mranger neighbor enumeration in native C++.
 */
[[nodiscard]] core::SparsePattern build_neighbor_pattern(const core::Structure& structure,
                                                         const core::BasisData& basis,
                                                         double padding_bohr = 0.0);

} // namespace siesta_kokkos::integrals
