/**
 * @file grid_device.hpp
 * @brief Internal device kernels of the grid density and potential matrix (OPEN_ISSUES D1, D-029).
 *
 * The batch orbital values cached by \c build_grid_eval_context and the compact CSR edge tables
 * are uploaded once (\c DeviceGridCache); the density and potential-matrix kernels then run one
 * team per batch with 32 x 32 tiles in team scratch memory. Collinear spin (nspin 1, 2) and
 * LDA/GGA only; the callers fall back to the host loops otherwise.
 */

#pragma once

#include "siesta_kokkos/grid/grid_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace siesta_kokkos::grid::detail {

/// Upload the cached batch orbitals and edge tables of \p ctx (requires \c ctx.orbitals_cached).
[[nodiscard]] std::shared_ptr<const DeviceGridCache>
build_device_grid_cache(const BeckeGrid& grid, const GridEvalContext& ctx,
                        const core::SparsePattern& pattern);

/// Whether \p bytes fit in 80% of the free device memory (always true without a GPU backend).
[[nodiscard]] bool device_memory_fits(std::size_t bytes);

/// Whether the device kernels support this request (cached orbitals, nspin 1/2, no tau/k-weight).
[[nodiscard]] bool device_grid_supported(const GridEvalContext* ctx, int nspin, bool tau,
                                         bool k_weight);

/// Density, gradient and sigma for nspin 1/2 (layouts of \c GridDensityResult).
void compute_density_device(const DeviceGridCache& dc, const std::vector<double>& dm_sparse,
                            int nspin, GridDensityResult& out);

/// Potential matrix (n_pot * nnz) for nspin 1/2 from v_loc and optional GGA grad_pot.
[[nodiscard]] std::vector<double>
assemble_potential_matrix_device(const DeviceGridCache& dc, const std::vector<double>& v_loc,
                                 const std::vector<double>& grad_pot, int nspin);

} // namespace siesta_kokkos::grid::detail
