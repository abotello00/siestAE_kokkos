# Bottleneck Assessment Plan

## Methodology

1. **Host-Transfer Audit (`HostTransferAuditor`):** Run Kokkos Tools `begin_deep_copy` callback around SCF iterations in CI and Phase 4 GPU runs; require `device_to_host_copies() == 0` inside the SCF loop.
2. **Stage-Level Kernel Profiling:** Record wall-clock breakdowns (median of 5 runs) using Kokkos Profiling / Nsight Systems / rocprof across:
   - Setup (symmetry, neighbor list, two-center tables, Becke grid & `GridBatchPlan`, $S(\mathbf{k})$ factor)
   - Bloch assembly & eigensolver (`eigh`)
   - `rhoofd` / `tauofd` GEMMs
   - Multipole projection + 1D radial Poisson + periodic Ewald
   - Device XC (`PW92`, `PBE`, `r2SCAN`)
   - `vmat` / `vmat_tau` GEMMs
   - Post-SCF `DM_out` + variational forces/stress
3. **Reporting Standard:** Every number added to `known_bottlenecks.md` must include commit SHA, hardware model, Kokkos backend, build preset, and median-of-5 timing.
