# Known Performance Bottlenecks & Evidence Ledger

All performance statements in this repository follow the strict evidence discipline from `jsiesta`:
every claim must be explicitly labeled **`[measured]`**, **`[read from code]`**, or **`[estimate]`**, and
measured timings must record git commit SHA, hardware, Kokkos backend, and median-of-5 wall times.

## Architectural Rules Inherited from `jsiesta` (Design-Stage `[read from code]`)

1. **Spatial batching + BLAS-3 GEMM (`rhoofd` / `vmat`):** `[read from code]` (`jsiesta_release/docs/design/known_bottlenecks.md`) — edge-parallel kernels recomputing orbitals per `(edge, point)` or contending on global `atomicAdd` bottleneck GPU scaling. `siesta_kokkos` uses `GridBatchPlan` ($B \sim 64\text{--}256$) with `KokkosBatched` / vendor BLAS-3 GEMMs.
2. **64-bit offsets (`int64_t`):** `[read from code]` — `jsiesta` `int32` plan offsets capped grid plans around $2^{31}$ orbital values (~2800 Si atoms). `SparsePattern` and `GridBatchPlan` use `std::int64_t` from Commit 1.
3. **Zero host-staged XC & zero per-SCF host copies:** `[read from code]` — host-staged Libxc took 44% of `jsiesta` r2SCAN iteration time on A100. `siesta_kokkos` evaluates device-native Kokkos XC and audits SCF loops with `HostTransferAuditor`.
4. **Once-per-geometry $S(\mathbf{k})$ factorization & real $\Gamma$/zone-boundary eigh:** `[read from code]` — avoids redundant per-iteration Cholesky factorizations (`jsiesta` D-032).

## Measured Baselines (`siesta_kokkos`)

- **Test Environment (`[measured]`):** `Intel(R) Core(TM) i7-1068NG7 CPU @ 2.30GHz` (4 physical / 8 logical CPUs), macOS, AppleClang 21.0.0, `RelWithDebInfo` (`-O2 -g -DNDEBUG`), uncommitted working tree (post-Phase-1 Round-1 optimization). Note `cpu-openmp` runs with `OMP_PROC_BIND=false` under Homebrew `libomp` (8 threads).

### Phase 1 Round-1 Optimization Summary (`[measured]`)

| Benchmark / Suite | Backend | Before (`s`) | After (`s`) | Speedup | Scope / Notes |
|---|---|---:|---:|---:|---|
| Catch2 full suite (`27` cases, `39,165` assertions) | `cpu-openmp` | `459.600` | `206.387` | **2.23x** | `0` failures, `0` skipped |
| Catch2 `[observables][scf_fd]` (full-SCF FD) | `cpu-openmp` | `323.183` | `109.031` | **2.96x** | SCF reuse of `grid_ctx`, `tc_der`, `h_free0` |
| Catch2 `[observables][fixed_dm]` (fixed-DM FD) | `cpu-openmp` | `97.951` | `68.646` | **1.43x** | Geometry changes each FD step |
| Catch2 End-to-end SCF (`test_scf.cpp`) | `cpu-openmp` | `12.399` | `5.757` | **2.15x** | Cached orbitals, flat Hartree, single-thread BLAS |
| Catch2 full suite (`27` cases, `39,165` assertions) | `cpu-serial` | `1706.183` | `623.870` | **2.73x** | `0` failures, `0` skipped |
| Pytest external-reference parity (`21` tests) | `cpu-openmp` | `305.273` | `114.839` | **2.66x** | `21/21` passed, zero relaxed tolerances |
| `siesta_kokkos_run` `H2O/PBE` (`ReallyTight`, `l=10`) | `cpu-openmp` | `11.879` | `3.482` | **3.41x** | Median of 5: `[3.989, 3.497, 3.482, 3.482, 3.480]` |
| `siesta_kokkos_run` `Si 2x2x2` (`Tight`, `l=8`, SCF+F+σ) | `cpu-openmp` | `76.842` | `27.302` | **2.81x** | Median of 5: `[27.449, 28.037, 27.302, 26.818, 26.907]` |
| Pytest `H2O/LDA` STO-3G SCF | `cpu-openmp` | `11.860` | `3.443` | **3.44x** | Single JUnit timing |
| Pytest `CO/PBE` STO-3G SCF | `cpu-openmp` | `8.085` | `3.107` | **2.60x** | Single JUnit timing |
| Pytest `N2/PBE` STO-3G SCF | `cpu-openmp` | `5.319` | `1.919` | **2.77x** | Single JUnit timing |
| Pytest `MgO 2x2x2` STO-3G SCF+F+σ (parity) | `cpu-openmp` | `113.152` | `41.040` | **2.76x** | Single JUnit timing (`28.054 s` for `Si 2x2x2`) |

### Bottlenecks Diagnosed (`sample`) & Eliminated in Round 1

1. **Nested OpenBLAS threading under Kokkos OpenMP (`[measured]`):** Disabling OpenBLAS internal threads (`openblas_set_num_threads(1)`) inside `KokkosGuard` under `Kokkos::OpenMP` eliminated nested barrier contention in batched `dgemm`/`dsygv` (`src/core/kokkos_ctx.cpp`).
2. **Solid harmonic zero-init & repeated normalizations (`[measured]`):** Precomputed the `11 x 11` normalization table (now the device-callable `detail::solid_harmonic_norm(l, |m|)`, D-014), added `l_max <= 1` fast paths, split value-only evaluation, and removed `{}` `_platform_bzero` zero-initialization (`include/siesta_kokkos/core/math_utils.hpp`).
3. **Multipole Hartree splines, transcendental calls & periodic Ewald (`[measured]`):** Cached free-atom fields across fixed-geometry SCF (`evaluate_free_atom_fields`), cached Lebedev $Y_{lm}$ projections, flattened per-atom multipole splines/adjoints (`FlatAtomSplines`), hoisted `exp`/`cbrt` in radial interpolation, reduced reciprocal Ewald to canonical half-space via 3-trig phase recurrence with fused adjoint, and used `Kokkos::Schedule<Kokkos::Dynamic>` (`src/hartree/multipole_hartree.cpp`).
4. **Redundant grid orbital evaluation inside SCF (`[measured]`):** Added `GridEvalContext` caching CSR batch edges and `(Phi, grad_Phi)` up to a 1 GiB budget (`build_grid_eval_context`), grouped `(atom, shift)` radial lookups in `eval_batch_orbitals`, and switched grid kernels to dynamic scheduling (`src/grid/grid_kernels.cpp`).
5. **Becke/SSF setup, two-center FFT twiddles & SCF->forces reuse (`[measured]`):** Cached all 6 Lebedev rules and SSF reciprocal/Bragg-Slater tables (`src/grid/becke_grid.cpp`), cached `RealGauntTable` & reused twiddle scratch (`src/integrals/two_center.cpp`), and reused `tc_der`, `grid_ctx`, and `h_free0` from SCF into `compute_variational_forces_and_stress` (`src/scf/driver.cpp`, `src/observables/forces_stress.cpp`).
6. **Remaining dominant cost (`[read from code]`):** Non-batched FD geometry perturbations in `[observables][fixed_dm]` (`68.6 s` `cpu-openmp`) and periodic 2x2x2 k-mesh Ewald / GGA force evaluation prior to Phase 2 `spglib` IBZ & irreducible-atom symmetry reduction.

### Phase 2 Native Symmetry Impact (`[measured]`, `cpu-openmp`)

Adding native `spglib` space/magnetic group symmetry (`enable_symmetry = true`: IBZ $k$-mesh reduction, irreducible-atom Becke/SSF grid & multipole Poisson unfolding, irreducible two-center orbits, and ELL $\mathcal{P}_{\text{sym}}$ projection):

| System / Parity Test (`cpu-openmp`, `RelWithDebInfo`) | Phase 1 Baseline (`s`) | Round-1 Opt No-Sym (`s`) | Phase 2 With Symmetry (`s`) | Total Speedup | Symmetry Reduction |
|---|---:|---:|---:|---:|---|
| Pytest `Si 2x2x2` STO-3G PBE (`Tight`, `l=8`) | `76.842` | `28.054` | `15.015` | **5.12x** | 48 ops, `1/2` atoms, `3/8` IBZ kpts (faster than PySCF DF `18.409 s`) |
| Pytest `H2O/LDA` STO-3G SCF | `11.860` | `3.443` | `2.687` | **4.41x** | $C_{2v}$ 4 ops, `2/3` irred atoms |
| Pytest `H2O/PBE` STO-3G SCF+Forces | `11.879` | `3.330` | `2.837` | **4.19x** | $C_{2v}$ 4 ops, `2/3` irred atoms |
| Pytest `N2/PBE` STO-3G SCF+Forces | `5.319` | `1.833` | `1.479` | **3.60x** | `1/2` irred atoms |
| Pytest `MgO 2x2x2` STO-3G PBE (`Tight`, `l=8`) | `113.152` | `41.040` | `41.778` | **2.71x** | `2/2` irred atoms (distinct species), `3/8` IBZ kpts |
| Full Catch2 suite (`39` cases/sections, `43,859` assertions) | — | — | `320.534` (`cpu-openmp`) / `993.358` (`cpu-serial`) | — | Includes new full-BZ vs IBZ SCF/FD tests (`0` failures) |

## Phase 3 & Phase 4 Measured Profiling, Streaming, & Supercell Scaling (`[measured]`)

- **Test Environment (`[measured]`):** `Intel(R) Core(TM) i7-1068NG7 CPU @ 2.30GHz`, macOS, AppleClang 21.0.0, `RelWithDebInfo` (`-O2 -g -DNDEBUG`), `uncommitted-worktree`, `Kokkos::OpenMP` (`OMP_PROC_BIND=false`, 8 threads) and `Kokkos::Serial`, measured via `siesta_kokkos_run --profile-scf --audit-transfers`.
- **SCF Zero-Transfer Audit (`[measured]`):** Every profiled run below (cached and `--force-stream`, OpenMP and Serial, collinear/NC/SOC, PBE and `r2SCAN`) recorded **`scf_device_to_host_copies = 0`** and **`scf_total_deep_copies = 0`** inside the SCF loop (`HostTransferAuditor`). **CPU backends only:** on a discrete GPU (`gpu-cuda`, NVIDIA A16, D-014) the same audit records **3 device-to-host copies per SCF iteration** — the `XCFunctionalDispatcher` `sync_host()` of `exc`, `v_rho`, `v_sigma` (`n_pts`-sized; +`v_tau` for meta-GGA) — because host and device memory alias on CPU backends and the audit cannot see the copies there.

### Si Diamond Supercell Scaling (`[measured]`, `SZ`, `Light`, `l_hartree=4`, Gamma, PBE)

| System (`N_atoms`) | Mode / Backend | Total (`s`) | `sym` (`s`) | `tc` (`s`) | `scf_hartree` (`s`) | `scf_grid+vmat` (`s`) | `scf_eigs` (`s`) | `sym_proj` (`s`) | Symmetry / Parallel Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Si-2` (`2`) | `omp`, `sym=True` (med-of-3) | `0.818` | `0.078` | `0.374` | `0.167` | `0.063` | `0.001` | `0.003` | `d2h=0`, `4150` irred pts, `nnz=6754` |
| `Si-2` (`2`) | `omp`, `sym=False` (med-of-3) | `0.980` | `0.000` | `0.362` | `0.299` | `0.106` | `0.001` | `0.000` | `1.20x` sym speedup; `serial` `sym=True`: `3.032 s` (**3.71x** OpenMP) |
| `Si-2` (`2`) | `omp`, `sym=True`, `--force-stream` (`chunks=3`) | `0.863` | `0.076` | `0.359` | `0.159` | `0.114` | `0.001` | `0.003` | `+5.5%` streaming re-eval overhead (`dE = 0.0 Ha`) |
| `Si-8` (`8`) | `omp`, `sym=True` (med-of-3) | `2.324` | `1.176` | `0.376` | `0.379` | `0.084` | `0.009` | `0.043` | **2.17x** vs `nosym` (`5.039 s`), **2.39x** vs `serial` (`5.548 s`) |
| `Si-8` (`8`) | `omp`, `sym=True`, `--force-stream` (`chunks=3`) | `2.442` | `1.153` | `0.388` | `0.403` | `0.151` | `0.009` | `0.047` | `+5.1%` streaming overhead (`dE = 0.0 Ha`) |
| `Si-16` (`16`) | `omp`, `sym=True` (med-of-3) | `3.094` | `1.508` | `0.441` | `0.541` | `0.089` | `0.035` | `0.062` | **4.22x** vs `nosym` (`13.051 s`); `hart` cut `8.812 -> 0.541 s` |
| `Si-16` (`16`) | `omp`, `sym=True`, `--force-stream` (`chunks=3`) | `3.216` | `1.531` | `0.439` | `0.555` | `0.153` | `0.035` | `0.066` | `+3.9%` streaming overhead (`dE = 0.0 Ha`) |
| `Si-32` (`32`) | `omp`, `sym=True` (1 run) | `9.459` | `6.905` | `0.560` | `0.783` | `0.091` | `0.189` | `0.239` | **3.55x** vs `nosym` (`33.553 s`, where `hart=23.312 s`) |
| `Si-64` (`64`) | `omp`, `sym=True` (1 run) | `137.758` | `128.629` | `1.466` | `1.304` | `0.102` | `1.392` | `2.486` | `n_orb=576`, `nnz=216128`, `npts=4150` (`d2h=0`) |

### Phase 3 Physics Profile Timings (`[measured]`, `cpu-openmp`, `d2h=0`)

| System / Features | Basis / Grid | Sym | Iterations | Total (`s`) | Breakdown Highlights |
|---|---|---|---:|---:|---|
| `H2O/PBE` AE (`AtomicZora`, Forces) | `DZP`, `Tight` | `True` | `14` | `2.255` | `tc=0.597s`, `hart=0.872s`, `xc=0.272s`, `fs=0.200s` |
| `H2O/PBE` Frozen-Core (`DZP`, Forces) | `DZP`, `Tight` | `True` | `13` | `2.816` | Includes core-density grid + Huzinaga projection in `faz=0.684s` |
| `H2O/r2SCAN` (`AtomicZora`, Forces) | `DZP`, `Tight` | `True` | `14` | `2.943` | Only `+0.688 s` (`1.31x`) vs PBE for meta-GGA `tau` + Hessian stress |
| `Co-hcp` (`nspin=2`, `AtomicZora`, `2x2x2`) | `SZ`, `Interm.` | `False / True` | `19 / 15` | `8.269 / 4.464` | **1.85x** sym speedup (`E = -2798.196206 / -2798.196205 Ha`) |
| `Co-hcp` (`nspin=4`, `AtomicZora`, `2x2x2`) | `SZ`, `Interm.` | `False / True` | `20 / 15` | `11.239 / 6.483` | **1.73x** sym speedup (`E = -2798.196206 / -2798.196205 Ha`) |
| `Co-hcp` (`nspin=8`, `ZoraSoc`, `2x2x2`) | `SZ`, `Interm.` | `False / True` | `15 / 14` | `9.398 / 5.950` | **1.58x** sym speedup (`E = -2798.196595 / -2798.196595 Ha`) |

### Phase 4 Diagnosed Bottlenecks & GPU Node Readiness (`[measured]` / `[read from code]`)

1. **Supercell Symmetry Setup Scaling (`[measured]`, resolved by D-013 — see below):** On `Si-64` (`2x2x2` conventional supercell), all physics (two-center `1.466 s`, grid density/vmat `0.102 s`, Hartree `1.304 s`, 8x LAPACK eigensolve `1.392 s`, `sym_proj` `2.486 s`, post-SCF `0.298 s`) took **`9.129 s`**, while `symmetry_s` (`build_symmetry_closed_pattern` + `NativeSymmetryEngine` `ELL` projection construction across all `48 * 32 = 1536` supercell space-group+translation operations) took **`128.629 s` (93.4%)**. Future optimization: factor pure supercell translations out of point-group operations during orbit/ELL construction.
2. **Double-Buffered Pinned Streaming (`[measured]` & `[read from code]`):** When orbital storage (`grid_total_orbital_bytes`) fits within `grid_max_cache_bytes` (default `1 GiB`), `(Phi, grad_Phi)` remain resident (`orbitals_cached = true`, `15.32 MB` across all `4150` irreducible `Si` grid points). Under tight memory budgets (`--grid-cache-mb` or `--force-stream`), `GridEvalContext` allocates two ping-pong `core::PinnedHostMemSpace` + `core::DeviceMemSpace` chunk buffers (`stage_stream_chunk`) with `< 6%` overhead on CPU OpenMP and exact `<= 1e-13` parity.
3. **GPU Backends (`[read from code]`; first CUDA hardware run in D-014 below):** `CMakePresets.json` (`gpu-cuda`, `gpu-hip`, `gpu-sycl`), device-native LDA/PBE/PBEsol/`r2SCAN` Kokkos XC kernels, `core::PinnedHostMemSpace` (`CudaHostPinnedSpace` / `HIPHostPinnedSpace` / `SYCLHostUSMSpace`), and `HostTransferAuditor` are compiled and verified on CPU OpenMP/Serial; GPU wall timings and A100/H100/MI300A bandwidth measurements await GPU node access.

## D-013 Translation-Factorized Symmetry Projection & Orbit-Wise CSR Closure (`[measured]`)

- **Environment (`[measured]`):** `Intel(R) Core(TM) i7-1068NG7 CPU @ 2.30GHz`, macOS, AppleClang 21.0.0, `RelWithDebInfo`, `Kokkos::OpenMP` (`OMP_PROC_BIND=false`, 8 threads), uncommitted working tree (repository has no commits yet), `siesta_kokkos_run --run-scf <case> --profile-scf`.
- **Cases:** Si diamond conventional-cell supercells, `a = 10.2612` Bohr, `SZ`, `light`, `l_hartree = ewald_lmax = 4`, Gamma, PBE, `enable_symmetry = true`, no forces/stress. Case generator: `gen_si.py` (session scratchpad; trivially reproducible).
- **Diagnosis (`[measured]`, macOS `sample`):** `compile_projection_table` emitted one triplet per (edge, operation, nonzero $D$-element) and globally sorted them — $O(\text{nnz}\,|G|)$ (`~3.3e8` triplets on Si-64) — and the resulting ELL table had row width $\sim|G|$, which also made every per-SCF `sym_proj` pass $O(\text{nnz}\,|G|)$. After that fix, `build_symmetry_closed_pattern` (`seed x |G| x 2` keys + global sort) dominated the remaining setup.
- **Fix (`[read from code]`):** `src/symmetry/projection.cpp` — exact factorization $\mathcal{P}_G = \mathcal{P}_{G/T}\circ\mathcal{P}_T$ over the normal pure-translation subgroup $T$ (identity rotation, no time reversal) with the coset ELL stage stored only on $T$-orbit representative edges (`ProjectionTable::{trans_orbit, rep_of_edge, n_translations, n_coset_ops, n_rep_edges}`), and orbit-wise hash-set CSR closure.

| System | `n_orb` | `nnz` | Total before (`s`) | Total after (`s`, med-of-3) | `symmetry_s` before → after | `sym_proj` (all SCF iters) before → after |
|---|---:|---:|---:|---:|---|---|
| `Si-8` (`|T|=4`, `|G|=192`) | `72` | `26,920` | `2.481`¹ | `1.284` `[1.263, 1.284, 1.293]` | `1.239`¹ → `0.088` | `0.046`¹ → `0.007` |
| `Si-16` | `144` | `53,840` | `3.094`² | `1.661` `[1.656, 1.661, 1.683]` | `1.508`² → `0.061` | `0.062`² → `0.008` |
| `Si-32` | `288` | `107,680` | `9.459`² | `2.559` `[2.537, 2.559, 2.615]` | `6.905`² → `0.104` | `0.239`² → `0.012` |
| `Si-64` (`|T|=32`, `|G|=1536`) | `576` | `215,360` | `137.758`² | **`6.169`** `[6.163, 6.169, 6.213]` | **`128.629`² → `0.330`** | **`2.486`² → `0.027`** |

¹ Measured this session with the pre-D-013 binary at `a = 10.2631` Bohr (same `nnz`, `n_orb`).
² Phase 4 ledger rows above (previous session; Si-64 recorded `nnz = 216,128`, so the supercell geometry differed slightly from this table — the before/after ratio is indicative, not like-for-like).

- **Correctness (`[measured]`):** `Si-8` `final_post_scf_free_e` identical to the pre-D-013 binary within `2.6e-12` Ha (same 8 iterations); `Si-64` symmetry-on vs symmetry-off (`a = 10.2631`, `115.6 s` no-sym) `|dE| = 1.8e-11` Ha (`2.8e-13` Ha/atom), Mulliken charges `<= 1.3e-12`; new Catch2 case `[symmetry][projection][supercell]` matches the unfactorized full-group projector to `< 1e-13` on Si conventional (`nspin=1`) and AFM BCC 2x1x1 Type-IV (`nspin=1,2,4,8`), and was mutation-tested (breaking the translation stage fails it).
- **Remaining Si-64 profile (`[measured]`):** two-center `1.472 s`, Hartree `1.446 s`, 1x Gamma LAPACK eigensolve over SCF `1.569 s`, grid density+vmat `0.101 s`, symmetry setup `0.330 s`. Next candidates: `integrals::build_neighbor_pattern` (visible in `sample` at Si-64) and the dense eigensolver for larger cells.

## D-014 Linux/CUDA Bring-Up on UU `gemini2`, BLAS-3 Density Matrix, Threaded Eigensolve, & Hartree Chunking (`[measured]`)

- **Platforms (`[measured]`, 2026-11-29, run while Snellius was in maintenance):**
  - **`S`** — `gemini2` `short` node `science-bs43`: 2x Intel Xeon E5-2640 v4 (20 cores, 2.4 GHz), GCC 11.5.0, `RelWithDebInfo` (`-O2 -g`), `Kokkos::OpenMP` (`OMP_PLACES=cores OMP_PROC_BIND=spread`), conda-forge OpenBLAS 0.3.34 (pthreads), Libxc 7.1.2, spglib 2.8.0, FFTW 3.3.10.
  - **`G`** — `gemini2` `gpu16` nodes `science-bs49/50`: 2x Intel Xeon Gold 6346 (32 cores) + 4x NVIDIA A16 (GA107, `sm_86`, 15 GB, weak FP64), driver 620.70.06, CUDA 12.4, `nvcc_wrapper` + GCC 11.5, `Kokkos_ARCH_AMPERE86`, 16 host OpenMP threads. **Host CPUs on these nodes run ~4x slower than the login node** (pure-Python loop `5.70 s` vs `1.37 s`; 1-thread `dgemm` `n=2000` `0.72 s` vs `0.18 s`; slower than the 2016 Broadwell `S` nodes; no cpufreq driver) — `G` host-side timings are inflated and only comparable with each other.
  - **`L`** — the macOS laptop of the D-013 section (8 threads).
  - Cases: `gen_si.py` Si supercells of the D-013 section, plus Si-128 (`4x2x2`, `n_orb = 1152`) and Si-216 (`3x3x3`, `n_orb = 1944`). Scripts, cases, and raw JSON: `~/siesta_kokkos_bench` on `gemini2`.

### Diagnosis (`[measured]`)

1. **Dense density-matrix build (`scf_eigensolve_s`).** OpenBLAS `dsyevd` on `n = 576` takes `0.039 s` single-threaded on `gemini2`, yet Si-64 spent `~1.04 s` per SCF step in `scf_eigensolve_s`, independent of thread count, growing as $n^3$ (Si-128 `54.7 s`, Si-216 `221.4 s` over 7 steps on `G`, 32 threads). The cost was `LapackEigenSolver::solve`'s scalar rank-1 accumulation of $D$ and $E$ over every state with $f_m > 0$ — all $n$ states at the default 300 K — i.e. $4n^3$ scalar flops per spin/k that GCC `-O2` does not vectorize (AppleClang `-O2` does, which is why `L` showed only `1.57 s`).
2. **Hartree parallel ceiling.** `MultipoleHartreeEngine::evaluate` chunked points as `n_points / 512` (max 64): Si-64's 4,150 symmetry-irreducible points gave **8 chunks**, so `scf_hartree_s` on `S` plateaued at `3.23 s` from 8 to 20 threads.
3. **Serial LAPACK.** Under `Kokkos::OpenMP` OpenBLAS is pinned to one thread for the whole run, including the dense eigensolve, which runs outside every parallel region. On Linux the pin itself had silently never executed (detected via `OPENBLAS_CONFIG_H`, which conda-forge's netlib-style `cblas.h` lacks).
4. **GPU-only defects (invisible on CPU backends, where `DeviceMemSpace` aliases host memory):** `nvcc` rejected run-time indexing of the namespace-scope `constexpr` table `detail::kSolidHarmonicNorm` in device code (the only compile error), and `--force-stream` segfaulted because `stage_stream_chunk` handed `DeviceMemSpace` pointers to `HostExecSpace` grid consumers.

### Optimization results (`[measured]`, `S`, 20 threads; `total / scf_eigensolve_s / scf_hartree_s` in seconds; median of 3 where marked)

| System (`n_orb`) | BLAS-3 DM (`dgemm`) | + threaded LAPACK | + Hartree chunking (final) |
|---|---|---|---|
| Si-8 (`72`) | `1.936 / 0.009 / 1.079` | — | `1.372 / 0.010 / 0.579` (med-of-3) |
| Si-64 (`576`) | `7.379 / 0.642 / 3.241` (med-of-3) | `7.127 / 0.392 / 3.212` | **`5.832 / 0.405 / 2.085`** (med-of-3) |
| Si-128 (`1152`) | `15.394 / 3.738 / 4.451` | `13.408 / 1.586 / 4.584` | `13.210 / 1.405 / 4.576` |
| Si-216 (`1944`) | `36.784 / 15.980 / 5.885` | `25.522 / 4.708 / 5.841` | **`22.946 / 4.246 / 4.108`** |
| Si-64 no-sym (`576`, 265,600 pts) | `109.994 / 0.636 / 88.456` | — | `96.324 / 0.713 / 76.037` |

- **Before the BLAS-3 rewrite** (scalar DM loops; `G` host, 32 threads, same binaries otherwise): Si-64 `21.7 s` (`eig 8.31 s`), Si-128 `83.0 s` (`eig 54.7 s`), Si-216 `279.2 s` (`eig 221.4 s`). Same-node `G` before/after (CUDA build, 16 threads): Si-64 `27.5 -> 21.2 s`, Si-128 `89.0 -> 46.5 s` (`eig 53.5 -> 11.1 s`). On `L`: Si-64 `eig 1.57 -> 0.70 s` (BLAS-3) `-> 0.48 s` (threaded LAPACK), total `6.17 -> 5.18 s`.
- **Threaded LAPACK threshold:** with all 20 threads on Si-8 (`n = 72`) the eigensolve rose `0.009 -> 0.216 s` and the following `sym_proj` region `0.005 -> 0.114 s` (OpenBLAS wake-up + worker spin-wait contending with `Kokkos::OpenMP`); `kThreadedLapackMinDim = 256` keeps small problems single-threaded (final Si-8 row).
- **Si-64 strong scaling (`S`, final):** `1 / 4 / 8 / 20` threads = `26.94 / 9.75 / 7.29 / 5.83 s` (`4.6x`); Hartree `18.03 / 4.94 / 3.12 / 2.09 s` (previously `19.98 / 4.83 / 3.23 / 3.24 s`, flat beyond 8).
- **Correctness:** all energies within `<= 2e-12` Ha of the pre-change code (summation order); repeat runs at fixed thread count bitwise identical; Si-64 `1 / 4 / 8 / 20`-thread energies within `7.5e-13` Ha.

### First CUDA hardware run (`[measured]`, `G`, NVIDIA A16)

- **Correctness:** `gpu-cuda` reproduces the OpenMP energies on Si-8, Si-64, Si-128, Si-216 to `<= 3e-12` Ha; `--force-stream` vs cached `dE = 0` Ha (Si-8, Si-64) after the D-014 streaming fix.
- **Transfer audit:** **`scf_device_to_host_copies = 3` per SCF iteration** (24 over 8 iterations; 21 over 7) — `XCFunctionalDispatcher::evaluate_pointwise` `sync_host()` of `exc`, `v_rho`, `v_sigma` (`n_pts`-sized). The Phase 4 `d2h = 0` audit is a CPU-backend result only.
- **Device utilization (`nsys` from CUDA 13.5 on the CUDA 12.4 binary, Si-64):** 10 kernel launches, all `eval_xc_kokkos`, **`3.24 ms` total GPU time against `> 20 s` of wall time**; `18.9 MB` H2D in 109 copies, `2.0 MB` D2H in 31. Grid density/`vmat`, Hartree, two-center, eigensolver, and mixer all execute on `HostExecSpace`, so CUDA wall time is host time (final Si-64 `16.2 s` on the throttled `G` host). **GPU speedups require porting the grid kernels and Hartree point loops to the device execution space** (next GPU item); A16 FP64 is also too weak for production timing — A100/H100 (Snellius) remain the target.

### Remaining profile & next candidates (`S`, 20 threads, final)

- Si-216 `22.9 s`: two-center `7.24 s`, eigensolve `4.25 s`, Hartree `4.11 s`, symmetry setup `3.72 s`, free-atom ZORA `2.39 s`.
- `neighbor_two_center_s` scales poorly (Si-64 `3.52 s` at 1 thread -> `1.62 s` at 20); `free_atom_zora_s` is thread-independent (`~0.70 s` on Si-64, serial); no-symmetry runs are Hartree-bound (`76 s` of `96 s` on Si-64).
- **Libxc 7.1.2 portability:** `test_xc.cpp` "Device-native Kokkos XC matches Libxc to 1e-14" fails on Linux with Libxc 7.1.2 at one point (`rho = 1e-10`, PBE `v_sigma = 1.0776e9`, `|diff| = 1.2e-4`, relative `1.1e-13`) and passes on the same Linux toolchain linked to conda-forge Libxc 7.0.0 (`[xc]` `1,167` assertions) — a Libxc 7.1 low-density change, not a kernel or compiler issue. Tolerance policy decision pending.

## D-015 Cost Relative to SIESTA 5.4.2 (`[measured]`, laptop, 2026-11-29)

- **Environment:** Intel Core i7-1068NG7 (4 cores / 8 threads), macOS. SIESTA 5.4.2 (`GNU-15.2.0 -O3 -march=native`, MPI build) with PseudoDojo 0.5 `nc-sr-05_pbe_standard` PSML, `MeshCutoff 200 Ry`, DZP (SIESTA default `PAO.EnergyShift`), molecules in a 12 Angstrom box. siesta_kokkos `cpu-openmp` (AppleClang, `RelWithDebInfo`), DZP, grid `intermediate`, symmetry on, `energy_shift_ev = 0.02` for Fe. PBE, identical structures and k-meshes, wall time including basis generation, forces and stress. Script: `docs/design/bench_siesta_comparison.py`.
- "One core": SIESTA 1 MPI rank, siesta_kokkos 1 thread. "Laptop": SIESTA 4 ranks (`Diag.ParallelOverK T` for Si-2, Fe, Pt; without it SIESTA Fe took 14.7 s, Pt 6.0 s, Si-2 2.6 s on 4 ranks), siesta_kokkos 8 threads.

| System | Electrons SIESTA/AE | Orbitals SIESTA/AE | Grid: SIESTA mesh / AE points | One core SIESTA (s) | One core AE (s) | Laptop SIESTA (s) | Laptop AE (s) | AE/SIESTA (laptop) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| H2O | 8 / 10 | 23 / 24 | 108^3 / 23,721 | 4.74 | 4.32 | 2.26 | 1.67 | 0.74 |
| Si-2, 4x4x4 shifted | 8 / 28 | 26 / 36 | 30^3 / 10,544 | 4.36 | 18.27 | 1.64 | 6.09 | 3.7 |
| Si-8, 2x2x2 shifted | 32 / 112 | 104 / 144 | 48^3 / 10,544 | 13.51 | 22.14 | 4.95 | 7.38 | 1.5 |
| Si-64, Gamma, symmetry | 256 / 896 | 832 / 1152 | 96^3 / 10,544 | 99.33 | 55.22 | 30.42 | 25.29 | 0.83 |
| Si-64, Gamma, **no symmetry** | 256 / 896 | 832 / 1152 | 96^3 / 674,816 | - | - | 29.23 | 684.74 | **23** |
| bcc Fe FM, 8x8x8 shifted, 1000 K | 16 / 26 | 19 / 21 | 18^3 / 10,058 | 12.33 | 28.43 | 2.05 | 9.16 | 4.5 |
| fcc Pt, 8x8x8 shifted, 1000 K | 18 / 78 | 19 / 46 | 20^3 / 10,340 | 5.51 | 51.25 | 1.51 | 17.76 | 11.8 |

- **Reading (`[measured]`):** with symmetry the irreducible AE grid does not grow with a perfect supercell (10,544 points for Si-2 to Si-64), so symmetric cells are cheap; without symmetry the multipole Hartree solver (`O(n_points x n_atoms_in_range)`; 76 of 96 s for Si-64 no-sym on 20 cores, D-014) makes siesta_kokkos ~23x slower than SIESTA's FFT at 64 atoms. Heavy elements pay for the core: Pt has 4.3x the electrons and 2.4x the orbitals.
- **Accuracy context (`[measured]`, pressures at the experimental lattice constants):** Si 5.43 A: SIESTA +2.61 GPa, AE DZP +1.46 GPa (default shift) / ~+3.0 GPa (0.02 eV); bcc Fe 2.83 A: SIESTA -6.62 GPa, moment 2.17 mu_B; AE (0.02 eV) -1.39 GPa, 2.24 mu_B; fcc Pt 3.92 A: SIESTA +9.10 GPa; AE +9.51 GPa (0.02 eV) but -5.60 GPa with the default 0.136 eV shift.
- **Pt re-timed with the D-016 d-block default energy shift (0.02 eV)**: 51.25 s one core / 17.76 s laptop (with 0.136 eV: 48.23 s / 16.27 s). SIESTA Pt times are from the first runs (a later rerun reused its `.DM` file and is not comparable).
- **Defect found:** AE basis generation fails for Au with ZORA (`Atomic Numerov solver failed to bracket shell`, SZ and DZP, any energy shift); non-relativistic Au and ZORA Ag, Pt, W, Pb work.

## D-020: Fe and Pt Re-Timed After the Polarisation Fix (2026-11-29)

- **Change:** elements whose outermost valence shell is s now get a p polarisation shell (SIESTA convention): Fe 21 -> 24 and Pt 46 -> 49 orbitals per atom; the ZORA kinetic factor uses the own-atom-weighted potential (no cost change).
- **Timings (`[measured]`, same settings as the D-015 table):** bcc Fe FM 43.37 s one core / 14.97 s laptop (was 28.43 / 9.16 s; 3.5x / 7.3x SIESTA); fcc Pt 63.24 s / 21.30 s (was 51.25 / 17.76 s; 11.5x / 14.1x).
- **Accuracy context:** pressures at the experimental lattice constants are now Fe +2.23 GPa (moment 2.13 mu_B), Pt +18.3 GPa (SIESTA +9.1). The earlier closer Pt value came from a cancellation between the missing 6p shell and the ZORA gauge error; ACWF PBE: Pt V0 +3.6 % with DZP (`docs/user_guide/accuracy.rst`).
- **ACWF benchmark cost:** 15 crystals x 7 volumes with DZP in 1569 s on the laptop (Na 14 s ... W 222 s).

## D-021: Cost Table Re-Timed With the Per-Row Energy-Shift Defaults (2026-11-30)

- **Change:** main-group orbitals are longer (0.02 eV instead of 5 mHa; Si non-zeros +75 %), 3d/4d shorter (5 mHa instead of 0.02 eV), 5d 0.05 eV.
- **siesta_kokkos times (`[measured]`, one core / laptop, SIESTA times unchanged from D-015):** H2O 4.37 / 1.72 s (0.92x / 0.76x); Si-2 23.17 / 8.39 s (5.3x / 5.1x); Si-8 29.91 / 11.43 s (2.2x / 2.3x); Si-64 symmetry 71.29 / 32.39 s (0.72x / 1.06x); **Si-64 no symmetry - / 2317.5 s (79x; was 684.7 s, 23x)**; Fe 28.64 / 10.25 s (2.3x / 5.0x); Pt 59.82 / 21.22 s (10.9x / 14.1x).
- **Reading:** the low-symmetry Hartree cost grows steeply with the orbital range (more atoms in range of each grid point and more density non-zeros), so the main-group default makes the C1 bottleneck 3.4x worse; `energy_shift_ev=0.136` restores the D-015 cost. Pressures at the experimental lattice constants: Si +3.1 GPa, Fe +5.1 GPa (2.13 mu_B), Pt +21.8 GPa.

## D-022: Grid Matrices for Long-Range Bases, Bloch Phase Table, Tier-Basis Cost (2026-12-01)

- **Diagnosis (`[measured]`, laptop, Cu tier2):** `assemble_potential_matrix`, `assemble_zora_soc_matrix` and `assemble_kinetic_weighted_matrix` stored per-batch contribution lists and scattered them serially into the sparse matrix; with the long confinement radii of the tier bases this was the dominant, single-threaded cost and held GBs. The eigensolver evaluated cos/sin per CSR element per k-point and SCF step.
- **Change:** batches grouped into up to 64 contiguous blocks with private accumulators (<= 256 MB), summed in block order (deterministic, thread-count independent); Bloch phases computed once per distinct lattice translation (`build_shift_table`, `bloch_phases`), bitwise identical. Cu tier2 CPU use 48 % -> 300-425 % of 8 cores.
- **On-site integral fix (A10) as a cost fix:** with the truncated on-site kinetic energy the SCF of heavy elements fought a spurious minimum; after the fix Au tier3 per EOS 4.8 h -> 63 min, Li tier3 17 h (laptop, before the block accumulation) -> 8.5 min.
- **ACWF EOS cost (`[measured]`, Snellius genoa, 48 cores, `tight`, seven volumes, k spacing 0.10 1/A):** tier2 1-81 min (Li 1, Na 1, Mg 1, Si 3, Al 3, Ge 7, C 8, Ag 9, Mo 12, W 13, Fe 14, Pt 16, Cu 37, Au 70, Pb 81), total 4.5 h; tier3 2-158 min (Mg 2, Li 9, Al 11, Pb 12, Na 12, Si 14, Ge 16, Ag 21, C 32, Mo 55, Au 63, Pt 95, W 112, Cu 124, Fe 158), total 12.2 h. Pb/Au tier2 are slower than tier3 because their SCF needed more iterations.
- **Peak memory (MaxRSS, `[measured]`):** tier2 1.2-17 GB (Fe 17.3, Mo 17.0, W 14.6, Cu 14.1); tier3 4.2-36 GB (Fe 36.1, Mo 34.1, Cu 30.0, W 28.4, Pt 23.0, C 22.3). tier3 does not fit a 16 GB laptop for the d metals; the cached per-batch edge lists and grid work matrices dominate (OPEN_ISSUES C7).

## D-024: Compact Batch Edge Tables (C7) (2026-12-02)

- **Diagnosis (`[measured]`, laptop, Si tier2 `tight`, 256 batches, n_act ~ 700):** `GridEvalContext::batch_edges` held a 16-byte (a, c, edge) entry per active pair and batch and reserved n_act^2 per batch: 126 M entries = 2.0 GB of a 2.77 GB peak; each CSR element was repeated in ~570 batches.
- **Change:** one dense int32 table per (atom pair, relative shift) of row offsets (about nnz entries), per batch only its (shift, atom) groups and the block id of each group pair; kernels visit edges with `for_each_batch_edge` (no allocation, same order).
- **Result (`[measured]`):** Si tier2 (laptop, 8 threads) 2.77 -> 1.56 GB, 26.7 -> 24.9 s; Fe tier3 single point (Snellius genoa, 48 cores, old commit vs new, same input) **38.0 -> 15.9 GB**, 283 -> 278 s; energies and eigenvalues bitwise identical.

## D-025: Serial Setup Stages Removed (C2, C3, C5) (2026-12-02)

- **Profile (`[measured]`, Snellius genoa, 48 threads, Si conventional supercells `a = 10.2612` Bohr, SZ, `light`, `l_hartree = 4`, Gamma, symmetry on, no forces; uncontended node).** Si-216 (`n_orb = 1944`) before: total 29.3 s, two-centre 10.1 s, free-atom ZORA 6.5 s, symmetry 4.9 s, eigensolve 3.1 s, Hartree 3.1 s. The three setup stages did not scale with threads (1 thread: 12.0 / 6.6 / 4.7 s).
- **Causes (new sub-timers `neighbor_pattern_s`, `symmetry_group_s`, `symmetry_engine_s`, `free_atom_fields_s`, `zora_grid_matrices_s`, `zora_onsite_s`; macOS `sample`):** (1) `integrals::build_neighbor_pattern` looped serially over all orbital pairs and lattice shifts; (2) the neutral-atom pair energy in `evaluate_free_atom_fields` was a serial double loop with a radial quadrature per pair; (3) `extract_space_group` validated every candidate operation with an O(n_atoms^2) atom match, serially (1296 operations for Si-216).
- **Changes:** (1) rows in parallel, one distance per atom pair and shift tested against the atom's largest cut-off before the orbital loop; (2) pair sums per first atom in parallel, added in atom order; (3) operations validated in parallel, kept in their original order. All deterministic and independent of the thread count.
- **Result (`[measured]`, genoa, 48 threads):** Si-216 total **29.3 -> 11.3 s** (two-centre 10.1 -> 0.59 s, free-atom ZORA 6.5 -> 0.33 s, symmetry 4.9 -> 1.7 s: group + closed pattern 0.56 s, projection engine 1.12 s); Si-64 total 3.5 s (two-centre 0.26 s, free-atom 0.30 s, symmetry 0.92 s). Energies identical (Si-216 dE = 0; Si-64 4e-12 Ha from the reordered pair sum), eigenvalues and nnz identical. Laptop (8 threads) Si-216 symmetry 6.3 -> 1.8 s.
- **Not a bottleneck after all:** the slow eigensolve of an earlier 48-thread profile (38 s) came from a shared node; on an uncontended node it scales 8 -> 48 threads (4.3 -> 3.1 s), with or without `OMP_PROC_BIND=close` / `OMP_WAIT_POLICY=passive` (OpenBLAS 0.3.29 is the OpenMP build). Remaining Si-216 costs (48 threads): eigensolve 3-4 s, Hartree 2.8 s, projection engine 1.1 s (serial sorts in `compile_projection_table`).

## D-028: Multipole Hartree on the GPU (C1, D1, D3) (2026-12-05)

- **Profile before (`[measured]`, laptop, Si-8 no symmetry):** Hartree 18.36 s, of which the point loop 18.09 s, projection 0.014 s, adjoint back-projection 0.025 s (new profile fields `scf_hartree_project_s`, `scf_hartree_points_s`, `scf_hartree_adjoint_s`; device split `scf_hartree_dev_{upload,kernel,wg,download}_s`; force split `forces_{two_center,density_xc,hartree,orbital_grid,weights}_s`, `forces_hartree_{points,free_field}_s`).
- **Nsight Compute (Si-8, one launch, H100):** first port IPC 0.10, 108 cycles per issued instruction (54 % LSU-queue, 43 % L1TEX-scoreboard stalls), a third of all instructions local loads/stores (solid-harmonic tables, per-thread phase tables, the normalisation table rebuilt per call); after streaming and the `switch`: 155 ms, 128 registers, local stores 15 M (from 3.6 G).
- **Results (`[measured]`, H100 node, 18 Zen 4 host cores):**

| case | SCF Hartree host | SCF Hartree device | Hartree-force points host / device | wall host / device |
|---|---|---|---|---|
| H2O DZP | 0.10 s | 0.04 s | 0.01 / 0.00 s | 1.8 / 1.7 s |
| Si-8 SZ | 3.8 s | 1.7-2.6 s | 0.96 / 0.15 s | 13.8 / 11.0 s |
| Si-64 SZ | 75.4 s | 9.9 s | 23.6 / 0.93 s | 155 / 61 s |

- **Laptop, host only (`[measured]`, Intel i7-1068NG7, 8 threads, clean-repo commit 1997bb5, 2026-12-07, one run):** Si-64 no symmetry, DZP, default energy shifts, single point with forces and stress, `bench_siesta_comparison.py` settings: **908 s** (D-021 re-timing: 2317 s), 9 SCF iterations; vs SIESTA 29 s: 31x (was 79x). `docs/user_guide/cost_and_scope.rst` updated.
- **Same build on an A100 node (`[measured]`, 18 AMD Rome host cores, job 30199066):** Si-64 SCF Hartree 99.5 / 15.4 s, Hartree-force points 26.8 / 1.48 s, SSF weight forces 29.8 s (host), wall 192.6 / 76.2 s; Si-8 wall 15.7 / 12.0 s; H2O 2.3 / 1.9 s. Energies host vs device within 5e-16 relative; all `[hartree]` tests pass.

- **Remaining Si-64 costs on the device run (61 s):** SSF partition-weight force derivatives 24.0 s (host; `eval_ssf_weight_and_grad` loops over all pairs of nearby image centres per point; hoisting `SSFPrecomp` out of the point loop changed nothing, the pair loop is the cost), SCF Hartree 9.9 s, Becke grid 6.9 s, potential matrix 5.9 s, density 3.4 s, Hartree forces besides the point loop 2.0 s.

## D-029: SSF Weight Forces and Device Grid Kernels (C1, D1) (2026-12-08)

- **SSF weight forces:** per point, only the centres with a non-zero cell function and the switching-region pairs that touch them (`contract_ssf_weight_gradients`); H100 node host Si-64 **24.0 -> 3.1 s**.
- **Device density and potential matrix** (`grid_backend`, `grid_device.cpp`): need the cached batch orbitals; with the 1 GiB cache of D-028 Si-64 (3.8 GB of orbitals) streamed and stayed on the host. With the D-030 cache (`[measured]`, H100 node, 18 Zen 4 host cores, Si-64 SZ no symmetry, 11 SCF iterations):

| stage | SSF fix only (streamed, old eta, host grid) | cached, host grid | cached, device grid |
|---|---|---|---|
| total (`total_s`) | 34.8 s | 27.3 s | **23.2 s** (wall 25.0 s) |
| SCF Hartree | 9.8 s | 6.5 s | 6.4 s |
| potential matrix | 5.9 s | 4.2 s | 2.4 s |
| density | 3.4 s | 2.4 s | 0.32 s |
| forces and stress | 7.8 s | 7.4 s | 7.1 s (weights 3.1, Hartree 2.6) |
| Becke grid | 2.8 s | 2.8 s | 2.8 s |

  The D-028 baseline was 61 s wall (SSF weights 24 s). Si-8: device vmat 0.74 s vs 0.76 s host (no gain), density 0.11 vs 0.31 s.
- **Remaining on the H100 (Si-64, 23 s):** forces and stress 7.1 s (SSF weights 3.1 s host, Hartree forces 2.6 s), SCF Hartree 6.4 s, Becke grid 2.8 s (host), potential matrix 2.4 s, free-atom ZORA 1.1 s.

## D-030: Si-216 Scaling on a Genoa Node, 12 -> 192 Cores (C1, C4, C7) (2026-12-08)

- **Setup:** Si-216 conventional supercell with one displaced atom (no symmetry), PBE DZP, Gamma, single point with forces and stress; SIESTA 5.4 (PSML PseudoDojo, 200 Ry, MPI ranks) vs siesta_kokkos (all-electron, OpenMP threads); `docs/design/bench_scaling.py`, `scripts/snellius/scaling_genoa.sbatch` (`--codes=skk` reruns only siesta_kokkos).
- **Profile before:** potential matrix and ZORA kinetic matrix limited to ~3 threads (per-block accumulators capped at 256 MB, nnz ~ 9 M); orbitals streamed (1 GiB cache, Si-216 needs more) and re-evaluated in every call; eigensolve 218 s on 192 OpenBLAS threads vs 27 s on 24.
- **Fixes:** wave assembly (deterministic, thread-count independent), automatic cache = a quarter of the usable memory (cgroup aware), OpenBLAS threads capped at min(dim/128, 48), eta prefactor 2.25. Laptop Si-64 (4 threads, 2 iterations): `scf_vmat` 17.2 s wave / 65.1 s owner-computes / 21.7 s block; ZORA matrices 11.2 / 32.0 / 21.3 s.
- **Results (`[measured]`, wall s, energy -1706430.9170296 eV at every core count):**

| cores | SIESTA | before | wave | wave + cache + eta | ratio to SIESTA |
|---|---|---|---|---|---|
| 12 | 85.3 | 2229 | 1558 | 1111 | 13x |
| 24 | 53.2 | 1582 | 905 | 618 | 12x |
| 48 | 35.5 | 1370 | 578 | 398 | 11x |
| 96 | 31.6 | 1220 | 549 | 324 | 10x |
| 192 | 43.6 | 1475 | 721 | 431 | 10x |

- **Remaining:** Hartree point sum flat at ~128 s from 48 cores (memory bound), forces and stress ~70 s, eigensolve 143-155 s at 192 cores (both sockets; 29 s at 96). Both codes are slower on 192 than on 96 cores. SIESTA uses pseudopotentials on a uniform mesh, so the ratio is not like for like.

## D-031: Independent-Review Performance Fixes (R-E1, R-E3, R-E6, R-E7) (2026-12-10)

- **Changes:** Hartree point chunks (at most 256, set by the grid) run in memory-bounded waves and are reduced in chunk order, replacing the 512 MiB cap on all chunks at once (46 chunks for Si-216) and the 32/64-chunk caps of the force loops; `VmatFunctor` tiles padded to stride 33; the last iteration's H[D_out] is the post-SCF evaluation; spin-orbit forces run the Hartree point sums once (`add_free_field_forces`); (spin, k) eigenproblems below dim 256 are solved in parallel.
- **Results (`[measured]`, old a2e5746 vs new, identical energies to 1e-10 Ha):**

| case | machine | old | new |
|---|---|---|---|
| Si-64 SZ no symmetry, 12 iterations + forces | gemini2 `short`, 20 cores | 66.6 s | 62.2 s |
| Si-8 DZP 6x6x6 k-points | gemini2 `short`, 20 cores | 25.3 s (eigensolve 14.5 s) | 15.9 s (5.4 s) |
| Pb fcc-like ZORA-SOC 3x3x3, forces | gemini2 `short`, 20 cores | 53.4 s | 47.2 s |
| Si-216 DZP no symmetry, 3 iterations + forces | Snellius genoa, 48 threads | 98.1 s | 79.3 s |
| same | Snellius genoa, 192 threads | 98.8 s (Hartree force points 22.7 s) | 66.7 s (8.9 s) |
| Si-64 SZ device grid, 12 iterations | Snellius H100 | potential matrix 1.33 s | 0.255 s |

- **Not done:** grid batching by spatial bisection (R-E4) made the batch orbital cache 20-64 % larger and was reverted; fusing the reciprocal force sums beyond 4 MiB per chunk is memory bound (Si-64 force points ~19 s vs 12 s).

