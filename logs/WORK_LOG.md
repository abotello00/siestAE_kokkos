# Append-Only Engineering Work Log

## 2026-11-27 — Project Specification & Memory Initialization (Pre-Phase 0)
- **Objective:** Establish the architectural specification, initial decisions, and live project memory for `siesta_kokkos` (all-electron C++20 + Kokkos SIESTA-inspired DFT engine) modeled after the philosophy, validation discipline, and GPU lessons of `jsiesta` (`jsiesta_release` v0.1).
- **Files Created:**
  - `docs/design/IMPLEMENTATION_PLAN.md`: Full physical, Kokkos GPU, symmetry, `scf_params`, verification, auto-docs, dynamic KG, and Phase 0–4 roadmap specification.
  - `README.md`: Project entry point, planned capabilities table, and engineering standards.
  - `MEMORY.md`: Initial live state (`never_run` across all subsystems) and Phase 0 open items.
  - `logs/DECISIONS.md`: Initial architectural decisions `D-001` through `D-008`.
  - `logs/WORK_LOG.md`: Initialized append-only work log.
- **Checks Run:** None (documentation/specification phase only).
- **Next:** Begin **Phase 0** — CMake + Kokkos dual-backend scaffold, core immutable types & C++20 concepts, Doxygen + Sphinx `-W`, schema-v2 KG + MCP server, and frozen external-reference fixtures (NIST, PySCF, QE `rVV10`, `simple-dftd3`).

## 2026-11-27 — Phase 0 Complete: C++20 + Kokkos Scaffold, Auto-Docs, Schema-v2 KG, & Frozen References
- **Objective:** Implement Phase 0 of `docs/design/IMPLEMENTATION_PLAN.md` and pass `make check` cleanly across Serial and OpenMP backends.
- **Files Created/Updated:**
  - Repository & CI config: `.gitignore`, `.clang-format`, `.clang-tidy`, `pyproject.toml`, `requirements-dev.txt`, `CMakeLists.txt`, `CMakePresets.json`, `Makefile`.
  - Core C++20/Kokkos & IO: `include/siesta_kokkos/core/{constants,kokkos_ctx,types,concepts}.hpp`, `include/siesta_kokkos/io/{case_json,observables_json}.hpp`, `src/core/{kokkos_ctx,types}.cpp`, `src/io/{case_json,observables_json}.cpp`, `apps/siesta_kokkos_run.cpp`.
  - C++ Catch2 tests: `tests/cpp/{test_main,test_core_types,test_kokkos_audit,test_external_libs}.cpp`.
  - Docs & Knowledge Graph: `docs/{Doxyfile,conf.py,index.rst}`, `docs/theory/*.md` (8 theory files), `docs/design/{known_bottlenecks,bottleneck_assessment_plan}.md`, `kg/{__init__,junit_ingest,build_kg,server_mcp}.py`.
  - Python tooling & frozen fixtures: `python/siesta_kokkos_tools/{__init__,fixtures,freeze_fixtures}.py`, `tests/external_refs.toml`, `tests/parity/{conftest,test_phase0_scaffold}.py`, `tests/fixtures/{nist_atoms.json,dftd3_refs.json,pyscf_ae_refs.json,qe_rvv10/*}`.
- **Checks Run:**
  - `make check` exited `0`:
    - `cpu-serial` (`Kokkos::Serial`) & `cpu-openmp` (`Kokkos::OpenMP`, concurrency 8) built with `-Wall -Wextra -Wpedantic` and zero warnings, linked to `spglib 2.8.0`, `Libxc 7.0.0`, `OpenBLAS`, and `FFTW3`.
    - `clang-format --dry-run --Werror`, `clang-tidy`, `ruff check`, and `mypy --strict` all passed with 0 errors.
    - `doxygen docs/Doxyfile` (`WARN_AS_ERROR=YES`) and `sphinx-build -E -W -b html` (`sphinx_immaterial`) succeeded with 0 warnings.
    - `siesta_kokkos_tests` passed on both Serial and OpenMP (40 assertions in 8 test cases, including `spglib` SG 227 and `Libxc` LDA_X/PW92), and `pytest` passed 5/5 Phase 0 tests.
    - `kg/build_kg.py` published `kg/current/docs_kg.db` ingesting `ctest_serial.junit.xml`, `ctest_openmp.junit.xml`, and `pytest.junit.xml`.
- **Next:** Begin **Phase 1** (1D radial AE/ZORA solver & confined NAOs, two-center $S/T$, Becke/SSF grid & `KokkosBatched` kernels, multipole Hartree + Ewald, device-native XC, and SCF + variational forces/stress).

## 2026-11-27 — Phase 1A Complete: Math, Semilocal XC + rVV10, 1D AE/ZORA Species, CSR Neighbors, & Two-Center S/T
- **Objective:** Implement Phase 1A foundational physics modules (`core/math_utils`, `xc/`, `species/`, `integrals/`) and verify every module against external references under `make check`.
- **Files Created/Updated:**
  - Math & types: `include/siesta_kokkos/core/math_utils.hpp`, `src/core/math_utils.cpp`, added `XCFunctional::LdaVwn5` to `include/siesta_kokkos/core/types.hpp` and `src/io/case_json.cpp`.
  - XC & `rVV10`: `include/siesta_kokkos/xc/{kokkos_xc,libxc_bridge,rvv10}.hpp`, `src/xc/{libxc_bridge,rvv10}.cpp`, `tests/cpp/test_xc.cpp`.
  - Radial AE/ZORA & confined NAOs: `include/siesta_kokkos/species/{radial_solver,basis_gen}.hpp`, `src/species/{radial_solver,basis_gen}.cpp`, `tests/cpp/test_radial_species.cpp`.
  - CSR neighbor list & two-center `S`/`T`/gradients: `include/siesta_kokkos/integrals/{neighbor_list,two_center}.hpp`, `src/integrals/{neighbor_list,two_center}.cpp`, `tests/cpp/test_two_center.cpp`.
  - CLI, fixtures, docs & CI: `apps/siesta_kokkos_run.cpp`, `CMakeLists.txt`, `docs/conf.py`, `python/siesta_kokkos_tools/freeze_fixtures.py`, `tests/fixtures/nist_atoms.json`, `tests/parity/test_phase1a_xc_species.py`.
- **Checks Run:**
  - `make check` exited `0`:
    - `cpu-serial` & `cpu-openmp` built with `-Wall -Wextra -Wpedantic` (0 warnings).
    - `clang-format --dry-run --Werror`, `clang-tidy`, `ruff`, `mypy --strict`, `doxygen`, and `sphinx -E -W` all passed with 0 errors.
    - Catch2 (`3940` assertions in `16` test cases on both `cpu-serial` and `cpu-openmp`) and `pytest` (`8/8` parity tests) passed: Libxc parity `<= 1e-14`, NIST SRD 141 H..Pb max residual `4.986e-07` Ha (light) / `2.071e-07` Ha (heavy), QE `rVV10` residual `3.436e-11` Ry, PySCF STO-3G H2O `S` max `6.536e-10` and `T` max `9.083e-09`.
    - `kg/build_kg.py` published updated `kg/current/docs_kg.db`.
- **Next:** Plan and implement **Phase 1B** (`grid/`, `hartree/`, `scf/`, `observables/`).

## 2026-11-28 — Phase 1B-1 Complete (Becke/SSF Grid, Batch GEMM Kernels & Multipole Hartree)
- **Implemented & Verified:**
  - `grid/`: $O_h$ Lebedev orbit tables (`{50, 110, 194, 302, 434, 590}`), Mura-Knowles + Bragg-Slater-shifted SSF partition + analytic position/strain derivatives, `w_ssf < 1e-14` core-preserving pruning, batch-centered periodic shift enumeration, and OpenBLAS-accelerated batched `eval_batch_orbitals`, `compute_density_on_grid`, and `assemble_potential_matrix`.
  - `hartree/`: `eval_point_ewald` (energy, forces, stress), 6th-order 1D radial `solve_radial_multipole_poisson`, `eval_gaussian_multipole_gamma` (including Taylor fix at $y < 0.12$), 4x128 Gauss-Legendre $k$-grid for $U_{\text{NA}}(R)$, periodic multipole Ewald (`[-0.5, 0.5)^3` primary-cell wrapping), and 4th-order free-atom Hartree/Gregory integration in `species/basis_gen.cpp`.
  - CLI `--eval-grid-hartree` in `apps/siesta_kokkos_run.cpp`, Catch2 suite `tests/cpp/test_grid_hartree.cpp`, and PySCF parity suite `tests/parity/test_phase1b1_grid_hartree.py`.
  - `make check` exited `0`:
    - `cpu-serial` & `cpu-openmp` built cleanly (`0` warnings), `clang-format --dry-run --Werror`, `clang-tidy`, `ruff`, `mypy --strict`, `doxygen`, and `sphinx -E -W` all passed with `0` errors.
    - Catch2 (`38543` assertions on both `cpu-serial` and `cpu-openmp`) and `pytest` (`9/9` passed): H2O STO-3G PBE (`ReallyTight`) `nelec` residual `2.234e-07`, `Exc` `1.097e-07` Ha, `Vxc` max `8.258e-08` Ha, total electrostatics `5.978e-06` Ha; NaCl/CsCl/ZnS Madelung `<= 1e-10`; Ewald FD forces/stress `<= 1e-9`; periodic multipole $\eta$-invariance `<= 1e-11`.
    - `kg/build_kg.py` published `kg/current/docs_kg.db` with `undocumented_public_entities: []`.
- **Next:** Plan and implement **Phase 1B-2** (`scf/` and `observables/`).

## 2026-11-28 — Phase 1 Complete: SCF Driver, Variational Forces & Stress, and Alias-Free Two-Center FFT
- **Implemented & Verified:**
  - `scf/`: `descriptors`, `mixer` (Scale-Invariant Tikhonov-Pulay, Modified Broyden, ADIIS-to-Pulay), `controller`, `eigensolver` (LAPACK Cholesky/Löwdin + Fermi-Dirac smearing + Mulliken/EDM), and `driver` (mandatory post-SCF `DM_out` evaluation + `delta_vh_sym_grid` variational Hartree).
  - `observables/`: `forces_stress.hpp/.cpp` (`compute_variational_forces_and_stress` & `VariationalObservableEvaluator`), orbital Hessians & `compute_orbital_grid_forces_stress` in `grid_kernels`, $O(m)$ SSF core fast-exit in `becke_grid`, Gaussian multipole Taylor expansion & `eval_na_pair_and_deriv` + `evaluate_with_forces` + `compute_phi_adj_from_accum` in `multipole_hartree`, smooth $C^3$/$C^7$ orbital taper in `basis_gen`, right-clamped `S'(r_cut) = 0` log cubic splines in `math_utils`, and alias-free radix-2 FFT Bessel pair inversion in `two_center`.
  - CLI `--run-scf` and `--run-scf-gaussian` updates in `apps/siesta_kokkos_run.cpp`; C++ Catch2 suites (`test_scf.cpp`, `test_forces_stress.cpp`) and PySCF parity suites (`test_phase1b2a_scf.py`, `test_phase1b2b_forces_stress.py`).
  - Full Phase 1 CI gate passed (`0` errors across `clang-format --dry-run --Werror`, `clang-tidy`, `ruff`, `mypy`, `doxygen WARN_AS_ERROR=YES`, `sphinx -E -W`):
    - `cpu-serial` & `cpu-openmp` Catch2 (`39165` assertions across `27` test cases on both backends): 0 failures.
    - `pytest` (`21/21` parity tests in `reports/pytest.junit.xml`): H2O/CO/N2 STO-3G SCF total energies `<= 1.989e-06` Ha, periodic Si/MgO 2x2x2 `<= 1.603e-03` Ha, STO-3G forces `<= 2.143e-05` Ha/Bohr, STO-3G `S` max `1.912e-10` / `T` max `1.060e-08`, H2O electrostatics `9.422e-07` Ha.
    - `make kg-results` published `kg/current/docs_kg.db`.
- **Next:** Begin **Phase 2** (`symmetry/`).

## 2026-11-28 — Phase 1 Round-1 Performance Optimization Pass
- **Objective:** Profile and eliminate CPU/OpenMP bottlenecks in Phase 1 SCF and force/stress evaluation before starting Phase 2 (`symmetry/`), with zero numerical regression.
- **Files Updated:**
  - `src/core/kokkos_ctx.cpp`: `openblas_set_num_threads(1)` when running under `Kokkos::OpenMP` (`concurrency > 1`).
  - `include/siesta_kokkos/core/math_utils.hpp`: constexpr `detail::kSolidHarmonicNorm[11][11]`, `l_max <= 1` fast paths, value-only path, removed `{}` zero-initialization in `real_solid_harmonics_and_{grad,hess}`.
  - `include/siesta_kokkos/hartree/multipole_hartree.hpp` & `src/hartree/multipole_hartree.cpp`: `evaluate_free_atom_fields` cache, mutex-cached Lebedev $Y_{lm}$, contiguous `FlatAtomSplines`/`FlatSplineAdjoint` with hoisted `exp`/`cbrt`, canonical half-space Ewald with 3-trig phase recurrence + fused adjoint, `Kokkos::Schedule<Kokkos::Dynamic>`.
  - `include/siesta_kokkos/grid/grid_kernels.hpp` & `src/grid/grid_kernels.cpp`: `GridEvalContext` (`build_grid_eval_context`, up to 1 GiB `(Phi, grad_Phi)` cache), `(atom, shift)` orbital grouping, dynamic schedule across all 5 grid kernels.
  - `src/grid/becke_grid.cpp`: cached Lebedev rules `50..590`, `SSFPrecomp` reciprocal/Bragg-Slater table, center/shell sorting, dynamic scheduling.
  - `src/integrals/two_center.cpp`: cached `RealGauntTable`, reused FFT twiddle scratch, dynamic pair spline loop.
  - `include/siesta_kokkos/observables/forces_stress.hpp`, `src/observables/forces_stress.cpp`, `src/scf/driver.cpp`: `ForceStressReuseCache` and SCF reuse of `tc_der`, `grid_ctx`, and `h_free0`.
  - `docs/design/known_bottlenecks.md`, `MEMORY.md`, `logs/WORK_LOG.md`.
- **Checks Run (zero relaxed tolerances):**
  - `make format`, `cpu-openmp` & `cpu-serial` builds (`-Wall -Wextra -Wpedantic`, 0 warnings), `make lint`, `make docs` (`doxygen WARN_AS_ERROR=YES` + `sphinx -E -W`), `make kg`, `make kg-results` all exited `0` (`undocumented_public_entities: []`).
  - `cpu-openmp` Catch2: `206.387 s` (down from `459.600 s`, **2.23x**; `[observables][scf_fd]` `323.183 s -> 109.031 s` **2.96x**; `39,165` assertions / `27` cases, `0` failures).
  - `cpu-serial` Catch2: `623.870 s` (down from `1706.183 s`, **2.73x**; `39,165` assertions / `27` cases, `0` failures).
  - `pytest`: `114.839 s` (down from `305.273 s`, **2.66x**; `21/21` passed).
  - CLI `--run-scf-gaussian` (`cpu-openmp`, median of 5): `H2O/PBE` `3.482 s` (down from `11.879 s`, **3.41x**), `Si 2x2x2` `27.302 s` (down from `76.842 s`, **2.81x**).
- **Next:** Plan and implement **Phase 2** (`symmetry/`).

## 2026-11-28 — Phase 2 Complete: Native `spglib` Crystal & Magnetic Symmetry Rollout
- **Objective:** Implement all 4 steps of Phase 2 native symmetry (`symmetry/`) and verify external parity and full-BZ vs IBZ/irreducible-atom equivalence across C++ Serial/OpenMP and Python suites.
- **Files Created/Updated:**
  - Symmetry engine: `include/siesta_kokkos/symmetry/{spacegroup,projection,engine}.hpp`, `src/symmetry/{spacegroup,projection,engine}.cpp`.
  - Irreducible grids & multipole unfolding: `include/siesta_kokkos/grid/becke_grid.hpp`, `src/grid/becke_grid.cpp` (`build_irreducible_becke_grid`), `include/siesta_kokkos/hartree/multipole_hartree.hpp`, `src/hartree/multipole_hartree.cpp` (`MultipoleSymmetryMap`).
  - SCF, forces/stress, CLI & build: `src/scf/driver.cpp`, `include/siesta_kokkos/observables/forces_stress.hpp`, `src/observables/forces_stress.cpp`, `apps/siesta_kokkos_run.cpp` (`--check-symmetry`, `enable_symmetry`), `CMakeLists.txt`.
  - Tests & docs: `tests/cpp/test_symmetry.cpp`, `tests/parity/test_phase2_symmetry.py`, `docs/design/known_bottlenecks.md`, `MEMORY.md`, `logs/WORK_LOG.md`.
- **Checks Run (zero relaxed tolerances):**
  - `make format`, `cpu-openmp` & `cpu-serial` builds (`-Wall -Wextra -Wpedantic`, `0` warnings), `make lint`, `make docs` (`doxygen WARN_AS_ERROR=YES` + `sphinx -E -W`), `make kg`, and `make kg-results` all exited `0` (`undocumented_public_entities: []`).
  - `cpu-openmp` Catch2: `43,859` assertions across `39` cases/sections passed in `320.534 s` (`0` failures).
  - `cpu-serial` Catch2: `43,859` assertions across `39` cases/sections passed in `993.358 s` (`0` failures).
  - `pytest tests/parity`: `23/23` passed in `139.426 s` (`0` failures); `Si 2x2x2` STO-3G PBE (`Tight`, `l=8`) SCF dropped from `28.054 s` (Round-1 no-sym) to `15.015 s` with symmetry (`5.12x` faster than Phase 1 baseline `76.842 s`).
- **Next:** Plan and implement **Phase 3** (Non-collinear & ZORA-SOC `nspin=4,8`, device `r2SCAN`, frozen-core mode, basis-enthalpy optimizer).

## 2026-11-28 — Phase 3 Complete: Device `r2SCAN`, Non-Collinear & `ZoraSoc` (`nspin=4,8`), Frozen-Core, & Basis Optimizer
- **Objective:** Implement all Phase 3 physics extensions and verify against external references (`Libxc 7.0.0`, PySCF `r2SCAN`, NIST Xe spin-orbit splittings, `scf_params` Co hcp endpoint spread) with zero relaxed tolerances.
- **Files Created/Updated:**
  - `include/siesta_kokkos/xc/{kokkos_xc,libxc_bridge}.hpp`, `src/xc/libxc_bridge.cpp`: Device-native `Dual<7>` `r2SCAN` (`Furness 2020` + exact `Gc=2.363` / analytic `C2` matching `Libxc 7.0.0`) and `is_mgga_functional`.
  - `include/siesta_kokkos/grid/grid_kernels.hpp`, `src/grid/grid_kernels.cpp`: `compute_tau` + `nspin in {4, 8}` D-011 local spin-frame rotation, Hermitian 6-channel `assemble_zora_soc_matrix`, NC/SOC `assemble_potential_matrix`, and meta-GGA/SOC `compute_orbital_grid_forces_stress`.
  - `include/siesta_kokkos/scf/mixer.hpp`, `src/scf/{mixer,eigensolver,driver}.cpp`: 6-channel decoupled Krylov mixing, $2N \times 2N$ complex Hermitian `lapack_zheevd` + 3D Mulliken moments, frozen-core density superposition + Huzinaga shift, and SOC/meta-GGA driver wiring.
  - `include/siesta_kokkos/core/types.hpp`, `src/core/types.cpp`, `src/observables/forces_stress.cpp`, `include/siesta_kokkos/species/{basis_gen,basis_opt}.hpp`, `src/species/{basis_gen,basis_opt,radial_solver}.cpp`, `apps/siesta_kokkos_run.cpp`, `CMakeLists.txt`.
  - Tests: `tests/cpp/test_xc.cpp`, `tests/cpp/test_phase3_physics.cpp`, `tests/parity/test_phase3_soc_r2scan.py`.
- **Checks Run:**
  - `[xc]` (`1,167` assertions): Kokkos `r2SCAN` matches `Libxc 7.0.0` `497/498` to `<= 1e-13 * scale` (`<= 1e-12` on `v_sigma`), zero host-device copies, 4th-order FD derivative checks.
  - `[phase3]` (`108` assertions in `5` test cases): `r2SCAN` SCF + 4th-order FD forces/stress, `nspin=4` vs `nspin=2` & `SO(3)` rotation invariance, Xe `ZoraSoc` Kramers pairs & `5p`/`4d` $j$-splittings, Co hcp `nspin=4,8` symmetry parity (`<= 0.2 meV/cell`), frozen-core stability, and `optimize_basis_enthalpy`.
  - `tests/parity/test_phase3_soc_r2scan.py` (`3/3` passed): PySCF STO-3G H2O `r2SCAN` parity, Co hcp `nspin=4/8` CLI symmetry parity, CLI `--optimize-basis`.
- **Next:** Implement and verify **Phase 4** (profiling, transfer audit, double-buffered pinned streaming, & scaling).

## 2026-11-28 — Phase 4 Complete: SCF Profiling, Zero-Copy Audit, Pinned Streaming, & Supercell Scaling
- **Objective:** Complete Phase 4 runtime instrumentation, portable double-buffered `PinnedHostMemSpace` grid streaming, Si `2..64` supercell scaling & Phase 3 profiling in `docs/design/known_bottlenecks.md`, and final end-to-end CI/docs/KG verification.
- **Files Created/Updated:**
  - `include/siesta_kokkos/core/kokkos_ctx.hpp`: Added portable `PinnedHostMemSpace` alias (`CudaHostPinnedSpace` / `HIPHostPinnedSpace` / `SYCLHostUSMSpace` / `HostSpace`).
  - `include/siesta_kokkos/grid/grid_kernels.hpp` & `src/grid/grid_kernels.cpp`: Added `GridEvalContext` double-buffered pinned/device staging views (`stage_stream_chunk`, `eval_batch_orbitals_into`) wired across `compute_density_on_grid`, `assemble_potential_matrix`, `assemble_zora_soc_matrix`, `assemble_kinetic_weighted_matrix`, and `compute_tau_grad_on_grid`.
  - `include/siesta_kokkos/scf/driver.hpp`, `src/scf/driver.cpp`, `apps/siesta_kokkos_run.cpp`: Added `SCFProfileTimings`, `SCFRunOptions` streaming/audit knobs, scoped SCF `HostTransferAuditor`, and CLI flags (`--profile-scf`, `--audit-transfers`, `--force-stream`, `--grid-cache-mb`, `--stream-chunk-batches`).
  - `tests/cpp/test_phase4_profiling_streaming.cpp`, `CMakeLists.txt`, `docs/design/known_bottlenecks.md`, `MEMORY.md`, `logs/WORK_LOG.md`.
- **Checks Run:**
  - `[phase4]` (`78` assertions in `3` test cases): `scf_device_to_host_copies == 0` and `scf_total_deep_copies == 0` inside SCF, `<= 1e-13` streaming vs cached kernel & SCF parity, and automatic 32 KiB cache fallback.
  - Measured `Si` `2 -> 8 -> 16 -> 32 -> 64` supercells (`0.818 -> 2.324 -> 3.094 -> 9.459 -> 137.758 s`, all `d2h = 0`, `< 6%` streaming overhead, Phase 3 `H2O/r2SCAN` & `Co-hcp nspin=2,4,8` profiles) recorded in `docs/design/known_bottlenecks.md`.
  - Final full-repo CI gate (`zero relaxed tolerances`):
    - `cpu-openmp` & `cpu-serial` built with `-Wall -Wextra -Wpedantic` (`0` warnings); `make format`, `make lint` (`clang-format --dry-run --Werror`, `clang-tidy`, `ruff`, `mypy`), `make docs` (`doxygen WARN_AS_ERROR=YES` + `sphinx -E -W`), `make kg`, and `make kg-results` all exited `0`.
    - `reports/ctest_serial.junit.xml`: `44,242` Catch2 assertions (`48` test cases/sections) passed in `1456.016 s` (`0` failures, `0` skipped).
    - `reports/ctest_openmp.junit.xml`: `44,242` Catch2 assertions (`48` test cases/sections) passed in `504.772 s` (`0` failures, `0` skipped).
    - `reports/pytest.junit.xml`: `26/26` external-reference parity tests passed in `213.734 s` (`0` failures, `0` skipped).
    - Knowledge Graph (`kg/current/docs_kg.db`): `846` code entities, `0` undocumented public entities (`[]`), `up_to_date: true`, `results_stale.stale: false`.

## 2026-11-28 — Post-Phase 4: Translation-Factorized Symmetry Projection (D-013)
- **Objective:** Resolve MEMORY.md open issue 3 / Phase 4 primary scaling finding: `NativeSymmetryEngine` setup took `128.6 s` of `137.8 s` on Si-64 (`1,536` ops).
- **Files Updated:**
  - `include/siesta_kokkos/symmetry/projection.hpp`, `src/symmetry/projection.cpp`: translation-factorized `ProjectionTable` (`trans_orbit`, `rep_of_edge`, coset ELL on representatives), `factor_translations` reference flag, three-pass `apply_projection_table`, orbit-wise hash-set `build_symmetry_closed_pattern`.
  - `tests/cpp/test_symmetry.cpp`: new `[symmetry][projection][supercell]` case (factorized vs unfactorized projector `< 1e-13`, idempotence, `|T| * |G/T| = |G|`) on Si conventional and AFM BCC 2x1x1 Type-IV for `nspin = 1, 2, 4, 8`; mutation-tested.
  - `docs/design/known_bottlenecks.md`, `logs/DECISIONS.md` (D-013), `MEMORY.md`, `logs/WORK_LOG.md`.
- **Checks Run:**
  - `make check` exited `0` (`2384 s`): `cpu-serial` & `cpu-openmp` builds (0 warnings), `clang-format --dry-run --Werror`, `clang-tidy` (exit 0; advisory warnings unchanged in kind), `ruff`, `mypy`, `doxygen WARN_AS_ERROR=YES`, `sphinx -E -W`, KG build + JUnit ingest.
  - `reports/ctest_serial.junit.xml`: `44,277` assertions, `0` failures, `0` skipped (`1446.968 s`); `reports/ctest_openmp.junit.xml`: `44,277` assertions, `0` failures, `0` skipped (`515.921 s`); `reports/pytest.junit.xml`: `26/26` passed (`204.221 s`).
  - Si-8/16/32/64 `--profile-scf` median-of-3 (`cpu-openmp`): Si-64 total `6.169 s` (`symmetry_s 0.330 s`, `sym_proj 0.027 s`, `d2h = 0`); Si-64 sym vs no-sym `|dE| = 1.8e-11` Ha; Si-8 vs pre-change binary `|dE| = 2.6e-12` Ha.
- **Next:** GPU node benchmarks (needs hardware); `simple-dftd3` C API link (`xc/dftd3.cpp`, open issue 1); profile `integrals::build_neighbor_pattern` and dense eigensolver on larger supercells.


## 2026-11-29 — Post-Phase 4: Linux/CUDA Bring-Up on UU `gemini2`, Eigensolver/Hartree Scaling (D-014)
- **Objective:** With Snellius down for maintenance, use the Utrecht `gemini2` cluster (`short` CPU nodes, `gpu16` 4x NVIDIA A16 nodes) for the first Linux and first discrete-GPU builds, scaling, and profiling.
- **Environment:** conda env `~/.conda/envs/skk` (cmake 4.5, ninja, spglib 2.8.0, OpenBLAS 0.3.34, FFTW, Libxc 7.1.2), GCC 11.5, CUDA 12.4 (`nvcc_wrapper`, `Kokkos_ARCH_AMPERE86`); repo rsynced (no `.git`) to `~/siesta_kokkos` / `~/siesta_kokkos_exp`, jobs/cases/results in `~/siesta_kokkos_bench`. Interactive `srun` does not launch from the login node; everything ran via `sbatch`.
- **Files Updated:**
  - `include/siesta_kokkos/core/math_utils.hpp`: device-callable `detail::solid_harmonic_norm(l, |m|)` replaces the namespace-scope `kSolidHarmonicNorm` table (only `nvcc` compile error).
  - `src/scf/eigensolver.cpp`: `dgemm`/`zgemm` density matrices (`weighted_density_real/cplx`) in real, complex-k, and non-collinear paths; `ScopedBlasThreads` around `prepare`/`solve` for `dim >= kThreadedLapackMinDim = 256`.
  - `include/siesta_kokkos/core/kokkos_ctx.hpp`, `src/core/kokkos_ctx.cpp`, `CMakeLists.txt`: `core::ScopedBlasThreads`; `SIESTA_KOKKOS_HAS_OPENBLAS` definition (replaces `OPENBLAS_CONFIG_H` detection); `OPENBLAS_ROOT` hint.
  - `src/grid/grid_kernels.cpp`, `include/siesta_kokkos/grid/grid_kernels.hpp`, `include/siesta_kokkos/scf/driver.hpp`: streamed chunks read the pinned host slot (fixes CUDA `--force-stream` segfault); removed dead H2D staging and `GridEvalContext::device_phi/device_grad`.
  - `src/hartree/multipole_hartree.cpp`: `point_chunk_count` (grid-only, ~128 pts/chunk, <= 256, 512 MiB accumulator cap) and parallel deterministic `reduce_flat_adj_chunks` in `evaluate` and free-atom fields.
  - `tests/cpp/test_external_libs.cpp`: explicit `<xc_funcs.h>` (Libxc >= 7.1).
  - `docs/design/known_bottlenecks.md` (D-014 section + three corrected Phase 4 statements), `logs/DECISIONS.md` (D-014), `MEMORY.md`, `logs/WORK_LOG.md`.
- **Checks Run:**
  - Linux `lin-openmp` full Catch2 suite (final code, `short`, 20 threads): `43,903` assertions, **1 failure** (`589.2 s`) — `test_xc.cpp:105` Kokkos vs Libxc 7.1.2 PBE `v_sigma` at `rho = 1e-10` (relative `1.1e-13` vs `1e-14` bound). Same failure on the pre-D-014-threading tree on `gpu16`. With conda-forge Libxc 7.0.0 on the same Linux toolchain, `[xc]` passes (`1,167` assertions) — Libxc 7.1 behavior change; tolerance left unchanged pending a decision.
  - Linux `lin-cuda` full Catch2 suite on NVIDIA A16 (final code, 16 host threads): `43,868` assertions, **4 failures** (`1764.8 s`): the same Libxc 7.1.2 `test_xc.cpp:105` point, and the three `[phase4]` assertions `scf_device_to_host_copies == 0` (`test_phase4_profiling_streaming.cpp:90, 270, 331`; measured `39`, `48`, `48`) — the XC dispatcher's per-iteration `sync_host` of `exc`/`v_rho`/`v_sigma`, which the zero-copy rule forbids and which only shows with real device memory. Left failing on purpose: it is the correct verdict until the grid pipeline is device-resident.
  - Benchmarks (`docs/design/known_bottlenecks.md` D-014): Si-216 `36.8 -> 22.9 s`, Si-64 `7.38 -> 5.83 s` on 20 cores after the BLAS-3 rewrite (scalar loops: Si-216 `279 s`); CUDA reproduces OpenMP energies `<= 3e-12` Ha, `--force-stream` `dE = 0`, `3` D2H copies per SCF iteration, GPU busy `3.24 ms` per Si-64 run (only XC is on the device).
  - macOS `make check` exited `0` on the final code: `cpu-serial` & `cpu-openmp` builds, `clang-format --dry-run --Werror`, `clang-tidy` (exit 0; advisory warnings unchanged in kind), `ruff`, `mypy`, `doxygen WARN_AS_ERROR=YES`, `sphinx -E -W`, KG build + JUnit ingest (`up_to_date: true`, `results_stale: false`). `ctest_serial`: `44,277` assertions, `0` failures (`1646.7 s`); `ctest_openmp`: `44,277`, `0` failures (`601.2 s`); `pytest`: `26/26` (`235.5 s`).
- **Findings for the user:** `gpu16` host CPUs are throttled ~4x (micro-benchmarks above) — worth reporting to the `gemini` admins.
- **Next:** port grid density/`vmat` and Hartree point loops to the device execution space (only then are GPU timings meaningful; A100/H100 on Snellius); two-center and free-atom ZORA host scaling; Libxc 7.1 tolerance decision.

## 2026-11-29 — User Interface, Tutorials, Examples and Documentation Site (D-015)
- **Objective:** Make the verified engine usable: input files, Python API, examples, tutorials, and a documentation site organised like jsiesta's; state the cost relative to SIESTA.
- **Files Created/Updated:**
  - `python/siesta_kokkos/` (new): `units`, `structure`, `fdf`, `calculation`, `results`, `runner`, `report`, `cli`, `__main__`; `pyproject.toml` (installable package, `siesta-kokkos` script); `kg/build_kg.py`, `kg/server_mcp.py` (new package tracked by the KG).
  - `apps/siesta_kokkos_run.cpp`, `include/siesta_kokkos/scf/driver.hpp`, `src/scf/driver.cpp`: run summary (eigenvalues, k-points, Fermi level, basis, SCF history), non-SCF `band_kpoints`, new case keys.
  - `examples/` (new): `si_bulk`, `h2o`, `o2_spin`, `fe_bcc`, `xe_spin_orbit`, README.
  - `docs/`: `index.rst`, `getting_started/`, `user_guide/` (incl. `cost_and_scope.rst`), `tutorials/` (01-09 + 10_solutions, `.py` + executed `.ipynb`), `api/`, `theory/index.rst`, `development/`, `_static/custom.css`, `conf.py` (myst-nb, per-module C++ API, development pages); `docs/design/bench_siesta_comparison.py`; `.github/workflows/ci.yml`; `Makefile` (`tutorials`); `requirements-dev.txt`; `README.md` (rewritten; was still "pre-Phase 0").
  - `tests/parity/test_user_interface.py` (new, 6 tests, `self_consistent_only`).
- **Checks Run:**
  - `tests/parity/test_user_interface.py`: 6/6 passed (Python results equal a direct engine run in converted units; non-SCF bands at Gamma equal SCF eigenvalues; fdf units, normalisation, BandLines scales; CLI exit codes and files).
  - `make tutorials`: all ten notebooks executed (laptop, ~15 min). `doxygen` + `sphinx -E -W`: 0 warnings.
  - SIESTA 5.4.2 comparison on seven systems (`docs/design/known_bottlenecks.md`, D-015).
- **Findings while writing the tutorials (all recorded in `MEMORY.md` open issues):** Gamma-centred meshes converge slowly for Si (4x4x4: 0.2 eV vs 3 meV shifted); default energy shift contracts Fe by ~4 % and Pt (pressure -5.6 vs +9.1 GPa SIESTA); Hamiltonian mixing diverges for the spin-polarised H atom; Au basis generation fails with ZORA; valence p spin-orbit splittings ~25 % low (Pb 6p 1.13 vs 1.49 eV); ZORA overbinds heavy-atom 1s (Pb 11 %); stress verified against finite differences for Si (fit) and FM/NM Fe.
- **Next:** decide the physics defaults above; Au ZORA bracket failure; faster Hartree for low-symmetry systems (the main cost gap to SIESTA); grid/Hartree on the GPU; push to GitHub to publish the site.

## 2026-11-29 — New Defaults (D-016)
- **Objective:** Act on the D-015 findings: per-element energy shift, automatic density mixing for an empty spin channel, shifted k-meshes in the user layer.
- **Files Updated:** `include/siesta_kokkos/species/basis_gen.hpp`, `src/species/basis_gen.cpp` (`energy_shift_tm_ha`, `energy_shift_for_species`); `include/siesta_kokkos/scf/driver.hpp`, `src/scf/driver.cpp` (fallback, `mixing_mode_used`); `apps/siesta_kokkos_run.cpp` (`energy_shift_tm_ha`, explicit shift applies to all species, `mixing_mode` output); `python/siesta_kokkos/{calculation,fdf,report}.py` (automatic `kshift`, report notes); `tests/cpp/test_scf.cpp` (`[defaults]`), `tests/parity/test_user_interface.py` (k-shift rules); tutorials 2, 5, 6, 8, 10, `examples/fe_bcc/fe.fdf`, user guide (basis, input keywords, troubleshooting, cost), landing page; `docs/design/known_bottlenecks.md` (Pt re-timed), `MEMORY.md`, `logs/DECISIONS.md`.
- **Checks Run:** `[defaults]` (37 assertions) and `test_user_interface.py` (7 tests) pass; H atom DZP collinear converges (-0.4936 Ha, density mixing), O atom keeps Hamiltonian mixing (-75.04191 Ha); Fe -1.39 GPa / 2.242 mu_B and Pt +9.51 GPa with defaults; Si 4x4x4 default uses 10 shifted irreducible k-points. Tutorials re-executed and `make check` (see commit).

## 2026-11-29 — Open-Issues Plan, Phase 1 Correctness Fixes (D-017, D-018, D-019)
- **Objective:** List all open issues with a phased plan (`docs/design/OPEN_ISSUES.md`) and complete Phase 1 (A1, A2, A3, B6).
- **Files Created/Updated:** `docs/design/OPEN_ISSUES.md` (new); `src/species/radial_solver.cpp`, `include/siesta_kokkos/species/radial_solver.hpp` (DIIS-step rejection in the free-atom SCF; informative bracket error; `zora_soc_radial_potential`, `AtomicSocLevel`, `solve_atom_zora_soc_levels`); `src/species/basis_gen.cpp` (j = 1/2 radial functions for ZORA-SOC valence p shells); `apps/siesta_kokkos_run.cpp` (`--eval-atom-soc`); `CMakeLists.txt` (Libxc >= 7.1 warning); tests `test_radial_species.cpp` (`[all_elements]`, free-atom `[soc]`), `test_phase3_physics.cpp` (Pb basis `[soc]`); tutorial 7, user guide (basis/relativity, cost, troubleshooting), `MEMORY.md`, `logs/DECISIONS.md`.
- **Checks Run:** `[all_elements]` 516 assertions (Z = 1-86, ZORA and non-relativistic PBE); `[soc]` 37 assertions (free-atom j-resolved ZORA vs NIST RLDA within 3 % for Ge and Pb shells above -200 Ha; Pb SCF 5d and 6p within 5 %); `[phase3]` 120 assertions; fcc Au PBE 4.08 A converges (P = +14.3 GPa). Pb 6p 1.50 eV (was 1.13-1.19; RLDA 1.49). Tutorials re-executed and `make check` (see commit).
- **Next:** Phase 2 step 5 — ACWF/Delta all-electron equation-of-state validation (OPEN_ISSUES B1).

## 2026-11-29 — ACWF Equation-of-State Verification (D-020)
- **Objective:** OPEN_ISSUES B1: all-electron EOS parity for 15 elemental crystals against WIEN2k/FLEUR.
- **Files Created/Updated:** `python/siesta_kokkos_tools/acwf.py`, `docs/design/bench_acwf.py`, `docs/design/acwf_results_DZP.json`, `tests/fixtures/acwf_ae_average_unaries.json`, `tests/parity/test_acwf.py` (new); `src/species/basis_gen.cpp` (polarisation on the outermost valence shell); `include/siesta_kokkos/hartree/multipole_hartree.hpp`, `src/hartree/multipole_hartree.cpp`, `src/scf/driver.cpp`, `src/observables/forces_stress.cpp`, `tests/cpp/test_forces_stress.cpp` (own-atom-weighted ZORA potential and its force/stress derivative); docs `user_guide/accuracy.rst` (new), `cost_and_scope.rst`, `basis_and_relativity.rst`, `index.rst`, `theory/ae_nao_and_zora.md`, tutorial 6; `docs/design/OPEN_ISSUES.md`, `docs/design/known_bottlenecks.md`, `MEMORY.md`, `logs/DECISIONS.md`.
- **Checks Run:** metric implementation against exact polynomial integration (1e-7) and fit round trips (`test_acwf.py`, 6 fast tests + Si EOS); `[observables]` 573 assertions after the ZORA change; diagnostics: k-spacing (Si/Au 0.06/0.10/0.15), grid tier and l_Hartree (Si, Al, W), TZP (Na, Al, Si, W, Pb, Au, Mo, Fe), energy shift (Na, Al, Si, Ge, Pb), frozen core (W, Pb, Mo), non-relativistic W, nearest-atom vs weighted ZORA potential. Full benchmark 15 crystals in 26 min (laptop). Tutorials re-executed and `make check` (see commit).
- **Next:** decide A6 (energy shift for heavier main-group elements), A7 (frozen-core EOS), then Phase 3 step 10 (Hartree performance).

## 2026-11-30 — Energy-Shift Defaults from the ACWF Benchmark (D-021)
- **Objective:** user request: defaults with the largest number of good ACWF results; user goal: an all-electron reference for checking SIESTA pseudopotentials (convergeable basis and GPU Hartree next).
- **Files Updated:** `include/siesta_kokkos/species/basis_gen.hpp`, `src/species/basis_gen.cpp` (`energy_shift_heavy_ha`, per-row classes), `apps/siesta_kokkos_run.cpp` (`energy_shift_heavy_ha` key), `python/siesta_kokkos/calculation.py`, `tests/cpp/test_scf.cpp` (`[defaults]` classes), `docs/design/bench_acwf.py` (`--energy-shift-ev`), `docs/design/bench_siesta_comparison.py` (Fe uses the default shift), `docs/design/acwf_results_DZP*.json`; docs (accuracy page with the shift scan, basis/relativity, fdf reference, troubleshooting, cost and scope, landing page, tutorials 1, 6, 8, `examples/fe_bcc/fe.fdf`), `docs/design/OPEN_ISSUES.md`, `docs/design/known_bottlenecks.md`, `MEMORY.md`, `logs/DECISIONS.md`.
- **Checks Run:** ACWF scans at 0.05 eV (15 crystals) and 0.02 eV (8 main-group); full benchmark with the new defaults reproduces the scan values (median epsilon 0.31, 9/15 <= 0.35); `[defaults]` 38 assertions; cost table re-timed (Si-64 no symmetry 2317 s, 79x SIESTA); tutorials re-executed; `make check` (see commit).
- **Next:** A8 convergeable basis, then the multipole Hartree solver on the GPU.

## 2026-12-01 — Convergeable Basis Tiers, Exact On-Site Integrals, Snellius Benchmark (D-022)
- **Objective:** OPEN_ISSUES A8 (user goal: all-electron reference for checking SIESTA pseudopotentials): a systematically convergeable basis, verified on the 15-crystal ACWF benchmark; heavy tests moved to Snellius genoa (user request).
- **Files Created/Updated:** `src/species/basis_gen.cpp`, `include/siesta_kokkos/species/basis_gen.hpp`, `src/species/radial_solver.cpp`, `include/siesta_kokkos/species/radial_solver.hpp` (confined-spectrum tiers, `element_shell_configuration`); `src/grid/grid_kernels.cpp`, `include/siesta_kokkos/grid/grid_kernels.hpp` (block-accumulated grid matrices, `onsite_zora_correction`); `src/integrals/two_center.cpp` (exact one-centre on-site S/T); `src/scf/eigensolver.cpp`, `include/siesta_kokkos/scf/eigensolver.hpp` (Bloch phase table); `src/scf/driver.cpp`; `apps/siesta_kokkos_run.cpp` (`spectrum_*`, `grid_n_rad`, `grid_n_ang`); `python/siesta_kokkos/calculation.py` (`basis="tierN"`, `basis_radius_ang`, `grid_radial_points`); tests `test_two_center.cpp` (Au 1s on-site), `test_radial_species.cpp` (`[spectrum]`), parity tests (environment kept, `OMP_PROC_BIND=false`); `scripts/snellius/*` (new); `docs/design/acwf_results_tier{2,3}_tight.json` (new); docs `accuracy.rst`, `basis_and_relativity.rst`, `fdf_reference.rst`, `docs/design/OPEN_ISSUES.md`, `docs/design/known_bottlenecks.md`, `MEMORY.md`, `logs/DECISIONS.md`.
- **Checks Run:** Snellius genoa: C++ 46 test cases / 46395 assertions passed, pytest exit 0 (job 29933867). Au atom vs exact radial ZORA atom +0.063 Ha (was -410 Ha); Pb 6p SOC splitting SZ 1.419 eV at 90 and 200 shells. ACWF tier2/tier3 `tight` 15 crystals: tier3 median epsilon 0.067, 14/15 <= 0.2, V0 within 0.35 %; tier2 median 0.22.
- **Next:** tier4/radius for Li, C, Ag, Au; re-measure DZP heavy elements; tier3 memory (C7); multipole Hartree on the GPU (C1/D1).

## 2026-12-02 — DZP Re-Measured, 5d Shift Class, Compact Edge Tables, tier4 Checks (D-023, D-024)
- **Objective:** follow-up of D-022: re-measure the DZP energy-shift scan with exact on-site integrals, cut the tier3 memory (C7), converge Li/C/Ag/Au beyond tier3 (tier4, radius, grid); literature review of `Algo_devel/methods` and `Hartree_Poisson` for OPEN_ISSUES.
- **Files Updated:** `src/species/basis_gen.cpp`, `include/siesta_kokkos/species/basis_gen.hpp` (5d metals in the d-block shift class); `src/grid/grid_kernels.cpp`, `include/siesta_kokkos/grid/grid_kernels.hpp` (edge tables, `for_each_batch_edge`, `expand_batch_edges`); tests `test_phase4_profiling_streaming.cpp` (`[edges]`), `test_scf.cpp` (`[defaults]`); `scripts/snellius/{build,test}_genoa.sbatch` (build dir argument); `docs/design/acwf_results_DZP*.json`, `acwf_results_tier4_tight.json`, `acwf_results_tier3_radius_grid_checks.json`; docs (accuracy, basis/relativity, fdf reference, troubleshooting, cost note, tutorial 8, Fe example), `OPEN_ISSUES.md` (A4, A6, A8, A9, A11, C1, C7, D1, new F section, GPU Hartree notes), `known_bottlenecks.md`, `MEMORY.md`, `logs/DECISIONS.md`.
- **Checks Run:** Snellius genoa: C++ 47 test cases / 46465 assertions passed, pytest exit 0 (job 29949275). Fe tier3 A/B (old commit vs new): 38.0 -> 15.9 GB, bitwise identical. DZP scan 45 EOS; tier4 5 EOS; tier3 radius scan 8 EOS; tier3 `really_tight` 2 EOS. Sphinx `-W` clean.
- **Next:** close open issues (user request): A5 bond lengths vs PySCF, A4 ZORA vs scalar-relativistic atoms, A11 diagnostic, E4, F3, C2/C3/C5, B-series.

## 2026-12-02 — Open-Issue Sweep (D-025)
- **Objective:** user request: close as many open issues as possible (GPU work excluded: stop before the GPU Hartree).
- **Closed:** A5 (bond lengths vs PySCF, tier3), A11 (overlap conditioning diagnostic), B3 (SIESTA cross-code fixture and test), B4 (DFT-D3 via simple-dftd3 1.7.0), C2/C3/C5 (serial setup stages; Si-216 29.3 -> 11.3 s on 48 genoa threads), E3 (Linux preset), E4 (basis radii input), E6 (by design), E8 (KG content fingerprint), F3 (tight-binding export).
- **Diagnosed, open:** A4 (Ag/Au V0 residual: not ZORA eigenvalues, not the WIEN2k/FLEUR spread, not Hartree l_max, k-points 0.02 %); A7 (frozen core: truncated Huzinaga shift fixed by padding, the shift energy is now positive, but the W EOS still has no minimum; next: explicit core orthogonalisation); A4 also excludes the grid (Ag `really_tight` +0.203 %); E10 (Doxygen 1.18.0 segfault, pre-existing).
- **Files:** see D-025; new `include/siesta_kokkos/xc/dftd3.hpp`, `src/xc/dftd3.cpp`, `python/siesta_kokkos/tight_binding.py`, `docs/design/bench_bonds.py`, `docs/design/bonds_results.json`, `tests/cpp/test_dftd3.cpp`, `tests/parity/test_siesta_crosscode.py`, `tests/fixtures/siesta_refs.json`; NIST fixture extended (Cu, Mo, Ag, W, Pt, Au).
- **Checks Run:** Snellius genoa job 29994142: C++ 49 test cases / 46556 assertions passed; pytest 1 failure (missing docstring sections on `load_tight_binding`), fixed, KG scaffold tests pass locally. Laptop checks in D-025.

## 2026-12-02 — Exact Frozen Core and Open-Issue Sweep, Continued (D-026)
- **Objective:** user request: continue with the open issues; work on A7 with both goals in mind (all-electron reference for SIESTA pseudopotentials, and eventually SIESTA `.ion.nc` files), so core orthogonality is essential.
- **Closed:** A7 (frozen core by exact projection: valence states orthogonal to every frozen core orbital; E_FC >= E_AE; forces and stress exact; per-species `frozen_core_electrons`; tier3 ACWF frozen-core EOS for 9 PseudoDojo cores, epsilon vs AE <= 0.005 except Si 0.045, W 0.074), B2 for the solids (hcp Co vs SIESTA: tier3 1.645 vs 1.662 muB/atom).
- **Narrowed:** A4 (semicore basis excluded: `semicore_zeta` moves Ag/Au V0 by < 0.01 %), B5 (frozen core and user interface now externally checked), E7 (clang-tidy triaged, no correctness findings), E10 (Doxygen 1.18.0 bug bisected to a four-file combination; 1.14.0 clean).
- **New:** F4 (`.ion.nc` export: file contents and two routes recorded).
- **Files:** `src/scf/eigensolver.cpp` (projected solve, energy-density matrix), `include/siesta_kokkos/core/types.hpp` (`is_frozen_orb`, `core_shell_frozen`), `src/species/basis_gen.cpp` (`select_frozen_core_electrons`, `semicore_zeta`, radial core orthogonalisation removed), `src/scf/driver.cpp` (Huzinaga shift, core density and padding removed), app/Python/FDF settings, `tight_binding.py` (projected bands), tests (`test_phase3_physics.cpp`, `test_user_interface.py`, `test_acwf.py`, `test_siesta_crosscode.py`), `docs/design/acwf_results_tier3_frozen_core.json`, `tests/fixtures/siesta_refs.json` (Co), Snellius scripts (absolute build dirs, `build=` side builds), Makefile (`DOXYGEN`), user guide.
- **Checks Run:** see D-026 (Snellius: C++ 52 test cases / 46575 assertions, pytest exit 0; laptop: frozen-core, affected C++ suites, Python UI/KG/ACWF/cross-code tests, Sphinx -W, ruff, mypy, clang-format).

## 2026-12-02 — SIESTA `.ion.nc` Export, Route (b) (D-027)
- **Objective:** user: start F4 with route (b) and radii from `optimize_basis`.
- **Done:** engine `--pseudo-atom` (KB pseudo-atom, AE basis recipe, V_na), `siesta_kokkos.ion` (read/write `.ion.nc`, `make_ion_nc`, `radii_from_optimize_basis`), optimizer honours the frozen core and all run options. Validated in SIESTA 5.4.2 against SIESTA's own Si/Fe bases (+10.7 / -83 meV, Fe moment 2.2143 vs 2.2130 muB). Found two SIESTA conventions that differ from the AE basis (split norm sqrt, compact "perturbative" polarisation; A12).
- **Result:** Si SIESTA EOS with the exported AE-optimised DZP: epsilon 0.303 against the frozen-core tier3 EOS (SIESTA default DZP 0.371).
- **Files:** `include/siesta_kokkos/species/pseudo_atom.hpp`, `src/species/pseudo_atom.cpp`, `include/siesta_kokkos/species/radial_basis_tools.hpp`, `radial_solver` (Hartree/XC potentials), `basis_gen.cpp` (shared helpers), `basis_opt.cpp`, app (`--pseudo-atom`, shared config parsing), `python/siesta_kokkos/ion.py`, `tests/cpp/test_pseudo_atom.cpp`, `tests/parity/test_ion_export.py`, `tests/fixtures/siesta_Si_dzp.ion.nc`, `siesta_refs.json`, `docs/user_guide/siesta_export.rst`, `docs/design/bench_siesta_ion_eos.py`, `docs/design/siesta_ion_export_si_eos.json`.
- **Checks Run:** see D-027.

## 2026-12-02 — TZP and Tier `.ion.nc` Exports (D-027 Follow-up)
- **Objective:** user: commit, then TZP and tier exports.
- **Done:** committed c6da978; confined-spectrum mode in the pseudo-atom (`tier=k`), TZP via `nzeta`; optimised Si TZP radii (frozen core).
- **Result:** Si SIESTA EOS epsilon against the frozen-core tier3 reference: SIESTA DZP 0.371, TZP 0.473; exports DZP 0.303, TZP 0.387, tier2 0.180, tier3 0.017 (V0 -0.009 % vs WIEN2k/FLEUR).
- **Checks Run:** `[pseudo_atom]` 79 assertions, `test_ion_export.py` 5 tests, Sphinx -W, ruff.

## 2026-12-03 — Fe, W and Pb Tier3 `.ion.nc` Exports in SIESTA (D-027 Follow-up)
- **Objective:** user: commit, then Fe, W and Pb tier3 exports.
- **Done:** committed 02b0c37; `bench_siesta_ion_eos.py` generalised to any ACWF unary (frozen-core protocol, symmetry-reduced k-points, MPI launcher); fixed the tier-mode V_na population bug (Fe 4s, W 6s were dropped); `make_ion_nc(lmax=...)` (`spectrum_lmax`); Pb on the PseudoDojo 0.4 FR PSML (0.5 Pb PSML has shifted projectors).
- **Result:** epsilon vs frozen-core tier3: Fe DZP 1.346 -> tier3 export 0.021; W 0.319 -> 0.009; Pb 0.530 -> 0.171 (tier4 0.192: pseudopotential-limited); Si tier3 without g 0.017 (same as with g).
- **Checks Run:** `[pseudo_atom]` 81 assertions, `test_ion_export.py` 5 tests, ruff, mypy.


## 2026-12-03 — PSML Input Without a Template; Siesta DM Symmetrisation Speed-up (D-027 Follow-up)
- **Objective:** user: commit (008367c), then PSML input without a SIESTA template; later: work on the slow `compute_dm` in the Siesta spglib branch.
- **Done:** `python/siesta_kokkos/psml.py` (PSML reader, libpsml interpolation); `ion.py`: `ion_from_psml` (Siesta's grid, cutoffs, `Self_energy` and `chlocal` construction), `default_shells`, `siesta_valence_n`, `siesta_chlocal`, `make_ion_nc(<file>.psml, basis=...)`; fixture `tests/fixtures/pseudodojo_Si.psml` (CC BY 4.0, `siesta_refs.json` "si_psml"); `bench_siesta_ion_eos.py` reuses finished volumes; Siesta built on Snellius (`~/wdir/siesta_spglib`, 2025 stack); `m_dm_symmetrize.F90::dm_sym_apply` patched in the user's Siesta branch (rank-local rows, O(1) supercell lookup, binary search).
- **Result:** PSML-built tier3 files reproduce the template-route SIESTA EOS (epsilon vs frozen core Si 0.017, Fe 0.024, W 0.009, Pb 0.172). Siesta's EOS is sensitive to `chlocal` (A13); the export keeps Siesta's construction. dm_sym fix: Fe tier3 volume 2512 -> 164 s on 48 ranks, identical energies. Plane-wave comparison (ACWF ABINIT PseudoDojo): Siesta tier3 V0 +0.03 % (Si), +0.22 % (Fe), +0.20 % (W) off.
- **Checks Run:** `test_ion_export.py` 8 pass, `[pseudo_atom]`, ruff, mypy, Sphinx; Siesta energies old vs new binary identical.

## 2026-12-04/05 — Multipole Hartree on the GPU (D-028)
- **Objective:** user: start the Hartree on the GPU; use Snellius for testing.
- **Done:** device point loops for `MultipoleHartreeEngine::evaluate` and `evaluate_with_forces` (`multipole_device.cpp`, shared arithmetic in `multipole_kernels.hpp`), `hartree_backend` option, streamed solid harmonics (with gradients), `solid_harmonic_norm` as a `switch`, table-free reciprocal sum, owner-resolved reciprocal moments for the forces; profile fields for the Hartree and force stages; Snellius CUDA scripts (`env_gpu.sh`, `configure_gpu.sh`, `build_gpu.sbatch`, `hartree_gpu.sbatch`, `hartree_ncu.sbatch`) and `docs/design/bench_hartree_device.py`.
- **Result:** H100, Si-64 no symmetry: SCF Hartree 75.4 s (18 host cores) -> 9.9 s, Hartree-force points 23.6 -> 0.93 s, SCF + forces 155 -> 61 s; host Hartree 3.6x faster from the normalisation fix; energies within 1e-15 relative. Next bottleneck: SSF weight forces (24 s, host).
- **Checks Run:** laptop: full C++ suite (46628 assertions) after the normalisation change; `[hartree]`, `[forces]`, `[forces_stress]`, `[ssf]` (1115 assertions) after the force port; Snellius A100 and H100: `[hartree]` all pass; clang-format, ruff.

## 2026-12-07 — Clean Repository for the First Public Commit
- **Objective:** user: a clean repository in a separate directory for the first push to a new GitHub repository, with everything useful, the knowledge graph and the documentation, without preliminary or testing material.
- **Done:** exported `main` (95c0a0f) as a single commit; dropped `docs/design/acwf_results_DZP_D020defaults.json` (superseded, cited nowhere); local `file://` links in `IMPLEMENTATION_PLAN.md` and a local path in the tutorial 9 output replaced by plain names; README performance row and MEMORY.md phase line updated for D-028; CI pinned to Doxygen 1.14.0 (1.18.0 segfaults, E10); `.gitignore` covers a `.venv` link; Doxygen docs for 79 public entities that the KG reported once rebuilt from fresh Doxygen XML (the device Hartree helper structs, the new profile fields, `OnsiteZoraCorrection`, file headers of `dftd3.hpp`, `pseudo_atom.hpp`, `radial_basis_tools.hpp`).
- **Checks Run:** clean copy: OpenMP and Serial builds; C++ suite (OpenMP) 46629 test cases pass, 2 skipped; pytest parity suite; ruff, mypy, clang-format; Doxygen 1.14.0 (Snellius) and Sphinx `-W`; KG rebuilt with JUnit results, no undocumented public entities.

## 2026-12-07 — User Documentation of the GPU Hartree (D-028)
- **Objective:** user: the user guide (cost_and_scope) did not mention the GPU Hartree; update the documentation.
- **Done:** `performance.rst` GPUs section (what runs on the device, `SK.HartreeBackend`, H100/A100 table, remaining host stages), Hartree and force stage timings in the profiling paragraph; `cost_and_scope.rst`: low-symmetry Si-64 re-measured, Hartree and "use SIESTA when" text, new "With a GPU" section, "What will change" rewritten; `index.rst` scope sentence; tutorial 9 GPU section (`.py` and `.ipynb` text, outputs unchanged); MEMORY.md item 12; known_bottlenecks laptop entry.
- **Result:** laptop Si-64 without symmetry 2317 -> 908 s (8 threads), 79x -> 31x SIESTA.
- **Checks Run:** Sphinx `-W`.


## 2026-12-07/08 — SSF Forces, Device Grid Kernels, Eta, Genoa Scaling (D-029, D-030)
- **Objective:** user: retune the Ewald eta for the GPU; speed up the SSF weight forces (24 of 61 s on H100); move the grid build, potential matrix and density to the GPU (A100 or H100); scaling comparison with SIESTA on a genoa node, 12 -> 192 cores; increase the orbital cache.
- **Done:** `contract_ssf_weight_gradients` (O(m k) per point); device density and potential matrix (`grid_device.{hpp,cpp}`, `grid_backend`, `device_memory_fits`); `ewald_eta` option and prefactor 2.25; wave assembly of the potential and ZORA kinetic matrices (`OwnerPlan`, `wave_assemble`; owner-computes variant tried and removed); `default_grid_cache_bytes` (cgroup aware) as the default cache; OpenBLAS thread cap; FDF `SK.GridBackend`, `SK.EwaldEta`, `SK.GridCacheMB` and Python settings; `bench_scaling.py`, `scaling_genoa.sbatch`, `bench_gpu.sbatch`; `bench_hartree_device.py` `--grid`, `--eta-scale`.
- **Result:** H100 Si-64 no symmetry wall 61 -> 25 s (SSF 24 -> 3.1 s, Hartree 9.9 -> 6.4 s, density 3.4 -> 0.32 s, vmat 5.9 -> 2.4 s). Genoa Si-216: 2229 -> 1111 s (12 cores), 1220 -> 324 s (96 cores); SIESTA 85 / 32 s (13x / 10x). Energies unchanged.
- **Checks Run:** laptop full C++ suite (47002 assertions, 61 cases, 2 skipped), new `[grid][ssf][fd]`, device-grid and `[grid][kernels][owner]` cases; Snellius H100 GPU test job (1382 assertions); parity UI tests (`tests/parity/test_user_interface.py`, `test_phase0_scaffold.py`); ruff, mypy.
