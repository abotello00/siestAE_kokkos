# Implementation Plan: Clean-Room All-Electron C++20 + Kokkos SIESTA-Inspired Engine (`siesta_kokkos`)

## 1. Objective, Scope, and Philosophy

This document defines the physical formulation, software architecture, verification contracts, documentation pipeline, dynamic knowledge graph, and phased implementation roadmap for **`siesta_kokkos`**: a clean-room **C++20 + Kokkos** implementation of an **all-electron, SIESTA-inspired Kohn–Sham DFT engine** scoped to **static single-point total energies, atomic forces, stress tensors, and confined-basis optimization**, engineered for single-source performance portability across **NVIDIA CUDA, AMD HIP/ROCm, Intel SYCL, and multi-core CPU (OpenMP/Serial)** backends.

`siesta_kokkos` inherits the exact engineering philosophy, scientific honesty, and validation discipline proven in [`jsiesta`](https://github.com/abotello00/jsiesta.git) (see `jsiesta/README.md`, `jsiesta/MEMORY.md`, and `jsiesta/logs/DECISIONS.md`) while advancing along two major axes:

1. **All-Electron (AE) Physics:** Retaining SIESTA’s strictly localized Numerical Atomic Orbitals (NAOs), neutral-atom electrostatic screening, and sparse matrix structure, while replacing pseudopotentials and the uniform 3D Cartesian mesh with **all-electron confined NAOs (including scalar-relativistic atomic ZORA and two-component ZORA-SOC)**, **atom-centered multi-center Becke quadrature grids**, and **atom-centered multipole + periodic Ewald electrostatics**.
2. **Pure C++20 + Kokkos GPU Portability & Zero-Overhead Setup:** Eliminating Python/XLA JIT compilation overhead, host-side NumPy setup bottlenecks, `int32` plan-size caps, and CUDA-only lock-in identified in `jsiesta`’s A100 scaling study (`jsiesta/docs/design/known_bottlenecks.md`).

### Core Architectural Decisions (D-001 to D-008)

1. **D-001 — All-Electron Confined NAO Basis with Atomic ZORA & Optional Frozen-Core**
   - Generate strictly confined all-electron NAOs $\phi_{nl\zeta}(\mathbf{r}) = \frac{u_{nl\zeta}(r)}{r} Y_{lm}(\hat{\mathbf{r}})$ (zero beyond $r_c$) directly on a logarithmic radial mesh $r_i = r_0 e^{ih}$ using an internal 1D radial all-electron solver.
   - Support **non-relativistic** (for exact testing against non-relativistic all-electron references), **scalar-relativistic atomic ZORA** (default for all elements, capturing core/valence relativistic shifts without breaking Hermiticity or locality), and **two-component ZORA-SOC** (`nspin = 8`).
   - Support core + valence + split-valence multiple-$\zeta$ + SIESTA-convention polarization orbitals (`P`), optional **frozen-core** orbital freezing (for fast large-cell runs while keeping all-electron cusp fidelity), and **Junquera basis-enthalpy optimization** (using the corrected pressure conversion $1\text{ GPa} = 9.2489\times 10^{-4}\text{ eV/Bohr}^3$ established in `jsiesta` D-040).

2. **D-002 — Multi-Center Atom-Centered Becke Grids with Spatial Batching (Replacing Uniform 3D Mesh)**
   - A uniform 3D Cartesian FFT mesh cannot resolve $1s$ nuclear cusps ($Z^2$ cutoff wall, $Z^3$ grid-point scaling). `siesta_kokkos` therefore uses **atom-centered logarithmic radial $\times$ Lebedev angular grids** stitched with smooth **Becke / Stratmann–Scuseria–Frisch (SSF)** partition-of-unity weights $w_I(\mathbf{r})$ ($\sum_I w_I(\mathbf{r}) = 1$).
   - **GPU-first lesson from `jsiesta` (D-036, D-038, D-043, D-044):** Never launch edge-parallel kernels that recompute orbitals per `(edge, point)` or contend on global `atomicAdd`. Instead, partition quadrature points spatially into compact tiles/batches of $B \sim 64\text{--}256$ points (`GridBatchPlan` with **`int64_t` offsets** from day one), evaluate active orbitals $(\phi_\mu, \nabla\phi_\mu, \nabla^2\phi_\mu)$ **once per point** (cached on device, or double-buffered/streamed from pinned host memory when exceeding VRAM), and contract `rhoofd`, `tauofd`, `vmat`, and `vmat_tau` via **batched dense BLAS-3 GEMMs (`KokkosBatched` / cuBLAS / rocBLAS)** with zero global atomic contention.

3. **D-003 — Neutral-Atom Screening + Atom-Centered Multipole Hartree + Periodic Ewald Summation**
   - Preserve SIESTA’s signature electrostatic decomposition: $\rho(\mathbf{r}) = \sum_I \rho_I^{\text{free}}(\mathbf{r} - \mathbf{R}_I) + \delta\rho(\mathbf{r})$, where each spherical free-atom neutral potential $V_I^{\text{free}}(r) = -Z_I/r + V_H[\rho_I^{\text{free}}](r)$ is strictly short-ranged and tabulated on 1D logarithmic splines (eliminating the bare $-Z/r$ nuclear singularity from the residual solve).
   - Partition the residual density via Becke weights $\delta\rho_I(\mathbf{r}) = w_I(\mathbf{r})\,\delta\rho(\mathbf{r})$, project onto spherical harmonics $\delta\rho_{I,lm}(r)$ ($l \le l_{\text{hartree}}$, typically $6\text{--}8$), solve the 1D radial Poisson equation per $(I, l, m)$ in $O(N_{\text{rad}})$, and couple periodic images with **multipole Ewald summation** (`ewald_lmax`). Include exact one-centre self-energy constants (`jsiesta` D-016) so absolute all-electron total energies are physically exact.

4. **D-004 — No `libgridxc`; Device-Native Kokkos XC + `Libxc` Bridge + `simple-dftd3` + Optional Auxiliary-Grid `rVV10`**
   - Because $\phi_\mu(\mathbf{r}_p)$ and $\nabla\phi_\mu(\mathbf{r}_p)$ are known analytically at every Becke quadrature point, $\nabla\rho(\mathbf{r}_p)$ and $\tau(\mathbf{r}_p) = \frac{1}{2}\sum_{\mu\nu} D_{\mu\nu}\nabla\phi_\mu\cdot\nabla\phi_\nu$ are evaluated **analytically** (no finite-difference stencil, no vacuum FFT Gibbs spikes), and GGA/meta-GGA Hamiltonian matrix elements are integrated by parts (Pople–Gill–Johnson) without ever computing $\nabla\cdot\mathbf{p}$ on the grid.
   - **GPU-first lesson from `jsiesta` (D-039, D-047):** Host-staged Libxc calls doubled PBE iteration time and took 44% of r2SCAN time on the A100. `siesta_kokkos` implements **device-native Kokkos XC kernels** for LDA (PW92), GGA (PBE, PBEsol), and meta-GGA (r2SCAN) verified pointwise against `Libxc` to $\le 10^{-14}$ relative error, while linking **`Libxc`** (C/CUDA) for arbitrary functionals and reference testing.
   - **Dispersion:** Link **`simple-dftd3`** directly via its C API for DFT-D3(BJ) (no Python wrapper overhead), and optionally evaluate **Sabatini `rVV10`** on a coarse auxiliary uniform FFT grid (`cuFFT`/`rocFFT`/`FFTW` via KokkosFFT) using the smooth valence density, validated against the frozen Quantum ESPRESSO fixture (`tests/fixtures/qe_rvv10`).

5. **D-005 — Pure C++20 + Kokkos Architecture Built for Maintainability & Modular Expansion**
   - **Zero hidden globals:** All state resides in explicit, immutable value structs and `Kokkos::DualView` / `ExecutionSpace` handles—never file-scope or Fortran `save`-style globals.
   - **Compile-time C++20 `concept`s + runtime virtual interfaces:** Mirror `jsiesta`’s `typing.Protocol` seams (`SpeciesAndBasis`, `TwoCenterIntegrals`, `SymmetryEngine`, `BeckeGridOps`, `MultipoleHartree`, `ExchangeCorrelation`, `DispersionModel`, `EigenSolver`, `SCFMixer`, `ObservableEvaluator`) so new physics (DFT+$U$, exact exchange/hybrids via Resolution-of-the-Identity RI-V, Bogoliubov–de Gennes Nambu pairing, or linear-scaling solvers) plugs in without modifying existing kernels.
   - **Dense & batched eigensolvers:** Thin C++ backend wrappers over `cuSOLVER` (CUDA), `rocSOLVER` (HIP), `oneMKL` (SYCL), and `LAPACK`/`ELPA` (CPU), computing the Cholesky/Löwdin factorization of $S(\mathbf{k})$ **once per geometry**, using real arithmetic whenever $2\mathbf{k} \in \mathbb{Z}^3$ (`nspin=1,2`), and assembling $H(\mathbf{k}), S(\mathbf{k})$ via gather kernels (`jsiesta` D-032, D-033).

6. **D-006 — Native Crystal & Magnetic Symmetry (`spglib` C API) + Irreducible-Atom Becke Grids**
   - Call **`spglib`** directly from C++ for crystallographic and Shubnikov Type I–IV magnetic groups, IBZ $k$-point reduction, 16-point Fibonacci Wigner-$D^l$ rotation matrices ($\|D^l(D^l)^T - I\|_\infty \le 10^{-10}$), Shepperd $SU(2)$ spinors, symmetry-closed CSR/COO sparsity, and static Kokkos sparse projection $\mathcal{P}_{\text{sym}}$ for both $D$ and $E$ across `nspin = 1, 2, 4, 8`.
   - **All-electron grid bonus:** Because Becke shells are atom-centered, evaluating $\rho, \nabla\rho, \tau, V_{\text{xc}}$ and solving the 1D radial multipole Poisson equations **only on symmetry-irreducible atoms** (rotating multipoles $Q_{I,lm}$ via Wigner-$D^l(S)$) reduces real-space and Hartree cost by up to $|G|\times$ with **zero Cartesian eggbox symmetry breaking**.

7. **D-007 — Physics-Informed, Adaptive, and Contract-Verified SCF (`scf_params` + `jsiesta`)**
   - Carry forward the full SCF stack from `scf_params` and `jsiesta` (`D-005`, `D-018`, `D-022`, `D-023`): physical conditioning descriptors ($\kappa_\varepsilon$, $d/f$-shell stiffness, vacuum fraction), Hamiltonian & DM mixing, Scale-Invariant Tikhonov–Pulay (default), Johnson Modified Broyden, ADIIS-to-Pulay, synchronized decoupled charge/spin preconditioning (`mix_spin="decoupled"`), exact $N=1$ scalar Gram SVD contract, native closed-loop adaptive trust-region controller (stationary $G$, 3-spike quarantine, monotonically non-increasing smearing annealing), Harris energy, and mandatory post-SCF `DM_out` recomputation (`final_post_scf_free_e` distinct from `last_scf_free_e` with no fallback).

8. **D-008 — External-Reference Validation, Zero-Warning Auto-Docs, Dynamic Knowledge Graph, & Resumable Memory**
   - **Strict validation rule (from `jsiesta` `MEMORY.md`):** Every `"validated"` entry must cite a passing test against an **external reference** (NIST atomic tables/`dftatom`, **PySCF** all-electron molecular & PBC DFT, Delta-factor/ACWF all-electron benchmarks, `Libxc`, `simple-dftd3`, QE `rVV10`, and SIESTA/`jsiesta` cross-code parity). Self-consistency tests alone are classified strictly as `self_consistent_only`.
   - **Living multi-layer docs + dynamic KG:** Every public C++20/Kokkos header and Python tooling module documents `Theory`, `Algorithm`, `Parameters`, `Returns`, `Invariants`, and `SIESTA/AE Mapping`. **Doxygen + Sphinx `-W`** (zero warnings, `sphinx_immaterial`) and a schema-v2 progressive **Knowledge Graph** (`kg/build_kg.py` + `kg/server_mcp.py`, ingesting CTest/Catch2 & pytest JUnit XML) track code, theory, decisions, and verification status atomically alongside `MEMORY.md`, `logs/DECISIONS.md`, `logs/WORK_LOG.md`, and `docs/design/known_bottlenecks.md`.

---

## 2. System Architecture & Kokkos Execution Model

```
  Inputs (Structure, Species/BasisSpec, RelativisticMode, k-mesh, GridTier)
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Initialization Layer (C++20 Host + Kokkos Parallel Builders)            │
  │  • 1D logarithmic-grid radial AE / atomic-ZORA solver -> PAOs & V_free  │
  │  • spglib (C API) space/Shubnikov magnetic group, IBZ k-points/weights  │
  │  • Symmetry-closed neighbor list & static int64 CSR/COO SparsePattern   │
  │  • 16-pt Fibonacci Wigner-D & Shepperd SU(2) tables -> Kokkos P_sym     │
  │  • Irreducible two-center integral evaluation -> S, T_nonrel (+ dS, dT) │
  │  • Becke/SSF multi-center grid (irreducible atoms) -> GridBatchPlan     │
  │    (spatial batches B=64..256, int64 offsets, optional pinned stream)   │
  │  • Cholesky / Löwdin factorization of S(k) ONCE per geometry            │
  │  • scf_params descriptors (kappa_eps, d/f stiffness) -> initial mixer   │
  └─────────────────────────────────────────────────────────────────────────┘
         │
         ▼  Immutable Kokkos::View / DualView structures resident on Device
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ SCF Loop (100% Device-Resident Kokkos Kernels + Vendor BLAS/LAPACK)     │
  │                                                                         │
  │  1. [Kokkos] Gather-based Bloch assembly H(k) from sparse H_0 + H_grid  │
  │  2. [cuSOLVER/rocSOLVER/LAPACK] Batched eigh(H'(k)) (real if 2k in Z^3) │
  │  3. [Kokkos] Occupations (optional annealing) -> raw D_ibz, E_ibz       │
  │  4. [Kokkos] Native symmetry projection: D = P_sym(D_ibz), E = ...      │
  │  5. [Kokkos] Mixer (H or D): Tikhonov-Pulay / Broyden / ADIIS +         │
  │              decoupled spin + adaptive trust-region controller          │
  │  6. [KokkosBatched GEMM] rhoofd / tauofd on GridBatchPlan -> rho,       │
  │              grad(rho), tau (irreducible atoms; exact analytic grads)   │
  │  7. [Kokkos] Multipole projection delta_rho_Ilm(r) -> 1D radial Poisson │
  │              + Wigner-D multipole unfolding + periodic Ewald -> V_H     │
  │  8. [Kokkos Device XC] LDA/PBE/PBEsol/r2SCAN (or Libxc) -> eps,v_r,v_s  │
  │  9. [KokkosBatched GEMM] vmat / vmat_tau (integration by parts, zero    │
  │              global atomics) + ZORA kinetic + SOC -> H_grid             │
  │ 10. [Kokkos] Trajectory diagnostics -> record last_scf_free_e & Harris  │
  └─────────────────────────────────────────────────────────────────────────┘
         │  Converged DM_out (at exact target ElectronicTemperature)
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Explicit Post-SCF DM_out Pass & Variational Forces / Stress             │
  │  • Fresh non-mixed pass from DM_out -> final_post_scf_free_e            │
  │  • Variational gradients at fixed (D, E):                               │
  │      - Pulay -Tr[E dS/dR] & two-center dT/dR                            │
  │      - Hellmann-Feynman + multipole Hartree + Ewald forces & stress     │
  │      - Grid orbital derivatives (rhoofd/tauofd adjoints) + ZORA/SOC     │
  │      - Becke/SSF partition-weight derivatives dw_p/dR and dw_p/deps     │
  │      - simple-dftd3 (C API) / auxiliary-grid rVV10 dispersion           │
  │  • Symmetry verification, final projection, JSON observables & taxonomy │
  └─────────────────────────────────────────────────────────────────────────┘
```

### Component Breakdown & Mapping to `jsiesta` / Legacy SIESTA

| `siesta_kokkos` Module | Responsibility | Execution Space | `jsiesta` / SIESTA Inspiration |
|---|---|---|---|
| `core/` (`types.hpp`, `concepts.hpp`, `kokkos_ctx.hpp`) | Immutable state structs, `Kokkos::DualView` owners, C++20 `concept`s, Kokkos Tools audit | Host + Device | `jax_siesta/core/{types,protocols}.py` |
| `species/` (`radial_solver.cpp`, `basis_gen.cpp`, `basis_opt.cpp`) | 1D log-grid AE / atomic-ZORA solver, confined NAOs, polarization (`P`), frozen-core, Junquera enthalpy optimizer | Host (Kokkos parallel over species/trials) | `jax_siesta/species/{pao_generator,basis_opt}.py`, `atom.F` |
| `symmetry/` (`spglib_bridge.cpp`, `wigner_d.cpp`, `projection.cpp`) | `spglib` C API, Shubnikov magnetic groups, 16-pt Fibonacci Wigner-$D$, Shepperd $SU(2)$, `P_sym`, irreducible-atom maps | Init Host $\to$ Static Device CSR/COO | `jax_siesta/symmetry/*`, `m_symmetry.F90`, `m_dm_symmetrize.F90` |
| `integrals/` (`neighbor_list.cpp`, `two_center.cpp`) | Symmetry-closed `int64` CSR pattern, irreducible-orbit $S$, $T_{\text{nonrel}}$, and pair derivatives | Kokkos Host/Device parallel | `jax_siesta/integrals/two_center.py`, `matel.F90`, `kinefsm.F` |
| `grid/` (`becke_grid.cpp`, `batch_plan.cpp`, `grid_gemm.cpp`) | Radial $\times$ Lebedev mesh, SSF/Becke weights & derivatives, spatial `GridBatchPlan` (with pinned streaming), `KokkosBatched` `rhoofd`/`tauofd`/`vmat`/`vmat_tau` | Device (`TeamPolicy` + `KokkosBatched`/cuBLAS/rocBLAS) | Upgrades `cpp/cuda/rhoofd_vmat.cu` (D-036–D-044) to AE Becke batches |
| `hartree/` (`multipole_poisson.cpp`, `ewald.cpp`) | Neutral-atom $V^{\text{free}}$, $\delta\rho_{I,lm}(r)$ projection, 1D radial Poisson, Wigner-$D$ multipole unfolding, periodic Ewald potential/energy/forces/stress | Device (`TeamPolicy` over atoms & batches) | Replaces `poison.F` / `naefs.F` with AE multipole+Ewald |
| `xc/` (`kokkos_xc.hpp`, `libxc_bridge.cpp`, `dftd3.cpp`, `rvv10.cpp`) | Device-native LDA/PBE/PBEsol/r2SCAN, `Libxc` C/CUDA bridge, C-native `simple-dftd3`, optional auxiliary-grid FFT `rVV10` | Device (native XC) + Host/Device (`Libxc`/D3) | `jax_siesta/xc/*`, `cpp/src/xc_ffi.cpp` (D-011, D-014, D-015, D-039) |
| `scf/` (`eigensolver.cpp`, `descriptors.cpp`, `mixer.cpp`, `controller.cpp`, `driver.cpp`) | Vendor `eigh` (once-per-geometry $S(\mathbf{k})$ factor, real at $2\mathbf{k}\in\mathbb{Z}^3$), `scf_params` descriptors, Tikhonov–Pulay/Broyden/ADIIS, decoupled spin, adaptive controller | 100% Device-Resident | `jax_siesta/scf/*`, `scf_params` |
| `observables/` (`post_scf.cpp`, `forces_stress.cpp`) | Mandatory `DM_out` pass, `last_scf_free_e` vs. `final_post_scf_free_e`, Harris energy, term-by-term analytical forces & stress | Device + Reduction | `jax_siesta/observables/forces.py`, `dfscf.f`, `post_scf_work.F` |
| `io/` (`case_json.cpp`, `fdf_reader.cpp`, `observables_json.cpp`) | `case.json` + FDF subset parser, `observables.json` compatible with `validation.py` | Host | `jax_siesta/io/*` |

### Hard-Won GPU Performance Rules Carried Forward from `jsiesta`
Every lesson from `jsiesta/docs/design/known_bottlenecks.md` is engineered into `siesta_kokkos` from Commit 1:
1. **Spatial point-batching + BLAS-3 GEMM (`rhoofd` / `vmat`):** Group geometrically proximate quadrature points into batches $b$ of size $B \sim 64\text{--}256$ sharing an active orbital list $\mathcal{A}_b$ ($|\mathcal{A}_b| = M_b$). Forming $\Phi_b \in \mathbb{R}^{M_b \times B}$ once per batch turns density assembly into $W_b = D_{\mathcal{A}_b \mathcal{A}_b} \Phi_b$ (`DGEMM`) followed by $\rho_p = \sum_{\mu} \Phi_{b,\mu p} W_{b,\mu p}$, and turns `vmat` into $H_{\mathcal{A}_b \mathcal{A}_b} \mathrel{+}= \Phi_b \operatorname{diag}(w_p V_p) \Phi_b^T$ (`DGEMM`/`DSYRK`)—maximizing FP64 Tensor Core utilization with **no global `atomicAdd`**.
2. **`int64_t` offsets & double-buffered streaming:** All batch plan offsets use `int64_t` (removing `jsiesta`’s $2^{31}$ cap). When cached orbital/gradient/Hessian tables exceed GPU memory budget, stream batches in chunks from `Kokkos::Experimental::PinnedHostSpace` using two overlapping Kokkos execution space instances (copy/compute overlap, `jsiesta` D-043/D-044).
3. **Zero host-staged XC & zero per-iteration host transfers:** Device-native Kokkos LDA/GGA/r2SCAN eliminates the host copy that slowed `jsiesta` r2SCAN by 44%. A Kokkos Tools (`Kokkos::Tools::Experimental`) callback test in CI audits that zero full-array `deep_copy(Host, Device)` calls occur inside the SCF loop.
4. **Once-per-geometry $S(\mathbf{k})$ transform & real $\Gamma$/zone-boundary arithmetic:** Factor $S(\mathbf{k}) = L(\mathbf{k}) L(\mathbf{k})^\dagger$ once per geometry and dispatch real symmetric `SYEVD` when $2\mathbf{k} \in \mathbb{Z}^3$ (`nspin=1,2`), avoiding the redundant per-iteration factorizations caught in `jsiesta` D-032.
5. **Fast native setup:** Neighbor lists, symmetry-closed CSR construction, and two-center tables run in Kokkos-parallel C++ (never Python loops), preventing setup time from dominating small/medium cells or basis-optimization loops.

---

## 3. All-Electron Physics & Mathematical Formulation

### 3.1 Confined All-Electron NAOs, Atomic ZORA, & Frozen-Core Mode
- **Logarithmic Radial Grid:** $r_i = r_0 \exp(i h)$ with $r_0 \approx 10^{-5}/Z\text{ Bohr}$ and $h \approx 0.01\text{--}0.02$ resolves the $1s$ cusp cleanly through $Z = 103$. All radial functions are stored and cubic-spline interpolated via SIESTA’s smooth reduced representation $R_{nl\zeta}(r) / r^l$ (`jsiesta` D-017).
- **1D Atomic Solver & Confinement:** Solves the spherical all-electron Kohn–Sham radial equation with bare nuclear potential $-Z/r$, Hartree potential, spherical XC, and optional Junquera soft confinement $V_{\text{conf}}(r) = V_0 \frac{\exp(-r_c / (r - r_i))}{r_c - r}$ ($r_i < r < r_c$) for valence and split-valence shells.
- **Polarization Orbitals (`P`):** Follows SIESTA’s perturbative electric-field source equation with the parent valence shell’s cutoff and confinement (`jsiesta` D-050).
- **Relativistic Treatment (Atomic ZORA + SOC):**
  - *Non-relativistic mode:* $T = -\frac{1}{2}\nabla^2$ (exact baseline for non-relativistic PySCF/NIST parity).
  - *Scalar-relativistic atomic ZORA (default):* Modifies kinetic energy locally via the free-atom superposition potential $V_{\text{at}}(\mathbf{r}) = \sum_I V_I^{\text{free}}(|\mathbf{r}-\mathbf{R}_I|)$:
    $$T^{\text{ZORA}} = \mathbf{p} \cdot \frac{c^2}{2c^2 - V_{\text{at}}(\mathbf{r})} \mathbf{p} \implies T^{\text{ZORA}}_{\mu\nu} = \int \frac{c^2}{2c^2 - V_{\text{at}}(\mathbf{r})} \nabla\phi_\mu(\mathbf{r}) \cdot \nabla\phi_\nu(\mathbf{r})\,d\mathbf{r}$$
    Because $T^{\text{ZORA}}$ uses the fixed atomic reference potential $V_{\text{at}}$, it is strictly Hermitian, gauge-invariant under constant potential shifts (up to the standard scaled-ZORA eigenvalue correction), and integrates cleanly on the Becke grid alongside $V_{\text{eff}}$.
  - *Spin–orbit coupling (`nspin = 8`):* Evaluates the ZORA-SOC operator $\mathbf{H}^{\text{SO}}_{\mu\nu} = \int \frac{c^2}{(2c^2 - V_{\text{at}})^2} \phi_\mu \, \boldsymbol{\sigma} \cdot (\nabla V_{\text{eff}} \times \mathbf{p}) \phi_\nu \, d\mathbf{r}$ (or atomic-sphere approximation for fast testing, with full variational ZORA-SOC as the target).
- **Frozen-Core Option:** Allows deep core shells (e.g., $1s$ for second-row, $[Ne]$ for $3d$ metals) to be orthogonalized out of the valence generalized eigenproblem while keeping their exact all-electron density $\rho_{\text{core}}(\mathbf{r})$ in XC and Hartree—providing a controllable bridge between full-core AE and fast large-cell calculations.

### 3.2 Multi-Center Becke Grid & Partition Weights
- Each atom $I$ carries radial Gauss–Chebyshev/Euler-Maclaurin or logarithmic-mapped radial shells (tiered presets: `light`, `intermediate`, `tight`, `really_tight`) crossed with adaptive angular Lebedev orders $L_{\text{ang}}(r_k)$ (smaller near the nucleus where $\rho$ is spherical, higher in the bonding region).
- Global integration weights combine spherical quadrature weights with smooth **Stratmann–Scuseria–Frisch (SSF)** (or Becke) partition functions:
  $$w_p = w_I(\mathbf{r}_p) \, w_p^{\text{rad}} \, w_p^{\text{ang}}, \qquad w_I(\mathbf{r}) = \frac{P_I(\mathbf{r})}{\sum_J P_J(\mathbf{r})}, \qquad P_I(\mathbf{r}) = \prod_{J \neq I} s\!\left(\mu_{IJ}(\mathbf{r})\right)$$
  SSF’s compact-support polynomial switching function $s(\mu)$ vanishes identically for $\mu \ge a$ ($a = 0.64$), giving linear $O(N_{\text{atoms}})$ weight evaluation and clean analytical derivatives $\partial w_p / \partial \mathbf{R}_K$ and $\partial w_p / \partial \epsilon_{\alpha\beta}$.

### 3.3 Neutral-Atom Screening + Multipole Hartree + Periodic Ewald
1. **Free-atom neutral potential:** Decompose $\rho(\mathbf{r}) = \rho^{\text{free}}(\mathbf{r}) + \delta\rho(\mathbf{r})$ with $\rho^{\text{free}}(\mathbf{r}) = \sum_I \rho_I^{\text{free}}(\mathbf{r} - \mathbf{R}_I)$. Each $V_I^{\text{free}}(r) = -Z_I/r + V_H[\rho_I^{\text{free}}](r)$ decays rapidly to zero beyond the atomic cutoff.
2. **Multipole decomposition of $\delta\rho$:** On each atom $I$’s radial grid, project the partitioned residual density onto real spherical harmonics up to $l_{\text{hartree}}$:
   $$\delta\rho_{I,lm}(r_k) = \int_{S^2} w_I(\mathbf{R}_I + r_k\hat{\mathbf{r}})\,\delta\rho(\mathbf{R}_I + r_k\hat{\mathbf{r}})\,Y_{lm}(\hat{\mathbf{r}})\,d\Omega$$
3. **1D radial Poisson solve:** For each $(I, l, m)$, solve the exact 1D radial Green’s function integral in $O(N_{\text{rad}})$ via prefix/suffix cumulative quadrature on the logarithmic mesh:
   $$\delta V_{I,lm}(r) = \frac{4\pi}{2l+1} \left[ r^{-(l+1)} \int_0^r r'^{l+2} \delta\rho_{I,lm}(r')\,dr' + r^l \int_r^{\infty} r'^{1-l} \delta\rho_{I,lm}(r')\,dr' \right]$$
4. **Periodic Ewald summation:** Outside each atom’s multipole radius $r_{\text{mp}}$, $\delta V_{I,lm}(r) = \frac{4\pi}{2l+1} q_{I,lm} r^{-(l+1)}$ is a pure point multipole. Split the infinite periodic lattice sum into rapidly convergent real-space (`erfc`) and reciprocal-space Gaussian-damped sums (with Ewald parameter $\eta$ chosen automatically from cell volume $\Omega$), yielding exact periodic $V_H(\mathbf{r}_p)$, $E_H$, forces, and virial stress.
5. **Exact total electrostatic energy:** Combine $E_{\text{nuc-nuc}} + E_{\text{e-nuc}} + E_H$ using the neutral-atom identity (including exact one-centre self-energies) so all $1/r$ divergences cancel analytically.

### 3.4 Analytical Semilocal/Meta-GGA XC & Dispersion
- **Pointwise analytic derivatives on the Becke grid:** Compute $\rho(\mathbf{r}_p)$, $\nabla\rho(\mathbf{r}_p)$, and $\tau(\mathbf{r}_p)$ directly from $(\phi_\mu, \nabla\phi_\mu)$. For non-collinear/SOC (`nspin = 4, 8`), rotate spin-density and $\tau$ gradients onto the local magnetization frame using `jsiesta`’s frozen spin-axis stabilization (D-011) and explicit vacuum density masking ($\rho \le 10^{-10}$).
- **Integration-by-parts matrix elements:** Form $V^{\text{XC}}_{\mu\nu}$ directly from $(v_\rho, v_\sigma, v_\tau)$:
  $$V^{\text{XC}}_{\mu\nu} = \sum_p w_p \Big[ v_\rho \phi_\mu \phi_\nu + 2 v_\sigma \nabla\rho \cdot (\phi_\mu \nabla\phi_\nu + \phi_\nu \nabla\phi_\mu) + \frac{1}{2} v_\tau \nabla\phi_\mu \cdot \nabla\phi_\nu \Big]$$
  Every term contracts cleanly via `KokkosBatched` GEMMs on the spatial batch plan!
- **Dispersion:** Link `simple-dftd3` (C API) for DFT-D3(BJ) with explicit functional parameters (`s9 = 1` ATM three-body enabled, `jsiesta` D-014). Optionally support Sabatini `rVV10` on an auxiliary coarse uniform periodic FFT grid evaluated on the smooth valence density $\rho_{\text{val}} = \rho - \rho_{\text{core}}$, verified against QE `tests/fixtures/qe_rvv10` (`jsiesta` D-015).

### 3.5 Variational Analytical Forces & Stress Tensor at Fixed $(D, E)$
At SCF convergence ($\partial E_{\text{KS}}/\partial D = 0$ subject to $\mathrm{Tr}[DS] = N_e$), compute every force $\mathbf{F}_I = -\partial E_{\text{KS}}/\partial \mathbf{R}_I$ and stress $\sigma_{\alpha\beta} = \frac{1}{\Omega}\partial E_{\text{KS}}/\partial \epsilon_{\alpha\beta}$ analytically at fixed converged $(D, E)$:
1. **Pulay overlap & two-center kinetic terms:** $-\mathrm{Tr}[E\,\partial S/\partial \mathbf{R}_I]$ and $\mathrm{Tr}[D\,\partial T_{\text{nonrel}}/\partial \mathbf{R}_I]$ (plus strain virials).
2. **Orbital-on-grid Pulay/Hellmann–Feynman terms:** Explicit derivatives of $\phi_\mu(\mathbf{r}_p - \mathbf{R}_I)$ and $\nabla\phi_\mu(\mathbf{r}_p - \mathbf{R}_I)$ contracted with $V_{\text{eff}}$, $v_\sigma \nabla\rho$, $v_\tau$, and ZORA/SOC operators (using the cached/streamed gradient & Hessian batch plans on GPU).
3. **Multipole Hartree & Ewald terms:** Analytic derivatives of $\sum_I V_I^{\text{free}}$, multipole potentials $\delta V_{I,lm}(\mathbf{r} - \mathbf{R}_I)$, the multipole-center residual correction $\int \nabla V_H \cdot \delta\rho_I$, and the periodic Ewald real/reciprocal sums.
4. **Becke/SSF partition-weight derivatives:** Exact $\sum_p \frac{\partial w_p}{\partial \mathbf{R}_I} f(\mathbf{r}_p)$ and $\sum_p \frac{\partial w_p}{\partial \epsilon_{\alpha\beta}} f(\mathbf{r}_p)$ terms (crucial in all-electron Becke-grid DFT to ensure analytical forces and stress match finite differences of the discrete total energy to $\le 10^{-9}\text{ Ha/Bohr}$!).
5. **Dispersion terms:** Exact analytical `simple-dftd3` (or `rVV10`) forces and stresses.

---

## 4. Native Crystal & Magnetic Symmetry (`spglib`) on All-Electron Grids

Reusing the verified mathematics from `siesta_spglib_full_impl` and `jsiesta` (`D-004`, `D-018`):
1. **Direct C API `spglib` integration:** Call `spg_get_dataset`, `spg_get_magnetic_dataset` (Shubnikov Type I–IV magnetic groups), and `spg_get_stabilized_reciprocal_mesh` natively in C++.
2. **Real-Harmonic Wigner-$D^l$ & $SU(2)$ Spinors:** Compute $D^l(S)$ for $l \le l_{\text{hartree}}$ (covering both PAOs $l \le 4$ and multipole Hartree $l \le 8$!) via overdetermined Fibonacci-sphere least squares ($N_{\text{probes}} \ge (2 l_{\max} + 1)^2$ so all $l \le l_{\text{hartree}}$ are full-rank and orthogonal to $\le 10^{-10}$), plus Shepperd $SU(2)$ matrices for `nspin = 8`.
3. **Symmetry-Closed Sparsity & Precompiled Device `P_sym`:** Close the `int64` CSR/COO orbital-pair graph under all $S \in G$, compile static COO projection buffers into Kokkos device views, and symmetrize both $D$ and $E$ on-device for `nspin = 1, 2, 4, 8`.
4. **Irreducible-Atom Becke Grid & Multipole Reduction:**
   - Generate Becke radial $\times$ Lebedev shells **only on symmetry-irreducible atoms** (orienting equivalent atoms’ Lebedev shells by $R_S^{\text{cart}}$ so the full grid is strictly invariant under $G$ with zero eggbox noise).
   - Compute $\rho, \nabla\rho, \tau, V_{\text{xc}}$ and solve 1D radial Poisson equations only on irreducible atoms; unfold multipole moments $q_{J,lm} = \sum_{m'} D^l_{mm'}(S)\,q_{I,lm'}$ and accumulate irreducible orbital blocks into the full symmetry-closed $H$ via Wigner-$D$.
   - Evaluate two-center $S, T$ and derivatives only on irreducible pair orbits.

---

## 5. SCF Procedure & Mixing Architecture (`scf_params` + `jsiesta` Contracts)

Embed the complete SCF stack developed in `scf_params` and validated in `jsiesta` (`D-005`, `D-018`, `D-022`, `D-023`) natively in C++ + Kokkos:
1. **Physics-Informed Conditioning Descriptors:** Compute $\kappa_\varepsilon \sim 1 + (k_{\text{TF}} L_{\text{eff}}/2\pi)^2$, open $d/f$-shell stiffness ($f_d + 1.5 f_f$), periodic largest-gap vacuum fraction (`jsiesta` D-018 M2), dimensionality, and spin mode to select safe cold-start defaults (`Hamiltonian` mixing default, $w_{\text{base}} \in [0.02, 0.25]$, Krylov history $N_{\text{hist}} \in [4, 12]$).
2. **Device-Resident Mixers:** Implement Scale-Invariant Multiplicative Tikhonov–Pulay (default, $\lambda \sim 1.0\text{--}1.5\times 10^{-3}$ normalized by residual norm as in `jsiesta` Phase 2), Johnson Modified Broyden (`w0 = 0.01`, multiplicative), ADIIS-to-Tikhonov–Pulay hybrid (for Hamiltonian mixing), synchronized block-preconditioned decoupled charge/spin mixing (`mix_spin="decoupled"`, $w_{\text{spin}} \approx 1.4\text{--}1.6\,w_{\text{charge}}$), and deterministic $N=1$ scalar Gram SVD (`info=0, rank=0, B=0` for zero scalar).
3. **Native Closed-Loop Adaptive Controller:** Preserve stationary metric $G = w_{\text{base}} I$ during early Krylov build (`iscf <= 4`) and monotone contraction; apply multiplicative backoff ($0.65\times$) on severe residual explosions; quarantine/flush oldest history after 3 consecutive severe spikes; optionally apply monotonically non-increasing Fermi-surface smearing annealing (`jsiesta` D-018 L1: convergence requires current temperature == target temperature).
4. **Explicit Trajectory vs. Post-SCF `DM_out` Energy Contract & Outcome Taxonomy:**
   - Perform a mandatory non-mixed post-SCF evaluation from `DM_out` after convergence.
   - Emit both `last_scf_free_e` and `final_post_scf_free_e` (plus exact Harris energy under DM mixing and SIESTA convention under H mixing, `jsiesta` D-023) with explicit provenance and zero silent fallback.
   - Classify runs explicitly (`converged`, `iteration_cap_exhausted` treated as right-censored, `numerical_breakdown`, `invalid_input`, `normal_state_collapse`) with full magnetic moment and charge-neutrality metadata.

---

## 6. Maintainability, External-Reference Verification, Auto-Docs, & Dynamic Knowledge Graph

### 6.1 Repository & CMake/Kokkos Layout

```
siesta_kokkos/
├── CMakeLists.txt           # C++20, Kokkos (Serial/OpenMP/CUDA/HIP/SYCL), spglib, Libxc, simple-dftd3
├── CMakePresets.json        # Presets: cpu-serial, cpu-openmp, gpu-cuda, gpu-hip, gpu-sycl
├── Makefile                 # Single-entry quality gates (make build, lint, docs, kg, test, test-refs, check)
├── include/siesta_kokkos/
│   ├── core/                # Immutable state structs, DualView owners, C++20 concepts, Kokkos Tools audit
│   ├── species/             # 1D radial AE/ZORA solver, confined NAOs, polarization, basis-enthalpy optimizer
│   ├── symmetry/            # spglib wrapper, Shubnikov groups, Wigner-D, SU(2), Kokkos P_sym, irred-atom maps
│   ├── integrals/           # Symmetry-closed int64 CSR neighbor list, irreducible two-center S & T
│   ├── grid/                # Becke/SSF quadrature, spatial GridBatchPlan (int64, pinned streaming), GEMM kernels
│   ├── hartree/             # Neutral-atom V_free, multipole projection, 1D radial Poisson, periodic Ewald
│   ├── xc/                  # Device-native Kokkos LDA/PBE/PBEsol/r2SCAN, Libxc bridge, simple-dftd3, rVV10
│   ├── scf/                 # Vendor eigensolvers, scf_params descriptors, mixers, adaptive controller, driver
│   ├── observables/         # Post-SCF DM_out pass, Harris/KS energies, analytical forces & stress
│   └── io/                  # case.json / FDF subset parser, observables.json writer
├── src/                     # Implementation files mirroring include/siesta_kokkos/
├── apps/                    # CLI single-point runner (`siesta_kokkos_run`) & basis optimizer CLI
├── python/                  # Thin tooling, PySCF/NIST/SIESTA reference adapters, profiling/plotting scripts
├── kg/                      # Schema-v2 progressive Knowledge Graph (build_kg.py, junit_ingest.py, server_mcp.py)
├── docs/
│   ├── conf.py              # Sphinx -W (sphinx_immaterial, offline font=False, mathjax, Doxygen XML bridge)
│   ├── Doxyfile             # Full C++20/Kokkos XML extraction (warn-as-error)
│   ├── design/              # IMPLEMENTATION_PLAN.md, EVIDENCE.md, known_bottlenecks.md, bottleneck_assessment_plan.md
│   ├── theory/              # Mathematical derivations (AE NAOs, ZORA/SOC, Becke/SSF, multipole+Ewald, forces)
│   ├── architecture/        # Auto-rendered Mermaid dependency, lineage, and verification-status diagrams
│   └── api/                 # Auto-generated C++ & Python API reference
├── tests/
│   ├── cpp/                 # Catch2 / GoogleTest unit, Kokkos CPU-vs-GPU parity, & 4th-order FD tests
│   ├── parity/              # pytest external-reference suites (NIST, PySCF, Delta/ACWF, Libxc, D3, QE, SIESTA)
│   ├── fixtures/            # Frozen reference caches (NIST atomic tables, QE rVV10, PySCF/Delta/SIESTA refs)
│   └── external_refs.toml   # Per-machine external binaries/caches (overridden by external_refs.local.toml / env)
├── logs/
│   ├── DECISIONS.md         # Numbered architectural & physical decisions (D-001 ff.)
│   └── WORK_LOG.md          # Append-only session history
└── MEMORY.md                # Live project state, strict external-reference validation status, open issues
```

### 6.2 External-Reference Verification Matrix
Following `jsiesta`’s strict status rule, **self-consistency tests alone never mark a module `verified`**. Every physical component has both an **external reference** and an **independent mathematical identity check**:

| Physics / Numerical Subsystem | External Reference Target | Independent Mathematical / Identity Check |
|---|---|---|
| **1D Radial AE / ZORA Atom & NAOs** | **NIST Atomic Reference Data** / `dftatom` (H–Bi total energies & eigenvalues $\le 10^{-6}\text{ Ha}$); `jsiesta`/SIESTA polarization overlap $= 1.0000$ | Virial theorem ($-2T/V = 1$ non-rel), radial orthonormality, confinement continuity |
| **Two-Center Integrals ($S, T$)** | **PySCF** (basis-matched overlaps/kinetics) & SIESTA/`jsiesta` `.ion.xml` radial-table parity | $S = S^\dagger$, positive-definiteness of $S(\mathbf{k})$, 4th-order FD $\partial S/\partial \mathbf{R}_I$ |
| **Becke/SSF Quadrature & `rhoofd`/`vmat`** | **PySCF** (`dft.numint` density & potential integrals on matched grid/orbitals) | $\sum_p w_p \rho_p = N_e$, adjoint identity $\langle V | \rho(D) \rangle = \mathrm{Tr}[D V_{\text{grid}}]$, CPU vs. GPU Kokkos parity ($\le 10^{-13}$) |
| **Multipole Hartree + Periodic Ewald** | **PySCF** molecular & PBC (`pbc.dft`) $E_H$ and electrostatic potential; analytic Madelung constants (NaCl, CsCl, ZnS) | Exact point-charge / Gaussian-charge analytic solutions, $\eta$-invariance of Ewald energy/forces/stress ($\le 10^{-12}$) |
| **Device XC (LDA/PBE/PBEsol/r2SCAN)** | **`Libxc`** pointwise comparison ($\le 10^{-14}$ relative on all spin channels) | Functional derivative $\delta E_{\text{xc}}/\delta \rho$ vs. FD perturbation, spin-rotation invariance (`nspin=4,8`) |
| **Dispersion (DFT-D3(BJ) & rVV10)** | **`simple-dftd3`** library identity; **Quantum ESPRESSO** `tests/fixtures/qe_rvv10` ($\le 10^{-10}\text{ Ry}$) | Analytic kernel $k=0$ limit, 4th-order FD forces & stress ($\le 10^{-9}$) |
| **Crystal & Magnetic Symmetry (`spglib`)** | `siesta_spglib_full_impl` & `jsiesta` IBZ $k$-points, Wigner-$D$, and `D`/`E` projection | $\mathcal{P}_{\text{sym}}^2 = \mathcal{P}_{\text{sym}}$, $[H, U_S]=0$, irreducible-atom vs. full-cell energy/force/stress equivalence |
| **SCF Convergence & `DM_out` Contract** | `scf_params` & `jsiesta` Co hcp spin pilot (`collinear`, `NC`, `SOC`) | Mixer-endpoint `final_post_scf_free_e` spread ($\le 0.2\text{ meV/cell}$), cold-start repeatability, Harris identity |
| **Molecular & Periodic AE Total Energy, Forces, Stress, & EOS** | **PySCF** all-electron molecules (H2O, N2, CO, Fe/Co dimers) & periodic solids (Si, C, MgO, Fe, Co); **Delta-factor / ACWF** AE benchmarks ($V_0, B_0, B_1$); relative energetics/forces/stress vs. **SIESTA/`jsiesta`** | Term-by-term 4th-order FD of every energy component at fixed $(D, E)$ ($\le 10^{-9}\text{ Ha/Bohr}$, $\text{Ha/Bohr}^3$), full-SCF FD forces/stress, acoustic sum rule $\sum_I \mathbf{F}_I = \mathbf{0}$, Kokkos CPU vs. GPU parity |

### 6.3 Multi-Layer Auto-Documentation & CI Quality Gates (`Makefile`)
- **Inline C++20 Doxygen Contract:** Every public class, concept, function, and Kokkos kernel header must carry structured Doxygen blocks with explicit `\par Theory`, `\par Algorithm`, `\param`, `\return`, `\par Invariants`, and `\par SIESTA/AE Mapping` sections (with LaTeX equations and explicit atomic units: Bohr, Hartree, eV).
- **Single-command quality gate (`make check`):**
  1. `make lint`: `clang-format --dry-run --Werror`, `clang-tidy` on `include/` + `src/`, `ruff` + `mypy` on `python/` + `kg/`.
  2. `make docs`: `doxygen docs/Doxyfile` (warnings-as-errors) + `sphinx-build -E -W -b html docs docs/_build/html` (with `sphinx_immaterial`, `font=False` offline build).
  3. `make kg`: Rebuild and atomically publish `kg/current/docs_kg.db` + refresh Mermaid diagrams in `docs/architecture/`.
  4. `make test` / `make test-refs`: Run Catch2 CTest suite + pytest external-reference parity suite, exporting JUnit XML to `reports/ctest.junit.xml` and `reports/pytest.junit.xml`. Each run goes through `kg/provenance.py run`, which stamps the report with the source fingerprint (content hash of `include`, `src`, `apps`, `python`, `tests`, `kg`, build files), commit, dirty state, whether the sources changed during the run and whether the test executable was older than the C++ sources (S-9). (`make refs-cache` freezes external reference outputs into `refs_cache/` for GPU nodes without PySCF/SIESTA installed.)
  5. `make kg-results`: Ingest both CTest and pytest JUnit XMLs into `kg/current/docs_kg.db` so every `verified_by` edge reflects real pass/fail/skip/never-run status and recorded numerical residuals.

### 6.4 Dynamic Knowledge Graph & Resumable Memory (Agents + Humans)
Directly adopting `jsiesta`’s schema-v2 progressive Knowledge Graph (`kg/build_kg.py`, `kg/junit_ingest.py`, `kg/server_mcp.py`, `D-006`, `D-019`) adapted for C++20 + Kokkos:
- **Graph Nodes:**
  - `CodeEntity`: C++20 classes, concepts, namespaces, functions, and Kokkos kernels parsed deterministically from Doxygen XML (pinned to file SHA256 and exact line spans), plus Python tooling/test modules parsed via `ast`.
  - `TheoryNode`: Derivations and unit/gauge conventions in `docs/theory/*.md`.
  - `LegacyReferenceNode`: Links into SIESTA’s `docs.db` and `jsiesta`’s `kg/current/docs_kg.db` (`inspired_by`, `replaces_routine`).
  - `ValidationNode`: CTest & pytest suites tagged with `external_refs` vs. `self_consistent_only`, carrying JUnit pass/fail/skip status, commit SHA, platform (`cpu-openmp`, `gpu-cuda`, `gpu-hip`), and measured residuals/tolerances.
  - `DecisionAndTaskNode`: Parsed live from `MEMORY.md`, `logs/DECISIONS.md`, and `logs/WORK_LOG.md`.
- **MCP Server (`python kg/server_mcp.py`):** Read-only SQLite URI access resolving `kg/current/docs_kg.db` per request, exposing:
  - `resume_session_context`: Current phase, `verified` vs. `self_consistent_only` vs. `failing` vs. `skipped` vs. `never_run` module breakdown, undocumented public entities, active blockers, recent decisions, and next step.
  - `trace_physics_lineage`: Walks `TheoryNode` $\leftrightarrow$ `CodeEntity` $\leftrightarrow$ `LegacyReferenceNode` $\leftrightarrow$ `ValidationNode` (with recorded numerical residuals).
  - `check_staleness`: Separately reports source-hash staleness (`up_to_date`) and test-result staleness (`results_stale`, per `jsiesta` D-019). Results are stale when a report has no fingerprint, when its fingerprint differs from the live sources, or when it differs from the fingerprint the KG was built from (S-9).
  - Freshness at entry (S-9): the MCP `initialize` instructions and every `resume_session_context`, `trace_physics_lineage` and `search_kg` result carry a `freshness` block (indexed and current commit, source drift counts, result staleness reasons, changed hand-off docs, one-line `summary`, `refresh` make targets).
- **Performance Evidence Discipline:** Maintain `docs/design/known_bottlenecks.md` and `docs/design/bottleneck_assessment_plan.md`, strictly labeling every performance claim as **measured**, **read from code**, or **estimate**, with git SHA, hardware, Kokkos backend, and median-of-5 timings.

---

## 7. Phased Implementation Roadmap

### Phase 0: C++20 + Kokkos Scaffolding, Auto-Docs, Dynamic KG, & Reference Freeze
- Set up `CMakeLists.txt`, `CMakePresets.json` (`cpu-serial`, `cpu-openmp`, `gpu-cuda`, `gpu-hip`, `gpu-sycl`), and `Makefile` (`lint`, `docs`, `kg`, `test`, `test-refs`, `refs-cache`, `check`).
- Define immutable core data structs (`Structure`, `SpeciesData`, `BasisData`, `SparsePattern`, `GridBatchPlan`, `SCFConfig`, `SCFState`, `Observables`) and C++20 `concept`s + runtime interfaces in `include/siesta_kokkos/core/`.
- Stand up `Doxygen` + `Sphinx -W` (`sphinx_immaterial`), `kg/build_kg.py` (Doxygen XML + Python AST + CTest/pytest JUnit ingestion), and `kg/server_mcp.py` (`resume_session_context`, `trace_physics_lineage`, `check_staleness`).
- Freeze Phase 0 external-reference fixtures (`tests/fixtures/`): NIST atomic tables (H, C, O, Si, Co, Fe, Ge, Pb), PySCF all-electron molecular & periodic reference energies/forces/stresses, QE `rVV10` fixture, and `simple-dftd3` reference values.
- **Gate:** Zero-warning C++20/Kokkos build (Serial + OpenMP), `make check` green, MCP smoke tests green, initial `kg/current/docs_kg.db` published.

### Phase 1: Core Non-Symmetrized All-Electron Engine (Molecular & Periodic)
1. **1D Radial AE Solver & Confined NAO Generator (`species/`):** Implement non-relativistic & scalar-relativistic atomic ZORA 1D logarithmic-grid radial solver, confined SZ/DZ/DZP/TZP PAO generation, SIESTA-convention polarization (`P`), and free-atom neutral density/potential tables. *Gate: isolated-atom total energies & eigenvalues match NIST/`dftatom` ($\le 10^{-6}\text{ Ha}$); update KG.*
2. **Symmetry-Closed Neighbor List & Two-Center $S, T$ (`integrals/`):** Kokkos-parallel `int64` CSR builder + radial/spherical-harmonic two-center $S, T_{\text{nonrel}}$ and exact Cartesian derivatives. *Gate: basis-matched parity vs. PySCF & SIESTA `.ion.xml`, 4th-order FD derivative checks; update KG.*
3. **Becke/SSF Quadrature, Spatial `GridBatchPlan`, & `KokkosBatched` Grid Kernels (`grid/`):** Implement radial $\times$ Lebedev grids, SSF partition weights & analytical derivatives, spatial batching ($B \sim 64\text{--}256$, `int64_t` offsets), and `KokkosBatched`/BLAS-3 `rhoofd` & `vmat` (plus exact orbital-gradient backward modes). *Gate: $\int \rho = N_e$, adjoint identity, PySCF `numint` parity, CPU-vs-GPU Kokkos parity ($\le 10^{-13}$); update KG.*
4. **Neutral-Atom + Multipole Hartree + Periodic Ewald (`hartree/`):** Implement $\delta\rho_{I,lm}(r)$ projection, $O(N_{\text{rad}})$ 1D radial Poisson, periodic multipole Ewald summation, and exact one-centre self-energies. *Gate: exact analytic Gaussian-charge and Madelung constant checks, $\eta$-invariance ($\le 10^{-12}$), PySCF molecular/PBC $E_H$ parity; update KG.*
5. **Device-Native Kokkos XC, `Libxc`, & Dispersion (`xc/`):** Implement Kokkos device-resident LDA (PW92), PBE, and PBEsol matching `Libxc` to $\le 10^{-14}$, `Libxc` C/CUDA bridge, C-native `simple-dftd3`, and optional auxiliary-grid `rVV10`. *Gate: pointwise `Libxc` ($\le 10^{-14}$), `simple-dftd3` FD, and QE `rVV10` ($\le 10^{-10}\text{ Ry}$) parity; update KG.*
6. **Device SCF Loop & Post-SCF Variational Forces/Stress (`scf/`, `observables/`):** Implement vendor eigensolver wrappers (once-per-geometry $S(\mathbf{k})$ factor, real at $2\mathbf{k}\in\mathbb{Z}^3$), `scf_params` descriptors, Tikhonov–Pulay / Broyden / ADIIS, decoupled spin mixing, exact $N=1$ SVD, adaptive controller, mandatory post-SCF `DM_out` pass, and full analytical forces + stress (including Becke weight and multipole/Ewald derivatives). *Gate: term-by-term 4th-order FD forces/stress at fixed $(D, E)$ ($\le 10^{-9}$) and full SCF, plus PySCF all-electron parity on molecules (H2O, CO, N2) and periodic solids (Si, MgO, Co hcp) & Delta-factor EOS check; update KG + `MEMORY.md`.*

### Phase 2: 4-Step Native Symmetry Rollout (`spglib`)
1. **Step 1 — Space/Magnetic Group Engine & IBZ Reduction:** Direct C `spglib` integration (crystallographic + Shubnikov Type I–IV groups), atom/shift maps, IBZ $k$-points & weights, and irreducible-atom partition. *Gate: exact IBZ agreement with `siesta_spglib_full_impl` / `jsiesta` across cubic, hexagonal, nonsymmorphic, and magnetic cells.*
2. **Step 2 — Symmetry-Closed Sparsity & Device `P_sym` Operator:** 16-pt+ Fibonacci Wigner-$D^l$ ($l \le l_{\text{hartree}}$, orthogonality $\le 10^{-10}$), Shepperd $SU(2)$, symmetry-closed `int64` CSR, and static Kokkos `P_sym` for $D$ and $E$ (`nspin = 1, 2, 4, 8`). *Gate: $\mathcal{P}_{\text{sym}}^2 = \mathcal{P}_{\text{sym}}$, trace preservation, parity vs. `jsiesta` / `m_dm_symmetrize.F90`.*
3. **Step 3 — Irreducible-Atom Becke Grids, Multipole Unfolding, & Irreducible Two-Center Orbits:** Restrict quadrature, XC, and 1D radial Poisson to symmetry-unique atoms; unfold multipoles via $D^l(S)$ and two-center pairs via orbits. *Gate: $[H, U_S] = 0$ to machine precision, exact IBZ vs. full-BZ energy/force/stress equivalence with zero eggbox noise.*
4. **Step 4 — End-to-End Symmetry Validation:** Cross-check full-BZ vs. IBZ, rigid rotation/permutation invariance, and finite-difference energy-derivative consistency; publish updated KG + Sphinx auto-docs.

### Phase 3: Relativistic SOC, Device Meta-GGA (`r2SCAN`), Frozen-Core, & Basis Optimization
- **Non-collinear & ZORA-SOC (`nspin = 4, 8`):** Smooth local spin-frame rotation (`jsiesta` D-011) + all-electron ZORA spin–orbit coupling; validate against `scf_params` Co hcp collinear/NC/SOC consistency ($\le 0.2\text{ meV/cell}$ endpoint spread) and all-electron SOC band/moment references (e.g., Au, Bi, Pb, Co).
- **Device-Native Meta-GGA (`r2SCAN`):** Analytic `tauofd`/`vmat_tau` + Hessian batch plans on GPU with device-resident Kokkos `r2SCAN` verified pointwise against `Libxc` ($\le 10^{-14}$), plus full fixed-$(D, E)$ FD stress/force checks.
- **Frozen-Core Mode & Junquera Basis-Enthalpy Optimizer:** Core-valence orthogonalization option and C++ Nelder–Mead/Powell/DE basis-enthalpy optimizer reusing symmetry and radial tables across evaluations (`jsiesta` D-049/D-050).

### Phase 4: Multi-Backend GPU Profiling, Streaming, & Scaling Validation
- Execute Kokkos Tools transfer audit (verifying zero per-SCF host copies) and kernel timing breakdown across **NVIDIA CUDA (A100/H100)**, **AMD HIP**, and **OpenMP CPU**.
- Implement and validate double-buffered `PinnedHostSpace` $\to$ Device chunked streaming for large `GridBatchPlan`s (512–2000+ atoms, meta-GGA Hessian plans).
- Run head-to-head scaling benchmarks (8–1000+ atoms) against SIESTA, `jsiesta`, and PySCF/FHI-aims; record every result in `docs/design/known_bottlenecks.md` with strict **measured** / **read from code** / **estimate** labeling and publish final KG verification status.
