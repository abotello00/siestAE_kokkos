# Open Issues and Plan (2026-12-01, updated during D-022)

Status of every known open issue, with evidence, and the plan to address them. Keep this file current: mark an
item `done (D-0xx)` with the decision that closed it, and record measurements in `known_bottlenecks.md`.

## A. Correctness

| # | Issue | Evidence | Severity | Status |
|---|---|---|---|---|
| A1 | Au basis generation fails with ZORA (`Atomic Numerov solver failed to bracket shell`) | Au and Hg with GGA + ZORA: a DIIS step of the free-atom SCF extrapolated to a potential without a bound 5d state | High | **done (D-017)** |
| A2 | Valence p spin-orbit splittings ~25 % low | Shared scalar radial functions for p1/2 and p3/2; free-atom j-resolved ZORA matches RLDA to ~1 % | High | **done (D-018)**: Pb 6p 1.50 vs 1.49 eV |
| A3 | Hamiltonian mixing diverges for an empty spin channel | Root cause (D-019): PBE correlation's spin-scaling phi(zeta) makes the empty-channel potential singular (H atom: empty-channel level +6.2 Ha with PBE, identical in Libxc; -0.05 Ha with PBE exchange + LDA correlation); the D-016 density-mixing switch is the appropriate treatment | Medium | **done (D-019)** |
| A4 | ZORA overbinds deep core of heavy atoms | Pb 1s 11 % too deep vs ScRLDA. ACWF (D-020): the EOS error of heavy elements came from the gauge dependence of the superposition ZORA potential (W -3.6 % in V0), fixed by the own-atom-weighted potential; the remaining deep-core overbinding affects absolute energies only | Low | open (narrowed, D-025): Ag/Au V0 +0.18..0.20 % (epsilon ~0.11-0.13) is not the basis (tier4, +-25 % radius), not ZORA valence levels (ZORA vs NIST ScRLDA within 0.8 mHa for Cu-Pb with no Ag/Au-specific trend), not the reference (WIEN2k vs FLEUR epsilon 0.019 Ag, 0.010 Au), not the Hartree multipole order (l 6/8/10 identical), not the grid (Ag `really_tight` epsilon 0.132, V0 +0.203 %), and k-points only 0.02 % (spacing 0.10 -> 0.06). not the semicore basis either (D-026: `semicore_zeta` 2/3 move tier3 V0 Ag +0.201 -> +0.196/+0.194 %, Au +0.184 -> +0.181/+0.174 %). Remaining hypothesis: ZORA vs scalar-relativistic (Koelling-Harmon) total energies of the crystal, which needs a scalar-relativistic reference implementation or a ZORA all-electron EOS from another code |
| A5 | Basis errors on first-row bond lengths | DZP O-H 0.99 A (CBS 0.97), O2 1.27 A (1.22) | Medium | **done (D-025)**: tier3 bonds vs PySCF PBE (def2-QZVPP/aug-cc-pVQZ): O-H 0.9687 vs 0.9693/0.9698, O-O 1.2216 vs 1.2199/1.2195 A (DZP 0.9947/1.2777). Beyond tier3 molecules are not monotonic (tier4 0.9655/1.2141; longer radii lengthen the bonds); grid and overlap conditioning excluded (`docs/design/bonds_results.json`, accuracy page) |
| A6 | Energy-shift defaults not matched to the element class | ACWF scan of 0.02/0.05/0.136 eV for 15 crystals (D-021); epsilon non-monotonic in the shift | Medium | **done (D-021, revised D-023)**: 0.02 eV main group, 0.136 eV d block (3d/4d/5d), 0.05 eV 4f/5f (untested). Re-measured with exact on-site integrals: DZP median epsilon 0.43, 7/15 <= 0.35 |
| A7 | Frozen-core equations of state unusable | W B0 3e4 GPa, Pb -15 %, Mo no minimum with `frozen_core` (D-020); the Huzinaga shift was truncated by the sparsity pattern (negative shift energy) and, once padded, the W EOS still had no minimum: a finite penalty leaves a compression-dependent core admixture (D-025) | Medium | **done (D-026)**: penalty replaced by exact projection. The core orbitals stay in the basis, their span is kept occupied (D_c = S_cc^-1) and the valence states solve Q^H H Q x = e Q^H S Q x, Q = (I; -S_cc^-1 S_cv), so they are orthogonal to every frozen core orbital (on-site and neighbours) by construction; energy-density matrix D_c H D_c + D_c H D_v + D_v H D_c + sum f e c c^H. E_FC >= E_AE in the same basis (H2O +1.2 meV, Si +1.6 meV, W DZP +11..29 meV all-core, +2..4 meV with the PseudoDojo core); forces and stress match finite differences as all-electron. `frozen_core_electrons` per species selects the pseudopotential core (W 60: 5s5p variational). tier3 ACWF EOS with the PseudoDojo cores (`docs/design/acwf_results_tier3_frozen_core.json`, `test_acwf.py`): E_FC - E_AE >= 0 at all 77 volumes; epsilon(FC vs AE) Fe, Cu, Ag 0.000, Pb 0.001, Au, Mo 0.002, Pt 0.005, Si 0.045, W 0.074 (frozen 4f, +3.4..7.7 meV); all core shells frozen: Mo 0.062, W 0.344 (5s5p frozen) |
| A8 | Basis not systematically convergeable (blocks the pseudopotential-reference goal) | ACWF DZP with D-021 defaults: median epsilon 0.31, Al +5.0, Pt +3.4, Li +2.6 % in V0; epsilon jumps with small radius changes (Na 0.22/1.57/1.43); good pseudopotentials reach ~0.1-0.3 | **High** | **largely done (D-022)**: confined-spectrum tiers `tier1`..`tier4`. ACWF `tight`: tier3 median epsilon 0.067, 14/15 <= 0.2, V0 within 0.35 %. tier4 (2026-12-02): Li 0.233 -> 0.071, C 0.144 -> 0.061, Si 0.068 -> 0.045, Ag 0.130 -> 0.126, Au 0.107 -> 0.097. Radius at fixed tier is erratic (Li 0.233/0.006/0.184 at 4.47/5.0/5.6 A): converge with the tier, keep the default radius. Open: Ag/Au residual (V0 +0.14..0.25 % with every tier/radius: not the basis, see A4) |
| A10 | On-site integrals of heavy-atom ZORA functions wrong (variational collapse) | Fourier-Bessel R = 0 splines truncated at 25 Z: Au 1s kinetic 5520.8 vs 5701.0 Ha, overlap 0.999974; Au atom 410 Ha below the exact radial ZORA atom; tier2/tier3 Au -6/-9 %, W -14 % in V0, Pt no minimum. Radial quadrature of the on-site ZORA/SOC terms: 3.7 Ha (Au, 90 shells), Pb 6p splitting grid-dependent | **High** | **done (D-022)**: exact one-centre S, T and free-atom ZORA kinetic/SOC on-site integrals; Au atom +0.063 Ha above exact at 90 and 200 shells; tier3 epsilon Au 0.107, Pt 0.063, Pb 0.067, W 0.046. All earlier heavy-element EOS numbers (D-020/D-021 DZP, energy-shift scan) are invalidated and need re-measuring |
| A9 | `intermediate` grid not converged at reference precision | Al DZP V0 +5.0 % (`intermediate`) vs +3.8 % (`really_tight`); Si tier2 epsilon 0.46 vs 0.23 (`tight`), B1 2.3 vs 4.1 (D-022) | Medium | **done for the tier bases (2026-12-02)**: `really_tight` changes tier3 by <= 0.015 in epsilon (Li 0.233 -> 0.219, C 0.144 -> 0.129); reference runs use `tight`. DZP at `intermediate` stays a production setting |
| A11 | Near-linear dependence of large bases not removed | Cholesky of S(k) falls back to Lowdin S^-1/2, which keeps the near-null directions; relevant for tier4 and longer radii (A8); tier4 runs pending | Medium | **diagnostic done (D-025)**, fix not needed so far: runs report `overlap_rcond_min` (LAPACK estimate after Cholesky) and `overlap_lowdin_kpoints`; worst seen: tier4 C 3.7e-8, Ag 5.4e-8, Li 2.0e-7, H2O tier4 1.3e-6, all Cholesky. Pivoted Cholesky (Pedersen et al. 2024 sec. 2.1) if rcond approaches ~1e-12 |
| A12 | All-electron DZP conventions differ from SIESTA's in two places (found in F4, D-027) | (1) split norm: the AE basis compares the tail norm with 0.15, SIESTA its square root (AE second zetas are harder: Si 3s split radius 2.98 vs 3.96 Bohr); (2) polarisation: SIESTA's perturbative orbital solves (H - e)u_p = -r u (dr/di)^{-3/2} (a Numerov-form quirk), more compact than the first-order response the AE basis uses (Si 3d <r> 2.90 vs 3.50 Bohr), and lower in SIESTA energy (Si SZP -245 meV) | Low | open: test both conventions on the ACWF DZP set; tier bases (the reference) are not affected |
| A13 | SIESTA's equation of state depends on the construction of `chlocal` (found in F4, D-027) | Siesta's short-range ion-ion correction (`electrostatic.f`) samples the tabulated local charges every pi/qmax and renormalises them; a Poisson-exact charge on an extended, tapered table moved V0 by -0.09 % (Si), +0.55 % (Fe), -0.35 % (W) against Siesta's own, while accurate overlap integrals give < 0.1 %. Siesta's tier3 V0 is 0.2 % above plane waves (same PseudoDojo) for Fe and W | Medium (for SIESTA) | open: `ion_from_psml` reproduces Siesta's construction; a converged ch_overlap in Siesta (finer q grid, no renormalisation) would remove the sensitivity |

## B. Validation gaps

| # | Issue | Status |
|---|---|---|
| B1 | No ACWF/Delta all-electron equation-of-state benchmark (IMPLEMENTATION_PLAN 6.2) | **done (D-020)**: 15 crystals, `docs/user_guide/accuracy.rst`; found and fixed the missing s-shell polarisation and the ZORA gauge dependence |
| B2 | PySCF fixtures lack Fe/Co dimers and Fe/Co solids: magnetic metals have no external check | **done for the solids (D-025, D-026)**: bcc Fe and hcp Co moments against SIESTA 5.4.2 + PseudoDojo (`test_siesta_crosscode.py`): Fe tier3 2.155 vs SIESTA DZP 2.213 muB; Co DZP 1.650, tier2 1.644, tier3 1.645 (converged) vs SIESTA DZP 1.662 muB/atom. Fe2/Co2 dimers left out on purpose: their DFT ground-state multiplicity is ambiguous, so a cross-code check needs a fixed spin moment, which the engine does not have |
| B3 | No SIESTA/jsiesta cross-code tests (SIESTA 5.4.2 available locally) | **done (D-025)**: `tests/parity/test_siesta_crosscode.py` vs frozen SIESTA 5.4.2 + PseudoDojo values (`tests/fixtures/siesta_refs.json`, inputs and pseudopotential hashes stored): Si tier3 vs SIESTA DZP direct gap 2.562/2.522, Gamma->X 0.706/0.673, width 11.966/11.917 eV (within 0.05 eV). bcc Fe moment SIESTA DZP 2.213 muB vs siesta_kokkos DZP 2.119, tier2 2.1554, tier3 2.1553 (converged; not in the test: tier3 Fe too slow for the suite) |
| B4 | DFT-D3 not linked into the engine (`SIESTA_KOKKOS_HAS_DFTD3=0`) | **done (D-025)**: `xc::Dftd3BjModel` over the simple-dftd3 C API (v1.7.0; v1.2.1 does not export `dftd3_get_dispersion` with gfortran >= 16): energy, forces, stress in the SCF driver; `dispersion="d3"` / FDF `DFTD3 T`; `[dftd3]` tests vs the frozen fixture (1e-11) and SCF additivity; built into `~/wdir/opt/s-dftd3` by `scripts/snellius/install_deps.sh`; optional (tests skip without it) |
| B5 | Frozen core, basis optimiser, user interface, CUDA build are `self_consistent_only` | **partly done (D-025, D-026)**: frozen core verified against WIEN2k/FLEUR through the stored tier3 ACWF results (`test_acwf.py::test_frozen_core_tier3_equations_of_state`, external_refs) and against the all-electron energies; user interface (FDF reader, `Calculation`) exercised by the SIESTA cross-code tests (external_refs). Left: basis optimiser (no external reference exists for an optimised basis), CUDA build (D3) |
| B6 | Libxc 7.1.2 policy for the 1e-14 low-density XC test | **done (D-019)**: test suite expects Libxc 7.0.x; CMake warns for >= 7.1 |

## C. Performance (CPU)

| # | Issue | Evidence | Status |
|---|---|---|---|
| C1 | Multipole Hartree without symmetry (user priority: move it to the GPU) | Si-64 no-sym 685 s vs SIESTA 29 s (23x); Hartree 76 of 96 s on 20 cores | **largely done (D-028)**: device point loops for the SCF and the forces; Si-64 SCF Hartree 75.4 s (18 host cores) -> 9.9 s (H100), Hartree-force points 23.6 -> 0.93 s; the harmonic-normalisation fix also made the host loop 3.6x faster. SSF weight forces 24 -> 3.1 s by contraction (D-029); Ewald eta retuned (D-030: H100 Hartree 9.9 -> 6.4 s, host 75.8 -> 42.2 s). Left: on many cores the host point sum stops scaling (Si-216 genoa ~128 s from 48 to 192 cores, D-030) |
| C2 | Two-centre integrals scale poorly | Si-64 3.5 s (1 thread) -> 1.6 s (20) | **done (D-025)**: neighbour pattern in parallel and pruned per atom pair; Si-216 two-centre 10.1 -> 0.59 s (48 genoa threads) |
| C3 | Free-atom ZORA stage serial, grows with cell | 2.4 s Si-216 | **done (D-025)**: neutral-atom pair energy in parallel; Si-216 free-atom ZORA 6.5 -> 0.33 s |
| C4 | Dense eigensolver beyond ~2000 orbitals | 4.2 s Si-216 | open (re-measured D-025: Si-216 eigensolve 3.1 s on 48 uncontended genoa threads, scales 8 -> 48; the 38 s of an earlier profile was a shared node). Not a bottleneck at reference cell sizes. D-030: with all 192 genoa threads `?syevd` was 7x slower than with 24 (AE Si-216, n = 3888); threads capped at min(dim/128, 48); 143 s at 192 cores remains (both sockets) |
| C5 | Symmetry setup for large supercells | 3.7 s Si-216 | **done (D-025)**: space-group operations validated in parallel; Si-216 symmetry 4.9 -> 1.7 s (projection engine 1.1 s of serial sorts left) |
| C6 | No MPI (single node only) | - | open |
| C7 | Large bases with long radii: grid potential matrix scales as points x (active orbitals)^2; memory | tier3 ACWF EOS on 48 genoa cores: 2-158 min, peak memory 4-36 GB (Fe 36, Mo 34, Cu 30); tier2 1-17 GB; tier3 d metals do not fit a 16 GB laptop (D-022, known_bottlenecks) | **partly done (D-024)**: per-batch edge lists replaced by shared per-atom-pair tables, bitwise identical: Si tier2 peak 2.77 -> 1.56 GB, Fe tier3 38.0 -> 15.9 GB (same input, 48 cores). Remaining: tier4 C 42 GB (partly old binary), work matrices and the orbital cache (D-030: now a quarter of the usable memory by default, `SK.GridCacheMB`; potential matrix by deterministic wave assembly, scratch max(512 MB, 24 MB per thread)) |

## D. GPU

| # | Issue | Status |
|---|---|---|
| D1 | Only XC kernels on the device (grid, Hartree, two-centre, eigensolver, mixer on host) | **partly done (D-028)**: multipole Hartree point loops (SCF and forces) on the device (`hartree_backend`); grid density and potential matrix on the device with cached orbitals, nspin 1/2, LDA/GGA (D-029, `grid_backend`): H100 Si-64 density 2.4 -> 0.32 s, vmat 4.2 -> 2.4 s, wall 25.0 s (61 s at D-028). Next: Becke grid build (2.8 s), SSF weight forces (3.1 s host), Hartree forces |
| D2 | XC results synced to host each iteration; 3 `[phase4]` zero-copy tests fail on CUDA | open |
| D3 | No A100/H100 numbers (Snellius); HIP/SYCL untested on hardware | **partly done (D-028)**: CUDA builds for A100 (`AMPERE80`) and H100 (`HOPPER90`) via `scripts/snellius/configure_gpu.sh`, `[hartree]` tests pass on both, Hartree timings recorded; HIP/SYCL untested |

### GPU Hartree: lessons from FHI-aims (C1, D1)

Source: Wu et al., *Front. Chem.* **11**, 1156891 (2023), OpenCL port of the all-electron FHI-aims grid
stages (Becke grids, NAOs, multipole Hartree: the same scheme as siesta_kokkos). Their `sum_up` (sum of every
atom's multipole/spline potential at every grid point) is our `dvh_mol` / `dvh_pbc` point loop over
`accum_atom_dv_flat` in `src/hartree/multipole_hartree.cpp`; it was 75-84 % of their run time.

- **Measured there:** `sum_up` 14-100x on one GPU vs CPU cores, CPU parity ~1e-11 (L2 of the response
  vector). Of the gain, data placement gave 56 %, control flow 18 %, finer parallelism 11 %. Grid density and
  Hamiltonian matrix only 1.7-3x, so the end-to-end gain was 4-5x: after Hartree they became the limit.
- **Point-per-thread:** drop batches for the Hartree evaluation only (keep them for the GEMM grid kernels);
  map one or a few grid points to a thread. Fuse loops so per-thread scratch is O(n_lm) (solid harmonics,
  Ewald phase factors), not O(n_lm^2).
- **Data placement:** per-atom radial spline tables and multipole moments `q_lm` are read by every thread:
  keep them in team scratch / read-only (`RandomAccess`) memory; tile when they exceed it.
- **Uniform control flow:** decide the near-field (spline, r < `r_active`) vs far-field (multipole) case and
  the periodic image cases before the kernel, e.g. per-batch near/far atom lists sorted by case (also the C1
  CPU lever), so a warp follows one path.
- **Not covered there:** the symmetry adjoint accumulation (`FlatSplineAdjoint`, now per-chunk copies) needs a
  team-level reduction on the device; the Ewald reciprocal sum (`chunk_wtot`) likewise.
- **Plan after Hartree:** grid density and potential matrix (D1/D2). Ours are batched GEMMs with the D-024
  edge tables, a better fit for the device than FHI-aims' kernels, but expect them to dominate next.
- **Acceptance:** CPU/GPU parity at <= 1e-12 Ha on the existing `[phase4]` streaming cases and the ACWF Si
  and Au points; timings on Snellius A100/H100 (D3).

## E. Infrastructure and usability

| # | Issue | Status |
|---|---|---|
| E1 | No git remote: documentation site not published, no site/repo links | open |
| E2 | CI runs lint and docs only; physics tests local | open |
| E3 | CMake presets assume macOS/Homebrew | **done (D-025)**: `linux-openmp` preset (compiler OpenMP, libraries via CMAKE_PREFIX_PATH; same `build/cpu-openmp`), `cpu-openmp` restricted to macOS; `make build-openmp` picks by `uname`; configures on Snellius |
| E4 | Optimised basis radii cannot be reused (no radius input, no `PAO.Basis`) | **done (D-025)**: `SCFRunOptions::valence_rcuts_bohr` per species (case.json `valence_rcuts_bohr`), Python `Settings(valence_radii_ang=...)`, FDF `%block SK.ValenceRadii`; `optimize_basis` returns `optimal_radii_ang` per species |
| E5 | No restart files, ghost atoms, LDA+U, hybrids, external fields | open (hybrids dropped, F2) |
| E6 | Engine `case.json` default Gamma-centred vs Python layer shifted (documented) | **closed, by design (D-025)**: case.json is the engine's internal format; the user interfaces (Python, FDF) apply the SIESTA-style shifted default and document it |
| E7 | Hundreds of advisory clang-tidy warnings | **triaged (D-026)**: 700 warnings over `src`/`apps`, none a correctness finding. 303 are `bugprone-misplaced-widening-cast` / `implicit-widening-of-multiplication-result`, all bounded index products such as `static_cast<std::size_t>(3 * a + b)` or `i + j * n` of dense matrices (int overflow would need n > 46340, i.e. a 17 GB dense matrix); 15 `signed-bitwise` on non-negative values; 316 style suggestions (`use-designated-initializers` 145, `use-auto` 139, `use-ranges` 46, `use-std-numbers` 31, ...). Fixed `performance-move-const-arg` (driver) and `performance-unnecessary-value-param` / `modernize-pass-by-value` (basis generator options moved); `performance-use-std-move` on `result.grid` kept as a copy (the grid evaluation context still refers to it). Left open: decide whether to adopt the style checks project-wide or drop them from `.clang-tidy` |
| E8 | KG marks results stale after every commit (results tied to the pre-commit HEAD) | **done (D-025)**: results are stale only when a result-relevant file's content changes (`code_fingerprint` stored in the KG metadata), not on commit or checkout |
| E9 | gemini2 gpu16 host CPUs ~4x throttled (report to the admins; external) | open |
| E10 | Doxygen 1.18.0 (Homebrew, laptop) segfaults after parsing the headers, also on the committed tree (64a1699): `make check` cannot run its Doxygen step here (found 2026-12-02) | **narrowed (D-026)**: a Doxygen bug, not the sources. Bisected: 1.18.0 crashes only when `grid_kernels.cpp`, `multipole_hartree.cpp`, `neighbor_list.cpp` and `two_center.cpp` are parsed together (leaving out any one of them stops the crash); Doxygen 1.14.0 (Snellius module `Doxygen/1.14.0-GCCcore-14.2.0`) processes the whole tree with `WARN_AS_ERROR` and exits 0, so the documentation is complete. `make docs DOXYGEN=<1.14 binary>` overrides the binary. Left: a 1.14 binary on the laptop (no conda/brew formula for it) or an upstream fix; CI pins 1.18.0 (untested on Linux, no remote, E1) |

## F. New capabilities (from the methods literature, 2026-12-01)

Read from `~/Documents/Research/Algo_devel/methods/`; the other papers there (SCF theory, Riemannian and
trust-region minimisers, elliptic preconditioner, CheFSI, ADMM, THC, finite-difference exchange, embedding,
NEGF, electron-phonon) do not fit an all-electron, small-cell reference code.

| # | Capability | Basis in the literature | Payoff | Status |
|---|---|---|---|---|
| F1 | Bases fitted to all-electron reference states by spillage | Lin et al., WIREs Comput. Mol. Sci. 14, e1687 (2024), sec. 2.1: radial functions as spherical-Bessel sums inside r_c, coefficients minimising the spillage of reference states, with the gradient term of Lin-Ren-He (their DZP matches a plain-spillage QZTP) | Compact bases with near-tier3 accuracy (cheaper reference runs); fitting SIESTA valence bases to all-electron states, a step toward generating `.ion.nc` files. References: tier3/tier4 dimers or crystals; overlaps from the two-centre code. Different from `basis_opt` (Junquera enthalpy over radii only) | open (after A8 tier4) |
| F2 | Hybrid functionals (PBE0, HSE06) | Lin et al. 2024 sec. 3.2 (localised RI, as in FHI-aims and ABACUS); Pedersen et al. 2024 sec. 3 (Cholesky auxiliary bases) | - | **dropped (user, 2026-12-01)**: not part of the reference goal; kept here so it is not re-proposed |
| F3 | Export of the ab initio tight-binding Hamiltonian H(R), S(R) | Lin et al. 2024 sec. 3.5 | Band unfolding, Berry curvature, optical response by post-processing; off the reference goal | **done (D-025)**: `Calculation.run(tight_binding=...)` writes H(T), S(T) with orbital/geometry metadata; `load_tight_binding`, `TightBinding.bloch/eigenvalues`; bands reproduce the engine's to 1e-7 eV |
| F4 | SIESTA `.ion.nc` species files from the all-electron reference (user goal, 2026-12-02) | SIESTA 5.4.2 `Fe.ion.nc` (PseudoDojo, DZP): PAO tables `orb(norbs, 500)` with `cutoff`, `delta`, n/l/zeta/polarisation/population per orbital; KB projectors `proj`, `pjnl_ekb`; `vna` (neutral-atom potential of the PAO valence density); `chlocal`, `reduced_vlocal`; NLCC `core`; `Self_energy`, `Valence_charge` | Hand SIESTA a basis tuned against the all-electron frozen-core reference | **partly done (D-027)**, route (b): `siesta_kokkos.ion.make_ion_nc(template, output, radii)` keeps a SIESTA-written file's pseudopotential tables and replaces the PAOs and V_na by the pseudo-atom solved with the file's own KB projectors (the solid's Hamiltonian), confined with the all-electron recipe at radii from `optimize_basis` against the frozen-core reference (`radii_from_optimize_basis`). Engine `--pseudo-atom` (`species::generate_pseudo_basis`). Validated in SIESTA 5.4.2: with SIESTA's conventions the regenerated Si/Fe DZP give E_tot +10.7 / -83 meV and the Fe moment 2.2143 vs 2.2130 muB of SIESTA's own; SZ +35 meV (Si), -2.17 eV (Fe, KB 4s). Si SIESTA EOS against the frozen-core tier3 EOS: export with optimised radii epsilon 0.303 vs SIESTA default DZP 0.371 (V0 -0.48 vs +0.60 %); DZP remains basis-limited. TZP and tiers exported (`nzeta`, `tier=k`): Si SIESTA EOS with the tier3 export epsilon 0.017 against both the frozen-core tier3 and WIEN2k/FLEUR (V0 -0.009 %), tier2 0.18, TZP 0.39 (SIESTA's own TZP 0.47). Fe/W/Pb tier3 exports (l <= 3, `lmax=3`, for the spglib SIESTA branch's DM symmetrisation) against the frozen-core tier3 EOS: Fe 0.021, W 0.009, Pb 0.171 (pseudopotential-limited: tier4 0.192; PseudoDojo 0.4 FR because the local 0.5 Pb PSML has shifted projectors), vs SIESTA DZP 1.346 / 0.319 / 0.530 (`siesta_ion_export_metals_eos.json`). PSML input without a template done (`ion_from_psml`, Siesta's tables exactly; PSML-built tier3 files reproduce the template-route EOS). Left: g functions once SIESTA's DM symmetrisation supports l = 4; fully relativistic (lj) projectors for SIESTA spin-orbit runs; double polarisation; spillage-based compact bases (F1) |

## R. Independent review (2026-12-10, `../skk_eval/report/report.tex`)

49 findings (P physics, A numerical accuracy, U usability, E efficiency), prefixed `R-` here and in code
comments so they do not clash with the IDs above. "Verified" is our own reading of the code and, where noted, a
measurement; the review's severity is not repeated where we disagree with it. Phase 1 fixes are on branch
`Bug_fixing`, one commit per item.

| # | Finding (review) | Verification | Status |
|---|---|---|---|
| R-P1 | Time-reversal k-folding with symmetry off and for spinors | **Confirmed, silently wrong**: spinor meshes were folded k/-k without the Kramers partner (GaAs SOC 3x3x3: max abs DM error 0.58 from the full mesh); symmetry-off P1 also folded | **done**: spinor DM/EDM add the partner J G* J^T when folded; no folding for spinors without symmetry; folding kept for collinear magnets (exact); no spin seed for folded (grey-group) spinor meshes. Test: folded = full mesh to 1e-10 |
| R-P2 | Moment symmetrization uses C_S instead of C_S^T | **Confirmed** (op S maps I to atom_map[S, I]); affects the reported moments only, for 3-, 4-, 6-fold axes permuting atoms | **done**: `symmetry::symmetrize_atomic_moments`, C3 triangle test |
| R-P3 | No force/stress derivative of the D-022 on-site ZORA grid term | **Confirmed** missing; measured negligible: the grid values replaced by the exact on-site integrals depend on geometry only through their quadrature error. Full-SCF FD minus analytic (SZ, light grid): Au2 force 1.9e-6 Ha/Bohr with ZORA vs 1.7e-6 non-relativistic; fcc Au pressure 1.9e-7 vs 2.1e-7 Ha/Bohr^3, so the missing term is below 2e-7 Ha/Bohr | **done** (measured, not implemented): Au2 scalar-ZORA full-SCF FD test, 1e-5 Ha/Bohr |
| R-P4 | Mixed PBC (slabs, wires) accepted with a 3D Ewald sum | **Confirmed** | **done**: rejected in `Structure::validate()` and Python `Structure` |
| R-P5 | Pd and lanthanide shell configurations | **Confirmed**: Pd (no 5s occupied) had 3d/4s/4p valence, no 5s and no polarization; Ce-Lu 4f core; docs claimed actinides (Z <= 86) | **done**: outermost n from the period (Pd: 4d + empty 5s, 5p polarization); Ce-Lu 4f valence; actinide claims removed. NIST free-atom tests unchanged |
| R-P6 | r2SCAN empty-channel guard bypass (+ PBE correlation singularity) | **Confirmed**: the 1e-15 floor doubled to 2e-15 passed the guard (v_tau 3.1e3, v_sigma -3.9e17 in the empty channel). The PBE part is the known D-019 behaviour (A3) | **done**: guard before the spin scaling; test against Libxc |
| R-P7 | Non-collinear GGA/meta-GGA without transverse terms | **Confirmed, large**: the potential held the local spin axis fixed and missed the field B_k = sum_d a_d d_d u_k + b (tau_m,k - u_k tau_m) / m of the rotating axis (a_d, b: derivatives of e_xc by the projected gradient and tau). Canted Cr3 triangle (120 degree moments, SZ, light): force minus FD 7.2e-4 Ha/Bohr (4 %) with PBE, 9.7e-4 with r2SCAN; the SCF stalled at h 5e-6 and its energy was 2.5e-5 Ha above the minimum. The paramagnetic current in tau (current DFT) is not included | **done**: `grid::noncollinear_transverse_xc_field` in the SCF and force potentials; Cr3: 9.9e-7 (PBE), 3.6e-7 (r2SCAN) Ha/Bohr, 35 instead of 46-120 iterations. Test: Cr3 full-SCF FD, 1e-5 |
| R-P8 | `spectrum_tier` discards ZORA-SOC p1/2 functions; non-relativistic polarization | **Confirmed, large**: Pb atom tier 2 split 6p by 1.15 eV (fully relativistic 1.49, DZP 1.39) | **done**: the j = 1/2 functions of the occupied valence p shells are added to the spectrum tiers too (Pb tier 2: 1.54 eV, energy 6 Ha lower through the 2p1/2 core). The perturbative polarization function stays non-relativistic (a basis function, variational) |
| R-P9 | Charged cells: no jellium alignment, no dipole/slab corrections | Overstated: the average-potential convention cancels in total energies; dipole corrections moot with R-P4 | open (low) |
| R-P10 | Unscaled ZORA as the cause of the Ag/Au +0.2 % V0 plateau | Hypothesis, consistent with A4 above | open (A4) |
| R-P11 | Harris non-stationary, rVV10 unwired, Libxc hybrids, missing physics | **Confirmed** for Libxc: hybrids ran without exact exchange, Laplacian meta-GGAs got a null Laplacian; Harris is report-only | **partly done**: Libxc hybrids, Laplacian meta-GGAs and VV10 functionals rejected; rest open |
| R-P12 | `.ion.nc`/PSML export and pseudo-atom bugs | not verified | open |
| R-P13 | Atomic virial, frozen-core high-pressure fragility, evaluator gaps | not verified | open |
| R-A1 | Rayleigh cancellation in off-site L = 6-8 two-centre integrals | **Overstated**: against direct Bessel quadrature at every R (Al, Au tier 3, all pairs) the largest error of S_L R^L and T_L R^L is 7e-13 (L = 2), 3e-11 (4), 6e-10 (6), 5e-9 (8) relative, just past r_direct (1.3 Bohr for L = 8) and falling steeply with R. The FD test did cover only s and p pairs | **done**: FD test over all orbital pairs (d polarization, L <= 4); switch unchanged |
| R-A2 | R(r)/r^l clamped at r <= 1e-3 Bohr | **Confirmed, large for heavy atoms**: Pb atom 43 mHa too high (scalar ZORA), 85 mHa with spin-orbit (6p splitting 1.394 -> 1.409 eV); Si 2.6e-7 Ha | **done**: clamp at 1e-6 Bohr (energies converged to 1e-6 Ha from 1e-5 down, no noise) |
| R-A3 | Cutoff taper onset 0.80 inside soft-confinement onset 0.90 | **Confirmed, large**: onset 0.95 instead of 0.80 (DZP, light): energy Si -2.8, Al -0.8, Cu -24.8 mHa/cell; pressure at fixed a Si -0.6, Al -3.2, Cu -9.3 GPa; all from the valence functions (Cu core taper 0.95 alone: 1e-6 Ha, 0.03 GPa) | open: `BasisGenOptions::taper_onset_ratio` (case.json `taper_onset`, default 0.80 unchanged); a new default needs the D-021 energy shifts refitted against ACWF |
| R-A4 | Upward recurrence in `gaussian_multipole_gamma` | Overstated: 1e-12 to 1e-10 in our parameter range | open (low) |
| R-A5 | High-l radial Poisson stencil noise | Unproven | open (low) |
| R-A6 | Density-matrix mixing: zero residual in the Pulay history; ADIIS flaws; mixer details | **Confirmed**: iteration 0 pushed with D_in = D_out; ADIIS took the residuals H_out - H_in as Fock matrices and lacked the spinor trace weights; decoupled spin weight 1.6 w unbounded; descriptors used total Z for k_F and 15 Pauling values. Measured, no change needed: ADIIS still returns the newest iterate alone on our monotone SCFs (all <D_i - D_n, F_n> > 0, energies falling), i.e. damped linear mixing until the residual is below 0.1 (Pb2 SOC 29 vs Pulay 9 iterations, before and after); quarantining the history when annealing ends gave Al 8 -> 8, Cu 15 -> 16, Fe 14 -> 14 iterations, not applied. Kerker preconditioning is a new feature, not a defect | **done**: iteration 0 skipped (H2O 16 -> 11, H 14 -> 10, Si2 17 -> 13 iterations); ADIIS uses H_out and the driver's trace weights; spin weight capped at 1; full Pauling table Z <= 86 and valence electrons (core orbitals of the basis) in the recommender |
| R-A7 | `spherical_bessel_jl` cancellation, Miller overflow | Negligible at our arguments | open (low) |
| R-A8 | Grid quadrature, radial solver, basis optimizer, pseudo-atom precision | not verified | open |
| R-A9 | No canonical orthogonalization; Fermi bisection not centred for insulators | not verified (see A11 above) | open |
| R-A10 | Splines, stretched-k aliasing, on-site kL = 4, symmetry tolerance | not verified | open |
| R-A11 | No NaN/Inf validation, constant drifts, BM fit maxima | not verified | open |
| R-A12 | Verification blind spots | **Confirmed**: `--require-refs` was never read; two parity tests transposed the cell (`rows.T.reshape(-1)`, harmless only for the symmetric FCC cells); parity tests hard-coded `build/cpu-openmp`; the SCF transfer audit asserted zero copies, vacuous on host builds | **fixed** (Phase 4): `--require-refs` turns skips into failures; cells passed as rows back to back; parity tests use `find_engine()` (`$SIESTA_KOKKOS_RUN`, GPU build first); the audit requires zero copies on host builds and a bounded count on device builds (H100: 5 SCF runs within the bound; a cached-vs-streamed check that compares the device and host paths differs by 9.1e-13 Ha and now allows 1e-11 on device builds). Missing external tests (periodic stress, SOC splittings, heavy `.ion.nc`) left open |
| R-U1 | Clean pip install: scipy missing, `np.trapezoid` needs numpy 2 | **Confirmed** | **done**: scipy dependency, `np.trapz` fallback |
| R-U2 | `band_edges()` crash without LUMO; `is_insulator()` true for Gamma-only metals | **Confirmed** (fcc Al at Gamma: 12 of 13 electrons below E_F, reported insulating) | **done**: electron-count check (frozen core added back); missing edge is nan |
| R-U3 | `find_engine()` prefers the CPU build; silent device fallback | **Confirmed**: the device orbital copy was built for meta-GGA and nspin 4/8 runs, whose grid work stays on the host | **fixed** (Phase 4): `find_engine()` takes a CUDA/HIP build first when an NVIDIA/AMD device node exists; the device grid copy is built only for nspin 1/2 without meta-GGA; an explicit `grid_backend device` that cannot run on the device warns; profile key `grid_on_device` |
| R-U4 | Presets (Apple Silicon, Linux OpenBLAS), `.clang-tidy`, no C++ CI | **Confirmed**: CI built no C++ | **fixed** (Phase 4): Homebrew libomp found under `/opt/homebrew` or `/usr/local`; OpenBLAS searched in system and conda paths too (Ubuntu `libopenblas-dev` layout), LAPACK checked at configure time and required (FATAL_ERROR), else any `find_package(LAPACK)` (`BLA_VENDOR` for MKL, Accelerate), CBLAS header chosen per vendor; `_deps` kept shared on purpose (presets, `configure_gpu.sh`) but overridable (`SIESTA_KOKKOS_DEPS_DIR`); `HeaderFilterRegex` independent of the checkout name; Makefile paths for both Homebrew prefixes; CI job `cpp`: Ubuntu 24.04, OpenBLAS, spglib, FFTW, Libxc 7.0.0 (cached), full Catch2 suite and the Python interface tests (18.9 min for the suite on 4 threads on gemini2) |
| R-U5 | Basis-opt pressure default 58.8 GPa, `case_json` round trip, ZORA-SOC case check | **Confirmed**: C++ default 0.002 Ha/Bohr^3; Python relativity check case-sensitive; nspin 8 accepted without ZoraSoc; `case_json` did not read or write `mixing_mode`, `mixer_kind`, `spin_mixing_mode` (the app read the first two, ignoring an unknown `mixing_mode`); unknown config keys silently ignored | **done**: 0.2 GPa default, case-insensitive check, nspin 8 requires ZoraSoc; the mixing keys round-trip through `case_json` and unknown values are errors; unknown config keys are listed in a warning on stderr |
| R-U6 | Hexagonal even-mesh k-shift; FDF parser pitfalls | **Confirmed** | **fixed** (Phase 4): automatic shift stays 0 in a hexagonal plane; FDF: off-diagonal `kgrid.MonkhorstPack` rejected, species labels kept distinct (`Fe-up` -> `Fe_up`), `Angstrom`/`LatticeConstant` coordinate formats, `%include`, first value wins for repeated keywords (warned, `--check` exit 3), per-segment `BandLines` counts, `DM.InitSpin` index checked and `+`/`-` = Hund moment of the free atom, short lines raise `ValueError` |
| R-U7 | Stale docs (performance SZ/DZP, DZP epsilon) | **Confirmed** | **done** |
| R-U8 | No ASE/pymatgen/Wannier90/sisl interfaces | Feature request | open |
| R-U9 | No DM restart, live progress, `.FA`/`.EIG` output | Feature request; not verified | open |
| R-U10 | `concepts.hpp` interfaces, global state | not verified | open |
| R-U11 | CLI ergonomics, `TwoCenterEngine` mapping | not verified | open |
| R-U12 | FDF/Settings parity, D3 options, examples | not verified | open |
| R-E1 | Genoa Hartree scaling wall | **Confirmed**: `point_chunk_count` capped at ~45 chunks for Si-216 (512 MiB / adjoint bytes), matching the 48-core plateau (C1). Force loops were capped at 32 point chunks and 64 G chunks | **fixed** (Phase 3): at most 256 point chunks set by the grid, run in waves of max(512 MiB, 32 MiB per thread) and reduced in chunk order (bitwise independent of threads and wave size); force G chunks 256. gemini2 20 cores: Si-64 Hartree force points 13.2 -> 11.7 s, SCF unchanged. Fusing the reciprocal force sums beyond 4 MiB per chunk made the point loop memory bound (Si-64 ~19 s vs 12 s); threshold kept. Snellius genoa, Si-216 DZP no symmetry, 3 iterations + forces: total 98.8 -> 66.7 s on 192 threads (98.1 -> 79.3 s on 48), Hartree force points 22.7 -> 8.9 s, SCF Hartree points 11.2 -> 7.9 s; the old code gained nothing from 48 to 192 threads |
| R-E2 | Fragmented GPU offload, transfers per iteration | The 11 `DualView`s are real but only synced once at setup; the per-iteration static Hartree upload is ~6 MB for Si-64 (~0.5 ms over PCIe against ~2 s per H100 iteration) | open, low (D2): a device-resident pipeline is not worth it for current sizes |
| R-E3 | `VmatFunctor` shared-memory bank conflicts (stride 32) | **Confirmed** | **fixed** (Phase 3): operand tiles padded to stride 33; device-grid tests pass on the CPU build and on an H100. H100, Si-64 SZ device grid, 12 iterations: potential matrix 1.33 -> 0.255 s (5.2x), total 12.8 -> 11.6 s |
| R-E4 | Grid batching, no angular pruning | **Refuted** for the batching: bisecting each atom's points into compact batches grew the batch orbital cache by 64 % (Si-8 light) and 20 % (tight) and doubled the potential-matrix time; ordering each shell spatially was also worse (tight 3.28 -> 3.81 GB). The radial-shell order stays. Angular pruning changes the grids (accuracy) | batching: no change; pruning: open (needs an accuracy check) |
| R-E5 | O(N^2) Hartree scans, `g_cut`, GPU stress atomics | not verified | open |
| R-E6 | Duplicate KS/Hartree evaluations | **Confirmed**: the post-SCF evaluation rebuilt the last iteration's H[D_out]; spin-orbit forces ran `evaluate_with_forces` twice | **fixed** (Phase 3): last H[D_out] reused (Si-64 -3.3 s of 65 s, Pb SOC -1.9 s); `add_free_field_forces` adds the tau-dependent term after the orbital pass (Pb SOC force Hartree 0.44 -> 0.18 s). DM-mixing double builds and the uncached `TwoCenterEngine` (0.5 s for Si-64) left |
| R-E7 | Serial k-points, small-dim threading, LAPACK | **Confirmed**: (spin, k) solves serial, one thread below dim 256 | **fixed** for dim < 256 (Phase 3): solves run in parallel (Si-8 6x6x6 DZP eigensolve 14.5 -> 5.4 s, total 24.0 -> 14.6 s; Pb SOC 7.0 -> 3.0 s on 20 cores). Large dims keep threaded LAPACK; Lowdin loops not converted (rare path) |
| R-E8 | -O2 presets vs SIESTA -O3 -march=native; NUMA first touch | Presets confirmed (RelWithDebInfo); the Snellius benchmarks were Release `-march=znver4/znver2` | presets: **fixed** (CPU presets Release, -O3; `-march` left to the user, as in the Snellius scripts). NUMA first touch: open, needs a 2-socket measurement |
| R-E9 | Pinned streaming, host RAM on GPU | not verified | open |
| R-E10 | Wigner-D QR, symmetry ELL padding | not verified | open |
| R-E11 | `pseudo_atom` dense eigensolver, repeated atoms in `basis_opt` | not verified | open |
| R-E12 | Subprocess start-up, JSON tight binding, Python loops | not verified | open |

**Review plan.** Phase 1 (done, branch `Bug_fixing`): R-P1, R-P2, R-P4, R-P5, R-P6, R-P11 (Libxc part), R-A6,
R-U1, R-U2, R-U5, R-U7. Phase 2 (done, same branch): R-P3, R-P7, R-P8, R-A1, R-A2
measured and fixed or tested; R-A3 measured, option added, default pending an ACWF refit. Phase 3 (done, same branch): R-E1, R-E3, R-E6, R-E7 fixed (A/B on gemini2 `short`, 20 cores: Si-64 66.6 -> 62.2 s, Si-8 k-mesh 25.3 -> 15.9 s, Pb SOC 53.4 -> 47.2 s, identical energies), R-E4 batching refuted, R-E2 measured as low value; Snellius: Si-216 on 192 genoa threads 98.8 -> 66.7 s, H100 potential matrix 5.2x faster.
Phase 4 (done, same branch): R-U3, R-U4, R-U6, R-A12 fixed, R-E8 presets; NUMA first touch and the missing external parity tests left open.

## Plan

**Phase 1 - correctness (1-2 sessions)**
1. A1: reproduce in the radial solver for Au ZORA; find the confined shell whose bracket fails; make the
   bracketing adaptive. Done: Au SZ-TZP builds with ZORA; regression test over all Z <= 86 (ZORA and
   non-relativistic, SZ).
2. A2: test the hypothesis that shared radial functions for j = l +/- 1/2 cause the deficit (j-dependent
   functions from a two-component atom). Done: Pb 6p and Xe 5p within 5 % of NIST RLDA, fixture-based test.
3. A3: find whether the divergence comes from the empty-channel GGA potential or the Pulay extrapolation.
   Done: H, Li, triplet H2 converge with Hamiltonian mixing; the fallback remains only as a safety net.
4. B6: decide (recommendation: pin Libxc 7.0 for the test suite, document 7.1).

**Phase 2 - validation (2-3 sessions)**
5. B1: ACWF/Delta equation-of-state parity for 10-15 elemental crystals (light to heavy): frozen reference
   (V0, B0, B1), parity test, Delta values. Informs A5, A6.
6. B2: PySCF Fe/Co dimers and bcc Fe (spin) in the fixtures.
7. B4: link simple-dftd3, validate against `tests/fixtures/dftd3_refs.json`.
8. B3: SIESTA cross-code tests for relative quantities (moments, energy differences, gap trends).
9. A4: decide on scaled ZORA with the heavy-element ACWF data.

**Phase 3 - CPU performance (2-3 sessions)**
10. C1 first: profile the Hartree terms (real-space multipoles, reciprocal sum, adjoint); levers: per-batch
    atom lists, cheaper per-point evaluation, adaptive multipole order per radial shell, Ewald split tuning.
    Target: Si-64 no-sym within 3x of SIESTA.
11. C2, C3, C5: two-centre threading, free-atom stage, symmetry setup.
12. C4/C6: design decision - threaded LAPACK + k-parallelism vs MPI/ELPA.

**Phase 4 - GPU (Snellius, 2-4 sessions)**
13. D1/D2: Hartree point loops first (FHI-aims lessons above: point-per-thread, shared spline tables, uniform
    near/far control flow), then device grid density + potential matrix; keep XC on the device.
14. D3: A100/H100 benchmarks; update the cost table; HIP/SYCL if hardware is available.

**Phase 5 - infrastructure (in parallel)**
15. E1 remote + Pages. 16. E2/E3 Linux presets and a CI job building the engine (conda) with a fast test
subset. 17. E4 radius input in engine and Python. 18. E5-E8 opportunistically. 19. E9 is for the user.

**Order (user, 2026-11-29: goal is an all-electron reference for checking SIESTA pseudopotentials):** Phase 1 and ACWF done -> A8 convergeable basis (tier3 done 2026-12-01, D-022; tier4 converges Li/C; Ag/Au residual -> A4 check) -> Hartree solver on the GPU (C1 + D1) -> F1 spillage-fitted bases -> A7 and the rest (F2 hybrids dropped).
