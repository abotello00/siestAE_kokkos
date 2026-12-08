# siesta_kokkos

An **all-electron** implementation of the SIESTA method in C++20 + Kokkos: total energies, atomic forces, the stress
tensor, band structures and magnetic moments of molecules and solids with confined numerical atomic orbitals -
core electrons included, **no pseudopotentials** - with scalar-relativistic and spin-orbit ZORA, atom-centred
integration grids and multipole electrostatics. Portable across CPUs (OpenMP) and NVIDIA, AMD and Intel GPUs
(CUDA, HIP, SYCL). It follows the philosophy and verification discipline of
[`jsiesta`](https://github.com/abotello00/jsiesta): every physics term is tied to a test against an external
reference.

## Use it like SIESTA, or from Python

```bash
make build-openmp                      # the engine: build/cpu-openmp/siesta_kokkos_run
python -m pip install -e ".[plot]"     # the Python package and the `siesta-kokkos` command

cd examples/si_bulk
siesta-kokkos si.fdf > si.out          # a SIESTA-style .fdf input; species need only their atomic number
```

The run prints a SIESTA-style report (basis with its core and valence shells, SCF table, energies, band gap, forces,
stress, Mulliken populations) and writes `si.json`, `si.FA`, `si.EIG`, `si.XV` and `si.bands`. Input keywords that
are not used are listed in a warning, never dropped silently (`siesta-kokkos si.fdf --check`). The same from Python:

```python
import siesta_kokkos as sk

calc = sk.Calculation(sk.bulk("diamond", 5.43, symbols=["Si"]),
                      sk.Settings(basis="DZP", kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5)))
res = calc.run(bands=sk.BandPath.from_labels("fcc", "L-G-X-W-K-G"))
print(res.energy_ev, res.pressure_gpa, res.band_gap())
res.bands.plot()
```

| | |
|---|---|
| [Getting started](docs/getting_started/index.rst) | Installation (macOS, Linux, GPU builds) and a first calculation |
| [User guide](docs/user_guide/index.rst) | The command, supported FDF keywords, Python interface, basis sets and relativity, performance, differences from SIESTA, troubleshooting |
| [Tutorials](docs/tutorials/index.rst) | Nine notebooks with exercises and solutions (`docs/tutorials`), also as plain Python scripts |
| [API reference](docs/api/index.rst) | Python interface and the C++ engine, organised by stage of the calculation |
| [`examples/`](examples/) | Ready-to-run inputs: Si, H2O, O2 triplet, ferromagnetic Fe, Xe with spin-orbit |

The documentation is built with `make docs` (Sphinx + Doxygen) into `docs/_build/html`, and published on GitHub
Pages by `.github/workflows/ci.yml` on every push to `main`.

Scope: static single points (relaxation through Python with the analytical forces, tutorial 5), all-electron only.

## What it does

| Area | Capability |
|---|---|
| Electrons & relativity | All-electron confined NAOs (core shells in the basis); non-relativistic, atomic ZORA, two-component ZORA-SOC; free atoms match NIST SRD 141 to 1e-6 Ha |
| Spin | `nspin` 1, 2 (collinear), 4 (non-collinear) and 8 (spin-orbit) |
| Grid & electrostatics | Becke/SSF radial x Lebedev grids, batched BLAS-3 kernels, neutral-atom decomposition, multipole Hartree + periodic Ewald; molecules without a box |
| Exchange-correlation | Native Kokkos LDA (PW92, PZ81, VWN5), GGA (PBE, PBEsol), meta-GGA (r2SCAN) verified against Libxc; Libxc bridge; rVV10 |
| Symmetry | spglib space and Shubnikov magnetic groups, irreducible k-points and grid points, translation-factorised symmetrisation |
| SCF | Tikhonov-Pulay, Broyden, ADIIS mixers, adaptive controller, Harris energy, mandatory post-SCF `DM_out` evaluation |
| Observables | Analytical forces and stress (including grid-weight and multipole terms), eigenvalues, band structures, DOS, Mulliken moments |
| Basis | SZ to TZP with SIESTA's energy shift and split norm, basis-enthalpy optimiser |
| Interface | `siesta-kokkos` command for `.fdf` inputs, `Calculation`/`Results` Python API, `.FA`/`.EIG`/`.XV`/`.bands`/`.json` output |
| Performance | OpenMP + threaded LAPACK; Si-216 (1944 orbitals) in 23 s on 20 cores; CUDA/HIP/SYCL builds with XC, the multipole Hartree (SCF and forces), grid density and potential matrix on the device: low-symmetry Si-64 single point with forces 95 s (18 host cores) -> 25 s on an H100 node |

The validation status of each item, with the test that checks it against an external reference, is kept in
[MEMORY.md](MEMORY.md); measured performance in [docs/design/known_bottlenecks.md](docs/design/known_bottlenecks.md).

## For developers

- Specification: [docs/design/IMPLEMENTATION_PLAN.md](docs/design/IMPLEMENTATION_PLAN.md)
- Project state, validation status and open issues: [MEMORY.md](MEMORY.md)
- Decisions: [logs/DECISIONS.md](logs/DECISIONS.md); history: [logs/WORK_LOG.md](logs/WORK_LOG.md)
- `make check`: builds (Serial, OpenMP), clang-format, clang-tidy, ruff, mypy, Doxygen and Sphinx with warnings as
  errors, Catch2 and pytest suites, knowledge graph. `make tutorials` re-executes the tutorial notebooks.

## Layout

```
include/siesta_kokkos/, src/   C++20/Kokkos engine
  core/          types, Kokkos context, math utilities        species/      radial solver, basis generation, optimiser
  integrals/     neighbour list, two-centre integrals         symmetry/     space/magnetic groups, projection
  grid/          Becke grids and kernels                       hartree/      multipole Hartree, Ewald
  xc/            native XC kernels, Libxc bridge, rVV10        scf/          eigensolver, mixers, controller, driver
  observables/   forces and stress                             io/           case/observables JSON
apps/            siesta_kokkos_run (the engine executable)
python/siesta_kokkos/          user interface: Calculation/Results, .fdf reader, siesta-kokkos command, reports
python/siesta_kokkos_tools/    reference fixtures and parity helpers
kg/              knowledge-graph builder and read-only MCP server
docs/            Sphinx + Doxygen sources: getting started, user guide, tutorials, API, theory, development
examples/        ready-to-run .fdf inputs
tests/           Catch2 (tests/cpp), pytest parity suite (tests/parity), external reference fixtures
logs/, MEMORY.md decision log, work log, live project state
```
