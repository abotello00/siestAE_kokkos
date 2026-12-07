# Examples

Ready-to-run SIESTA-style inputs. From a directory:

```bash
cd si_bulk && siesta-kokkos si.fdf > si.out
```

| Directory | System | Shows |
|---|---|---|
| `si_bulk/` | Bulk silicon, PBE, DZP, 4x4x4 k-points | A periodic solid, band structure (`BandLines`), core levels in `si.EIG` |
| `h2o/` | Water molecule | A molecule: no lattice vectors, no box; forces |
| `o2_spin/` | Oxygen molecule, triplet | `Spin polarized` and `DM.InitSpin` |
| `fe_bcc/` | Ferromagnetic bcc iron, 8x8x8 k-points | A magnetic metal |
| `xe_spin_orbit/` | Xenon atom | `Spin spin-orbit`: two-component ZORA, 5p and 4d spin-orbit splittings |

All calculations are all-electron: there are no pseudopotential files. Each run takes 2-10 s on a laptop and
writes `<label>.json`, `.FA`, `.EIG`, `.XV` (and `.bands` for silicon) in the directory where it is started.
The tutorials in `docs/tutorials` build on these systems.
