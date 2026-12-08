Cost compared with SIESTA, and when all-electron is worth it
============================================================

An all-electron calculation carries the core electrons and their orbitals, and integrates on grids that resolve
the nuclear cusp. This page measures what that costs relative to SIESTA on the same systems, and gives
guidance on when the extra cost buys something.

How it was measured
-------------------

Same laptop (Intel Core i7-1068NG7, 4 cores / 8 threads, macOS), same structures, PBE, DZP basis, same k-meshes
and electronic temperature. **SIESTA 5.4.2** with PseudoDojo 0.5 scalar-relativistic PSML pseudopotentials and
``MeshCutoff 200 Ry`` (molecules in a 12 Angstrom box); **siesta_kokkos** with its defaults (grid
``intermediate``, symmetry on, the default energy shifts of D-021: 0.02 eV for Si, O, H; 0.136 eV for Fe; 0.05 eV for
Pt, the 5d default until D-023, which moved it to 0.136 eV). Wall time of the whole run, including basis
generation, forces and stress. "One core": SIESTA on one MPI rank, siesta_kokkos with one thread. "Whole
laptop": SIESTA on 4 MPI ranks (``Diag.ParallelOverK T`` for the k-point-rich metals and Si-2), siesta_kokkos
with 8 threads. The script is ``docs/design/bench_siesta_comparison.py``. The rows were measured with the D-021
defaults; the low-symmetry Si-64 row was re-measured after the faster Hartree solver of D-028 (2317 s before,
908 s after). All siesta_kokkos times here are CPU only; a GPU is discussed below.

.. list-table::
   :header-rows: 1
   :widths: 22 14 14 12 12 13 13

   * - System
     - Electrons SIESTA / AE
     - Orbitals SIESTA / AE
     - One core SIESTA
     - One core AE / SIESTA
     - Laptop SIESTA
     - Laptop AE / SIESTA
   * - H\ :sub:`2`\ O molecule
     - 8 / 10
     - 23 / 24
     - 4.7 s
     - **0.9x**
     - 2.3 s
     - **0.8x**
   * - Si, 2 atoms, 4x4x4 k
     - 8 / 28
     - 26 / 36
     - 4.4 s
     - 5.3x
     - 1.6 s
     - 5.1x
   * - Si, 8 atoms, 2x2x2 k
     - 32 / 112
     - 104 / 144
     - 13.5 s
     - 2.2x
     - 5.0 s
     - 2.3x
   * - Si, 64 atoms, Gamma (symmetry on)
     - 256 / 896
     - 832 / 1152
     - 99 s
     - **0.7x**
     - 30 s
     - 1.1x
   * - Si, 64 atoms, Gamma, **no symmetry**
     - 256 / 896
     - 832 / 1152
     -
     -
     - 29 s
     - **31x**
   * - bcc Fe, ferromagnetic, 8x8x8 k
     - 16 / 26
     - 19 / 24
     - 12.3 s
     - 2.3x
     - 2.1 s
     - 5.0x
   * - fcc Pt, 8x8x8 k
     - 18 / 78
     - 19 / 49
     - 5.5 s
     - 10.9x
     - 1.5 s
     - 14x

What sets the cost
------------------

* **Electrons and orbitals.** The core shells add orbitals (silicon: 18 instead of 13 per atom; platinum: 49
  instead of 19) and electrons (platinum: 78 instead of 18). The dense eigensolver scales as the cube of the
  number of orbitals, so heavy elements pay most.
* **No vacuum penalty.** The grids are atom-centred. A molecule needs no box, so small molecules and clusters
  cost about the same as in SIESTA, or less.
* **Symmetry.** The full space group reduces the grid to irreducible points, which for a perfect crystal does
  not grow with the supercell: a symmetric 64-atom silicon cell costs about as much as in SIESTA (0.7x on one
  core, 1.1x on the laptop).
* **The Hartree solver** is the main limitation on a CPU. It sums atom-centred multipoles at every grid point,
  which costs grid points x nearby atoms, and grows with the orbital range. When symmetry does not reduce the
  grid - a defect, an amorphous structure, a large molecule - the whole calculation is about 30 times slower
  than SIESTA at 64 atoms with the default 0.02 eV orbitals of silicon, and the gap grows with size. On a GPU
  this part runs 6-8 times faster than on the host CPU cores (below).

Accuracy at that cost
---------------------

* Removing the pseudopotential removes the pseudopotential error and transferability questions, and gives
  the core levels. The free atoms agree with NIST to 1e-6 Ha.
* The **basis** is then the dominant error, as in SIESTA, and the all-electron basis needs the same care.
  Against the all-electron WIEN2k/FLEUR equations of state of 15 elemental crystals (:doc:`accuracy`), DZP
  volumes are within 0-5 % (median :math:`\epsilon` 0.31); W, Au and Ge reach the ACWF "good" level. That is
  not yet precise enough to be a reference for pseudopotentials. First-row
  bond lengths with DZP are 1-4 % long (tutorial 5).
* Relativity is in the Hamiltonian (ZORA) instead of the pseudopotential: valence levels of Pb agree with
  scalar-relativistic Dirac to 1 mHa, and spin-orbit splittings of valence d and p shells agree with fully
  relativistic atoms to a few per cent (Pb 5d 2.5 %, 6p 0.7 %).

When to use it
--------------

**All-electron makes sense when**

* you need **core-level information**: core eigenvalues and their chemical shifts, the density at the
  nucleus, the starting point for core spectroscopies;
* you want results **free of pseudopotential approximations**: validating pseudopotentials, high pressures
  where cores overlap, unusual oxidation states, semicore chemistry, short bonds;
* the system is a **molecule or cluster**, or a **high-symmetry crystal**, where the cost is close to
  SIESTA's or lower;
* you study **relativistic effects** of heavy elements directly in the Hamiltonian, scalar-relativistic or with
  spin-orbit.

**Use SIESTA when**

* the system is large and of **low symmetry** (defects in big supercells, amorphous materials, interfaces,
  molecular dynamics): there siesta_kokkos is about 30 times slower on a CPU; a GPU removes most of the
  Hartree cost but not that of the other grid stages;
* many **heavy atoms** and many k-points are involved and only valence properties matter: the core costs a
  factor 5-10 and adds nothing;
* you need features siesta_kokkos does not have (relaxation and dynamics in the code, restarts, LDA+U,
  TranSIESTA; see :doc:`siesta_differences`).

A practical pattern is to use both: SIESTA for exploration and large-scale work, siesta_kokkos to check the
pseudopotential error on representative small or symmetric cells, and for core-level quantities.

With a GPU
----------

In GPU builds the Hartree point loops of the SCF and of the forces, and the grid density and potential matrix,
run on the device (:doc:`performance`). On a Snellius H100 node (18 host cores), the low-symmetry Si-64 single
point (SZ) with forces and stress takes 25 s instead of 95 s on the same node without the GPU (155 s and 61 s
before the improvements of D-029 and D-030); the SCF Hartree drops from 42 s to 6 s and the Hartree forces from
25 s to 0.6 s. These are measured on different hardware from the laptop table above, so they are not a ratio to
SIESTA, which has not been timed on that node. Small and symmetric cells gain little, because their grid and
Hartree work is small.

On many CPU cores
-----------------

On a full Snellius genoa node, a 216-atom silicon cell with one displaced atom (no symmetry), DZP, with forces
and stress takes 1111 s on 12 cores and 324 s on 96, against 85 s and 32 s for SIESTA: 10-13x, on 12 to 192
cores (:doc:`performance`).

What will change
----------------

The remaining cost of low-symmetry cells is now spread over several stages: on the H100, forces and stress
(7 s, of which 3 s partition-weight derivatives on the host), the Hartree solver (6 s), the Becke grid (3 s,
host) and the potential matrix (2 s); on many CPU cores, the Hartree point sums, which stop scaling beyond 48
cores. Moving the remaining grid stages to the GPU, and a faster Hartree algorithm for low-symmetry systems, are
on the development plan (``docs/design/OPEN_ISSUES.md``, C1 and D1). This page will be updated with the
measurements.
