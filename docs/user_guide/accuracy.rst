Accuracy: all-electron equations of state
=========================================

How close are siesta_kokkos results to the exact PBE answer? The cleanest test for solids is the AiiDA
common-workflows (ACWF) verification of Bosoni et al., *Nat. Rev. Phys.* **6**, 45 (2024). It compares the
equation of state E(V) of elemental crystals with the average of two all-electron reference codes, WIEN2k and
FLEUR, which agree closely with each other. Because siesta_kokkos is all-electron too, any difference
comes from its basis, integration grid and relativistic treatment, not from a pseudopotential.

How it was measured
-------------------

* **Reference:** the WIEN2k/FLEUR average for the unary crystals (``tests/fixtures/acwf_ae_average_unaries.json``,
  frozen from ``aiidateam/acwf-verification-scripts`` with its provenance).
* **Protocol** (ACWF ``verification-PBE-v1``): PBE, no spin polarisation (also for Fe), Fermi-Dirac smearing of
  0.0045 Ry, seven volumes from 0.94 to 1.06 times the reference V0, a third-order Birch-Murnaghan fit.
  siesta_kokkos uses one Gamma-centred k-mesh with a spacing of 0.10 1/Angstrom for all seven volumes (converged
  to below 0.1 meV against the protocol's 0.06 for Si and Au).
* **siesta_kokkos settings:** atomic ZORA; DZP basis with the default energy shifts (0.02 eV main group,
  0.136 eV d block, D-023) on the ``intermediate`` grid, or the convergeable tier bases on the ``tight`` grid.
* **Metrics:** :math:`\epsilon` (normalised RMS difference of the two E(V) curves) and :math:`\nu` (weighted
  relative differences of V0, B0, B1, times 100), defined as in the ACWF scripts; :math:`\Delta` is the RMS
  energy difference in meV/atom. The paper calls :math:`\epsilon \le 0.06` excellent and
  :math:`\epsilon \le 0.2` good agreement (the paper uses these thresholds to compare codes with each
  other).

Rerun with ``python docs/design/bench_acwf.py [--basis tier3 --grid tight] [configuration ...]``; the results are
written to ``docs/design/acwf_results_<basis>.json`` (``--out`` to change). DZP takes about 25 minutes for the 15
crystals on a laptop; tier3 needs a compute node (``scripts/snellius/acwf_genoa.sbatch <configuration> tier3
tight`` runs one crystal per job).

Results (convergeable basis: tier2 and tier3)
---------------------------------------------

The confined-spectrum bases of :doc:`basis_and_relativity` (D-022) with the ``tight`` grid and the default
radius (where the outermost valence shell rises by 0.2 eV); everything else as above. The columns are tier3
except where tier2 is named. Time: one equation of state (seven volumes) on 48 cores of a Snellius genoa node.
Results: ``docs/design/acwf_results_tier2_tight.json``, ``acwf_results_tier3_tight.json``.

.. list-table::
   :header-rows: 1
   :widths: 12 16 14 11 10 9 9 8 8 8

   * - Crystal
     - V0 (A\ :sup:`3`/atom) AE / ref
     - V0 error (%) tier2 / tier3
     - B0 (GPa) AE / ref
     - B1 AE / ref
     - :math:`\epsilon` tier2
     - :math:`\epsilon` tier3
     - :math:`\nu`
     - :math:`\Delta` (meV)
     - Time (min)
   * - Li bcc
     - 20.338 / 20.267
     - +1.20 / +0.35
     - 14 / 14
     - 3.3 / 3.3
     - 0.722
     - 0.233
     - 0.38
     - 0.23
     - 8
   * - Na bcc
     - 37.013 / 37.015
     - -0.34 / -0.01
     - 8 / 8
     - 3.4 / 3.7
     - 0.222
     - **0.024**
     - 0.08
     - 0.02
     - 12
   * - C diamond
     - 5.708 / 5.696
     - +0.34 / +0.22
     - 443 / 433
     - 3.6 / 3.7
     - 0.219
     - 0.144
     - 0.24
     - 1.22
     - 31
   * - Si diamond
     - 20.435 / 20.457
     - +0.07 / -0.11
     - 89 / 89
     - 4.4 / 4.3
     - 0.059
     - 0.068
     - 0.11
     - 0.42
     - 14
   * - Ge diamond
     - 23.902 / 23.913
     - +0.06 / -0.05
     - 59 / 59
     - 4.8 / 4.9
     - 0.032
     - **0.033**
     - 0.06
     - 0.16
     - 16
   * - Al fcc
     - 16.496 / 16.495
     - +0.62 / +0.01
     - 78 / 78
     - 4.6 / 4.6
     - 0.373
     - **0.004**
     - 0.01
     - 0.02
     - 10
   * - Mg fcc
     - 23.099 / 23.125
     - +0.48 / -0.11
     - 35 / 35
     - 3.4 / 4.0
     - 0.310
     - 0.087
     - 0.12
     - 0.24
     - 2
   * - Cu fcc
     - 11.957 / 11.952
     - +0.08 / +0.04
     - 141 / 141
     - 5.1 / 5.1
     - 0.081
     - **0.028**
     - 0.04
     - 0.16
     - 124
   * - Ag fcc
     - 17.874 / 17.839
     - +0.64 / +0.20
     - 91 / 91
     - 5.9 / 5.8
     - 0.391
     - 0.130
     - 0.20
     - 0.73
     - 20
   * - Au fcc
     - 18.012 / 17.979
     - +0.59 / +0.18
     - 138 / 140
     - 5.6 / 5.9
     - 0.366
     - 0.107
     - 0.19
     - 0.92
     - 63
   * - Pt fcc
     - 15.671 / 15.656
     - +0.48 / +0.10
     - 247 / 247
     - 5.6 / 5.5
     - 0.298
     - 0.063
     - 0.10
     - 0.84
     - 95
   * - Pb fcc
     - 32.023 / 32.033
     - +0.09 / -0.03
     - 38 / 39
     - 4.7 / 4.7
     - 0.065
     - 0.067
     - 0.20
     - 0.29
     - 12
   * - Mo bcc
     - 15.795 / 15.793
     - -0.10 / +0.01
     - 262 / 259
     - 4.2 / 4.2
     - 0.060
     - **0.020**
     - 0.06
     - 0.28
     - 54
   * - W bcc
     - 16.157 / 16.145
     - +0.19 / +0.07
     - 302 / 302
     - 4.1 / 4.2
     - 0.120
     - **0.046**
     - 0.07
     - 0.77
     - 112
   * - Fe bcc
     - 10.512 / 10.500
     - +0.15 / +0.11
     - 268 / 268
     - 4.6 / 4.6
     - 0.103
     - 0.071
     - 0.11
     - 0.68
     - 158

tier3: median :math:`\epsilon` 0.067 (tier2 0.22, DZP 0.31), median :math:`\nu` 0.11; **14 of 15 crystals at
the ACWF "good" level** (:math:`\epsilon \le 0.2`), 6 of them "excellent" (:math:`\le 0.06`: Na, Ge, Al, Cu,
Mo, W); every V0 within 0.35 % of the reference (tier2: 1.2 %, DZP: 5 %).

* **The hierarchy converges.** From tier2 to tier3 :math:`\epsilon` falls for every crystal or stays where it
  already was: Si, Ge and Pb are converged at tier2 (changes of 0.01), the simple metals (Al 0.37 -> 0.004,
  Na, Mg), the noble metals and Pt need tier3.
* **Not yet converged:** Li (0.23, the only crystal above 0.2), C (0.14), Ag (0.13) and Au (0.11). Their V0 is
  still 0.2-0.35 % too large, the sign of an incomplete basis; tier4 or a longer radius is the next step
  (OPEN_ISSUES A8).
* **Heavy elements need the exact on-site integrals** of D-022 (OPEN_ISSUES A10). Without them a tier3 basis
  collapsed Au by -9 % and W by -14 % in V0; with them Au, Pt, Pb and W are at 0.05-0.11.

Beyond tier3: tier4, radius and grid checks
-------------------------------------------

The crystals not yet converged at tier3, and Si as a control (:math:`\epsilon`; V0 error in brackets;
``docs/design/acwf_results_tier4_tight.json``, ``acwf_results_tier3_radius_grid_checks.json``):

.. list-table::
   :header-rows: 1
   :widths: 10 16 16 16 22 22

   * - Crystal
     - tier3
     - tier3, ``really_tight``
     - tier4
     - tier3, radius +12 %
     - tier3, radius +25 %
   * - Li
     - 0.233 (+0.35 %)
     - 0.219 (+0.33 %)
     - **0.071** (+0.12 %)
     - 0.006 (-0.02 %)
     - 0.184 (+0.28 %)
   * - C
     - 0.144 (+0.22 %)
     - 0.129 (+0.20 %)
     - **0.061** (+0.10 %)
     - 0.045 (+0.07 %)
     - 0.062 (+0.09 %)
   * - Si
     - 0.068 (-0.11 %)
     - -
     - **0.045** (-0.07 %)
     - -
     - -
   * - Ag
     - 0.130 (+0.20 %)
     - -
     - **0.126** (+0.20 %)
     - 0.114 (+0.18 %)
     - 0.162 (+0.25 %)
   * - Au
     - 0.107 (+0.18 %)
     - -
     - **0.097** (+0.16 %)
     - 0.153 (+0.25 %)
     - 0.089 (+0.14 %)

* **The tier is the convergence parameter, not the radius.** tier3 -> tier4 improves Li and C by a factor
  of 2-3 and Si slightly. At a fixed tier the radius changes :math:`\epsilon` erratically (Li 0.233, 0.006,
  0.184 at 4.47, 5.0, 5.6 Angstrom): a larger sphere with the same number of functions gains range but loses
  resolution. Check a reference result by comparing tier3 and tier4, as with a plane-wave cut-off.
* **The grid is converged:** ``really_tight`` changes tier3 by at most 0.015.
* **Ag and Au keep V0 +0.14 to +0.25 %** (:math:`\epsilon` about 0.1) with tier4 and with every radius, so
  their remaining difference is not the basis. A likely cause is the relativistic Hamiltonian (ZORA here,
  scalar-relativistic Koelling-Harmon in WIEN2k and FLEUR; OPEN_ISSUES A4); this is a hypothesis to be tested.
* **Cost:** tier4 took 11-53 minutes per equation of state (48 cores), peak memory 19-42 GB (C 42 GB; partly
  measured before the edge-table change of D-024, which cut Fe tier3 from 38 to 16 GB).

Results (DZP, defaults)
-----------------------

DZP with the default energy shifts (D-023: 0.02 eV for main-group elements, 0.136 eV for the d block),
``intermediate`` grid; re-measured on Snellius after the on-site integral fix of D-022
(``docs/design/acwf_results_DZP.json``).

.. list-table::
   :header-rows: 1
   :widths: 14 18 10 12 12 9 9 10

   * - Crystal
     - V0 (A\ :sup:`3`/atom) AE / ref
     - V0 error (%)
     - B0 (GPa) AE / ref
     - B1 AE / ref
     - :math:`\epsilon`
     - :math:`\nu`
     - :math:`\Delta` (meV)
   * - Li bcc
     - 20.803 / 20.267
     - +2.6
     - 13 / 14
     - 5.8 / 3.3
     - 1.31
     - 2.62
     - 1.6
   * - Na bcc
     - 36.868 / 37.015
     - -0.4
     - 8 / 8
     - 5.8 / 3.7
     - 0.20
     - 0.46
     - 0.2
   * - C diamond
     - 5.711 / 5.696
     - +0.3
     - 446 / 433
     - 4.5 / 3.7
     - 0.20
     - 0.31
     - 1.7
   * - Si diamond
     - 20.687 / 20.457
     - +1.1
     - 87 / 89
     - 4.3 / 4.3
     - 0.67
     - 1.12
     - 4.4
   * - Ge diamond
     - 23.815 / 23.913
     - -0.4
     - 59 / 59
     - 6.4 / 4.9
     - 0.23
     - 0.42
     - 1.1
   * - Al fcc
     - 17.312 / 16.495
     - +5.0
     - 73 / 78
     - 1.2 / 4.6
     - 1.68
     - 4.85
     - 12.7
   * - Mg fcc
     - 23.003 / 23.125
     - -0.5
     - 35 / 35
     - 4.9 / 4.0
     - 0.31
     - 0.53
     - 0.9
   * - Cu fcc
     - 11.918 / 11.952
     - -0.3
     - 159 / 141
     - 5.3 / 5.1
     - 0.22
     - 0.67
     - 1.4
   * - Ag fcc
     - 17.991 / 17.839
     - +0.9
     - 93 / 91
     - 0.7 / 5.8
     - 0.43
     - 0.95
     - 2.4
   * - Au fcc
     - 17.540 / 17.979
     - -2.4
     - 131 / 140
     - 12.8 / 5.9
     - 1.24
     - 2.50
     - 12.2
   * - Pt fcc
     - 15.493 / 15.656
     - -1.0
     - 319 / 247
     - 5.8 / 5.5
     - 0.65
     - 1.64
     - 10.3
   * - Pb fcc
     - 32.439 / 32.033
     - +1.3
     - 43 / 39
     - 3.0 / 4.7
     - 0.75
     - 1.33
     - 3.6
   * - Mo bcc
     - 15.847 / 15.793
     - +0.3
     - 271 / 259
     - 6.5 / 4.2
     - 0.29
     - 0.43
     - 4.3
   * - W bcc
     - 16.111 / 16.145
     - -0.2
     - 282 / 302
     - 5.9 / 4.2
     - 0.15
     - 0.41
     - 2.5
   * - Fe bcc
     - 10.444 / 10.500
     - -0.5
     - 197 / 268
     - 7.6 / 4.6
     - 0.57
     - 1.62
     - 4.9

Median :math:`\epsilon` 0.43; 1 of 15 crystals at the ACWF "good" level (W),
7 within 0.35. DZP is a production basis, not a reference: use tier3 (above) to
check pseudopotentials.

How the energy-shift defaults were chosen
-----------------------------------------

The confinement energy shift was scanned for every crystal (:math:`\epsilon`, DZP; best value in bold):

.. list-table::
   :header-rows: 1
   :widths: 16 14 14 14

   * - Element
     - 0.02 eV
     - 0.05 eV
     - 0.136 eV
   * - Li
     - 1.31
     - **0.80**
     - 1.86
   * - Na
     - **0.20**
     - 1.58
     - 1.43
   * - C
     - 0.20
     - **0.05**
     - 0.38
   * - Si
     - 0.67
     - **0.65**
     - 0.72
   * - Ge
     - **0.23**
     - 0.47
     - 1.34
   * - Al
     - 1.68
     - **0.75**
     - 1.16
   * - Mg
     - **0.31**
     - 1.75
     - 1.72
   * - Cu
     - **0.18**
     - 1.18
     - 0.22
   * - Ag
     - 0.83
     - **0.26**
     - 0.43
   * - Au
     - 1.77
     - **1.02**
     - 1.24
   * - Pt
     - 1.67
     - 1.65
     - **0.65**
   * - Pb
     - 0.75
     - **0.23**
     - 1.54
   * - Mo
     - 0.83
     - 1.11
     - **0.29**
   * - W
     - 0.61
     - 0.60
     - **0.15**
   * - Fe
     - 1.12
     - 1.08
     - **0.57**

The result is not a smooth function of the shift (Na: 0.20, 1.58, 1.43; Cu: 0.18, 1.18, 0.22): the
equation of state of a DZP basis responds to small changes of the orbital radii, a sign that the basis is not
converged. The defaults are the per-class choice with the most crystals at :math:`\epsilon \le 0.35`:
**0.02 eV for main-group elements and 0.136 eV (5 mHa) for 3d, 4d and 5d metals** (lanthanides and actinides,
untested, keep 0.05 eV). They are a fit to these 15 crystals, not a convergence parameter: other elements
and other structures can do better with another value.

The first scan (D-021) chose 0.05 eV for the 5d metals (Au 0.17, W 0.11). Those values came from the
on-site integral error of D-022 cancelling part of the basis error; with exact on-site integrals Au is at
1.02 and W at 0.60 with 0.05 eV, and the 5d metals now share the 3d/4d value (W 0.15, Pt 0.65). Light
elements did not change (within 0.04).

What the numbers say
--------------------

* **The basis is the dominant error,** as it is in SIESTA. With DZP, equilibrium volumes are within 0-5 %
  (lattice constants within 0-1.7 %); B0 within 15 % except Pt (+29 %) and non-magnetic Fe (-26 %). That is
  larger than the error of good pseudopotentials, so DZP cannot serve as an all-electron reference for
  pseudopotentials; tier3 (above) can, and can be converged further (OPEN_ISSUES A8).
* **Systematic bases converge, SIESTA-style bases do not:** more zetas or other radii move DZP results
  erratically (the energy-shift scan above), while tier2 -> tier3 lowers :math:`\epsilon` for every crystal
  that is not already converged.
* **The integration grid** matters little for DZP at ``intermediate`` (Si, Al, W: below 0.8 % in V0 between
  grid tiers) but does at tier precision: use ``tight`` with the tier bases (OPEN_ISSUES A9).
* **Hard cases for DZP:** Al, Li and Au stay at least 1.3 % off in V0 with every energy shift tried.

What the benchmark fixed (D-020)
--------------------------------

Running the benchmark found two defects, both corrected:

* **Missing polarisation shell.** Elements whose outermost valence shell is an s shell (Na, Mg, K, Ca and the
  whole d block: Fe, Cu, Ag, Pt, Au, ...) had no polarisation orbital at DZP/TZP. They now get the SIESTA
  convention: a p shell polarising the outermost s shell (Mg had no energy minimum up to 1.3 V0 before; with the
  D-021 defaults it is within 0.5 %).
* **ZORA gauge dependence.** The ZORA kinetic factor used the superposition of all free-atom potentials, so the
  tails of neighbouring atoms shifted the deep-core ZORA energies as the volume changed. That compressed heavy
  elements spuriously (W -3.6 %). The factor now uses an own-atom-weighted potential, which equals the potential
  of the nearest nucleus near each core (W now -0.3 %, :math:`\epsilon` 0.18). Removing this compression also
  shows the true basis error of the 4d/5d metals, which it had partly cancelled before (Mo, Ag, Pt, Au).

A third defect was found with the tier bases (D-022):

* **On-site integrals of heavy atoms.** Overlap and kinetic integrals between two functions on the same atom
  came from Fourier-Bessel tables cut off at a finite momentum. Scalar-relativistic s functions are weakly
  singular at the nucleus, so the cut-off missed kinetic energy (Au 1s: 5521 instead of 5701 Ha); larger bases
  exploited the error and collapsed (a gold atom fell 410 Ha below the exact ZORA atom). On-site overlap,
  kinetic, ZORA and spin-orbit integrals are now exact one-centre radial integrals: the Au atom is within
  0.07 Ha of the exact radial result and the Pb 6p spin-orbit splitting no longer depends on the grid.

Molecules: bond lengths
-----------------------

PBE bond lengths of H\ :sub:`2`\ O (symmetric stretch at 104.5 degrees) and triplet O\ :sub:`2`, against PySCF
with large Gaussian basis sets (both non-relativistic all-electron; ``docs/design/bench_bonds.py``,
``bonds_results.json``):

.. list-table::
   :header-rows: 1
   :widths: 30 18 18

   * - Basis
     - O-H (A)
     - O-O (A)
   * - DZP
     - 0.9947
     - 1.2777
   * - tier2
     - 0.9760
     - 1.2363
   * - **tier3**
     - **0.9687**
     - **1.2216**
   * - tier4
     - 0.9655
     - 1.2141
   * - tier3 / tier4, radius 3.5 A
     - 0.9797 / 0.9730
     - 1.2567 / 1.2361
   * - PySCF def2-QZVPP / aug-cc-pVQZ
     - 0.9693 / 0.9698
     - 1.2199 / 1.2195

tier3 with the default radii is within 0.002 Angstrom of the basis-set limit, where DZP is 0.025 and
0.058 Angstrom too long. For molecules the hierarchy is not yet monotonic beyond tier3: tier4 overshoots
(0.004-0.006 Angstrom too short), and longer radii lower the energy but lengthen the bonds at a fixed tier. The
``really_tight`` grid changes nothing (below 0.0001 Angstrom) and the overlap stays well conditioned, so this is
the basis: the confinement radius and the number of functions interact for the vacuum tails. Use tier3 and
check the result with a second tier.

Caveats
-------

* The ACWF reference is scalar-relativistic and non-magnetic; siesta_kokkos is compared in the same setting.
* Absolute total energies of heavy elements still differ from scalar-relativistic Dirac because ZORA overbinds the
  deepest core (OPEN_ISSUES A4); equations of state, as shown above, are differences and are not affected by it.
* Frozen-core equations of state (:doc:`basis_and_relativity`) differ from the all-electron ones only by the core
  relaxation (D-026).
