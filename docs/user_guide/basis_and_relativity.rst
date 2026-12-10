Basis sets and relativity
=========================

All-electron numerical orbitals
-------------------------------

Each species gets its basis from a calculation of the free atom, all electrons included, confined so that every
orbital is strictly zero beyond a cut-off radius:

* **core shells** (for silicon 1s, 2s, 2p) get one radial function each, taken from the confined atom;
* **valence shells** get one (SZ), two (DZ) or three (TZ) radial functions, the extra ones built by SIESTA's
  split-norm construction;
* **polarisation** (DZP, TZP) adds a shell with one more unit of angular momentum to the outermost valence
  shell, as in SIESTA: 3s -> 3p for Na and Mg, 3p -> 3d for Al-Ar, 4s -> 4p for Fe-Zn, 6p -> 6d for Pb.

The report and ``Results.basis`` list every radial function with its cut-off radius. Counts for silicon: SZ 9,
DZ 13, DZP 18, TZP 22 orbitals per atom.

Choosing the basis
------------------

* **Size.** DZP is the production default; check important results with TZP. Bond lengths of first-row
  molecules are the most basis-sensitive quantities (tutorial 5).
* **Energy shift** (``PAO.EnergyShift``, ``energy_shift_ev``). The default depends on the element class:
  0.02 eV for main-group elements, 0.136 eV (5 mHa) for 3d, 4d and 5d transition metals, and 0.05 eV for the
  lanthanides (untested; their 4f shell is valence). Elements go up to Rn (Z = 86): no actinides. These
  values gave the best all-electron equations of state for 15 elemental crystals (:doc:`accuracy`), but
  results do not change monotonically with the shift and no single value is right for every element (Al, Li
  and Au stay at least 1.3 % off in volume; use the ``tier`` bases below for reference work). An explicit
  value applies to all species. **Check the energy shift for every new element** by converging the pressure
  or the lattice constant (tutorials 6 and 8).
* **Split norm** (``PAO.SplitNorm``, ``split_norm``): 0.15 as in SIESTA.
* **Optimisation**: ``Calculation.optimize_basis`` minimises the basis enthalpy :math:`E + P V_{\text{orb}}`
  over the cut-off radii (Junquera et al. 2001). Reuse the result with
  ``Settings(valence_radii_ang=res["optimal_radii_ang"])`` or ``%block SK.ValenceRadii`` (one line per species:
  label and first-zeta radii, one per valence shell).

Energies are total all-electron energies (silicon: about -15800 eV per two atoms). Only differences between
calculations with the same basis, grid and k-mesh are meaningful; basis errors do not cancel as well as grid
errors (tutorial 2).

Convergeable bases: ``tier1`` to ``tier4``
------------------------------------------

The SIESTA-style bases above are efficient but cannot be converged: more zetas and longer radii change the
equation of state erratically. For reference-quality results use a **confined-spectrum basis** (D-022). For
each angular momentum it takes the lowest eigenstates of the free atom confined in one sphere: the occupied
valence shells first, then states with one more node each, then unoccupied channels (d and f for Al). Per
angular momentum these functions are complete inside the sphere, so adding them converges the basis
systematically (the same construction as the primitive orbitals of OpenMX).

* ``basis="tier1"`` .. ``"tier4"``: tier *k* gives every occupied channel *k* extra radial functions and adds
  polarisation channels with *k*, *k* - 1, ... functions, up to g. Al: tier1 ``s2p2d1`` (DZP size), tier2
  ``s3p3d2f1``, tier3 ``s4p4d3f2g1``. Core shells keep one function each.
* ``basis="s3p3d2f1"``: an explicit count per angular momentum (occupied shells included).
* ``basis_radius_ang``: the confinement radius (default: where the outermost valence shell rises by 0.2 eV;
  Al 4.1, Si 3.5, Cu 3.6, W 3.7 Angstrom).

Use them with the ``tight`` grid: at this precision the ``intermediate`` grid is the larger error (Si tier2:
V0 +0.77 % on ``intermediate``, +0.35 % on ``tight``). tier1 is no better than DZP; the hierarchy pays off
from tier2 on. Check convergence by comparing tier *k* and *k* + 1, as with a plane-wave cut-off. They cost
more than DZP (Al tier2 about 4 times DZP per SCF, tier3 about 10 times), mostly in the grid integrals.

On the ACWF benchmark (:doc:`accuracy`) tier3 puts 14 of 15 elemental crystals at the "good" level
(:math:`\epsilon \le 0.2`, median 0.067) and every equilibrium volume within 0.35 % of WIEN2k/FLEUR; tier2
is enough for Si, Ge and Pb. One equation of state (seven volumes, 48 cores) takes 1-80 minutes at tier2 and
2-160 minutes at tier3 (light metals fastest; Cu, W, Fe slowest).

Frozen core
-----------

To compare with a pseudopotential calculation, freeze the same core: ``Settings(frozen_core_electrons={"W":
60})`` (FDF ``%block SK.FrozenCoreElectrons``) freezes the innermost shells holding Z minus the
pseudopotential valence charge, here 1s to 4f, and keeps W 5s5p variational as in PseudoDojo;
``frozen_core=True`` freezes all core shells. The core orbitals stay in the basis. Their span is kept fully
occupied, and the valence states are solved in its orthogonal complement, so they are exactly orthogonal to
every frozen core orbital, on the same atom and on its neighbours (D-026). The energy is the all-electron
functional at a constrained density. It is therefore never below the all-electron energy in the same basis,
and the difference is the core relaxation. Forces and stress are exact derivatives.

The frozen core makes nothing cheaper: it is a reference for the frozen-core approximation that every
pseudopotential makes. Band energies and eigenvalues exclude the frozen levels. On the ACWF crystals (tier3,
``tight``) with the PseudoDojo cores, the frozen-core equation of state differs from the all-electron one by:

========================================  ==========================================
Element (frozen core electrons)           :math:`\epsilon` (frozen core vs all-electron)
========================================  ==========================================
Fe, Cu (10), Ag (28)                      0.000
Pb (68), Au (60), Mo (28), Pt (60)        0.001-0.005
Si (10)                                   0.045 (2p relaxation)
W (60)                                    0.074 (the 4f in the PseudoDojo core)
========================================  ==========================================

So the frozen-core part of a pseudopotential's error is negligible for these cores except W and Si, and the
rest of a pseudopotential's :math:`\epsilon` is the pseudisation. Freezing every core shell is much worse
for the early 5d metals (W with 5s5p frozen: :math:`\epsilon` 0.34).

``semicore_zeta=2`` or ``3`` gives the semicore s and p shells (Ag 4s4p, Au 5s5p) extra radial functions; on
the ACWF crystals it changes the volumes by less than 0.01 %.

Relativity
----------

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Setting
     - Keyword
     - Use
   * - ``relativity="zora"``
     - ``SK.Relativity zora`` (default)
     - Scalar-relativistic; recommended for everything
   * - ``relativity="none"``
     - ``SK.Relativity none``
     - Non-relativistic; for comparison with non-relativistic references (NIST LDA tables, PySCF)
   * - ``spin="spin-orbit"``
     - ``Spin spin-orbit``
     - Two-component ZORA with spin-orbit coupling; doubles the matrix size

Accuracy, as checked in tutorial 7:

* Non-relativistic free atoms agree with NIST SRD 141 to 1e-6 Ha from H to Pb.
* ZORA valence eigenvalues agree with scalar-relativistic Dirac (NIST ScRLDA) to about 1 mHa; ZORA overbinds the
  deepest core levels of heavy atoms (Pb 1s by 11 %), so absolute total energies of heavy elements are not
  comparable with fully relativistic codes. Energy differences between structures are not affected, because the
  ZORA kinetic factor is built from an own-atom-weighted free-atom potential that does not change at a core when
  the neighbours move (with the plain superposition of atomic potentials bcc W was 3.6 % too dense;
  :doc:`accuracy`).
* Spin-orbit splittings agree with fully relativistic atoms to a few per cent: Pb 5d 2.53 vs 2.59 eV (DZP),
  Pb 6p 1.50 vs 1.49 eV. For this, spin-orbit runs add a
  :math:`j = 1/2` radial function to every valence p shell from Ge on, in the split-norm and the confined-spectrum
  bases alike (``spin="spin-orbit"`` therefore has one more p function per such shell than the scalar-relativistic
  basis; without it Pb tier 2 split 6p by 1.15 eV).
