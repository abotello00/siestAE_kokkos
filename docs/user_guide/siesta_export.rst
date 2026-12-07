Basis files for SIESTA (``.ion.nc``)
====================================

siesta_kokkos can write the species file SIESTA reads with ``user-basis-netcdf true``, with a basis tuned
against the all-electron frozen-core reference. The pseudopotential part of the file is SIESTA's own; only
the basis (the PAO tables) and the neutral-atom potential :math:`V_{na}` that depends on it are replaced.

How it works
------------

1. Give the pseudopotential: either the PSML file itself or a template that SIESTA wrote for it (any run with
   the PSML file writes ``Si.ion.nc``). The KB projectors, local potential, partial core, ``Self_energy`` and
   shell layout (zetas, polarisation) come from it (see `From the PSML file`_ below).
2. Optimise the radii against the all-electron reference with the pseudopotential's core frozen
   (:doc:`basis_and_relativity`):

   .. code-block:: python

      import siesta_kokkos as sk
      from siesta_kokkos.ion import make_ion_nc, radii_from_optimize_basis

      si = sk.bulk("diamond", 5.43, symbols=["Si"])
      s = sk.Settings(basis="DZP", kmesh=(8, 8, 8), frozen_core_electrons={"Si": 10})
      opt = sk.Calculation(si, s).optimize_basis()
      radii = radii_from_optimize_basis(opt["optimal_radii_ang"], "Si", "Si.ion.nc")
      make_ion_nc("Si.ion.nc", "Si_skk.ion.nc", radii)

3. Copy ``Si_skk.ion.nc`` to ``Si.ion.nc`` next to the SIESTA input and add ``user-basis-netcdf true``.

``make_ion_nc`` solves the pseudo-atom with the file's KB projectors, which is the Hamiltonian SIESTA uses in
the solid. SIESTA itself builds its PAOs from the semilocal potentials instead. The free atom is
self-consistent (PBE, partial core included). Each shell is confined at its radius as in the all-electron
basis: soft confinement, a taper to zero at :math:`r_c`, split-norm second zeta and perturbative polarisation.
Shells that are core in the all-electron basis but valence in the pseudopotential (Fe 3s3p, W 5s5p) keep the
template radius. Alternatively ``energy_shift_ev`` sets them from an energy shift.

From the PSML file
------------------

``make_ion_nc("Si.psml", "Si_skk.ion.nc", radii, basis="DZP")`` needs no SIESTA run. ``ion_from_psml`` builds the
pseudopotential tables as SIESTA 5.4 does (``atom.F``): its radial grid for PSML data
(:math:`r_i = 0.01(e^{0.001(i-1)} - 1)` Bohr, 50 Bohr), libpsml's degree-7 interpolation, its cutoff rules
(:math:`|rV_{loc} + 2Z_{val}| \ge 10^{-5}`, :math:`|\beta| > 10^{-6}`, :math:`\rho_c > 10^{-6}`), its
self-energy of the local charge and its construction of that charge (``chlocal``). The default shell layout
is SIESTA's: shells below SIESTA's valence principal quantum number are semicore and get one zeta, the
outermost shell is polarised, radii come from the energy shift. For Si, Fe, W and Pb (PseudoDojo) the
cutoffs equal SIESTA's, ``reduced_vlocal`` agrees to :math:`10^{-14}`, ``chlocal`` to :math:`10^{-7}`, the
projectors to :math:`10^{-4}` and the shell layout is the same.

SIESTA's equations of state depend on ``chlocal`` more than its role suggests: the short-range ion-ion
correction overlaps these charges on a coarse radial grid. A local charge that generates the local
potential exactly, on a table extended and tapered by one Bohr, moved V0 by -0.09 % (Si), +0.55 % (Fe) and
-0.35 % (W) in SIESTA, although accurate integrals give differences below 0.1 % for the same charges. The
export therefore reproduces SIESTA's construction, so that a PSML file gives the same results through
``make_ion_nc`` as through SIESTA itself.

Conventions
-----------

``make_ion_nc`` follows the all-electron basis by default, so the optimised radii mean the same thing in
both codes. Two SIESTA conventions differ from it. Both are available for comparison:

* ``split_convention="siesta"``: SIESTA's split-norm criterion compares the *square root* of the tail norm
  with ``PAO.SplitNorm``. The all-electron basis compares the tail norm itself, so its second zetas are
  harder (Si 3s split radius 2.98 instead of 3.96 Bohr at the same first-zeta radius).
* ``polarization="siesta"``: SIESTA's "perturbative" polarisation orbital is not the first-order response
  :math:`(H_{l+1} - \varepsilon)u_p = -r u_l`. Its Numerov form omits the grid factor
  :math:`(dr/di)^{3/2}` of the source, which weights it by :math:`(r + b)^{-3/2}`. The orbital is more
  compact (Si 3d: :math:`\langle r\rangle` 2.90 instead of 3.50 Bohr) and, in SIESTA, lower in energy.

``hard_confinement=True`` reproduces SIESTA's default hard wall without taper.

Validation
----------

With SIESTA's conventions and radii, the regenerated files reproduce SIESTA's own basis (SIESTA 5.4.2,
PseudoDojo, DZP; total energies from SIESTA itself):

=============================  ===================  ======================  ==============
System                         SIESTA's own PAOs    siesta_kokkos PAOs      difference
=============================  ===================  ======================  ==============
Si diamond, DZP                -230.0268 eV         -230.0161 eV            +10.7 meV
bcc Fe, DZP (moment)           -3409.6469 eV        -3409.7303 eV           -83 meV
                               (2.2130 muB)         (2.2143 muB)
Si, SZ                         -228.4448 eV         -228.4096 eV            +35 meV
Fe, SZ                         -3402.2179 eV        -3404.3843 eV           -2.17 eV
=============================  ===================  ======================  ==============

The first-zeta orbitals agree within 1-2 % (L2). The differences come from the KB-versus-semilocal
Hamiltonian, largest for Fe 4s, where the KB orbital is the better one in the solid.

Optimised radii in SIESTA: Si
-----------------------------

The radii from ``optimize_basis`` (DZP, frozen 1s2s2p, 0.2 GPa: 3s 6.19, 3p 7.55 Bohr; SIESTA's default
energy shift gives 5.39 and 6.84) were tested with SIESTA equations of state on the ACWF volumes. The
reference is the frozen-core tier3 equation of state, which has the same core as the pseudopotential:

.. list-table::
   :header-rows: 1

   * - SIESTA basis
     - :math:`\epsilon` vs frozen-core tier3
     - :math:`\epsilon` vs WIEN2k/FLEUR
     - V0 vs frozen core
   * - SIESTA's own DZP
     - 0.371
     - 0.349
     - +0.60 %
   * - exported, optimised radii, all-electron conventions
     - 0.303
     - 0.326
     - -0.48 %
   * - exported, optimised radii, SIESTA conventions
     - 0.453
     - 0.432
     - +0.73 %

The optimised basis is better than SIESTA's default, but only somewhat. At DZP size the basis error still
dominates, against the ACWF "good" threshold of 0.2 (``docs/design/siesta_ion_export_si_eos.json``,
``docs/design/bench_siesta_ion_eos.py``).

Larger bases: TZP and the confined-spectrum tiers
-------------------------------------------------

``make_ion_nc(..., nzeta={(3, 0): 3, (3, 1): 3})`` gives TZP (radii from ``optimize_basis`` with
``basis="TZP"``). ``make_ion_nc(..., tier=k)`` exports the convergeable confined-spectrum bases of
:doc:`basis_and_relativity`: for each l, the lowest :math:`N_l` eigenstates of the pseudo-atom in one sphere,
counted as for the all-electron tiers (Si tier3: s4p4d3f2g1, 54 orbitals). SIESTA cannot generate these
itself. SIESTA accepts up to g functions and 100 orbitals per atom, so tier3 fits for the transition metals
(Fe 76) but tier4 does not (Fe 101).

Si in SIESTA, same setting as above:

.. list-table::
   :header-rows: 1

   * - SIESTA basis
     - :math:`\epsilon` vs frozen-core tier3
     - :math:`\epsilon` vs WIEN2k/FLEUR
     - V0 vs WIEN2k/FLEUR
   * - SIESTA's own TZP
     - 0.473
     - 0.452
     - +0.74 %
   * - exported TZP, optimised radii
     - 0.387
     - 0.409
     - -0.62 %
   * - exported tier2 (s3p3d2f1)
     - 0.180
     - 0.156
     - +0.25 %
   * - exported tier3 (s4p4d3f2g1)
     - **0.017**
     - **0.017**
     - **-0.009 %**

With the tier3 export, the SIESTA equation of state matches the all-electron reference to within the ACWF
"excellent" threshold (0.06). The remaining difference is the pseudopotential's own error: for PseudoDojo Si
it is below 0.02. As in the all-electron code, TZP is no better than DZP; the tiers are the convergence path.

Transition and heavy metals: Fe, W, Pb
--------------------------------------

The same comparison for bcc Fe, bcc W and fcc Pb uses the protocol of the frozen-core runs: non-spin-polarised,
Fermi-Dirac 0.0045 Ry, the 0.10 1/Angstrom Gamma-centred mesh reduced by symmetry, 800 Ry
(``docs/design/siesta_ion_export_metals_eos.json``). The SIESTA build used here symmetrises the density
matrix only up to f functions, so the tier3 exports are made with ``lmax=3`` (Fe and W s5p4d4f3, 58
orbitals). For Si, dropping the g functions changes nothing (0.017 against the frozen core either way).

.. list-table::
   :header-rows: 1

   * - System
     - SIESTA's own DZP
     - tier3 export
     - tier3 export vs WIEN2k/FLEUR
   * - bcc Fe
     - 1.346 (V0 -2.8 %)
     - **0.021**
     - 0.052
   * - bcc W
     - 0.319
     - **0.009**
     - 0.112
   * - fcc Pb
     - 0.530
     - 0.171
     - 0.178

The first two columns give :math:`\epsilon` against the frozen-core tier3 equation of state. For Fe and W the
export reproduces the all-electron reference with the same frozen core. The W difference from WIEN2k/FLEUR is
the frozen 1s-4f core itself: the frozen-core all-electron EOS differs from WIEN2k/FLEUR by 0.12.

Pb does not improve from tier3 to tier4 (0.192), so its remaining 0.17 is the pseudopotential, not the basis
(B0 7 % too high). The Pb file of the local PseudoDojo 0.5 PSML set has its projectors shifted by one
channel. The pseudo-atom then finds a 6p ghost at -2.76 Ha, and SIESTA's own DZP has no minimum in the
ACWF volume range. Pb was therefore run with the PseudoDojo 0.4 fully relativistic PSML (its
scalar-relativistic set). An export with a confined-spectrum tier exposes such pseudopotential errors directly,
because the basis error is gone.

Plane-wave calculations with the same pseudopotentials (ACWF data, ABINIT) give the pseudopotential error
directly. V0 against WIEN2k/FLEUR:

.. list-table::
   :header-rows: 1

   * - System
     - SIESTA, tier3 export
     - ABINIT, PseudoDojo
   * - Si
     - -0.017 %
     - -0.050 %
   * - bcc Fe
     - +0.081 %
     - -0.135 %
   * - bcc W
     - +0.156 %
     - -0.045 %
   * - fcc Pb
     - -0.289 % (0.4, fully relativistic file)
     - -0.106 % (0.4, scalar-relativistic file)

For Si SIESTA matches the plane-wave value within 0.03 %. For Fe and W it is about 0.2 % larger. That
remainder is SIESTA's own (its integration grid, KB tables or the local-charge correction), not the basis.

