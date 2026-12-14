Input keywords
==============

Inputs use SIESTA's FDF format. As in SIESTA, labels are case-insensitive and ``.``, ``-`` and ``_`` inside
labels are ignored (``PAO.BasisSize`` = ``pao-basis-size``); ``#``, ``!`` and ``;`` start comments; physical
values carry their unit (``5.43 Ang``, ``300 K``, ``0.02 eV``). Every keyword that is present but not used is
reported, by ``--check`` and at the top of the output. ``%include file`` inserts another file (relative to the
including one). A keyword given twice keeps its first value, as in SIESTA, with a warning.

Geometry
--------

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Keyword
     - Default
     - Meaning
   * - ``SystemName``, ``SystemLabel``
     - ``siesta_kokkos``
     - Title; prefix of the output files
   * - ``%block ChemicalSpeciesLabel``
     - required
     - ``index Z label`` per species; there are no pseudopotential files. Labels that start with the element
       symbol are kept, with ``-`` and ``.`` turned into ``_`` (``Fe-up`` becomes ``Fe_up``); other labels get
       the element in front (``Ox`` with Z = 8 becomes ``O_Ox``), so species with the same Z stay distinct
   * - ``NumberOfAtoms``, ``NumberOfSpecies``
     - (counted)
     - Checked against the blocks if given
   * - ``LatticeConstant``
     - (none)
     - Scale of ``LatticeVectors``; alone it defines a simple-cubic cell
   * - ``%block LatticeVectors``
     - (none)
     - Rows, in units of ``LatticeConstant``
   * - ``%block LatticeParameters``
     - (none)
     - ``a b c alpha beta gamma``
   * - ``AtomicCoordinatesFormat``
     - ``Bohr``
     - ``Bohr``/``NotScaledCartesianBohr``, ``Ang``/``Angstrom``/``NotScaledCartesianAng``,
       ``ScaledCartesian``/``LatticeConstant``, ``Fractional``/``ScaledByLatticeVectors``
   * - ``%block AtomicCoordinatesAndAtomicSpecies``
     - required
     - ``x y z species`` per atom
   * - ``SK.Periodic``
     - (auto)
     - Without a lattice the system is a molecule (no box, free-space electrostatics); ``SK.Periodic F``
       forces a molecule even if lattice vectors are given

Electronic structure
--------------------

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Keyword
     - Default
     - Meaning
   * - ``XC.Functional``, ``XC.Authors``
     - ``GGA``, ``PBE``
     - ``LDA`` with ``CA``/``PZ``, ``PW92``, ``VWN``; ``GGA`` with ``PBE``, ``PBEsol``; ``MGGA`` with ``r2SCAN``
   * - ``Spin``
     - ``non-polarized``
     - ``non-polarized``, ``polarized``, ``non-collinear``, ``spin-orbit`` (also the older ``SpinPolarized``,
       ``NonCollinearSpin``, ``SpinOrbit`` logicals)
   * - ``%block DM.InitSpin``
     - (none)
     - ``atom moment [theta phi]``; ``moment`` may be ``+``/``-``, the largest moment of the free atom (Hund's
       rule on the Madelung filling: Fe 4, O 2 mu_B). Needed to find magnetic solutions
   * - ``ElectronicTemperature``
     - ``300 K``
     - Fermi-Dirac smearing; default unit Ry as in SIESTA. Use ``0 K`` for molecules
   * - ``NetCharge``
     - ``0``
     - Positive removes electrons
   * - ``SK.Relativity``
     - ``zora``
     - ``none``, ``zora``, ``zora-soc`` (implied by ``Spin spin-orbit``)

Basis and accuracy
------------------

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Keyword
     - Default
     - Meaning
   * - ``PAO.BasisSize``
     - ``DZP``
     - ``SZ``, ``DZ``, ``DZP``, ``TZP`` for the valence; core shells always get one function. Also the
       convergeable confined-spectrum bases ``tier1`` .. ``tier4`` or ``s3p3d2f1`` (no FDF keyword for their
       radius; use ``basis_radius_ang`` in Python) (:doc:`basis_and_relativity`)
   * - ``PAO.EnergyShift``
     - ``0.02 eV`` main group; ``5 mHa`` 3d/4d/5d metals; ``0.05 eV`` lanthanides
     - Confinement; smaller is longer orbitals. A given value applies to all species
       (:doc:`basis_and_relativity`)
   * - ``PAO.SplitNorm``
     - ``0.15``
     - Second-zeta split norm
   * - ``DFTD3``
     - ``F``
     - Grimme DFT-D3 with Becke-Johnson damping and the three-body term (PBE, PBEsol, r2SCAN) through
       simple-dftd3; needs an engine built with it (``siesta_kokkos_run --info``: ``has_dftd3``). Python:
       ``dispersion="d3"``
   * - ``%block SK.ValenceRadii``
     - (energy shift)
     - First-zeta radii per species, one per valence shell: ``Si 3.5 4.2`` (Angstrom) or ``Si 6.6 7.9 Bohr``;
       e.g. the radii from ``Calculation.optimize_basis`` (Python: ``valence_radii_ang``). Not for the tier bases
   * - ``SK.Grid``
     - ``intermediate``
     - Integration grid: ``light``, ``intermediate``, ``tight``, ``really_tight`` (replaces ``MeshCutoff``)
   * - ``SK.HartreeLmax``
     - ``6``
     - Multipole order of the Hartree solver
   * - ``SK.HartreeBackend``
     - ``auto``
     - Where the Hartree point loops (SCF and forces) run: ``auto`` (the GPU on GPU builds, else the host),
       ``host`` or ``device``. Python: ``hartree_backend``
   * - ``SK.GridBackend``
     - ``auto``
     - Where the grid density and potential matrix run (collinear spin, LDA/GGA): ``auto`` (the GPU on GPU
       builds when the batch orbitals fit the grid cache, else the host), ``host`` or ``device``. Python:
       ``grid_backend``
   * - ``SK.EigenBackend``
     - ``auto``
     - Where the dense eigen-decompositions run: ``auto`` (cuSOLVER on the GPU in CUDA builds from 1024
       orbitals, else LAPACK), ``host`` (LAPACK) or ``device`` (cuSOLVER at every size). Python:
       ``eigen_backend``
   * - ``SK.EwaldEta``
     - automatic
     - Ewald splitting parameter of periodic cells in 1/Bohr. Results do not depend on it, only the cost of
       the Hartree solver. Python: ``ewald_eta``
   * - ``SK.GridCacheMB``
     - automatic
     - Memory in MiB for caching the orbital values on the integration grid. Without the cache they are
       re-evaluated in every density and potential-matrix call, and the GPU grid kernels need it. Default: a
       quarter of the memory the job may use (physical memory or the Slurm/cgroup limit). Python:
       ``grid_cache_mb``
   * - ``SK.FrozenCore``
     - ``F``
     - Freeze all core shells: their span stays occupied and the valence states are orthogonal to it
       (:doc:`basis_and_relativity`)
   * - ``%block SK.FrozenCoreElectrons``
     - (none)
     - Frozen core electrons per species, innermost (n, l) shells first: ``W 60`` freezes 1s-4f and keeps 5s5p
       variational, as the PseudoDojo W pseudopotential (valence 14). Use Z minus the valence charge of the
       pseudopotential being checked (Python: ``frozen_core_electrons``)
   * - ``%block kgrid.MonkhorstPack``
     - Gamma only
     - Diagonal ``n`` and the fourth column as shift; off-diagonal entries must be 0. Without a fourth column,
       even meshes are shifted by 0.5 (the Monkhorst-Pack mesh, much faster to converge for fcc and diamond
       lattices) and odd ones are Gamma-centred, except along the two in-plane vectors of a hexagonal
       lattice, which stay Gamma-centred (a shift there breaks the threefold axis); write ``0.0`` for a
       Gamma-centred even mesh (tutorial 2)

SCF and output
--------------

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Keyword
     - Default
     - Meaning
   * - ``MaxSCFIterations``
     - ``100``
     -
   * - ``SCF.DM.Tolerance`` (``DM.Tolerance``)
     - ``1e-5``
     - Largest density-matrix change
   * - ``SCF.H.Tolerance``
     - ``1e-5 Ha``
     - Largest Hamiltonian change (default unit eV)
   * - ``SCF.Mixer.Weight`` (``DM.MixingWeight``)
     - ``0.15``
     -
   * - ``SCF.Mixer.History`` (``DM.NumberPulay``)
     - ``8``
     -
   * - ``SCF.Mixer.Method``
     - ``Pulay``
     - ``Pulay``, ``Broyden``, ``ADIIS``
   * - ``SCF.Mix``
     - ``Hamiltonian``
     - ``Hamiltonian`` or ``density`` (density matrix); switches to ``density`` by itself when a spin channel
       is empty (an isolated H atom)
   * - ``SK.UseSymmetry``
     - ``T``
     - Crystal / magnetic symmetry
   * - ``SK.Forces``
     - ``T``
     - Compute forces and stress
   * - ``BandLinesScale``
     - ``pi/a``
     - ``pi/a`` or ``ReciprocalLatticeVectors``; any other value is an input error
   * - ``%block BandLines``
     - (none)
     - ``n k1 k2 k3 label`` per corner: ``n`` points from the previous corner to this one (first ``n`` = 1);
       every ``n`` must be at least 1; periodic structures only; writes ``<label>.bands``

Not used
--------

Everything else is reported as unused. Notable SIESTA keywords without effect here: ``MeshCutoff`` (use
``SK.Grid``), pseudopotential keywords, ``PAO.Basis`` blocks, ``MD.*`` (geometry optimisation is done from
Python, tutorial 5), ``DM.UseSaveDM`` and other restart options.
