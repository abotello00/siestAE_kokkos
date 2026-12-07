# Native Crystal & Magnetic Symmetry (`spglib`) and Irreducible-Atom Grids

## TheoryNode: theory.native_symmetry

Space and Shubnikov Type I–IV magnetic groups are obtained directly from `spglib` (`spg_get_dataset`, `spg_get_magnetic_dataset`, `spg_get_stabilized_reciprocal_mesh`). Real-harmonic rotation matrices $D^l(S)$ ($l \le l_{\text{hartree}}$) are constructed via overdetermined Fibonacci-sphere least squares ($N_{\text{probes}} \ge (2l_{\max}+1)^2$) alongside Shepperd $SU(2)$ spinor maps for `nspin = 8`.

The static Kokkos projection operator $\mathcal{P}_{\text{sym}}$ satisfies $\mathcal{P}_{\text{sym}}^2 = \mathcal{P}_{\text{sym}}$ and $\mathrm{Tr}[\mathcal{P}_{\text{sym}}(D)S] = \mathrm{Tr}[DS]$. Because Becke grids are atom-centered, evaluating quadrature, XC, and 1D radial Poisson only on symmetry-irreducible atoms and unfolding multipoles via $q_{J,lm} = \sum_{m'} D^l_{mm'}(S) q_{I,lm'}$ reduces grid/Hartree cost by up to $|G|\times$ with zero Cartesian eggbox noise.
