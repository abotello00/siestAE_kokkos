# Neutral-Atom Screening, Multipole Hartree, and Periodic Ewald

## TheoryNode: theory.multipole_hartree_and_ewald

Decomposing the total electron density around spherical neutral free-atom densities:
$$\rho(\mathbf{r}) = \sum_I \rho_I^{\text{free}}(\mathbf{r} - \mathbf{R}_I) + \delta\rho(\mathbf{r})$$
eliminates bare $-Z_I/r$ nuclear singularities via short-ranged screened neutral-atom potentials $V_I^{\text{free}}(r) = -Z_I/r + V_H[\rho_I^{\text{free}}](r)$.

The residual density is partitioned via Becke/SSF weights $\delta\rho_I = w_I\,\delta\rho$, projected onto real spherical harmonics $\delta\rho_{I,lm}(r)$ ($l \le l_{\text{hartree}}$), and solved per $(I, l, m)$ in $O(N_{\text{rad}})$:
$$\delta V_{I,lm}(r) = \frac{4\pi}{2l+1}\left[ r^{-(l+1)}\int_0^r r'^{l+2}\delta\rho_{I,lm}(r')\,dr' + r^l \int_r^\infty r'^{1-l}\delta\rho_{I,lm}(r')\,dr' \right].$$
Periodic long-range tails from exterior multipoles $q_{I,lm}$ are summed via periodic multipole Ewald summation (`ewald_lmax`) with $\eta$-invariant energy, forces, and virial stress.
