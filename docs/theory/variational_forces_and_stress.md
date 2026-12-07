# Variational Analytical Forces and Virial Stress Tensor

## TheoryNode: theory.variational_forces_and_stress

At fixed converged $(D, E)$, atomic forces $\mathbf{F}_I = -\partial E_{\text{KS}}/\partial\mathbf{R}_I$ and stress $\sigma_{\alpha\beta} = \frac{1}{\Omega}\partial E_{\text{KS}}/\partial\epsilon_{\alpha\beta}$ combine five variational contributions:
1. Two-center Pulay overlap $-\mathrm{Tr}[E\,\partial S/\partial\mathbf{R}_I]$ and kinetic $\mathrm{Tr}[D\,\partial T_{\text{nonrel}}/\partial\mathbf{R}_I]$.
2. Analytic orbital-on-grid and gradient/Hessian derivatives contracted with $V_{\text{eff}}$, $v_\sigma\nabla\rho$, $v_\tau$, and ZORA/SOC terms.
3. Multipole Hartree, neutral-atom $V_I^{\text{free}}$, and periodic Ewald real/reciprocal gradients.
4. Exact Becke/SSF partition-weight derivatives $\partial w_p/\partial\mathbf{R}_I$ and $\partial w_p/\partial\epsilon_{\alpha\beta}$.
5. Analytical DFT-D3(BJ) or `rVV10` dispersion forces and stresses.

Every component is verified individually against 4th-order finite differences at fixed $(D, E)$ to $\le 10^{-9}\text{ Ha/Bohr}$ ($\text{Ha/Bohr}^3$).
