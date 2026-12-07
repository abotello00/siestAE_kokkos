# Analytical Semilocal/Meta-GGA XC and Dispersion

## TheoryNode: theory.xc_and_dispersion

Analytic gradients $\nabla\rho(\mathbf{r}_p)$ and kinetic energy density $\tau(\mathbf{r}_p) = \frac{1}{2}\sum_{\mu\nu} D_{\mu\nu}\nabla\phi_\mu\cdot\nabla\phi_\nu$ are evaluated directly on Becke quadrature points without finite-difference stencils. Integration by parts yields the exact variational XC matrix elements:
$$V^{\text{XC}}_{\mu\nu} = \sum_p w_p \left[ v_\rho \phi_\mu\phi_\nu + 2 v_\sigma \nabla\rho \cdot (\phi_\mu\nabla\phi_\nu + \phi_\nu\nabla\phi_\mu) + \frac{1}{2} v_\tau \nabla\phi_\mu\cdot\nabla\phi_\nu \right].$$

Device-native Kokkos XC kernels (PW92, PBE, PBEsol, r2SCAN) eliminate host transfers inside SCF and match `Libxc` to $\le 10^{-14}$ relative error. Dispersion corrections use C-native `simple-dftd3` for DFT-D3(BJ) (with ATM three-body $s_9=1$) and optional auxiliary-grid FFT `rVV10` on the smooth valence density.
