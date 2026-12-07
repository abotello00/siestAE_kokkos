# Multi-Center Becke/SSF Quadrature and Spatial Batching

## TheoryNode: theory.becke_grid_and_batching

To resolve $1s$ nuclear cusps without the $Z^2$ uniform Cartesian mesh cutoff wall, real-space integration uses atom-centered logarithmic radial shells crossed with adaptive angular Lebedev orders. Global weights combine spherical weights with smooth Stratmann–Scuseria–Frisch (SSF) partition-of-unity weights:
$$w_p = w_I(\mathbf{r}_p)\, w_p^{\text{rad}}\, w_p^{\text{ang}}, \qquad w_I(\mathbf{r}) = \frac{P_I(\mathbf{r})}{\sum_J P_J(\mathbf{r})}, \qquad \sum_I w_I(\mathbf{r}) = 1.$$

For GPU performance (D-002), quadrature points are grouped spatially into compact tiles $b$ of size $B \sim 64\text{--}256$ sharing an active orbital list $\mathcal{A}_b$ ($|\mathcal{A}_b| = M_b$). Forming $\Phi_b \in \mathbb{R}^{M_b \times B}$ once per batch enables contention-free BLAS-3 GEMMs (`KokkosBatched` / vendor BLAS):
$$W_b = D_{\mathcal{A}_b \mathcal{A}_b}\Phi_b, \qquad \rho_p = \sum_{\mu \in \mathcal{A}_b} \Phi_{b,\mu p} W_{b,\mu p}, \qquad H_{\mathcal{A}_b\mathcal{A}_b} \mathrel{+}= \Phi_b \operatorname{diag}(w_p V_p)\Phi_b^T.$$
