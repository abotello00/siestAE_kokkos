# All-Electron Confined NAOs, Atomic ZORA, and ZORA-SOC

## TheoryNode: theory.ae_nao_and_zora

Strictly localized Numerical Atomic Orbitals (NAOs) have the form:
$$\phi_{nl\zeta m}(\mathbf{r}) = \frac{u_{nl\zeta}(r)}{r} Y_{lm}(\hat{\mathbf{r}})$$
and vanish identically for $r \ge r_c$. Radial functions are solved on a logarithmic mesh $r_i = r_0 \exp(ih)$ ($r_0 \approx 10^{-5}/Z$, $h \approx 0.01\text{--}0.02$) and spline-interpolated in reduced form $R_{nl\zeta}(r)/r^l$.

Confined valence and split-valence orbitals apply Junquera's smooth soft-confinement potential:
$$V_{\text{conf}}(r) = V_0 \frac{\exp(-r_c / (r - r_i))}{r_c - r}, \qquad r_i < r < r_c.$$

Scalar-relativistic **atomic ZORA** (default) preserves strict Hermiticity and locality using a fixed potential built from the neutral free-atom potentials $V_I = V_I^{\text{free}}(|\mathbf{r} - \mathbf{R}_I|)$. It is the own-atom-weighted combination (D-020)
$$V_{\text{at}}(\mathbf{r}) = \frac{\sum_I V_I^3}{\sum_I V_I^2} = V_A + O\!\left(V_B^2/V_A\right) \quad \text{near nucleus } A,$$
not the plain superposition $\sum_I V_I$: ZORA energies are not invariant under a constant potential shift (the deep-core energy changes by about $\Delta V\,\varepsilon/c^2$ per electron), so the tails of neighbouring atoms at a heavy core would make the core energy depend on the interatomic distances and distort equations of state (bcc W: -3.6 % in V0 with the superposition, -0.3 % with the weighted potential, against WIEN2k/FLEUR). Forces and stress include $\partial V_{\text{at}}/\partial V_I = (3V_I^2 - 2V_I V_{\text{at}})/\sum_J V_J^2$.
$$T^{\text{ZORA}}_{\mu\nu} = \int \frac{c^2}{2c^2 - V_{\text{at}}(\mathbf{r})} \nabla\phi_\mu(\mathbf{r}) \cdot \nabla\phi_\nu(\mathbf{r})\,d\mathbf{r}.$$
Two-component **ZORA-SOC** (`nspin = 8`) adds:
$$\mathbf{H}^{\text{SO}}_{\mu\nu} = \int \frac{c^2}{(2c^2 - V_{\text{at}}(\mathbf{r}))^2} \phi_\mu(\mathbf{r})\, \boldsymbol{\sigma} \cdot (\nabla V_{\text{eff}} \times \mathbf{p})\phi_\nu(\mathbf{r})\,d\mathbf{r}.$$
A ZORA-SOC basis carries, besides the scalar functions, the $j = l - 1/2$ solution of the radial ZORA equation for the occupied valence p shells (D-018) and for every core shell with $l \ge 1$ (`soc_core_j_half`, default on), each orthogonalised to the functions of its shell. Without the core ones the $2p_{1/2} \ldots 5p_{1/2}$ spinors of a heavy atom share one scalar radial function (Bi atom 1.2 keV too high), and neighbouring basis functions with weight at the nucleus lower that error by a distance-dependent amount: a spin-orbit superposition error that put +132 GPa on Bi$_2$Se$_3$ (OPEN_ISSUES A14).
