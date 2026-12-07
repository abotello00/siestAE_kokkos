# Units, Lattice Geometry, and Immutable State Contracts

## TheoryNode: theory.units_and_geometry

All internal quantities in `siesta_kokkos` use **Hartree atomic units**:
- Length: Bohr ($a_0 = 0.529177210903\text{ \AA}$)
- Energy: Hartree ($E_h = 27.211386245988\text{ eV} = 2\text{ Ry}$)
- Electron charge $|e| = 1$, electron mass $m_e = 1$, reduced Planck constant $\hbar = 1$
- Speed of light: $c = 1/\alpha \approx 137.035999084$
- Basis-enthalpy pressure conversion: $1\text{ GPa} = 9.2489 \times 10^{-4}\text{ eV/Bohr}^3$

Crystal lattice vectors are stored column-major in $\mathbf{A} = [\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3] \in \mathbb{R}^{3\times 3}$ so Cartesian coordinates satisfy $\mathbf{r} = \mathbf{A}\mathbf{f}$ and reciprocal lattice vectors satisfy:
$$\mathbf{A}^T \mathbf{B} = 2\pi \mathbf{I}_3, \qquad \Omega = |\det(\mathbf{A})| > 0.$$
All sparse graph offsets (`SparsePattern`) and real-space quadrature batch offsets (`GridBatchPlan`) use signed 64-bit integers (`int64_t`) from Commit 1 to eliminate the $2^{31}$ cap encountered on large cells.
