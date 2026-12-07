# Physics-Informed Adaptive SCF and Post-SCF `DM_out` Contract

## TheoryNode: theory.adaptive_scf_and_dm_out

Cold-start mixing parameters are selected from `scf_params` physical descriptors ($\kappa_\varepsilon$, $d/f$-shell stiffness, vacuum fraction). Mixers include Scale-Invariant Multiplicative Tikhonov–Pulay (default), Johnson Modified Broyden, ADIIS-to-Pulay, and decoupled charge/spin preconditioning (`w_spin` $\approx 1.5\, w_{\text{charge}}$), with deterministic $N=1$ scalar Gram SVD handling.

A closed-loop adaptive trust-region controller maintains a stationary metric $G = w_{\text{base}}I$ during early Krylov build, backs off by $0.65\times$ on severe residual spikes, quarantines history after 3 consecutive spikes, and enforces monotonically non-increasing temperature annealing. Upon convergence, a mandatory fresh non-mixed post-SCF pass from `DM_out` computes `final_post_scf_free_e` (`dm_out_recomputed = true`), kept strictly distinct from `last_scf_free_e`.
