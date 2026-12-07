# %% [markdown]
# # Solutions to selected exercises
#
# Worked solutions, each self-contained. Run time: about three minutes.

# %%
from dataclasses import replace

import numpy as np

import siesta_kokkos as sk

# %% [markdown]
# ## Tutorial 1, exercise 1: a smaller basis
#
# With SZ silicon has 9 orbitals per atom (1s, 2s, 2p, 3s, 3p) instead of 18. The total energy rises, as the
# variational principle requires, and the pressure changes.

# %%
si = sk.bulk("diamond", 5.43, symbols=["Si"])
dzp = sk.Calculation(si, sk.Settings(basis="DZP", kmesh=(4, 4, 4))).run()
sz = sk.Calculation(si, sk.Settings(basis="SZ", kmesh=(4, 4, 4))).run()
print(f"orbitals {dzp.n_orbitals} -> {sz.n_orbitals}   E(SZ) - E(DZP) = {sz.energy_ev - dzp.energy_ev:.3f} eV   "
      f"P {dzp.pressure_gpa:.2f} -> {sz.pressure_gpa:.2f} GPa")

# %% [markdown]
# ## Tutorial 3, exercise 2: LDA lattice constant
#
# LDA binds more strongly than PBE and gives smaller lattice constants. A three-point fit is enough to see it.

# %%
def lattice_constant(xc, a_values=(5.34, 5.40, 5.46, 5.52)):
    s = sk.Settings(xc=xc, basis="DZP", kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5))
    e = [sk.Calculation(sk.bulk("diamond", a, symbols=["Si"]), s).run().energy_ev for a in a_values]
    c = np.polyfit(a_values, e, 3)
    r = np.roots(np.polyder(c))
    return float(np.real(r[np.argmin(np.abs(r - np.mean(a_values)))]))


a_lda, a_pbe = lattice_constant("LDA"), lattice_constant("PBE")
print(f"a0: LDA {a_lda:.4f} Ang   PBE {a_pbe:.4f} Ang   experiment 5.431 Ang")

# %% [markdown]
# ## Tutorial 4, exercise 1: diamond
#
# Diamond, like silicon, has an indirect gap: the valence-band maximum is at Gamma and the conduction-band
# minimum along Gamma-X, closer to X than in silicon.

# %%
c = sk.Calculation(sk.bulk("diamond", 3.567, symbols=["C"]),
                   sk.Settings(basis="DZP", kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5)))
res = c.run(bands=sk.BandPath.from_labels("fcc", "G-X", n_points=40))
e = res.bands.energies_ev[0] - res.bands.fermi_level_ev
n_occ = int(round(res.n_electrons / 2))
vb, cb = e[:, n_occ - 1], e[:, n_occ]
i_c = int(np.argmin(cb))
print(f"VBM {vb.max():.3f} eV at Gamma;  CBM {cb[i_c]:.3f} eV at {i_c / (len(cb) - 1):.2f} of Gamma-X;  "
      f"indirect gap {cb[i_c] - vb.max():.2f} eV (PBE literature about 4.1 eV, experiment 5.5 eV)")

# %% [markdown]
# ## Tutorial 5, exercise 1: atomisation energy of water
#
# The atoms are open-shell: O has two unpaired 2p electrons (moment 2) and H one (moment 1). They are computed
# as non-periodic single atoms with collinear spin. For hydrogen the spin-down channel is empty; the engine
# notices and mixes the density matrix instead of the Hamiltonian (Hamiltonian mixing does not converge for a
# single fully polarised electron), which `raw["mixing_mode"]` reports.

# %%
mol = sk.Settings(basis="DZP", temperature_k=0.0)
spin = replace(mol, spin="collinear")
water = sk.molecule(["O", "H", "H"], [[0.0, 0.0, 0.119], [0.0, 0.763, -0.477], [0.0, -0.763, -0.477]])
e_w = sk.Calculation(water, mol).run().energy_ev
o = sk.Calculation(sk.molecule(["O"], [[0, 0, 0]]).with_moments([2.0]), spin).run()
h = sk.Calculation(sk.molecule(["H"], [[0, 0, 0]]).with_moments([1.0]), spin).run()
print(f"moments: O {o.total_magnetic_moment[2]:.2f}  H {h.total_magnetic_moment[2]:.2f} mu_B   "
      f"converged: O {o.converged}, H {h.converged}   mixing for H: {h.raw['mixing_mode']}")
print(f"atomisation energy {o.energy_ev + 2 * h.energy_ev - e_w:.2f} eV   "
      "(experiment 10.1 eV without zero-point energy; PBE with a complete basis about 10.2 eV)")

# %% [markdown]
# The DZP value is too large: a finite basis describes the molecule better than the isolated atoms, because
# each atom in the molecule borrows the orbitals of its neighbours (basis-set superposition error).

# %% [markdown]
# ## Tutorial 6, exercise 1: nickel
#
# Started from 0.5 and from 2 $\mu_B$, the calculation ends at the same moment.

# %%
ni = sk.bulk("fcc", 3.52, symbols=["Ni"])
metal = sk.Settings(spin="collinear", basis="DZP", kmesh=(8, 8, 8), temperature_k=1000.0)
for m0 in (0.5, 2.0):
    r = sk.Calculation(ni.with_moments([m0]), metal).run()
    print(f"start {m0:.1f} mu_B -> moment {r.total_magnetic_moment[2]:.3f} mu_B   E = {r.energy_ev:.4f} eV")

# %% [markdown]
# The experimental moment is 0.6 $\mu_B$.

# %% [markdown]
# ## Tutorial 7, exercise 1: relativistic gold

# %%
au_nr = {(n, l): e for n, l, e in sk.free_atom("Au", relativistic=False)["shells"]}
au_zo = {(n, l): e for n, l, e in sk.free_atom("Au")["shells"]}
print(f"Au 6s: non-relativistic {au_nr[(6, 0)]:.3f} eV   ZORA {au_zo[(6, 0)]:.3f} eV")
print(f"Au 5d: non-relativistic {au_nr[(5, 2)]:.3f} eV   ZORA {au_zo[(5, 2)]:.3f} eV")
print(f"5d-6s gap: {au_nr[(6, 0)] - au_nr[(5, 2)]:.3f} eV -> {au_zo[(6, 0)] - au_zo[(5, 2)]:.3f} eV")

# %% [markdown]
# Relativity stabilises the 6s level by several eV and destabilises the 5d level, bringing them close
# together. In the metal this lowers the energy of the 5d -> 6s interband transitions into the visible range:
# blue light is absorbed and gold looks yellow. Silver, with weaker relativistic effects, absorbs only in the
# ultraviolet.
