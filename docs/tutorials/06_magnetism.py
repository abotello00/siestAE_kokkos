# %% [markdown]
# # 6. Magnetism: spin polarisation, starting moments, non-collinear spin
#
# With `spin="collinear"` (SIESTA: `Spin polarized`) the up- and down-spin densities are independent; with
# `spin="non-collinear"` the magnetisation can point in any direction at every point. A magnetic solution is
# found only if the SCF starts from a magnetic guess, set by **starting moments** (SIESTA: `%block DM.InitSpin`).
#
# **You will learn** how to obtain and check magnetic solutions for a molecule and a metal, and what
# non-collinear spin adds. Run time: about two minutes.

# %%
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

import siesta_kokkos as sk

# %% [markdown]
# ## The oxygen molecule
#
# O$_2$ has two unpaired electrons in its degenerate $\pi^*$ orbitals: its ground state is a triplet with a moment
# of 2 $\mu_B$. We compare a spin-unpolarised calculation, a spin-polarised one started from zero moments, and
# one started from 1 $\mu_B$ per atom.

# %%
o2 = sk.molecule(["O", "O"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.21]])
mol = sk.Settings(basis="DZP", temperature_k=0.0)
runs = {
    "unpolarised": sk.Calculation(o2, mol).run(),
    "polarised, start 0": sk.Calculation(o2.with_moments([0.0, 0.0]), replace(mol, spin="collinear")).run(),
    "polarised, start 1+1": sk.Calculation(o2.with_moments([1.0, 1.0]), replace(mol, spin="collinear")).run(),
}
e0 = runs["unpolarised"].energy_ev
for name, r in runs.items():
    print(f"{name:22s} E - E(unpolarised) = {r.energy_ev - e0:8.4f} eV   total moment = "
          f"{r.total_magnetic_moment[2]:6.3f} mu_B   per atom = {np.round(r.magnetic_moments[:, 2], 3)}")

# %% [markdown]
# Started from zero, the polarised calculation has nothing to break the symmetry between up and down spin and
# stays non-magnetic. Started from a magnetic guess it finds the triplet, about 1 eV lower in energy: the
# exchange energy gained by aligning the two $\pi^*$ electrons.
#
# **Check every magnetic calculation** by starting from different moments; the lowest-energy solution is the
# answer, and a solution that depends on the start is a warning sign.

# %% [markdown]
# ## Ferromagnetic iron
#
# Iron is a metal: it needs a dense k-mesh and a finite electronic temperature (here 1000 K) so that the
# occupations near the Fermi level are smooth.
#
# The default basis confinement depends on the element class (`energy_shift_ev`, SIESTA: `PAO.EnergyShift`):
# 0.136 eV (5 mHa) for 3d and 4d metals such as iron, 0.02 eV for main-group elements. The last cell of this
# section shows how much the pressure depends on it.

# %%
fe = sk.bulk("bcc", 2.83, symbols=["Fe"])
metal = sk.Settings(basis="DZP", kmesh=(8, 8, 8), temperature_k=1000.0)
nm = sk.Calculation(fe, metal).run()
fm = sk.Calculation(fe.with_moments([2.5]), replace(metal, spin="collinear")).run()
print(f"non-magnetic   E = {nm.energy_ev:.4f} eV")
print(f"ferromagnetic  E = {fm.energy_ev:.4f} eV   moment = {fm.total_magnetic_moment[2]:.3f} mu_B")
print(f"magnetic energy  {fm.energy_ev - nm.energy_ev:.3f} eV/atom")

# %% [markdown]
# The moment is close to the experimental 2.22 $\mu_B$. The spin-resolved density of states shows where it comes
# from: the exchange splitting of the 3d bands.

# %%
grid_e = np.linspace(-8.0, 4.0, 601)
dos = fm.dos(grid_e + fm.fermi_level_ev, sigma_ev=0.15)
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(grid_e, dos[0], label="up")
ax.plot(grid_e, -dos[1], label="down")
ax.axvline(0.0, color="0.5", ls=":")
ax.axhline(0.0, color="0.5", lw=0.5)
ax.set_xlabel("E - E$_F$ (eV)")
ax.set_ylabel("DOS (states / eV / atom)")
ax.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Moment and volume
#
# The moment of iron grows with the volume: the 3d bands get narrower and the exchange splitting wins.

# %%
for a in (2.75, 2.83, 2.91):
    r = sk.Calculation(sk.bulk("bcc", a, symbols=["Fe"]).with_moments([2.5]), replace(metal, spin="collinear")).run()
    print(f"a = {a:.2f} Ang   moment = {r.total_magnetic_moment[2]:.3f} mu_B   P = {r.pressure_gpa:7.2f} GPa")

# %% [markdown]
# The pressure at the experimental lattice constant is about +5 GPa: with a bulk modulus near 190 GPa the
# lattice constant of this basis is within one per cent of 2.83 Angstrom. Longer orbitals (0.02 eV) change the
# pressure by a few GPa:

# %%
loose = sk.Calculation(fe.with_moments([2.5]), replace(metal, spin="collinear", energy_shift_ev=0.02)).run()
print(f"energy shift 0.136 eV (default): P = {fm.pressure_gpa:7.2f} GPa")
print(f"energy shift 0.02 eV:            P = {loose.pressure_gpa:7.2f} GPa")

# %% [markdown]
# ## Non-collinear spin
#
# In a non-collinear calculation the moment is a vector. Without spin-orbit coupling the energy cannot depend on
# the direction of the magnetisation relative to the lattice: rotating all moments together is a symmetry.
# That is a useful check of the implementation:

# %%
nc = replace(metal, spin="non-collinear")
along_z = sk.Calculation(fe.with_moments([[0.0, 0.0, 2.5]]), nc).run()
along_x = sk.Calculation(fe.with_moments([[2.5, 0.0, 0.0]]), nc).run()
print("moment along z:", np.round(along_z.total_magnetic_moment, 4), "  E =", round(along_z.energy_ev, 6))
print("moment along x:", np.round(along_x.total_magnetic_moment, 4), "  E =", round(along_x.energy_ev, 6))
print(f"energy difference {1e6 * (along_x.energy_ev - along_z.energy_ev):.1f} micro-eV;"
      f"  collinear - non-collinear {1e6 * (fm.energy_ev - along_z.energy_ev):.1f} micro-eV")

# %% [markdown]
# The two directions agree to the SCF tolerance, and with the collinear result. With spin-orbit coupling
# (`spin="spin-orbit"`, tutorial 7) the direction would matter: that is the magnetocrystalline anisotropy,
# micro-eV to meV per atom, which needs very dense k-meshes.
#
# ## Exercises
#
# 1. Nickel (`sk.bulk("fcc", 3.52, symbols=["Ni"])`): find its moment (experiment 0.6 $\mu_B$). Does a start from
#    0.5 or from 2 $\mu_B$ give the same answer?
# 2. Antiferromagnetic chromium: build a simple-cubic cell with two Cr atoms at (0,0,0) and (a/2,a/2,a/2)
#    (a = 2.88 Angstrom), starting moments +2 and -2. Is the antiferromagnetic state lower than the
#    non-magnetic one, and what is the moment per atom?
# 3. Relax the O$_2$ bond length in the triplet and in the unpolarised state (tutorial 5). Which is longer, and
#    why?
