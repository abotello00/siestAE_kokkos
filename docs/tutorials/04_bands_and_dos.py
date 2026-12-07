# %% [markdown]
# # 4. Band structure, density of states and core levels
#
# The self-consistent calculation gives eigenvalues only on the k-mesh. A band structure needs them along lines
# between high-symmetry points: they are computed from the converged Hamiltonian, without further SCF
# iterations. Because the calculation is all-electron, the spectrum also contains the core levels.
#
# **You will learn** how to compute and plot bands, find a band gap and decide whether it is direct, compute a
# density of states, and read core-level energies. Run time: about one minute.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import siesta_kokkos as sk

WORK = Path("work/04")
WORK.mkdir(parents=True, exist_ok=True)
si = sk.Calculation(sk.bulk("diamond", 5.43, symbols=["Si"]),
                    sk.Settings(basis="DZP", kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5)))

# %% [markdown]
# ## Bands along a path
#
# `BandPath.from_labels` knows the high-symmetry points of the common lattices (here fcc: L, Gamma, X, W, K).
# The path is sampled with points spaced proportionally to the length of each segment.

# %%
path = sk.BandPath.from_labels("fcc", "L-G-X-W-K-G", n_points=120)
res = si.run(bands=path)
bands = res.bands
print("k-points on the path:", len(bands.x), "  bands:", bands.energies_ev.shape[2])

ax = bands.plot(window_ev=(-13.0, 6.0))
ax.set_title("Si, PBE, DZP")
plt.show()

# %% [markdown]
# ## The band gap
#
# The valence-band maximum is at Gamma. The conduction-band minimum is not at a high-symmetry point but along
# Gamma-X: silicon has an **indirect** gap.

# %%
e = bands.energies_ev[0] - bands.fermi_level_ev
n_occ = int(round(res.n_electrons / 2))  # doubly occupied bands, core included
vb, cb = e[:, n_occ - 1], e[:, n_occ]
i_v, i_c = int(np.argmax(vb)), int(np.argmin(cb))
print(f"valence-band maximum   {vb[i_v]:7.3f} eV at k = {np.round(bands.kpoints[i_v], 3)}")
print(f"conduction-band minimum {cb[i_c]:7.3f} eV at k = {np.round(bands.kpoints[i_c], 3)}")
i_g = int(np.argmin(np.abs(bands.x - bands.ticks[1])))  # Gamma is the second corner of the path
print(f"indirect gap {cb[i_c] - vb[i_v]:.3f} eV   direct gap at Gamma {cb[i_g] - vb[i_g]:.3f} eV")

# %% [markdown]
# The experimental gap is 1.17 eV; semilocal functionals such as PBE underestimate band gaps by a well-known
# amount (PBE gives about 0.6 eV for silicon with a converged basis). The Kohn-Sham gap is not a
# quasi-particle gap.

# %% [markdown]
# ## Density of states
#
# A density of states needs a dense, uniform sampling of the whole zone. We run on an 8x8x8 mesh and broaden
# each eigenvalue with a Gaussian. Only the valence and low conduction bands are shown.

# %%
dense = si.with_settings(kmesh=(8, 8, 8), grid="light").run()
grid_e = np.linspace(-14.0, 6.0, 801)
dos = dense.dos(grid_e + dense.fermi_level_ev, sigma_ev=0.15)[0]
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(grid_e, dos)
ax.axvline(0.0, color="0.5", ls=":")
ax.set_xlabel("E - E$_F$ (eV)")
ax.set_ylabel("DOS (states / eV / cell)")
fig.tight_layout()
plt.show()
occ = grid_e <= 0
print("electrons in the valence-band window:", round(float(np.trapezoid(dos[occ], grid_e[occ])), 2))

# %% [markdown]
# The integral over the valence bands gives 8: the four valence electrons of each of the two atoms. The other
# 20 electrons per cell are in the core levels, far below.

# %% [markdown]
# ## Core levels
#
# The lowest eigenvalues are the 1s, 2s and 2p states of the two atoms. They have essentially no dispersion:
# the core orbitals of neighbouring atoms do not overlap.

# %%
ev = res.eigenvalues_ev[0] - res.fermi_level_ev  # (k, band)
for name, idx in (("1s", [0, 1]), ("2s", [2, 3]), ("2p", list(range(4, 10)))):
    sub = ev[:, idx]
    print(f"Si {name}: {sub.mean():10.3f} eV relative to E_F;  spread over k-points and atoms "
          f"{1000 * (sub.max() - sub.min()):6.2f} meV")

# %% [markdown]
# Kohn-Sham eigenvalues are not binding energies: they miss the relaxation of the other electrons when a core
# hole is created. The measured Si 2p binding energy relative to the Fermi level is about 99 eV; the
# eigenvalue here is about 9 eV smaller. Differences between core levels of the same element in different
# environments (chemical shifts) are much better described than their absolute positions.
#
# The 2p level here is not split: spin-orbit coupling is not included in the scalar-relativistic (ZORA)
# treatment used by default. Tutorial 7 turns it on.
#
# ## The same from an input file
#
# With `%block BandLines` in the input, `siesta-kokkos` writes `<label>.bands` in SIESTA's format, readable by
# SIESTA's `gnubands` utility. `examples/si_bulk/si.fdf` has an example.

# %% [markdown]
# ## Exercises
#
# 1. Compute the band structure of diamond (`sk.bulk("diamond", 3.567, symbols=["C"])`). Is its gap direct or
#    indirect, and where is the conduction-band minimum?
# 2. Gallium arsenide: `sk.bulk("zincblende", 5.65, symbols=["Ga", "As"])`. Is the gap direct? Compare the
#    Ga 3d levels with the Si core levels: how far below the valence band are they?
# 3. Recompute the silicon bands with `basis="SZ"`. Which bands change most, and why?
