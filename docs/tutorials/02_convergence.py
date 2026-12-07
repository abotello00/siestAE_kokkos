# %% [markdown]
# # 2. Convergence: grid, k-points, basis
#
# Three numerical parameters control the accuracy of a calculation:
#
# * the **integration grid** (`SK.Grid`): atom-centred radial x angular grids on which the density, the
#   exchange-correlation potential and the Hartree potential are evaluated;
# * the **k-point mesh** (`kgrid.MonkhorstPack`): sampling of the Brillouin zone in a crystal;
# * the **basis** (`PAO.BasisSize`): how many radial functions describe each valence shell.
#
# This tutorial converges each of them for bulk silicon and shows the most important practical fact: energy
# *differences* converge much faster than total energies.
#
# **You will learn** how to run series of calculations, what converges how fast, and how to choose settings.
# Run time: about three minutes.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

import siesta_kokkos as sk

base = sk.Calculation(sk.bulk("diamond", 5.43, symbols=["Si"]),
                      sk.Settings(basis="DZP", kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5)))

# %% [markdown]
# ## The integration grid
#
# There is no plane-wave cutoff and no real-space mesh spacing: every atom carries its own radial grid
# (dense near the nucleus, where the core orbitals vary fastest) times a Lebedev angular grid, and Becke weights
# partition space between atoms. Four tiers are available. We compute the energy at two lattice constants and
# look at the total energies and at their difference.

# %%
rows = []
for grid in ["light", "intermediate", "tight", "really_tight"]:
    t0 = time.time()
    e = [base.with_structure(sk.bulk("diamond", a, symbols=["Si"])).with_settings(grid=grid).run()
         for a in (5.43, 5.48)]
    rows.append((grid, e[0].energy_ev, e[1].energy_ev - e[0].energy_ev, e[0].pressure_gpa, e[0].n_grid_points,
                 time.time() - t0))
ref = rows[-1]
print(f"{'grid':14s} {'E(5.43) - ref (meV)':>20s} {'dE(5.48-5.43) - ref (meV)':>27s} {'P (GPa)':>9s} "
      f"{'points':>8s} {'time (s)':>9s}")
for g, e0, de, p, npts, t in rows:
    print(f"{g:14s} {1000 * (e0 - ref[1]):20.3f} {1000 * (de - ref[2]):27.3f} {p:9.3f} {npts:8d} {t:9.1f}")

# %% [markdown]
# The total energy changes by up to about 0.1 eV between tiers, but the energy difference between the two
# lattice constants - the quantity that determines the lattice constant - is converged to about 10 meV with
# `light` and to about 1 meV with `intermediate`. The errors of the grid are mostly in the core region, and
# they are nearly the same in both calculations, so they cancel. The pressure is more demanding: `light` is
# off by more than 1 GPa, `intermediate` by a few hundredths.
#
# **Rule:** compare energies only between calculations with the same grid, basis and k-mesh. `intermediate`
# (the default) is good for most work; use `tight` for accurate forces and stress (equations of state,
# phonons) and `really_tight` only to check convergence.

# %% [markdown]
# ## k-points
#
# Silicon is an insulator, so a modest mesh should suffice. We use the `light` grid to make the series cheap:
# the k-point convergence does not depend on the grid. Two families of meshes are compared: **Gamma-centred**
# (`kshift=(0, 0, 0)`, which contains Gamma) and **shifted** by half a mesh spacing (`kshift=(0.5, 0.5, 0.5)`,
# the original Monkhorst-Pack choice; in an `.fdf` file it is the fourth column of
# `%block kgrid.MonkhorstPack`). Without an explicit `kshift`, even meshes are shifted and odd ones
# Gamma-centred.

# %%
light = base.with_settings(grid="light")
ref = light.with_settings(kmesh=(10, 10, 10), kshift=(0.5, 0.5, 0.5)).run()
meshes = [2, 4, 6, 8]
series = {}
for name, shift in (("Gamma-centred", (0.0, 0.0, 0.0)), ("shifted", (0.5, 0.5, 0.5))):
    series[name] = [light.with_settings(kmesh=(n, n, n), kshift=shift).run() for n in meshes]
    for n, r in zip(meshes, series[name], strict=True):
        print(f"{name:14s} {n}x{n}x{n}: {len(r.kpoints):3d} irreducible k   "
              f"E - E_ref = {1000 * (r.energy_ev - ref.energy_ev):9.3f} meV   P = {r.pressure_gpa:7.3f} GPa")

fig, ax = plt.subplots(figsize=(5, 3.2))
for name, rs in series.items():
    ax.semilogy([len(r.kpoints) for r in rs], [max(1e-3, abs(1000 * (r.energy_ev - ref.energy_ev))) for r in rs],
                "o-", label=name)
ax.set_xlabel("irreducible k-points")
ax.set_ylabel("|E - E_ref| (meV)")
ax.set_title("Si: k-point convergence")
ax.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# The shifted meshes win by a large margin: with a similar number of irreducible k-points, 4x4x4 shifted is
# converged to a few meV and 6x6x6 shifted to a small fraction of a meV, while the Gamma-centred 4x4x4 is still
# off by about 0.2 eV and its pressure by more than 1 GPa. For fcc and diamond lattices, Gamma-centred even
# meshes sample the zone badly; the shifted ones avoid the high-symmetry points with small weights. This is why
# even meshes are shifted by default. (Tutorial 1 asked for a Gamma-centred mesh explicitly, with `0.0` in the
# fourth column. Band structures are a separate, non-self-consistent step and do not need Gamma in the mesh.)
#
# Metals need denser meshes and a finite electronic temperature (tutorial 6).

# %% [markdown]
# ## The basis
#
# Each valence shell gets one (SZ), two (DZ) or three (TZ) radial functions; DZP and TZP add polarisation
# functions with one more unit of angular momentum. The core shells always have one function each: their shape
# hardly changes in the solid.

# %%
bres = {}
for basis in ["SZ", "DZ", "DZP", "TZP"]:
    r = base.with_settings(basis=basis).run()
    bres[basis] = r
    print(f"{basis:4s} {r.n_orbitals:3d} orbitals   E = {r.energy_ev:14.4f} eV   P = {r.pressure_gpa:7.3f} GPa"
          f"   gap = {r.band_gap():.3f} eV   time = {r.timings['total']:.1f} s")

# %% [markdown]
# Unlike the grid, the basis error does **not** cancel well: a larger basis lowers the energy (the variational
# principle) and changes the pressure, i.e. the equilibrium lattice constant. Polarisation functions (the step
# DZ -> DZP) matter most for bonding. DZP is the usual production choice; check important results with TZP.

# %% [markdown]
# ## Summary
#
# | Parameter | Converges | Typical choice |
# |---|---|---|
# | `SK.Grid` | fast for energy differences | `intermediate`; `tight` for stress |
# | k-mesh | exponentially for insulators | shifted mesh; check with the next mesh up |
# | basis | slowly, variationally | DZP; TZP to check |
#
# ## Exercises
#
# 1. Repeat the grid series for the **pressure** alone. Which tier do you need for 0.1 GPa accuracy?
# 2. Converge the **gap on the mesh** (`r.band_gap()`) with the shifted meshes. Why does it converge to a
#    larger value than the true indirect gap of tutorial 4?
# 3. Take aluminium (`sk.bulk("fcc", 4.05, symbols=["Al"])`), a metal, and repeat the k-point series at 300 K
#    and at 3000 K electronic temperature. Which converges faster, and what is the price?
