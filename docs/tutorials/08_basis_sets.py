# %% [markdown]
# # 8. Basis sets
#
# The basis consists of numerical atomic orbitals: a radial function times a real spherical harmonic, strictly
# zero beyond a cut-off radius. They are generated for each species from a free atom confined in a soft
# potential, with three handles (the same as in SIESTA):
#
# | Setting | SIESTA | Effect |
# |---|---|---|
# | `basis` | `PAO.BasisSize` | number of radial functions per valence shell; polarisation |
# | `energy_shift_ev` | `PAO.EnergyShift` | how far orbitals extend: smaller shift, longer orbitals |
# | `split_norm` | `PAO.SplitNorm` | radius of the second-zeta function |
#
# In contrast with SIESTA, the core shells are part of the basis (one radial function each).
#
# **You will learn** what a basis is made of, how the energy shift and the split norm act, and how to optimise
# the cut-off radii. Run time: about two minutes.

# %%
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

import siesta_kokkos as sk

BOHR = 0.529177210903
si = sk.bulk("diamond", 5.43, symbols=["Si"])
settings = sk.Settings(basis="DZP", kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5))


def show_basis(res):
    for sp in res.basis:
        print(f"{sp['label']}: {sp['orbitals_per_atom']} orbitals per atom")
        for r in sp["radial_functions"]:
            kind = "core" if r["core"] else f"zeta {r['zeta']}"
            print(f"   l = {r['l']}  {kind:7s} r_c = {r['rcut_bohr'] * BOHR:6.3f} Ang")


# %% [markdown]
# ## What the basis sizes contain

# %%
for basis in ["SZ", "DZ", "DZP", "TZP"]:
    r = sk.Calculation(si, replace(settings, basis=basis, forces=False, grid="light")).run()
    print(f"--- {basis}")
    show_basis(r)

# %% [markdown]
# * **SZ**: one radial function per occupied shell: 1s, 2s, 2p (core), 3s, 3p (valence).
# * **DZ**: a second radial function for each valence shell. It is built by the *split-norm* construction: it
#   coincides with the first one outside a smaller radius and is a smooth polynomial inside.
# * **DZP**: adds a polarisation shell with one more unit of angular momentum (3d for silicon), which lets the
#   valence orbitals deform in bonds.
# * **TZP**: a third radial function per valence shell.
#
# ## The energy shift
#
# The confinement is chosen so that each orbital's energy rises by `energy_shift_ev` relative to the free atom.
# A small shift gives long orbitals: a better (variationally lower) basis, but more neighbours, more non-zero
# matrix elements and a longer run.

# %%
rows = []
for shift in [0.5, 0.272, 0.136, 0.05, 0.02]:
    r = sk.Calculation(si, replace(settings, energy_shift_ev=shift)).run()
    rc = max(x["rcut_bohr"] for x in r.basis[0]["radial_functions"]) * BOHR
    rows.append((shift, rc, r.energy_ev, r.pressure_gpa, r.raw["nnz"], r.timings["total"]))
e_ref = rows[-1][2]
print(f"{'shift (eV)':>10s} {'max r_c (Ang)':>14s} {'E - E(0.02) (eV)':>17s} {'P (GPa)':>8s} {'non-zeros':>10s} {'time (s)':>9s}")
for shift, rc, e, p, nnz, t in rows:
    print(f"{shift:10.3f} {rc:14.3f} {e - e_ref:17.4f} {p:8.3f} {nnz:10d} {t:9.1f}")

fig, ax = plt.subplots(figsize=(4.8, 3.2))
ax.plot([x[1] for x in rows], [x[2] - e_ref for x in rows], "o-")
ax.set_xlabel("longest cut-off radius (Ang)")
ax.set_ylabel("E - E(shift 0.02 eV) (eV)")
fig.tight_layout()
plt.show()

# %% [markdown]
# The total energy falls steadily as the orbitals get longer, and the pressure changes by about 2 GPa between
# 0.136 eV (5 mHa) and 0.02 eV, the default for main-group elements: with $B_0 \approx 97$ GPa (tutorial 3),
# 2 GPa is about 2 % in volume, or 0.7 % in lattice constant. The pressure does not change monotonically, and the
# best shift differs between element classes, so the defaults were chosen per class from all-electron
# equations of state (user guide, *Accuracy*): 0.02 eV for main-group elements, 0.136 eV for 3d, 4d and 5d
# metals, 0.05 eV for lanthanides and actinides. **Check the energy shift for every new element**,
# by looking at the pressure or the lattice constant rather than the total energy; the price of a smaller shift
# is the growing number of non-zero matrix elements.
#
# ## The split norm
#
# `split_norm` is the fraction of the first-zeta orbital's norm carried by its tail beyond the second-zeta
# radius. A larger split norm gives a more compact second-zeta function:

# %%
for sn in [0.08, 0.15, 0.30, 0.50]:
    r = sk.Calculation(si, replace(settings, split_norm=sn)).run()
    z2 = [x["rcut_bohr"] * BOHR for x in r.basis[0]["radial_functions"] if not x["core"] and x["zeta"] == 2]
    print(f"split norm {sn:4.2f}: second-zeta radii {np.round(z2, 3)} Ang   E = {r.energy_ev:.4f} eV   "
          f"P = {r.pressure_gpa:6.3f} GPa")

# %% [markdown]
# A smaller split norm gives longer second-zeta functions and a lower energy; the pressure varies by about
# 1 GPa over this range. The default, 0.15 as in SIESTA, is a reasonable compromise rather than a converged
# value: for quantitative work compare with TZP or optimise the radii.

# %% [markdown]
# ## Optimising the cut-off radii
#
# Instead of a single energy shift for all orbitals, the radii can be optimised. Minimising the energy alone
# would make the orbitals ever longer; the **basis enthalpy** $H = E + P\,V_{\text{orb}}$ adds a penalty
# proportional to the volume of the orbitals, with a fictitious pressure $P$ that controls the trade-off
# (Junquera et al., Phys. Rev. B 64, 235111 (2001)). Here for water, starting from the default radii:

# %%
water = sk.molecule(["O", "H", "H"], [[0.0, 0.0, 0.119], [0.0, 0.763, -0.477], [0.0, -0.763, -0.477]])
opt = sk.Calculation(water, sk.Settings(basis="SZ", temperature_k=0.0)).optimize_basis(pressure_gpa=0.2,
                                                                                       max_evaluations=20)
names = ["O 2s", "O 2p", "H 1s"]
for n, a, b in zip(names, opt["initial_rcuts_bohr"], opt["optimal_rcuts_bohr"], strict=True):
    print(f"{n}: r_c {a * BOHR:5.3f} -> {b * BOHR:5.3f} Ang")
print(f"enthalpy {opt['initial_enthalpy_ev']:.4f} -> {opt['optimal_enthalpy_ev']:.4f} eV   "
      f"energy {opt['initial_energy_ev']:.4f} -> {opt['optimal_energy_ev']:.4f} eV   ({opt['n_evaluations']} evaluations)")

# %% [markdown]
# The optimiser lengthens the oxygen orbitals and lowers the energy by about 1 eV, the same direction as a
# smaller energy shift. (The optimised radii are reported; reusing them in later calculations is not yet
# exposed in the Python interface.)
#
# ## Exercises
#
# 1. Repeat the energy-shift series for the **lattice constant** of silicon (tutorial 3) with SZ and DZP. Which
#    matters more for $a_0$: the energy shift or the basis size?
# 2. For the O$_2$ molecule, find the bond length with DZP and TZP (tutorial 5). The experimental value is
#    1.208 Angstrom. How much does a smaller energy shift help?
# 3. Run the optimiser on water with a larger fictitious pressure (`pressure_gpa=1.0`). How do the radii change?
