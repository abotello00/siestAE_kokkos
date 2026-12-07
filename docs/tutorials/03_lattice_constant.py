# %% [markdown]
# # 3. Lattice constant and bulk modulus
#
# The equilibrium lattice constant is where the energy is lowest, or equivalently where the pressure vanishes.
# This tutorial computes the equation of state E(V) of silicon, fits it, and checks the result against the
# pressure from the analytical stress tensor.
#
# **You will learn** how to scan a structural parameter, fit an equation of state, and use the stress as an
# independent check. Run time: about two minutes.

# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

import siesta_kokkos as sk

settings = sk.Settings(basis="DZP", grid="intermediate", kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5))

# %% [markdown]
# ## Energy and pressure as a function of the lattice constant
#
# `Structure.scaled` applies a homogeneous strain; here we simply build the crystal at each lattice constant.

# %%
lattice = np.linspace(5.36, 5.56, 7)
runs = [sk.Calculation(sk.bulk("diamond", a, symbols=["Si"]), settings).run() for a in lattice]
volume = np.array([r.structure.volume_ang3 for r in runs]) / 2  # per atom
energy = np.array([r.energy_ev for r in runs]) / 2
pressure = np.array([r.pressure_gpa for r in runs])
for a, v, e, p in zip(lattice, volume, energy, pressure, strict=True):
    print(f"a = {a:.3f} Ang   V = {v:7.3f} Ang^3/atom   E = {e:.5f} eV/atom   P = {p:7.3f} GPa")

# %% [markdown]
# ## Birch-Murnaghan fit
#
# The third-order Birch-Murnaghan equation of state has four parameters: the equilibrium volume $V_0$, energy
# $E_0$, bulk modulus $B_0$ and its pressure derivative $B'_0$:
#
# $$ E(V) = E_0 + \frac{9 V_0 B_0}{16}\left\{\left[\left(\tfrac{V_0}{V}\right)^{2/3}-1\right]^3 B'_0
#   + \left[\left(\tfrac{V_0}{V}\right)^{2/3}-1\right]^2\left[6-4\left(\tfrac{V_0}{V}\right)^{2/3}\right]\right\}$$

# %%
EV_ANG3_GPA = 160.21766208


def birch_murnaghan(v, e0, v0, b0, bp):
    x = (v0 / v) ** (2.0 / 3.0) - 1.0
    return e0 + 9.0 * v0 * b0 / 16.0 * (x**3 * bp + x**2 * (6.0 - 4.0 * (v0 / v) ** (2.0 / 3.0)))


p0 = (energy.min(), volume[np.argmin(energy)], 0.5, 4.0)
(e0, v0, b0, bp), _ = curve_fit(birch_murnaghan, volume, energy, p0=p0)
a0 = (4.0 * 2 * v0) ** (1.0 / 3.0)  # 8 atoms in the conventional cubic cell of volume a^3
print(f"a0 = {a0:.4f} Ang   B0 = {b0 * EV_ANG3_GPA:.1f} GPa   B0' = {bp:.2f}")

# %% [markdown]
# ## The stress as a check
#
# The pressure printed by each run comes from the analytical stress tensor, an independent route: it is the
# derivative of the energy with respect to strain computed inside the code, not a finite difference. It
# should agree with $P = -dE/dV$ of the fitted curve, and vanish at $V_0$.

# %%
def bm_pressure(v):
    x = (v0 / v) ** (2.0 / 3.0)
    return 1.5 * b0 * (x**3.5 - x**2.5) * (1.0 + 0.75 * (bp - 4.0) * (x - 1.0)) * EV_ANG3_GPA


for v, p in zip(volume, pressure, strict=True):
    print(f"V = {v:7.3f}   P(stress) = {p:7.3f} GPa   P(fit) = {bm_pressure(v):7.3f} GPa")

a_p0 = np.interp(0.0, pressure[::-1], lattice[::-1])
print(f"lattice constant where the stress pressure vanishes: {a_p0:.4f} Ang (fit: {a0:.4f})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
vv = np.linspace(volume.min(), volume.max(), 200)
ax1.plot(volume, 1000 * (energy - e0), "o", label="calculated")
ax1.plot(vv, 1000 * (birch_murnaghan(vv, e0, v0, b0, bp) - e0), "-", label="Birch-Murnaghan")
ax1.set_xlabel("V (Ang$^3$/atom)")
ax1.set_ylabel("E - E$_0$ (meV/atom)")
ax1.legend()
ax2.plot(volume, pressure, "o", label="from stress")
ax2.plot(vv, bm_pressure(vv), "-", label="-dE/dV of fit")
ax2.axhline(0, color="0.6", lw=0.6)
ax2.set_xlabel("V (Ang$^3$/atom)")
ax2.set_ylabel("P (GPa)")
ax2.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# The two routes agree to a few hundredths of a GPa; the residual difference is the grid error of the stress
# (tutorial 2) and the finite fitting range.
#
# ## Comparison with experiment
#
# The experimental values are $a_0 = 5.431$ Angstrom and $B_0 \approx 98$ GPa. PBE is known to overestimate the
# lattice constant of silicon by about 0.7 % (complete-basis PBE: 5.47 Angstrom, about 88 GPa). The remaining
# difference to those numbers is the basis: DZP is not complete. Exercise 1 quantifies this.
#
# ## Exercises
#
# 1. Repeat the fit with `basis="TZP"` and with `basis="SZ"`. How do $a_0$ and $B_0$ move, and in which
#    direction does a larger basis push the lattice constant?
# 2. Use LDA (`xc="LDA"`) instead of PBE. LDA is known to underestimate lattice constants; is that what you
#    find?
# 3. Repeat the scan with `grid="tight"`. Which of $a_0$, $B_0$ and the stress pressure changes most?
