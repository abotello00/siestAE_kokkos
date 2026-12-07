# %% [markdown]
# # 5. Molecules: forces, geometry relaxation, vibrations
#
# In a plane-wave or SIESTA calculation a molecule sits in a large periodic box whose size must be converged.
# Here the integration grids and the electrostatics are atom-centred and free-space, so a molecule is simply a
# structure without lattice vectors: no box, no spurious interaction with periodic images.
#
# The code computes single points; a geometry relaxation is a few lines of Python around them, using the
# analytical forces.
#
# **You will learn** how to set up a molecule, use forces with an external optimiser, see the effect of the
# basis on a bond length, and compute a vibrational frequency. Run time: about three minutes.

# %%
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

import siesta_kokkos as sk

settings = sk.Settings(basis="DZP", temperature_k=0.0, symmetry=False)
water = sk.molecule(["O", "H", "H"], [[0.0, 0.0, 0.119], [0.0, 0.763, -0.477], [0.0, -0.763, -0.477]])

# %% [markdown]
# ## A single point
#
# For a molecule `temperature_k=0` gives integer occupations. Symmetry is switched off for the relaxation, so
# that the optimiser is free to move the atoms (the forces are symmetric anyway).

# %%
res = sk.Calculation(water, settings).run()
print(res)
print("forces (eV/Ang):\n", np.round(res.forces_ev_ang, 4))
print("sum of forces:", np.round(res.forces_ev_ang.sum(axis=0), 8))
print("Mulliken charges (electrons):", np.round(res.mulliken_charges, 3), " total", round(res.mulliken_charges.sum(), 6))
homo, lumo = res.band_edges()
print(f"HOMO {homo:.3f} eV   LUMO {lumo:.3f} eV   gap {lumo - homo:.3f} eV")

# %% [markdown]
# The forces sum to zero (no net force on an isolated molecule) and push the hydrogen atoms outwards: the
# starting O-H bond (0.968 Angstrom) is shorter than the equilibrium bond of this basis. Oxygen carries more
# than its 8 electrons: the bonds are polar.

# %% [markdown]
# ## Relaxation with an external optimiser
#
# `scipy.optimize.minimize` with the BFGS method needs the energy and its gradient, which is minus the force.
# Each evaluation is one SCF calculation. BFGS starts from a guess of the inverse Hessian; scipy's default (the
# unit matrix in Angstrom$^2$/eV) would make the first step one Angstrom long for a force of 1 eV/Angstrom - far
# too long, since bond-stretching force constants are tens of eV/Angstrom$^2$. We start from
# $0.02\,\text{\AA}^2/\text{eV}$, roughly the inverse of a typical force constant, as SIESTA's own optimisers
# do.

# %%
def relax(structure, settings, gtol=0.005):
    history = []

    def energy_and_gradient(x):
        r = sk.Calculation(structure.with_positions(x.reshape(-1, 3)), settings).run()
        history.append((r.energy_ev, np.abs(r.forces_ev_ang).max()))
        return r.energy_ev, -r.forces_ev_ang.ravel()

    x0 = structure.positions.ravel()
    out = minimize(energy_and_gradient, x0, jac=True, method="BFGS",
                   options={"gtol": gtol, "hess_inv0": 0.02 * np.eye(x0.size)})
    return structure.with_positions(out.x.reshape(-1, 3)), history


def geometry(st):
    d1, d2 = st.positions[1] - st.positions[0], st.positions[2] - st.positions[0]
    angle = np.degrees(np.arccos(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2))))
    return np.linalg.norm(d1), np.linalg.norm(d2), angle


relaxed, hist = relax(water, settings)
for i, (e, fmax) in enumerate(hist):
    print(f"step {i:2d}   E = {e:.6f} eV   max |F| = {fmax:.4f} eV/Ang")
r1, r2, ang = geometry(relaxed)
print(f"DZP:  O-H = {r1:.4f} / {r2:.4f} Ang   H-O-H = {ang:.2f} deg")

# %% [markdown]
# ## The basis matters for bond lengths
#
# The experimental geometry is O-H = 0.958 Angstrom and H-O-H = 104.5 degrees; PBE with a complete basis gives
# about 0.970 Angstrom and 104.2 degrees. The DZP bond is too long: the confined all-electron basis is not
# complete. The convergeable `tier3` basis gives 0.969 Angstrom (user guide, *Accuracy*). With TZP:

# %%
relaxed_tzp, hist_tzp = relax(relaxed, replace(settings, basis="TZP"))
r1t, _, angt = geometry(relaxed_tzp)
print(f"TZP:  O-H = {r1t:.4f} Ang   H-O-H = {angt:.2f} deg   ({len(hist_tzp)} evaluations)")

# %% [markdown]
# The larger basis shortens the bond towards the complete-basis value (the angle moves by about a degree).
# Bond lengths converge slowly with the number of radial functions; for quantitative geometries use TZP and
# check. Tutorial 8 shows how the basis can be optimised.

# %% [markdown]
# ## A vibrational frequency
#
# The stretching frequency of CO follows from the curvature of E(r) at the minimum:
# $\omega = \sqrt{k/\mu}$ with the reduced mass $\mu$. Five points around the minimum, a polynomial fit and the
# conversion to wavenumbers:

# %%
co = sk.Calculation(sk.molecule(["C", "O"], [[0, 0, 0], [0, 0, 1.15]]), settings)
r = np.linspace(1.11, 1.19, 5)
e = np.array([co.with_structure(sk.molecule(["C", "O"], [[0, 0, 0], [0, 0, x]])).run().energy_ev for x in r])
coef = np.polyfit(r - r.mean(), e, 4)
dp = np.polyder(coef)
roots = np.roots(dp)
x0 = float(np.real(roots[np.argmin(np.abs(roots))]))
k_ev_ang2 = float(np.polyval(np.polyder(dp), x0))
mu_amu = 12.000 * 15.995 / (12.000 + 15.995)
omega_cm = np.sqrt(k_ev_ang2 * 16.0217663 / (mu_amu * 1.66053907e-27)) / (2 * np.pi * 2.99792458e10)
print(f"CO: r_e = {x0 + r.mean():.4f} Ang   k = {k_ev_ang2:.1f} eV/Ang^2   omega = {omega_cm:.0f} cm^-1")

fig, ax = plt.subplots(figsize=(4.5, 3))
rr = np.linspace(r.min(), r.max(), 100)
ax.plot(r, 1000 * (e - e.min()), "o")
ax.plot(rr, 1000 * (np.polyval(coef, rr - r.mean()) - e.min()), "-")
ax.set_xlabel("r(C-O) (Ang)")
ax.set_ylabel("E - E$_{min}$ (meV)")
fig.tight_layout()
plt.show()

# %% [markdown]
# Experiment: $r_e = 1.128$ Angstrom and $\omega_e = 2170$ cm$^{-1}$; PBE with a complete basis gives about
# 1.136 Angstrom and 2130 cm$^{-1}$. As for water, the DZP bond is too long and correspondingly too soft.
#
# ## Exercises
#
# 1. Compute the atomisation energy of water, $E(\text{O}) + 2E(\text{H}) - E(\text{H}_2\text{O})$. The atoms
#    are spin-polarised: use `spin="collinear"` with starting moments 2 (O) and 1 (H). Compare with the
#    experimental 10.1 eV (without zero-point energy).
# 2. Relax ammonia, NH$_3$. What H-N-H angle do you get?
# 3. Compute the frequency of the H$_2$ molecule (experiment 4401 cm$^{-1}$). How sensitive is it to the
#    basis?
