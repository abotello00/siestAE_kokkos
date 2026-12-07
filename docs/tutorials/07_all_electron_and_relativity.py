# %% [markdown]
# # 7. All electrons and relativity
#
# What sets this code apart from SIESTA and most plane-wave codes is that **every electron is in the
# calculation**: there are no pseudopotentials to generate, choose or test, and core properties are available.
# For heavy elements the core electrons move fast, so relativity matters. Three treatments are available:
#
# | `relativity` | Physics | SIESTA analogue |
# |---|---|---|
# | `"none"` | Schrodinger kinetic energy | non-relativistic pseudopotential |
# | `"zora"` (default) | scalar-relativistic zeroth-order regular approximation | scalar-relativistic pseudopotential |
# | `"zora-soc"` with `spin="spin-orbit"` | two-component ZORA with spin-orbit coupling | `Spin spin-orbit` |
#
# **You will learn** how the free atoms behind the basis compare with the NIST reference database, what scalar
# relativity does to core and valence levels, and how spin-orbit coupling splits levels. Run time: about one
# minute.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import siesta_kokkos as sk

HA = 27.211386245988  # eV per Hartree
NIST = json.loads(Path("../../tests/fixtures/nist_atoms.json").read_text())["atoms"]

# %% [markdown]
# ## Free atoms against NIST
#
# The basis of every species is generated from a confined free-atom calculation. `sk.free_atom` runs the
# unconfined spherical atom (LDA, Vosko-Wilk-Nusair correlation) and returns its total energy and orbital
# eigenvalues. The NIST Standard Reference Database 141 tabulates the same quantities, computed independently;
# a copy is in `tests/fixtures`.

# %%
print(f"{'atom':4s} {'E (Ha), this code':>20s} {'E (Ha), NIST LDA':>18s} {'difference (Ha)':>16s}")
for el in ["H", "He", "C", "O", "Si", "Fe", "Co", "Ge", "Pb"]:
    e = sk.free_atom(el, relativistic=False)["energy_ev"] / HA
    ref = NIST[el]["energies_ha"]["LDA"]["Etot"]
    print(f"{el:4s} {e:20.6f} {ref:18.6f} {e - ref:16.1e}")

# %% [markdown]
# The non-relativistic total energies agree with NIST to a microhartree, from hydrogen to lead (20000 Ha). This
# comparison is part of the test suite: it is one of the external references every result of the code is tied
# to.

# %% [markdown]
# ## Scalar relativity: core and valence
#
# Relativity makes the inner orbitals of heavy atoms more tightly bound. Compare the 1s eigenvalue without
# relativity, with ZORA, and with NIST's scalar-relativistic Dirac-based calculation (ScRLDA):

# %%
rows = []
for el in ["C", "Si", "Ge", "Pb"]:
    nr = sk.free_atom(el, relativistic=False)["shells"][0][2] / HA
    zo = sk.free_atom(el)["shells"][0][2] / HA
    sc = NIST[el]["orbital_eigenvalues_ha"]["ScRLDA"]["1s"][0]
    rows.append((el, nr, zo, sc))
    print(f"{el:3s} 1s:  non-rel {nr:10.3f}   ZORA {zo:10.3f}   ScRLDA {sc:10.3f} Ha   "
          f"relativistic shift {100 * (sc - nr) / nr:5.1f} %   ZORA error {100 * (zo - sc) / sc:5.1f} %")

# %% [markdown]
# The relativistic shift of the 1s level grows like $(Z\alpha)^2$: negligible for carbon, a tenth of a per cent for
# silicon, 11 % for lead. ZORA reproduces the shift for light atoms but **overshoots** for the deepest levels of
# heavy atoms - a known property of the approximation - so absolute core energies and total energies of heavy
# elements are not comparable with fully relativistic codes. What ZORA does well is
# the valence region, which determines bonding:

# %%
pb_nr = {(n, l): e / HA for n, l, e in sk.free_atom("Pb", relativistic=False)["shells"]}
pb_zo = {(n, l): e / HA for n, l, e in sk.free_atom("Pb")["shells"]}
for (n, l), name in (((6, 0), "6s"), ((6, 1), "6p"), ((5, 2), "5d")):
    sc = np.mean(NIST["Pb"]["orbital_eigenvalues_ha"]["ScRLDA"][name])
    print(f"Pb {name}:  non-rel {pb_nr[(n, l)]:8.4f}   ZORA {pb_zo[(n, l)]:8.4f}   ScRLDA {sc:8.4f} Ha")

# %% [markdown]
# The famous relativistic stabilisation of the lead 6s level (about 0.095 Ha, 2.6 eV) is reproduced, and the
# ZORA valence eigenvalues agree with the Dirac-based ones to about 1 mHa. In energy differences between
# calculations - bonding, structures, reactions - the core errors cancel.

# %% [markdown]
# ## Spin-orbit coupling
#
# With `spin="spin-orbit"` each level with $l > 0$ splits into $j = l - 1/2$ and $j = l + 1/2$, with $2j+1$
# states each. We run a lead atom (as a non-periodic system with one atom) and group the eigenvalues into
# degenerate levels.

# %%
pb_soc = sk.Calculation(sk.molecule(["Pb"], [[0.0, 0.0, 0.0]]),
                        sk.Settings(xc="VWN", spin="spin-orbit", basis="DZP", temperature_k=0.0)).run()


def levels(values, tol=1e-4):
    out = []
    for x in np.sort(values):
        if out and abs(x - out[-1][0]) < tol:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return out


lev = levels(pb_soc.eigenvalues_ev[0, 0] / HA)
for e, deg in lev:
    if -1.0 < e < 0.1:
        print(f"  {e:9.4f} Ha   degeneracy {deg}")

# %% [markdown]
# Every level is (at least) doubly degenerate (Kramers' theorem). The 5d level splits into a 4-fold
# $5d_{3/2}$ and a 6-fold $5d_{5/2}$, the 6p level into a 2-fold $6p_{1/2}$ and a 4-fold $6p_{3/2}$. Compared
# with NIST's fully relativistic atom (RLDA):

# %%
valence = [x for x in lev if -1.0 < x[0] < 0.1]
d32, d52 = [e for e, g in valence if g == 4][0], [e for e, g in valence if g == 6][0]
p12, p32 = [e for e, g in valence if g == 2][-1], [e for e, g in valence if g == 4][-1]
rlda = NIST["Pb"]["orbital_eigenvalues_ha"]["RLDA"]
print(f"5d splitting: {HA * (d52 - d32):.3f} eV   NIST RLDA {HA * (rlda['5d'][1] - rlda['5d'][0]):.3f} eV")
print(f"6p splitting: {HA * (p32 - p12):.3f} eV   NIST RLDA {HA * (rlda['6p'][1] - rlda['6p'][0]):.3f} eV")

fig, ax = plt.subplots(figsize=(4, 3.4))
for e, g in valence:
    ax.hlines(e * HA, 0, 1, color="C0")
    ax.text(1.05, e * HA, f"x{g}", va="center", fontsize=8)
for name, vals in (("5d", rlda["5d"]), ("6p", rlda["6p"]), ("6s", rlda["6s"])):
    for v in vals:
        ax.hlines(v * HA, 1.6, 2.6, color="C3")
ax.set_xticks([0.5, 2.1], ["this code\n(ZORA-SOC, DZP)", "NIST RLDA\n(free atom)"])
ax.set_ylabel("eigenvalue (eV)")
ax.set_xlim(-0.2, 2.8)
fig.tight_layout()
plt.show()

# %% [markdown]
# The 6p splitting agrees with the Dirac-based reference to better than 1 % and the 5d splitting to about
# 2.5 %; the eigenvalues themselves are shifted by the confinement of the basis (the reference is a free atom).
#
# This needs one ingredient beyond the scalar-relativistic basis. The $6p_{1/2}$ state is more contracted than
# $6p_{3/2}$ (its small component has s character near the nucleus); one radial function shared by both
# would give a 6p splitting about 25 % too small. With `spin="spin-orbit"` each valence p shell therefore gets
# an extra radial function: the $j = 1/2$ solution of the radial ZORA equation, orthogonalised to the shell's
# other functions (the same idea as the "$p_{1/2}$ local orbitals" of LAPW codes). It is added only where it
# differs noticeably from the scalar function - from about germanium on - which is why the basis above has one
# more p function than without spin-orbit:

# %%
scalar = sk.Calculation(sk.molecule(["Pb"], [[0.0, 0.0, 0.0]]),
                        sk.Settings(xc="VWN", basis="DZP", temperature_k=0.0)).run()
print("orbitals: scalar-relativistic", scalar.n_orbitals, "  spin-orbit", pb_soc.n_orbitals)

# %% [markdown]
# `examples/xe_spin_orbit` runs the same analysis for xenon from an input file.
#
# ## Exercises
#
# 1. Gold: compare the 6s eigenvalue of the free atom with and without relativity (`sk.free_atom("Au", ...)`).
#    The relativistic 6s contraction is why gold is not silver-coloured.
# 2. Compute the band structure of GaAs (tutorial 4) with `spin="spin-orbit"` and find the splitting of the top
#    of the valence band at Gamma (experiment: 0.34 eV). It needs some patience: spin-orbit doubles the size of
#    every matrix.
# 3. Run bulk silicon with `relativity="none"` and with the default ZORA. How much do the total energy and the
#    lattice constant change? Which one would you trust to be negligible?
