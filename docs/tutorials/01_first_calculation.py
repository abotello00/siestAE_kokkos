# %% [markdown]
# # 1. A first calculation: bulk silicon
#
# This tutorial runs the same calculation twice: first the way SIESTA is used, with an input file given to a
# command, then from Python. Along the way it explains what the output means and what is different in an
# all-electron code.
#
# **You will learn** how to write a minimal input, run `siesta-kokkos`, read the output and the files it writes,
# and get the same numbers as Python objects.
#
# **Requirements:** the engine built (`make build-openmp`) and the Python package installed
# (`pip install -e .`), see *Getting started*. Run time: under a minute.

# %%
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import siesta_kokkos as sk

WORK = Path("work/01")
WORK.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## The input file
#
# The input uses SIESTA's FDF format: `Label value` lines and `%block` sections. This one describes silicon in
# the diamond structure: two atoms in a face-centred cubic cell.
#
# There is one important difference from a SIESTA input: **there are no pseudopotentials**. Every electron is
# treated explicitly, so a species is fully defined by its atomic number. Instead of `MeshCutoff`, the accuracy
# of the numerical integration is set by `SK.Grid` (atom-centred radial x angular grids).

# %%
fdf = """\
SystemName   Bulk silicon
SystemLabel  si                      # prefix of the output files

%block ChemicalSpeciesLabel
  1  14  Si                          # species index, atomic number, label
%endblock ChemicalSpeciesLabel

LatticeConstant  5.43 Ang
%block LatticeVectors                # rows, in units of the lattice constant
  0.0  0.5  0.5
  0.5  0.0  0.5
  0.5  0.5  0.0
%endblock LatticeVectors

AtomicCoordinatesFormat  Fractional
%block AtomicCoordinatesAndAtomicSpecies
  0.00  0.00  0.00  1
  0.25  0.25  0.25  1
%endblock AtomicCoordinatesAndAtomicSpecies

PAO.BasisSize  DZP                   # double-zeta plus polarisation for the valence shells
XC.Functional  GGA
XC.Authors     PBE
SK.Grid        intermediate          # integration grid quality

%block kgrid.MonkhorstPack           # 4 x 4 x 4 k-points
  4  0  0  0.0
  0  4  0  0.0
  0  0  4  0.0
%endblock kgrid.MonkhorstPack
"""
(WORK / "si.fdf").write_text(fdf)

# %% [markdown]
# ## Running the command
#
# In a terminal you would type
#
# ```bash
# siesta-kokkos si.fdf > si.out
# ```
#
# Here we start the same command from Python (`python -m siesta_kokkos` is the same program) so that the
# tutorial is self-contained.

# %%
run = subprocess.run([sys.executable, "-m", "siesta_kokkos", "si.fdf"], cwd=WORK, capture_output=True, text=True)
(WORK / "si.out").write_text(run.stdout)
print(run.stdout)
print("exit status:", run.returncode, run.stderr)

# %% [markdown]
# Reading the output from the top:
#
# * **Species and basis.** The basis of silicon contains the *core* shells 1s, 2s and 2p (one radial function
#   each) and the valence shells 3s and 3p with two radial functions each ("zeta 1" and "zeta 2"), plus a 3d
#   polarisation function: 1 + 1 + 3 + 2 + 6 + 5 = 18 orbitals per atom. Every orbital has a cut-off radius
#   beyond which it is exactly zero; the core orbitals are very compact (1s: 1.06 Angstrom). Strict locality
#   is what makes the Hamiltonian sparse.
# * **Size.** 36 orbitals for 28 electrons: all 14 electrons of each atom are in the calculation. Symmetry
#   reduces the 64 k-points of the 4x4x4 mesh to 8 irreducible ones.
# * **SCF table.** Each line is one iteration: the Kohn-Sham energy, its change, and the largest changes of
#   the density matrix (`dDmax`) and of the Hamiltonian (`dHmax`). The cycle stops when they and the energy
#   change are below their tolerances.
# * **Final energy.** The total energy is about -15803 eV, two orders of magnitude more than in a
#   pseudopotential code, because it includes the core electrons. Only energy *differences* between
#   calculations with the same settings are physically meaningful; tutorial 2 shows that they converge much
#   faster than the total energy.
# * **Band edges.** Valence-band maximum, conduction-band minimum and the gap on the k-mesh (0.78 eV here).
# * **Forces and stress.** By symmetry the forces vanish. The positive pressure tells that 5.43 Angstrom is
#   smaller than the equilibrium lattice constant of this functional and basis (tutorial 3).
#
# The exit status is 0 for a converged run.

# %% [markdown]
# ## The files
#
# All files are named after `SystemLabel`.

# %%
for f in sorted(WORK.iterdir()):
    print(f"{f.name:12s} {f.stat().st_size:8d} bytes")

# %% [markdown]
# `si.XV` (geometry), `si.FA` (forces), `si.EIG` (eigenvalues) use SIESTA's formats, so SIESTA
# post-processing tools read them; `si.json` has everything in machine-readable form. Note the first lines of
# `si.EIG`: the lowest eigenvalues, around -1789 eV, are the 1s core levels.

# %%
print("\n".join((WORK / "si.EIG").read_text().splitlines()[:4]))
summary = json.loads((WORK / "si.json").read_text())
print(summary["energies"]["total"], summary["units"]["energy"])
print(summary["n_iterations"], "iterations; pressure", round(summary["pressure"], 3), summary["units"]["pressure"])

# %% [markdown]
# ## The same calculation from Python
#
# `Calculation.from_fdf` reads the input file; `run` does the work and returns a `Results` object in eV,
# Angstrom and GPa.

# %%
calc = sk.Calculation.from_fdf(WORK / "si.fdf")
results = calc.run()

print("converged:        ", results.converged, "in", results.n_iterations, "iterations")
print("total energy (eV):", results.energy_ev)
print("Fermi level (eV): ", results.fermi_level_ev)
print("band gap (eV):    ", results.band_gap())
print("pressure (GPa):   ", results.pressure_gpa)
print("largest force (eV/Ang):", np.abs(results.forces_ev_ang).max())

# %% [markdown]
# The energy is the one the command printed. The structure can also be built directly in Python, without an
# input file:

# %%
si = sk.bulk("diamond", 5.43, symbols=["Si"])
direct = sk.Calculation(si, sk.Settings(basis="DZP", kmesh=(4, 4, 4))).run()
print("difference to the .fdf run (eV):", direct.energy_ev - results.energy_ev)

# %% [markdown]
# ## Changing a setting
#
# `Calculation` objects are immutable; `with_settings` returns a modified copy. Switching the crystal symmetry
# off gives the same energy with all 36 k-points of the mesh that are not related by time reversal, and more
# grid points, at a higher cost:

# %%
nosym = calc.with_settings(symmetry=False).run()
print("k-points:   ", len(results.kpoints), "->", len(nosym.kpoints))
print("grid points:", results.n_grid_points, "->", nosym.n_grid_points)
print("energy difference (eV):", nosym.energy_ev - results.energy_ev)
print("wall time (s):", round(results.timings["total"], 2), "->", round(nosym.timings["total"], 2))

# %% [markdown]
# ## Checking an input without running it
#
# `siesta-kokkos input.fdf --check` reads the input and stops. It shows the most useful warning of the program:
# keywords that were **not used**. Below, `PAO.BasisSise` is misspelt and `MeshCutoff` has no meaning in this
# code; both would otherwise be silently ignored.

# %%
(WORK / "typo.fdf").write_text(fdf.replace("PAO.BasisSize", "PAO.BasisSise") + "MeshCutoff 300 Ry\n")
check = subprocess.run([sys.executable, "-m", "siesta_kokkos", "typo.fdf", "--check"], cwd=WORK,
                       capture_output=True, text=True)
print(check.stdout)
print("exit status:", check.returncode)

# %% [markdown]
# ## Exercises
#
# 1. Change `PAO.BasisSize` to `SZ` and run again. How many orbitals are there now, and how do the total energy
#    and the pressure change? (The total energy must go *up*: a smaller basis is a more constrained
#    variational space.)
# 2. Displace the second atom to `0.25 0.25 0.27` and look at the forces. In which direction do they point, and
#    is their sum zero?
# 3. With the displaced atom, how many irreducible k-points are used, and why more than for the perfect
#    crystal?
# 4. Run with `SK.Grid light`. Which results change most? Tutorial 2 looks at this systematically.
#
# Worked solutions to selected exercises are in the *Solutions* notebook.
