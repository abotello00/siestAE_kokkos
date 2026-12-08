# %% [markdown]
# # 9. Under the hood: the engine, its stages, and performance
#
# The Python package is a thin layer: it writes a JSON input for the compiled C++/Kokkos engine
# `siesta_kokkos_run`, runs it, and converts its JSON output to eV and Angstrom. This tutorial looks at that
# input, at the stages of a calculation and where the time goes, and at the settings that change the speed
# without changing the result.
#
# **You will learn** how to run the engine directly, read a timing profile, and use threads and symmetry.
# Run time: about two minutes.

# %%
import json
import os
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import siesta_kokkos as sk

WORK = Path("work/09")
WORK.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## The engine input
#
# `Calculation.to_case()` is the complete input of the engine, in Hartree atomic units (Bohr). It is what
# `run()` writes to a temporary file.

# %%
calc = sk.Calculation(sk.bulk("diamond", 5.43, symbols=["Si"]),
                      sk.Settings(basis="SZ", grid="light", kmesh=(4, 4, 4), kshift=(0.5, 0.5, 0.5)))
case = calc.to_case()
print(json.dumps(case, indent=1)[:1200])

# %% [markdown]
# Running the engine by hand on this file gives the same numbers as `run()`; its output is the JSON that
# `Results.raw` keeps:

# %%
(WORK / "case.json").write_text(json.dumps(case))
engine = sk.find_engine()
out = subprocess.run([str(engine), "--run-scf", "case.json"], cwd=WORK, capture_output=True, text=True,
                     env={**os.environ, "OMP_PROC_BIND": "false"})
raw = json.loads(out.stdout)
res = calc.run()
print("engine:", engine)
print("E from the engine:", raw["final_post_scf_free_e"], "Ha =", raw["final_post_scf_free_e"] * 27.211386245988,
      "eV;  from Results:", res.free_energy_ev, "eV")
print("keys of the engine output:", sorted(raw))

# %% [markdown]
# ## The stages of a calculation
#
# A run goes through these stages, in this order:
#
# 1. **Species and basis** (`free_atom_zora`): the radial all-electron free atom of each species, confined,
#    gives the radial functions, the free-atom density and its potential.
# 2. **Symmetry** (`symmetry`): space group (and magnetic group) from spglib, irreducible k-points and grid
#    points, and the symmetrisation operators.
# 3. **Two-centre integrals** (`neighbor_two_center`): overlap and kinetic matrix elements between all pairs
#    of orbitals within range, on the sparse pattern.
# 4. **Grid** (`becke_grid`): atom-centred radial x angular points with Becke partition weights.
# 5. **SCF loop**, repeated until convergence: density on the grid, exchange-correlation potential (`xc`),
#    Hartree potential from atom-centred multipoles (`hartree`), potential matrix elements (`vmat`),
#    diagonalisation (`eigensolve`), symmetrisation (`symmetry_proj`) and mixing (`mixer`).
# 6. **Post-SCF**: energy from the converged density matrix (`post_scf_dm_out`), forces and stress.
#
# `run(profile=True)` adds the time spent in each stage to `Results.timings`. A larger cell shows the balance
# better; here the eight-atom cubic cell of silicon:

# %%
a = 5.43
frac = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0], [0.25, 0.25, 0.25], [0.25, 0.75, 0.75],
                 [0.75, 0.25, 0.75], [0.75, 0.75, 0.25]])
si8 = sk.Structure(("Si",) * 8, frac * a, np.eye(3) * a, (True, True, True))
calc8 = sk.Calculation(si8, sk.Settings(basis="DZP", kmesh=(2, 2, 2), kshift=(0.5, 0.5, 0.5)))
prof = calc8.run(profile=True)
stages = {k: v for k, v in prof.timings.items() if k not in ("total", "grid_context") and v > 0.01}
for k, v in sorted(stages.items(), key=lambda kv: -kv[1]):
    print(f"{k:24s} {v:7.3f} s")
print(f"{'total':24s} {prof.timings['total']:7.3f} s   ({prof.n_iterations} SCF iterations)")

fig, ax = plt.subplots(figsize=(5.5, 3))
names = sorted(stages, key=lambda k: stages[k])
ax.barh(names, [stages[k] for k in names])
ax.set_xlabel("time (s)")
ax.set_title("Si, 8 atoms, DZP")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Threads
#
# The engine uses all cores by default (OpenMP through Kokkos). `run(threads=n)` (or `--threads n`, or
# `OMP_NUM_THREADS`) sets the number:

# %%
n_cores = os.cpu_count() or 1
threads = [t for t in (1, 2, 4, 8, 16) if t <= n_cores]
times = []
for t in threads:
    r = calc8.run(threads=t)
    times.append(r.timings["total"])
    print(f"{t:2d} threads: {r.timings['total']:6.2f} s   speed-up {times[0] / r.timings['total']:4.2f}   "
          f"E = {r.energy_ev:.8f} eV")

# %% [markdown]
# The energy does not depend on the number of threads beyond the last digits (the order of floating-point
# sums changes). The speed-up saturates for a small cell: the parts that are still serial (Amdahl's law), the
# memory bandwidth and, beyond the number of physical cores, hyper-threading limit it. Larger systems scale
# better (see *Performance* in the user guide).
#
# ## Symmetry
#
# Symmetry reduces both the k-points and the grid points to irreducible sets, and is exact: the result is the
# same as without it.

# %%
off = calc8.with_settings(symmetry=False).run()
print(f"with symmetry:    {len(prof.kpoints):3d} k-points {prof.n_grid_points:7d} grid points  "
      f"{prof.timings['total']:6.2f} s  E = {prof.energy_ev:.8f} eV")
print(f"without symmetry: {len(off.kpoints):3d} k-points {off.n_grid_points:7d} grid points  "
      f"{off.timings['total']:6.2f} s  E = {off.energy_ev:.8f} eV")

# %% [markdown]
# ## GPUs
#
# The engine is written with Kokkos and builds for NVIDIA (`cmake --preset gpu-cuda`), AMD (`gpu-hip`) and
# Intel (`gpu-sycl`) GPUs. In a GPU build the exchange-correlation kernels, the loops of the Hartree solver
# over the grid points (in the SCF and in the forces), the grid density and the potential matrix run on the
# GPU; `Settings(hartree_backend="host", grid_backend="host")` keeps them on the CPU for comparison. The Becke
# grid, the partition-weight forces and the diagonalisation run on the host. The gain is largest in
# low-symmetry cells: a 64-atom silicon cell without symmetry, with forces and stress, takes 25 s instead of
# 95 s on an H100 node, while small or symmetric cells like this one gain little. With `profile=True` the
# timings split the Hartree time into the multipole projection (`scf_hartree_project`), the point loops
# (`scf_hartree_points`) and the back-projection (`scf_hartree_adjoint`). See *Performance* in the user guide.
#
# ## Exercises
#
# 1. Profile a molecule (water, tutorial 5) and a metal (iron, tutorial 6). Which stage dominates in each case,
#    and why?
# 2. Double the cell along one direction (`si8.repeat((2, 1, 1))`). How do the two-centre, Hartree and
#    eigensolver times grow?
# 3. The memory for orbital values on the grid is reported in `res.raw["profile"]["grid_total_orbital_bytes"]`.
#    How does it grow with the grid tier?
