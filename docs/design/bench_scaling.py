"""Strong scaling of SIESTA (MPI ranks) and siesta_kokkos (OpenMP threads) on one CPU node.

Usage::

    SIESTA=/path/to/siesta PSEUDO_DIR=/path/to/nc-sr-05_pbe_standard_psml \\
        python docs/design/bench_scaling.py <out.json> <n_cores> [siesta] [skk] [--system=si216]

Runs the same structure with both codes on ``n_cores`` cores and appends the wall times to
``out.json`` (keys ``<system>:<code>:<n_cores>``). SIESTA runs ``n_cores`` MPI ranks through
``$SIESTA_LAUNCH`` (default ``srun --cpu-bind=cores -n <n>``), one thread each; siesta_kokkos runs
one process with ``n_cores`` OpenMP threads (the engine in ``$SIESTA_KOKKOS_RUN``).

System ``si216``: the conventional Si cell repeated 3 x 3 x 3 with one atom displaced by
(0.05, -0.03, 0.02) Angstrom (a point defect: no symmetry), PBE, DZP, Gamma point, a single point
with forces and stress. SIESTA: PseudoDojo nc-sr-0.5 PSML, ``MeshCutoff`` 200 Ry, default
diagonalisation (ScaLAPACK). siesta_kokkos: all-electron, defaults with symmetry off. ``si64`` is
the same at 2 x 2 x 2.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import siesta_kokkos as sk
from siesta_kokkos.structure import Structure

A_SI = 5.43


def si_defect(n: int) -> Structure:
    frac = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0],
                     [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75], [0.75, 0.75, 0.25]])
    cell = np.eye(3) * A_SI
    st = Structure(("Si",) * 8, frac @ cell, cell, (True, True, True), None)
    return st.repeat((n, n, n)).displaced(0, (0.05, -0.03, 0.02))


def siesta_fdf(label: str, st: Structure) -> str:
    lines = [f"SystemLabel {label}", "%block ChemicalSpeciesLabel", " 1 14 Si",
             "%endblock ChemicalSpeciesLabel", "LatticeConstant 1.0 Ang", "%block LatticeVectors"]
    lines += [" {:.10f} {:.10f} {:.10f}".format(*v) for v in st.cell]
    lines += ["%endblock LatticeVectors", "AtomicCoordinatesFormat Ang",
              "%block AtomicCoordinatesAndAtomicSpecies"]
    lines += [" {:.10f} {:.10f} {:.10f} 1".format(*p) for p in st.positions]
    lines += ["%endblock AtomicCoordinatesAndAtomicSpecies", "PAO.BasisSize DZP", "XC.Functional GGA",
              "XC.Authors PBE", "MeshCutoff 200 Ry", "MaxSCFIterations 100", "ElectronicTemperature 300 K",
              "%block kgrid.MonkhorstPack", " 1 0 0 0.0", " 0 1 0 0.0", " 0 0 1 0.0",
              "%endblock kgrid.MonkhorstPack"]
    return "\n".join(lines) + "\n"


def run_siesta(name: str, st: Structure, n: int, work: Path) -> dict:
    d = work / f"siesta_{name}_{n}"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(os.environ["PSEUDO_DIR"]) / "Si.psml", d / "Si.psml")
    (d / f"{name}.fdf").write_text(siesta_fdf(name, st))
    launch = os.environ.get("SIESTA_LAUNCH", f"srun --cpu-bind=cores -n {n}")
    cmd = shlex.split(launch.replace("{n}", str(n))) + [os.environ["SIESTA"]]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    t0 = time.perf_counter()
    with open(d / f"{name}.fdf") as fin, open(d / f"{name}.out", "w") as fout:
        p = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=subprocess.STDOUT, cwd=d, env=env)
    wall = time.perf_counter() - t0
    out = (d / f"{name}.out").read_text()
    it = re.findall(r"SCF cycle converged after\s+(\d+)", out)
    etot = re.findall(r"siesta:\s+Total =\s+(-?[\d.]+)", out)
    return {"code": "siesta", "n_cores": n, "wall_s": wall, "ok": p.returncode == 0 and bool(it),
            "scf_iterations": int(it[-1]) if it else None,
            "energy_ev": float(etot[-1]) if etot else None}


def run_skk(st: Structure, n: int) -> dict:
    calc = sk.Calculation(st, sk.Settings(basis="DZP", kmesh=(1, 1, 1), symmetry=False))
    t0 = time.perf_counter()
    res = calc.run(threads=n, profile=True)
    wall = time.perf_counter() - t0
    return {"code": "skk", "n_cores": n, "wall_s": wall, "ok": bool(res.converged),
            "scf_iterations": res.n_iterations, "energy_ev": res.energy_ev,
            "n_orbitals": res.n_orbitals, "n_grid_points": res.n_grid_points,
            "timings": res.timings, "backends": res.backends}


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    system = "si216"
    for a in sys.argv[1:]:
        if a.startswith("--system="):
            system = a.split("=", 1)[1]
    out, n = Path(args[0]), int(args[1])
    codes = args[2:] or ["siesta", "skk"]
    st = si_defect({"si64": 2, "si216": 3}[system])
    results = json.loads(out.read_text()) if out.exists() else {}
    for code in codes:
        row = run_siesta(system, st, n, out.parent / "scaling_runs") if code == "siesta" else run_skk(st, n)
        results[f"{system}:{code}:{n}"] = row
        print(system, code, n, json.dumps({k: v for k, v in row.items() if k != "timings"}), flush=True)
        out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
