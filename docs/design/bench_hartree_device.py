"""Host versus device multipole Hartree point loops: energies and timings (OPEN_ISSUES C1/D1).

Usage::

    python docs/design/bench_hartree_device.py <out.json> [case ...] [--backends=host,device]

Runs each case with ``hartree_backend`` set to each backend through the engine in
``$SIESTA_KOKKOS_RUN`` (``--run-scf --profile-scf``) and records the total energy, the SCF Hartree
time and the wall time. Cases (no symmetry, so every grid point is evaluated):

* ``h2o``: water molecule, DZP, intermediate grid (molecular point loop);
* ``si8``: conventional Si cell, one atom displaced, SZ, intermediate grid, Gamma;
* ``si64``: the same repeated 2 x 2 x 2 (the C1 reference size);
* ``si216``: repeated 3 x 3 x 3.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import siesta_kokkos as sk
from siesta_kokkos.runner import run_case
from siesta_kokkos.structure import Structure

A_SI = 5.43


def si_conventional(n: int) -> Structure:
    frac = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0],
                     [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75], [0.75, 0.75, 0.25]])
    cell = np.eye(3) * A_SI
    st = Structure(("Si",) * 8, frac @ cell, cell, (True, True, True), None)
    return st.repeat((n, n, n)).displaced(0, (0.05, -0.03, 0.02))


def make_case(name: str) -> dict[str, Any]:
    if name == "h2o":
        st = sk.molecule(["O", "H", "H"], [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
        settings = sk.Settings(basis="DZP", symmetry=False)
    else:
        n = {"si8": 1, "si64": 2, "si216": 3}[name]
        settings = sk.Settings(basis="SZ", kmesh=(1, 1, 1), kshift=(0.0, 0.0, 0.0), symmetry=False)
        st = si_conventional(n)
    return sk.Calculation(st, settings).to_case()


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    backends = ["host", "device"]
    for a in sys.argv[1:]:
        if a.startswith("--backends="):
            backends = a.split("=", 1)[1].split(",")
    out = Path(args[0])
    names = args[1:] or ["h2o", "si8", "si64"]
    results = json.loads(out.read_text()) if out.exists() else {}
    for name in names:
        case = make_case(name)
        for backend in backends:
            case["config"]["hartree_backend"] = backend
            t0 = time.perf_counter()
            res = run_case(case, "--run-scf", extra=["--profile-scf"])
            wall = time.perf_counter() - t0
            prof = res.get("profile", res.get("timings", {}))
            row = {
                "energy_ha": res.get("energy_components", {}).get("e_total"),
                "free_energy_ha": res.get("final_post_scf_free_e"),
                "wall_s": wall,
                "scf_hartree_s": prof.get("scf_hartree_s"),
                "scf_iterations": res.get("iterations"),
                "converged": res.get("converged"),
                "profile": prof,
            }
            results[f"{name}:{backend}"] = row
            print(name, backend, json.dumps({k: row[k] for k in row if k != "profile"}), flush=True)
            out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
