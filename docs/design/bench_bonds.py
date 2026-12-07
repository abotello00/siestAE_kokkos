"""Bond lengths of H2O (O-H, fixed 104.5 degree angle) and triplet O2 against a PySCF basis-set limit (A5).

    python docs/design/bench_bonds.py siesta tier3 [--out f.json]   # siesta_kokkos scan, PBE, non-relativistic
    python docs/design/bench_bonds.py pyscf def2-qzvpp [--out f.json]

Five-point scan of the bond length (symmetric stretch for H2O), parabola fit of E(r) for r_e. Both codes
run non-relativistic all-electron PBE, so the difference is the basis (and the grid).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

HARTREE_EV = 27.211386245988
ANGLE_DEG = 104.5
SCANS = {"h2o": [0.94, 0.955, 0.97, 0.985, 1.00], "o2": [1.18, 1.20, 1.22, 1.24, 1.26]}


def geometry(mol: str, r: float) -> tuple[list[str], list[list[float]]]:
    if mol == "o2":
        return ["O", "O"], [[0.0, 0.0, 0.0], [0.0, 0.0, r]]
    h = math.radians(ANGLE_DEG / 2)
    return ["O", "H", "H"], [[0.0, 0.0, 0.0], [0.0, r * math.sin(h), r * math.cos(h)],
                             [0.0, -r * math.sin(h), r * math.cos(h)]]


RCOND: list[float] = []


RADIUS_ANG: list[float] = []


def energy_siesta(mol: str, r: float, basis: str, grid: str = "tight") -> float:
    import siesta_kokkos as sk
    sym, pos = geometry(mol, r)
    st = sk.molecule(sym, pos)
    s = sk.Settings(xc="PBE", basis=basis, grid=grid, relativity="none", forces=False,
                    temperature_k=10.0, spin="collinear" if mol == "o2" else "none",
                    basis_radius_ang=RADIUS_ANG[0] if RADIUS_ANG else None)
    if mol == "o2":
        st = st.with_moments([1.0, 1.0])
    res = sk.Calculation(st, s).run()
    if not res.converged:
        raise RuntimeError(f"{mol} r={r}: SCF did not converge")
    RCOND.append(float(res.raw.get("overlap_rcond_min", float("nan"))))
    return res.free_energy_ev / HARTREE_EV


def energy_pyscf(mol: str, r: float, basis: str, grid: str = "") -> float:
    from pyscf import dft, gto
    sym, pos = geometry(mol, r)
    m = gto.M(atom=[[s, p] for s, p in zip(sym, pos, strict=True)], basis=basis, unit="Angstrom",
              spin=2 if mol == "o2" else 0, verbose=0)
    mf = (dft.UKS if mol == "o2" else dft.RKS)(m)
    mf.xc = "pbe"
    mf.grids.level = 5
    mf.conv_tol = 1e-10
    return float(mf.kernel())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("code", choices=("siesta", "pyscf"))
    ap.add_argument("basis")
    ap.add_argument("--grid", default="tight", help="siesta_kokkos grid tier")
    ap.add_argument("--radius-ang", type=float, default=None, help="confined-spectrum radius, all species")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or f"docs/design/bonds_{a.code}_{a.basis}.json")
    if a.radius_ang is not None:
        RADIUS_ANG.append(a.radius_ang)
    res = {}
    for mol, rs in SCANS.items():
        t0 = time.time()
        RCOND.clear()
        es = [(energy_siesta if a.code == "siesta" else energy_pyscf)(mol, r, a.basis, a.grid) for r in rs]
        c = np.polyfit(np.array(rs) - rs[2], es, 2)
        res[mol] = {"r_ang": rs, "e_ha": es, "r_e_ang": rs[2] - c[1] / (2 * c[0]),
                    "k_ha_per_ang2": 2 * c[0], "time_s": time.time() - t0,
                    "overlap_rcond_min": min(RCOND) if RCOND else None, "grid": a.grid,
                    "radius_ang": a.radius_ang}
        print(mol, a.code, a.basis, f"r_e = {res[mol]['r_e_ang']:.4f} A", flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
