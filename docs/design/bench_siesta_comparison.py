"""SIESTA (PseudoDojo PSML) vs siesta_kokkos (all-electron) on identical systems: wall times.

Usage:  SIESTA_BIN=/path/to/siesta PSEUDO_DIR=/path/to/nc-sr-05_pbe_standard_psml MPIRUN=mpirun \
        python bench_siesta_comparison.py serial|full [system ...]

"serial": SIESTA on 1 MPI rank, siesta_kokkos with 1 thread. "full": SIESTA on 4 ranks, siesta_kokkos with 8
threads (add "Diag.ParallelOverK T" to the SIESTA inputs of k-point-rich cells, as in the published table).
Results: docs/user_guide/cost_and_scope.rst and docs/design/known_bottlenecks.md (D-015).
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import siesta_kokkos as sk

SIESTA = os.environ["SIESTA_BIN"]
PSEUDO = Path(os.environ["PSEUDO_DIR"])
MPIRUN = os.environ.get("MPIRUN", "mpirun")
mode = sys.argv[1]            # "serial" or "full"
only = sys.argv[2:] if len(sys.argv) > 2 else None

a = 5.43
frac8 = np.array([[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0],[.25,.25,.25],[.25,.75,.75],[.75,.25,.75],[.75,.75,.25]])
si8 = sk.Structure(("Si",)*8, frac8*a, np.eye(3)*a, (True,)*3)
systems = {
    "Si2":  (sk.bulk("diamond", a, symbols=["Si"]), dict(kmesh=(4,4,4), kshift=(.5,.5,.5))),
    "Si8":  (si8, dict(kmesh=(2,2,2), kshift=(.5,.5,.5))),
    "Si64": (si8.repeat((2,2,2)), dict(kmesh=(1,1,1))),
    "H2O":  (sk.molecule(["O","H","H"], [[0,0,0.119],[0,0.763,-0.477],[0,-0.763,-0.477]]), dict(temperature_k=0.0)),
    "Fe":   (sk.bulk("bcc", 2.83, symbols=["Fe"]).with_moments([2.5]), dict(kmesh=(8,8,8), kshift=(.5,.5,.5), spin="collinear", temperature_k=1000.0)),
    "Pt":   (sk.bulk("fcc", 3.92, symbols=["Pt"]), dict(kmesh=(8,8,8), kshift=(.5,.5,.5), temperature_k=1000.0)),
    "Si64nosym": (si8.repeat((2,2,2)), dict(kmesh=(1,1,1), symmetry=False)),
}

def fdf_for(name, st, kw):
    labels = list(st.species_labels)
    z = {s: sk.atomic_number(s) for s in labels}
    L = [f"SystemLabel {name}", "%block ChemicalSpeciesLabel"] + [f" {i+1} {z[s]} {s}" for i,s in enumerate(labels)] + ["%endblock ChemicalSpeciesLabel"]
    cell = st.cell if st.is_periodic else np.eye(3)*12.0
    L += ["LatticeConstant 1.0 Ang", "%block LatticeVectors"] + [" %.8f %.8f %.8f" % tuple(v) for v in cell] + ["%endblock LatticeVectors"]
    pos = st.positions + (0 if st.is_periodic else 6.0)
    L += ["AtomicCoordinatesFormat Ang", "%block AtomicCoordinatesAndAtomicSpecies"] + [" %.8f %.8f %.8f %d" % (*p, labels.index(s)+1) for p,s in zip(pos, st.symbols)] + ["%endblock AtomicCoordinatesAndAtomicSpecies"]
    L += ["PAO.BasisSize DZP", "XC.Functional GGA", "XC.Authors PBE", "MeshCutoff 200 Ry", "MaxSCFIterations 100"]
    km, sh = kw.get("kmesh",(1,1,1)), kw.get("kshift",(0,0,0))
    if st.is_periodic:
        L += ["%block kgrid.MonkhorstPack"] + [" " + " ".join(str(km[i]) if j==i else "0" for j in range(3)) + f" {sh[i]}" for i in range(3)] + ["%endblock kgrid.MonkhorstPack"]
    L += [f"ElectronicTemperature {kw.get('temperature_k',300.0)} K"]
    if kw.get("spin") == "collinear":
        L += ["Spin polarized", "%block DM.InitSpin", " 1 2.5", "%endblock DM.InitSpin"]
    return "\n".join(L) + "\n"

rows = {}
for name, (st, kw) in systems.items():
    if only and name not in only: continue
    d = Path(f"run_{mode}/{name}"); d.mkdir(parents=True, exist_ok=True)
    for s in st.species_labels: shutil.copy(PSEUDO / f"{s}.psml", d / f"{s}.psml")
    (d / f"{name}.fdf").write_text(fdf_for(name, st, kw))
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    cmd = [SIESTA] if mode == "serial" else [MPIRUN, "-np", "4", "--oversubscribe", SIESTA]
    t = time.time()
    p = subprocess.run(cmd, stdin=open(d / f"{name}.fdf"), stdout=open(d / f"{name}.out", "w"), stderr=subprocess.STDOUT, cwd=d, env=env)
    t_siesta = time.time() - t
    out = (d / f"{name}.out").read_text()
    it = re.findall(r"SCF cycle converged after\s+(\d+)", out)
    norb = re.findall(r"initatomlists: Number of atoms, orbitals, and projectors:\s+\d+\s+(\d+)", out)
    nel = re.findall(r"Total number of electrons:\s+([\d.]+)", out)
    mesh = re.findall(r"InitMesh: MESH =\s+(\d+) x\s+(\d+) x\s+(\d+)", out)
    settings = sk.Settings(basis="DZP", **kw)
    t = time.time()
    r = sk.Calculation(st, settings).run(threads=1 if mode == "serial" else 8)
    t_sk = time.time() - t
    rows[name] = dict(siesta_s=round(t_siesta,2), siesta_iter=int(it[-1]) if it else None, siesta_norb=int(norb[-1]) if norb else None,
                      siesta_nel=float(nel[-1]) if nel else None, siesta_mesh=[int(x) for x in mesh[-1]] if mesh else None, siesta_ok=p.returncode==0 and bool(it),
                      sk_s=round(t_sk,2), sk_iter=r.n_iterations, sk_norb=r.n_orbitals, sk_nel=r.n_electrons, sk_grid=r.n_grid_points, sk_ok=r.converged,
                      ratio=round(t_sk/t_siesta,2))
    print(name, rows[name], flush=True)
Path(f"bench_{mode}.json").write_text(json.dumps(rows, indent=1))
