"""SIESTA EOS of an ACWF unary on the ACWF volumes, with SIESTA's own basis or a user ``.ion.nc`` (D-027).

    SIESTA=<siesta binary> PSML_DIR=<PseudoDojo PSML dir> [PAO_BASIS=DZP] [MESH_CUTOFF_RY=800] \\
        [SIESTA_LAUNCH="mpirun -np 4"] \\
        python docs/design/bench_siesta_ion_eos.py <element> <configuration> <workdir> <out.json> [X.ion.nc]

Same protocol as the stored frozen-core tier3 runs (``docs/design/acwf_results_tier3_frozen_core.json``, same
frozen core as the pseudopotential): PBE, non-spin-polarised, Fermi-Dirac 0.0045 Ry, one Gamma-centred mesh of
spacing 0.10 1/Angstrom at the reference volume, reduced by the crystal symmetry (``kgrid.UseSymmetry``). Fits
Birch-Murnaghan to SIESTA's free energies per atom and compares with that frozen-core EOS and with the ACWF
WIEN2k/FLEUR reference. Results: ``docs/design/siesta_ion_export_metals_eos.json`` (Si, Fe, W, Pb);
``siesta_ion_export_si_eos.json`` holds the earlier Si runs (600 Ry, 10x10x10 shifted mesh).
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from siesta_kokkos_tools.acwf import (  # noqa: E402
    ACWF_SMEARING_RY,
    epsilon,
    fit_birch_murnaghan,
    kmesh_for_spacing,
    load_reference,
    nu,
    primitive_cell,
)

FDF = """SystemLabel x
NumberOfAtoms {nat}
NumberOfSpecies 1
%block ChemicalSpeciesLabel
 1 {z} {el}
%endblock ChemicalSpeciesLabel
LatticeConstant 1.0 Ang
%block LatticeVectors
{cell}
%endblock LatticeVectors
AtomicCoordinatesFormat Ang
%block AtomicCoordinatesAndAtomicSpecies
{coords}
%endblock AtomicCoordinatesAndAtomicSpecies
XC.Functional GGA
XC.Authors PBE
PAO.BasisSize {basis}
MeshCutoff {mesh} Ry
OccupationFunction FD
ElectronicTemperature {temp} Ry
%block kgrid.MonkhorstPack
 {k0} 0 0 0.0
 0 {k1} 0 0.0
 0 0 {k2} 0.0
%endblock kgrid.MonkhorstPack
kgrid.UseSymmetry true
Diag.ParallelOverK true
MaxSCFIterations 300
SCF.Mixer.Weight 0.1
SCF.DM.Tolerance 1.e-6
"""


def main() -> None:
    el, conf = sys.argv[1], sys.argv[2]
    work, out = Path(sys.argv[3]), Path(sys.argv[4])
    ion = Path(sys.argv[5]) if len(sys.argv) > 5 else None
    siesta = shlex.split(os.environ.get("SIESTA_LAUNCH", "")) + [os.environ.get("SIESTA", "siesta")]
    psml = Path(os.environ["PSML_DIR"]) / f"{el}.psml"
    cfg = f"{el}-X/{conf}"
    fc = json.loads((REPO / "docs/design/acwf_results_tier3_frozen_core.json").read_text())[cfg]
    ref = load_reference()[cfg]
    kmesh = kmesh_for_spacing(primitive_cell(el, conf, ref.v0), fc["settings"]["kspacing"])
    energies = []
    for i, v in enumerate(fc["volumes"]):
        d = work / f"v{i}"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(psml, d)
        if ion is not None:
            shutil.copy(ion, d / f"{el}.ion.nc")
        st = primitive_cell(el, conf, v)
        text = FDF.format(
            nat=st.n_atoms, z=int(st.atomic_numbers[0]), el=el, basis=os.environ.get("PAO_BASIS", "DZP"),
            mesh=os.environ.get("MESH_CUTOFF_RY", "800"), temp=ACWF_SMEARING_RY, k0=kmesh[0], k1=kmesh[1],
            k2=kmesh[2], cell="\n".join(" ".join(f"{x:.10f}" for x in row) for row in np.asarray(st.cell)),
            coords="\n".join(" ".join(f"{x:.10f}" for x in p) + " 1" for p in np.asarray(st.positions)))
        (d / "run.fdf").write_text(text + ("user-basis-netcdf true\n" if ion is not None else ""))
        done = (d / "0_NORMAL_EXIT").exists() and (d / "out.txt").exists()
        if not done:  # rerunning the script reuses volumes that already finished
            with (d / "run.fdf").open() as fin, (d / "out.txt").open("w") as fout:
                subprocess.run(siesta, stdin=fin, stdout=fout, stderr=subprocess.STDOUT, cwd=d, check=True)
        line = [ln for ln in (d / "out.txt").read_text().splitlines() if "siesta: FreeEng" in ln][-1]
        energies.append(float(line.split()[-1]) / st.n_atoms)  # per atom, as the ACWF energies
    vols = np.array(fc["volumes"])
    fit = fit_birch_murnaghan(vols, np.array(energies))
    ffc = fit_birch_murnaghan(vols, np.array(fc["energies"]))
    res = {"config": cfg, "kmesh": list(kmesh), "energies": energies, "v0": fit.v0, "b0": fit.b0, "b1": fit.b1,
           "eps_ref": epsilon(fit, ref), "nu_ref": nu(fit, ref), "eps_fc": epsilon(fit, ffc),
           "v0_err_pct_ref": 100 * (fit.v0 / ref.v0 - 1), "v0_err_pct_fc": 100 * (fit.v0 / ffc.v0 - 1)}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "energies"}))


if __name__ == "__main__":
    main()
