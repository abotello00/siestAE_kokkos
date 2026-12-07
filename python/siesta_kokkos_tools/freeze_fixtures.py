#!/usr/bin/env python3
"""Freeze Phase 0 external-reference fixtures under ``tests/fixtures/``.

Theory:
    Generates deterministic, provenance-stamped reference benchmarks from:
    1. NIST SRD 141 Atomic Reference Data (LDA, LSD, RLDA, ScRLDA total energies and eigenvalues).
    2. ``simple-dftd3`` (``dftd3``) PBE-D3(BJ)+ATM dispersion.
    3. ``PySCF`` all-electron molecular and periodic DFT.

Algorithm:
    Parses official NIST SRD 141 HTML tables for H, He, C, O, Si, Fe, Co, Cu, Ge, Mo, Ag, W, Pt, Au and Pb,
    runs ``dftd3`` and ``pyscf``, and writes ``nist_atoms.json``, ``dftd3_refs.json``,
    and ``pyscf_ae_refs.json`` under ``tests/fixtures/``.

Invariants:
    - All energies are stored in Hartree, lengths in Bohr, forces in Hartree/Bohr,
      and stresses in Hartree/Bohr^3.
    - Every output JSON includes ``provenance`` with exact source and library versions.

SIESTA/AE Mapping:
    Parallels ``jsiesta/tests/fixtures/generate_fixtures.py`` for all-electron parity.
"""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import dftd3.interface as d3
import numpy as np
import pyscf
from pyscf import dft as mol_dft
from pyscf import gto
from pyscf.pbc import dft as pbc_dft
from pyscf.pbc import gto as pbc_gto

BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM

NIST_ELEMENTS: tuple[tuple[str, str, int], ...] = (
    ("H", "Hydrogen", 1),
    ("He", "Helium", 2),
    ("C", "Carbon", 6),
    ("O", "Oxygen", 8),
    ("Si", "Silicon", 14),
    ("Fe", "Iron", 26),
    ("Co", "Cobalt", 27),
    ("Cu", "Copper", 29),
    ("Ge", "Germanium", 32),
    ("Mo", "Molybdenum", 42),
    ("Ag", "Silver", 47),
    ("W", "Tungsten", 74),
    ("Pt", "Platinum", 78),
    ("Au", "Gold", 79),
    ("Pb", "Lead", 82),
)


def freeze_nist_atoms(out_path: Path) -> dict[str, Any]:
    """Fetch and freeze NIST SRD 141 atomic DFT reference tables (LDA, LSD, RLDA, ScRLDA).

    Theory:
        NIST SRD 141 (Kotochigova et al., Phys. Rev. A 55, 191 (1997)) provides
        high-precision radial VWN LDA/LSD and scalar/fully-relativistic atomic energies
        and Kohn-Sham eigenvalues in Hartree.

    Algorithm:
        Resolves exact element URLs from the NIST SRD 141 HTML index page (since NIST
        page indices skip elements and do not equal ``Z - 1``) and parses each HTML
        reference table verbatim into structured float values.

    Parameters:
        out_path: Destination JSON file path.

    Returns:
        Frozen fixture dictionary written to ``out_path``.

    Invariants:
        - Every energy and eigenvalue comes verbatim from NIST SRD 141.
        - Element identity is verified against each page's resolved index entry and H1 title.

    SIESTA/AE Mapping:
        Primary external reference for Phase 1 ``species/`` 1D radial AE/ZORA solver.
    """
    index_url = (
        "https://www.nist.gov/pml/atomic-reference-data-electronic-structure-calculations/"
        "atomic-reference-data-electronic-7"
    )
    req_idx = urllib.request.Request(index_url, headers={"User-Agent": "Mozilla/5.0"})
    index_html = urllib.request.urlopen(req_idx, timeout=15).read().decode("utf-8", "ignore")
    element_urls: dict[str, str] = {}
    for href, link_text in re.findall(
        r'href="([^"]*atomic-reference-data-electronic-7-\d+)"[^>]*>(.*?)</a>',
        index_html,
        re.S,
    ):
        clean_text = re.sub(r"<[^>]+>", "", link_text).strip()
        elem_name = clean_text.split(",")[-1].strip()
        full_url = href if href.startswith("http") else f"https://www.nist.gov{href}"
        element_urls[elem_name] = full_url

    atoms: dict[str, Any] = {}
    for symbol, full_name, z_num in NIST_ELEMENTS:
        if full_name not in element_urls:
            raise RuntimeError(f"Could not resolve NIST SRD 141 URL for {full_name} ({symbol})")
        url = element_urls[full_name]
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "ignore")
        h1_match = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S)
        h1_text = re.sub(r"<[^>]+>", "", h1_match.group(1)).strip() if h1_match else ""
        if full_name not in h1_text:
            raise RuntimeError(f"NIST page mismatch for {full_name}: got H1 '{h1_text}' at {url}")
        match = re.search(r"<table.*?</table>", html, re.S)
        if not match:
            raise RuntimeError(f"Could not find NIST reference table for {symbol} ({url})")
        rows = re.findall(r"<tr.*?</tr>", match.group(0), re.S)
        header_cells = [
            re.sub(r"<[^>]+>", "", c).strip()
            for c in re.findall(r"<t[hd].*?</t[hd]>", rows[0], re.S)
        ]
        methods = header_cells[1:]
        energies: dict[str, dict[str, float]] = {m: {} for m in methods}
        orbitals: dict[str, dict[str, list[float]]] = {m: {} for m in methods}
        for row_html in rows[1:]:
            raw_cells = re.findall(r"<t[hd].*?</t[hd]>", row_html, re.S)
            if len(raw_cells) < 1 + len(methods):
                continue
            label = re.sub(r"<[^>]+>", "", raw_cells[0]).strip()
            clean_key = label.rstrip(" =").strip()
            is_energy = label.endswith("=")
            for idx, mname in enumerate(methods):
                nums = [float(x) for x in re.findall(r"-?\d+\.\d+", raw_cells[idx + 1])]
                if not nums:
                    continue
                if is_energy:
                    energies[mname][clean_key] = nums[0]
                else:
                    orbitals[mname][clean_key] = nums
        atoms[symbol] = {
            "atomic_number": z_num,
            "source_url": url,
            "energies_ha": energies,
            "orbital_eigenvalues_ha": orbitals,
        }

    payload: dict[str, Any] = {
        "provenance": {
            "source": "NIST Standard Reference Database 141",
            "reference": "Kotochigova, Levine, Shirley, Stiles, Clark, Phys. Rev. A 55, 191 (1997)",
            "xc_functional": "LDA VWN (Vosko-Wilk-Nusair)",
            "units": "Hartree",
            "generated_at": datetime.now(UTC).isoformat(),
        },
        "atoms": atoms,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def freeze_dftd3_refs(out_path: Path) -> dict[str, Any]:
    """Compute and freeze PBE-D3(BJ)+ATM reference energies, gradients, and stresses.

    Theory:
        Evaluates Grimme DFT-D3(BJ) dispersion with Axilrod-Teller-Muto three-body term
        using the ``dftd3`` C library via its Python binding.

    Algorithm:
        Constructs ``DispersionModel`` with ``RationalDampingParam(method="pbe", atm=True)``
        for H2O molecule and Si diamond (2-atom).

    Parameters:
        out_path: Destination JSON file path.

    Returns:
        Frozen fixture dictionary written to ``out_path``.

    Invariants:
        - Sum of atomic gradients vanishes to machine precision.

    SIESTA/AE Mapping:
        Provides exact external identity checks for Phase 1 ``xc/dftd3.cpp``.
    """
    d3_mod: Any = d3
    param = d3_mod.RationalDampingParam(method="pbe", atm=True)
    cases: dict[str, Any] = {}

    h2o_numbers = np.array([8, 1, 1], dtype=np.int32)
    h2o_pos = np.array(
        [
            [0.0, 0.0, 0.22166],
            [0.0, 1.43092, -0.88665],
            [0.0, -1.43092, -0.88665],
        ],
        dtype=np.float64,
    )
    res_h2o = d3.DispersionModel(h2o_numbers, h2o_pos).get_dispersion(param, grad=True)
    cases["h2o_molecule"] = {
        "atomic_numbers": h2o_numbers.tolist(),
        "positions_bohr": h2o_pos.tolist(),
        "pbc": [False, False, False],
        "energy_ha": float(res_h2o["energy"]),
        "gradient_ha_per_bohr": np.asarray(res_h2o["gradient"], dtype=np.float64).tolist(),
    }

    a_si = 5.4307 * ANGSTROM_TO_BOHR
    si_lat = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]], dtype=np.float64) * a_si
    si_pos = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64) @ si_lat
    si_num = np.array([14, 14], dtype=np.int32)
    si_pbc = np.array([True, True, True], dtype=bool)
    res_si = d3.DispersionModel(si_num, si_pos, lattice=si_lat, periodic=si_pbc).get_dispersion(
        param, grad=True
    )
    cases["si_diamond_2atom"] = {
        "atomic_numbers": si_num.tolist(),
        "lattice_rows_bohr": si_lat.tolist(),
        "positions_bohr": si_pos.tolist(),
        "pbc": [True, True, True],
        "energy_ha": float(res_si["energy"]),
        "gradient_ha_per_bohr": np.asarray(res_si["gradient"], dtype=np.float64).tolist(),
        "virial_ha": np.asarray(res_si["virial"], dtype=np.float64).tolist(),
    }

    payload: dict[str, Any] = {
        "provenance": {
            "source": "simple-dftd3",
            "version": getattr(d3, "__version__", "1.7.0"),
            "damping": "BJ",
            "method": "pbe",
            "atm": True,
            "generated_at": datetime.now(UTC).isoformat(),
        },
        "cases": cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def freeze_pyscf_ae_refs(out_path: Path) -> dict[str, Any]:
    """Compute and freeze all-electron PySCF molecular and PBC reference values.

    Theory:
        Runs non-relativistic all-electron Kohn-Sham DFT with ``PySCF`` (``LDA,PW``
        and ``PBE,PBE``) for molecules and periodic solids to establish external
        parity targets for Phase 1.

    Algorithm:
        1. Molecular RKS (``H2O``, ``N2``, ``CO``) with ``sto-3g`` and ``def2-tzvp``:
           records total energy, energy components, and analytic nuclear forces.
        2. Periodic KRKS (``Si`` diamond 2-atom, ``MgO`` rocksalt 2-atom) with ``sto-3g``
           and 2x2x2 k-mesh: records per-cell total energy.

    Parameters:
        out_path: Destination JSON file path.

    Returns:
        Frozen fixture dictionary written to ``out_path``.

    Invariants:
        - All geometries are converted cleanly to Bohr and energies stored in Hartree.

    SIESTA/AE Mapping:
        Replaces pseudopotential-only SIESTA references with all-electron PySCF parity targets.
    """
    mol_specs = {
        "h2o": "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692",
        "n2": "N 0.0 0.0 -0.5488; N 0.0 0.0 0.5488",
        "co": "C 0.0 0.0 -0.6465; O 0.0 0.0 0.4849",
    }
    molecules: dict[str, Any] = {}
    for mname, atom_str in mol_specs.items():
        molecules[mname] = {}
        for basis in ("sto-3g", "def2-tzvp"):
            molecules[mname][basis] = {}
            for xc_label, xc_code in (("lda_pw92", "LDA,PW"), ("pbe", "PBE,PBE")):
                mol = gto.M(atom=atom_str, basis=basis, unit="Angstrom", verbose=0)
                mf = mol_dft.RKS(mol)
                mf.xc = xc_code
                mf.grids.level = 4
                mf.conv_tol = 1.0e-11
                e_tot = float(mf.kernel())
                grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
                molecules[mname][basis][xc_label] = {
                    "converged": bool(mf.converged),
                    "n_ao": int(mol.nao_nr()),
                    "n_elec": int(mol.nelectron),
                    "positions_bohr": np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64).tolist(),
                    "atomic_numbers": [int(mol.atom_charge(i)) for i in range(mol.natm)],
                    "e_total_ha": e_tot,
                    "e_nuc_ha": float(mf.scf_summary["nuc"]),
                    "e_1e_ha": float(mf.scf_summary["e1"]),
                    "e_coul_ha": float(mf.scf_summary["coul"]),
                    "e_xc_ha": float(mf.scf_summary["exc"]),
                    "forces_ha_per_bohr": (-grad).tolist(),
                }

    solids: dict[str, Any] = {}
    a_si = 5.4307
    cell_si = pbc_gto.Cell()
    cell_si.atom = f"Si 0.0 0.0 0.0; Si {0.25 * a_si} {0.25 * a_si} {0.25 * a_si}"
    cell_si.a = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * a_si
    cell_si.basis = "sto-3g"
    cell_si.unit = "Angstrom"
    cell_si.verbose = 0
    cell_si.build()

    a_mgo = 4.212
    cell_mgo = pbc_gto.Cell()
    cell_mgo.atom = f"Mg 0.0 0.0 0.0; O {0.5 * a_mgo} {0.5 * a_mgo} {0.5 * a_mgo}"
    cell_mgo.a = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * a_mgo
    cell_mgo.basis = "sto-3g"
    cell_mgo.unit = "Angstrom"
    cell_mgo.verbose = 0
    cell_mgo.build()

    for sname, cell_obj in (("si_diamond_2atom", cell_si), ("mgo_rocksalt_2atom", cell_mgo)):
        kpts = cell_obj.make_kpts([2, 2, 2])
        kmf = pbc_dft.KRKS(cell_obj, kpts).density_fit()
        kmf.xc = "PBE,PBE"
        kmf.conv_tol = 1.0e-9
        e_tot = float(kmf.kernel())
        solids[sname] = {
            "basis": "sto-3g",
            "xc": "PBE,PBE",
            "kmesh": [2, 2, 2],
            "converged": bool(kmf.converged),
            "n_ao": int(cell_obj.nao_nr()),
            "n_elec": int(cell_obj.nelectron),
            "lattice_rows_bohr": np.asarray(cell_obj.lattice_vectors(), dtype=np.float64).tolist(),
            "positions_bohr": np.asarray(cell_obj.atom_coords(unit="Bohr"), dtype=np.float64).tolist(),
            "e_total_ha": e_tot,
        }

    payload: dict[str, Any] = {
        "provenance": {
            "source": "PySCF",
            "version": str(pyscf.__version__),
            "relativistic": "non_relativistic",
            "mol_grid_level": 4,
            "generated_at": datetime.now(UTC).isoformat(),
        },
        "molecules": molecules,
        "solids": solids,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    """Entry point to generate Phase 0 frozen reference JSON fixtures.

    Theory:
        Orchestrates NIST, ``simple-dftd3``, and ``PySCF`` reference freezing into ``tests/fixtures/``.

    Algorithm:
        Calls :func:`freeze_nist_atoms`, :func:`freeze_dftd3_refs`, and :func:`freeze_pyscf_ae_refs`.

    Invariants:
        - Writes atomic-unit JSON fixtures with verified external provenance.

    SIESTA/AE Mapping:
        Replaces ``jsiesta/tests/fixtures/generate_fixtures.py``.
    """
    root = Path(__file__).resolve().parent.parent.parent / "tests" / "fixtures"
    freeze_nist_atoms(root / "nist_atoms.json")
    freeze_dftd3_refs(root / "dftd3_refs.json")
    freeze_pyscf_ae_refs(root / "pyscf_ae_refs.json")
    print(f"Froze NIST, dftd3, and PySCF references in {root}")


if __name__ == "__main__":
    main()
