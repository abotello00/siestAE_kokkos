"""Human-readable report and SIESTA-format output files.

Theory:
    The report follows the order of a SIESTA output: system, species and basis, SCF table, final energy
    decomposition, forces, stress, Mulliken populations, timings.

Algorithm:
    :func:`format_report` returns the text; :func:`write_files` writes ``<label>.json``, ``.FA``, ``.EIG``,
    ``.XV`` and, with a band path, ``.bands``, in SIESTA's formats.

Invariants:
    - Report values are the :class:`~siesta_kokkos.results.Results` values printed in fixed formats.

SIESTA/AE Mapping:
    SIESTA's standard output and its ``.FA``, ``.EIG``, ``.XV``, ``.bands`` files.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from siesta_kokkos import __version__
from siesta_kokkos.calculation import Calculation
from siesta_kokkos.results import Results
from siesta_kokkos.units import ANG_BOHR, BOHR_ANG

_L = "spdfghi"


def _shell_names(radial: list[dict[str, object]]) -> list[str]:
    core_count: dict[int, int] = {}
    for r in radial:
        if r["core"]:
            core_count[int(str(r["l"]))] = core_count.get(int(str(r["l"])), 0) + 1
    seen_core: dict[int, int] = {}
    names = []
    for r in radial:
        lval = int(str(r["l"]))
        if r["core"]:
            n = lval + 1 + seen_core.get(lval, 0)
            seen_core[lval] = seen_core.get(lval, 0) + 1
            names.append(f"{n}{_L[lval]} core")
        else:
            n = lval + 1 + core_count.get(lval, 0)
            names.append(f"{n}{_L[lval]} zeta {r['zeta']}")
    return names


def format_report(calc: Calculation, res: Results, *, system_name: str = "", unused: list[str] | None = None,
                  hints: dict[str, str] | None = None) -> str:
    """Text report of a finished calculation.

    Theory:
        Everything a user needs to judge a run: inputs as understood, convergence, and results with units.

    Algorithm:
        Fixed-format string assembly.

    Parameters:
        calc: The calculation that was run.
        res: Its results.
        system_name: Optional ``SystemName``.
        unused: Input keywords that were not used.
        hints: Explanations for some unused keywords.

    Returns:
        The report text.

    Invariants:
        - Ends with a newline.

    SIESTA/AE Mapping:
        SIESTA's standard output.
    """
    s, st = calc.settings, calc.structure
    out: list[str] = []
    w = out.append
    w(f"siesta_kokkos {__version__} -- all-electron SIESTA-type DFT (C++20/Kokkos)")
    w("=" * 78)
    if system_name:
        w(f"System: {system_name}")
    w(f"Label:  {calc.label}")
    if unused:
        for u in unused:
            hint = (hints or {}).get(u)
            w(f"WARNING: input keyword {u!r} was not used" + (f" ({hint})" if hint else ""))
    for msg in res.engine_warnings:
        w(f"WARNING: engine: {msg}")
    w("")
    w(f"Structure: {st.n_atoms} atoms, " + (f"periodic, volume {st.volume_ang3:.4f} Ang^3" if st.is_periodic
                                             else "molecule (non-periodic, no box)"))
    if st.is_periodic:
        w("  Lattice vectors (Ang):")
        for v in st.cell:
            w(f"    {v[0]:12.6f} {v[1]:12.6f} {v[2]:12.6f}")
    w("  Atoms (Ang):")
    for i, (sym, p) in enumerate(zip(st.symbols, st.positions, strict=True)):
        w(f"    {i + 1:4d} {sym:6s} {p[0]:12.6f} {p[1]:12.6f} {p[2]:12.6f}")
    w("")
    if st.is_periodic:
        shift = s.effective_kshift(st.cell)
        kdesc = "x".join(str(k) for k in s.kmesh) + (" shifted" if any(x != 0.0 for x in shift) else
                                                     " Gamma-centred")
    else:
        kdesc = "Gamma (molecule)"
    w(f"Settings: {s.xc}, spin {s.spin}, relativity {s.relativistic_mode}, basis {s.basis}, grid {s.grid},")
    w(f"          k-mesh {kdesc}, T = {s.temperature_k:g} K, symmetry {'on' if s.symmetry else 'off'}")
    w("")
    w("Species and basis (all-electron, generated from the confined free atom):")
    for sp in res.basis:
        w(f"  {sp['label']} (Z = {sp['atomic_number']}): {sp['orbitals_per_atom']} orbitals per atom")
        for name, r in zip(_shell_names(sp["radial_functions"]), sp["radial_functions"], strict=True):
            w(f"     {name:16s} r_c = {r['rcut_bohr'] * BOHR_ANG:6.3f} Ang")
    w("")
    w(f"Size: {res.n_orbitals} orbitals, {res.n_electrons:g} electrons, "
      f"{len(res.kpoints)} irreducible k-points, {res.n_grid_points} grid points")
    w("")
    w("SCF:   iter        E_KS (eV)       dE (eV)     dDmax    dHmax (eV)")
    prev = None
    for h in res.scf_history:
        de = "" if prev is None else f"{h['free_energy_ev'] - prev:13.3e}"
        w(f"      {int(h['iteration']):4d} {h['free_energy_ev']:16.6f} {de:>13s} {h['dm_max']:9.2e} "
          f"{h['h_max_ev']:11.2e}")
        prev = h["free_energy_ev"]
    w(f"SCF {'converged' if res.converged else 'NOT converged (' + res.outcome + ')'} after "
      f"{res.n_iterations} iterations")
    if s.mixing.lower() not in ("density", "density_matrix", "dm") and res.raw.get("mixing_mode") == "density_matrix":
        w("    (density-matrix mixing was used: a spin channel has no electrons)")
    w("")
    w("Final energy (eV):")
    for k, v in res.energies_ev.items():
        w(f"  {k:14s} {v:20.6f}")
    w(f"  {'Fermi level':14s} {res.fermi_level_ev:20.6f}")
    if res.eigenvalues_ev.size and st.is_periodic:
        if res.is_insulator():
            vbm, cbm = res.band_edges()
            w(f"  {'band edges':14s} {vbm:12.4f} {cbm:10.4f}   gap {cbm - vbm:.4f} eV (SCF k-mesh)")
        else:
            w(f"  {'metallic':14s} bands cross the Fermi level")
    elif res.eigenvalues_ev.size:
        vbm, cbm = res.band_edges()
        if np.isfinite(cbm - vbm):
            w(f"  {'HOMO / LUMO':14s} {vbm:12.4f} {cbm:10.4f}   gap {cbm - vbm:.4f} eV")
        else:
            w(f"  {'HOMO / LUMO':14s} {vbm:12.4f} {cbm:10.4f}   (no level on one side of the Fermi energy)")
    if res.forces_ev_ang is not None and res.stress_gpa is not None:
        w("")
        w("Forces (eV/Ang):")
        for i, f in enumerate(res.forces_ev_ang):
            w(f"    {i + 1:4d} {f[0]:12.6f} {f[1]:12.6f} {f[2]:12.6f}")
        tot = res.forces_ev_ang.sum(axis=0)
        w(f"    {'Tot':>4s} {tot[0]:12.6f} {tot[1]:12.6f} {tot[2]:12.6f}")
        w(f"    {'Max':>4s} {np.abs(res.forces_ev_ang).max():12.6f}")
        if st.is_periodic:
            w("")
            w("Stress tensor (GPa):")
            for row in res.stress_gpa:
                w(f"    {row[0]:12.5f} {row[1]:12.5f} {row[2]:12.5f}")
            w(f"Pressure (GPa): {res.pressure_gpa:.5f}")
    elif s.forces:
        w("")
        w(f"Forces and stress: not computed ({res.outcome})")
    w("")
    w("Mulliken populations (electrons)" + (" and moments (mu_B):" if s.nspin > 1 else ":"))
    for i, q in enumerate(res.mulliken_charges):
        line = f"    {i + 1:4d} {st.symbols[i]:6s} {q:12.6f}"
        if s.nspin > 1:
            m = res.magnetic_moments[i]
            line += f"   m = ({m[0]:8.4f} {m[1]:8.4f} {m[2]:8.4f})"
        w(line)
    if s.nspin > 1:
        m = res.total_magnetic_moment
        w(f"    total moment ({m[0]:.4f} {m[1]:.4f} {m[2]:.4f}) mu_B")
    w("")
    if res.backends:
        b = res.backends
        def stage(k: str) -> str:
            # T-1: device kernels on a CPU build run on host threads; say so rather than "device".
            where = "device" if b[k].get("on_device") else "host"
            return f"{k} {where}" + (" (device kernels)" if b[k].get("device_kernels") and where == "host" else "")

        stages = ", ".join(stage(k) for k in ("hartree", "grid", "eigen", "bands_eigen") if k in b)
        threads = b.get("host_concurrency", b.get("concurrency", "?"))  # older JSON: concurrency only
        w(f"Backends: {stages} ({b.get('execution_space', '?')}, {threads} host threads)")
    # S-8: the driver time leaves out bands, exports and process start-up; show each part.
    t = res.timings
    parts = [f"species {t['species']:.2f}"] if t.get("species", 0.0) > 0.0 else []  # T-2
    parts += [f"SCF driver {t['total']:.2f}"]
    parts += [f"{name} {t[k]:.2f}" for k, name in (("bands", "bands"), ("tight_binding", "tight binding"))
              if t.get(k, 0.0) > 0.0]
    parts += [f"{name} {t[k]:.2f}" for k, name in (("engine", "engine process"), ("elapsed", "elapsed"))
              if k in t]
    threads = res.raw.get("timing", {}).get("threads")
    w("Time (s): " + ", ".join(parts) + (f" ({threads} threads)" if threads else ""))
    return "\n".join(out) + "\n"


def write_files(calc: Calculation, res: Results, directory: str | Path = ".") -> list[Path]:
    """Write ``<label>.json``, ``.FA``, ``.EIG``, ``.XV`` (and ``.bands``) in SIESTA's formats.

    Theory:
        Lets SIESTA post-processing tools (``eig2bxsf``, ``gnubands``, plotting scripts) read the results.

    Algorithm:
        Plain text writers; ``.bands`` path coordinates are in 1/Bohr as in SIESTA.

    Parameters:
        calc: The calculation (label, structure).
        res: Its results.
        directory: Output directory.

    Returns:
        Paths of the written files.

    Invariants:
        - ``.FA`` in eV/Ang, ``.EIG`` and ``.bands`` energies in eV, ``.XV`` in Bohr.
        - ``.FA`` only when the engine computed forces (``Results.forces_computed``).
        - Bands of an unconverged run (``provisional_exports``) go to ``<label>.bands.provisional``.

    SIESTA/AE Mapping:
        SIESTA ``write_fa``, ``write_eig``, ``write_xv``, ``write_bands``.
    """
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    lab = calc.label
    written: list[Path] = []

    p = d / f"{lab}.json"
    res.save_json(p)
    written.append(p)

    p = d / f"{lab}.FA"
    if res.forces_ev_ang is not None:
        lines = [f"{calc.structure.n_atoms:6d}"]
        lines += [f"{i + 1:6d} {f[0]:14.8f} {f[1]:14.8f} {f[2]:14.8f}" for i, f in enumerate(res.forces_ev_ang)]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(p)
    elif p.exists():
        # S-2: no forces this run; an older .FA must not pass for this geometry's forces.
        warnings.warn(f"{p} is from an earlier run: this run computed no forces and did not write it",
                      stacklevel=2)

    e = res.eigenvalues_ev
    if e.size:
        p = d / f"{lab}.EIG"
        n_blk, n_k, n_b = e.shape
        lines = [f"{res.fermi_level_ev:16.8f}", f"{n_b:6d} {n_blk:6d} {n_k:6d}"]
        for k in range(n_k):
            vals = np.concatenate([e[blk, k] for blk in range(n_blk)])
            for start in range(0, vals.size, 10):
                head = f"{k + 1:5d}" if start == 0 else "     "
                lines.append(head + "".join(f"{v:12.5f}" for v in vals[start:start + 10]))
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(p)

    st = calc.structure
    p = d / f"{lab}.XV"
    lines = [f"{v[0] * ANG_BOHR:18.9f}{v[1] * ANG_BOHR:18.9f}{v[2] * ANG_BOHR:18.9f}"
             f"{0.0:18.9f}{0.0:18.9f}{0.0:18.9f}" for v in st.cell]
    lines.append(f"{st.n_atoms:12d}")
    labels = list(st.species_labels)
    for sym, z, pos in zip(st.symbols, st.atomic_numbers, st.positions, strict=True):
        x = pos * ANG_BOHR
        lines.append(f"{labels.index(sym) + 1:3d}{z:6d}{x[0]:18.9f}{x[1]:18.9f}{x[2]:18.9f}"
                     f"{0.0:18.9f}{0.0:18.9f}{0.0:18.9f}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(p)

    if res.bands is not None:
        b = res.bands
        # S-3: bands of an unconverged run never take the place of a converged .bands.
        p = d / (f"{lab}.bands" if res.converged else f"{lab}.bands.provisional")
        x = b.x * BOHR_ANG
        n_blk, n_k, n_b = b.energies_ev.shape
        lines = [f"{b.fermi_level_ev:16.8f}", f"{x[0]:14.8f}{x[-1]:14.8f}",
                 f"{b.energies_ev.min():14.6f}{b.energies_ev.max():14.6f}", f"{n_b:6d}{n_blk:6d}{n_k:6d}"]
        for k in range(n_k):
            vals = np.concatenate([b.energies_ev[blk, k] for blk in range(n_blk)])
            for start in range(0, vals.size, 10):
                head = f"{x[k]:12.6f}" if start == 0 else " " * 12
                lines.append(head + "".join(f"{v:12.4f}" for v in vals[start:start + 10]))
        lines.append(f"{len(b.ticks):6d}")
        lines += [f"{t * BOHR_ANG:12.6f} '{lab_}'" for t, lab_ in zip(b.ticks, b.labels, strict=True)]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(p)
    return written
