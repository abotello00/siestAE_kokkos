"""The ``siesta-kokkos`` command: run a SIESTA-style ``.fdf`` input.

Theory:
    ``siesta-kokkos input.fdf > input.out`` reads the input, runs the self-consistent calculation and prints a
    report; results are also written to ``<SystemLabel>.json``, ``.FA``, ``.EIG``, ``.XV`` (and ``.bands`` when
    the input has ``%block BandLines``) in the current directory.

Algorithm:
    :func:`main` parses the arguments, reads the input with :func:`~siesta_kokkos.fdf.read_fdf`, optionally
    stops after the check (``--check``), runs, prints :func:`~siesta_kokkos.report.format_report` and writes the
    files.

Invariants:
    - Exit status 0: converged; 1: input or engine error; 2: SCF not converged; 3: ``--check`` found unused
      or repeated keywords.

SIESTA/AE Mapping:
    ``siesta < input.fdf > output``.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

from siesta_kokkos import __version__
from siesta_kokkos.fdf import read_fdf
from siesta_kokkos.report import format_report, write_files
from siesta_kokkos.runner import EngineError, EngineWarning, find_engine


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``siesta-kokkos`` command.

    Theory:
        See the module docstring.

    Algorithm:
        ``argparse`` -> read input -> (check) -> run -> report -> files.

    Parameters:
        argv: Command-line arguments without the program name (default: ``sys.argv[1:]``).

    Returns:
        Process exit status.

    Invariants:
        - Never raises for input or engine errors; prints ``ERROR:`` and returns 1.

    SIESTA/AE Mapping:
        SIESTA's main program.
    """
    ap = argparse.ArgumentParser(
        prog="siesta-kokkos",
        description="All-electron SIESTA-type DFT: run a SIESTA-style .fdf input file.",
    )
    ap.add_argument("input", nargs="?", help="input .fdf file")
    ap.add_argument("--check", action="store_true", help="read the input, report it and stop")
    ap.add_argument("--threads", type=int, default=None, help="number of host threads (default: all)")
    ap.add_argument("--out-dir", default=".", help="directory for the output files (default: .)")
    ap.add_argument("--profile", action="store_true", help="add a per-phase timing breakdown")
    ap.add_argument("--provisional-exports", action="store_true",
                    help="write bands also when the SCF does not converge (to <label>.bands.provisional)")
    ap.add_argument("--version", action="store_true", help="print version and engine path")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.version:
        try:
            engine = str(find_engine())
        except FileNotFoundError as exc:
            engine = f"not found ({exc})"
        print(f"siesta_kokkos {__version__}\nengine: {engine}")
        return 0
    if not args.input:
        ap.print_usage()
        return 1
    try:
        inp = read_fdf(args.input)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"ERROR: cannot read {args.input}: {exc}")
        return 1
    calc = inp.calculation
    for d in inp.duplicates:
        print(f"WARNING: input keyword {d!r} is given more than once; the first value is used")
    if args.check:
        try:
            calc.validate(bands=inp.band_path)
        except ValueError as exc:
            print(f"ERROR: {exc}")
            return 1
        s = calc.settings
        print(f"check: {args.input}: {calc.structure.n_atoms} atoms, "
              f"{'periodic' if calc.structure.is_periodic else 'molecule'}, {s.xc}, spin {s.spin}, "
              f"basis {s.basis}, grid {s.grid}, k-mesh {'x'.join(map(str, s.kmesh))}")
        for u in inp.unused:
            hint = inp.hints.get(u)
            print(f"WARNING: input keyword {u!r} was not used" + (f" ({hint})" if hint else ""))
        n_bad = len(inp.unused) + len(inp.duplicates)
        print("check: OK" if not n_bad else f"check: {len(inp.unused)} unused, {len(inp.duplicates)} repeated "
              "keyword(s)")
        return 0 if not n_bad else 3
    try:
        with warnings.catch_warnings():
            # Printed below with the CLI option instead (S-3).
            warnings.filterwarnings("ignore", message="not computed", category=RuntimeWarning)
            warnings.filterwarnings("ignore", category=EngineWarning)  # printed below (S-4)
            res = calc.run(bands=inp.band_path, threads=args.threads, profile=args.profile,
                           provisional_exports=args.provisional_exports)
    except (EngineError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    for w in res.engine_warnings:  # also in the report; stderr reaches the terminal when stdout is redirected
        print(f"WARNING: engine: {w}", file=sys.stderr)
    print(format_report(calc, res, system_name=inp.system_name, unused=inp.unused, hints=inp.hints), end="")
    if args.profile:
        print("Timings (s): " + ", ".join(f"{k} {v:.3f}" for k, v in res.timings.items() if v > 0.005))
    if res.exports_skipped:
        hint = "; use --provisional-exports" if "not converged" in res.exports_skipped_reason else ""
        print(f"WARNING: not computed: {', '.join(res.exports_skipped)} ({res.exports_skipped_reason}{hint})")
    files = write_files(calc, res, Path(args.out_dir))
    print("Files: " + " ".join(f.name for f in files))
    return 0 if res.converged else 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
