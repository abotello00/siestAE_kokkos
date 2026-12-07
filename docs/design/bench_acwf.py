"""Run the ACWF all-electron EOS verification for a set of unaries and write the results (OPEN_ISSUES B1).

Usage:  .venv/bin/python docs/design/bench_acwf.py [--basis DZP] [--grid intermediate] [--kspacing 0.10]
                                                  [--energy-shift-ev X] [--out docs/design/acwf_results_DZP.json]
                                                  [config ...]

Each configuration is "<Element>-X/<SC|BCC|FCC|Diamond>"; the default set spans light to heavy, insulators and
metals. Results: per configuration the seven (V, E) points, the fit, and epsilon, nu, Delta against the
WIEN2k/FLEUR average (tests/fixtures/acwf_ae_average_unaries.json).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from siesta_kokkos_tools.acwf import (
    EV_ANG3_GPA,
    delta,
    epsilon,
    fit_birch_murnaghan,
    load_reference,
    nu,
    run_eos,
)

DEFAULT = ["Li-X/BCC", "Na-X/BCC", "C-X/Diamond", "Si-X/Diamond", "Ge-X/Diamond", "Al-X/FCC", "Mg-X/FCC",
           "Cu-X/FCC", "Ag-X/FCC", "Au-X/FCC", "Pt-X/FCC", "Pb-X/FCC", "Mo-X/BCC", "W-X/BCC", "Fe-X/BCC"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*", default=DEFAULT)
    ap.add_argument("--basis", default="DZP")
    ap.add_argument("--grid", default="intermediate")
    ap.add_argument("--kspacing", type=float, default=0.10)
    ap.add_argument("--energy-shift-ev", type=float, default=None,
                    help="energy shift for all species (default: the per-element-class engine default)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"docs/design/acwf_results_{args.basis}.json")
    results = json.loads(out.read_text()) if out.is_file() else {}
    ref = load_reference()
    print(f"{'configuration':16s} {'V0 (A^3)':>9s} {'ref':>9s} {'B0 (GPa)':>9s} {'ref':>8s} {'B1':>6s} {'ref':>6s} "
          f"{'eps':>6s} {'nu':>6s} {'Delta':>7s} {'time':>6s}")
    for cfg in args.configs:
        if cfg in results:
            continue
        el, conf = cfg.split("-X/")
        t0 = time.time()
        extra = {} if args.energy_shift_ev is None else {"energy_shift_ev": args.energy_shift_ev}
        vols, ens = run_eos(el, conf, ref[cfg], basis=args.basis, grid=args.grid, kspacing=args.kspacing, **extra)
        fit = fit_birch_murnaghan(vols, ens)
        r = ref[cfg]
        results[cfg] = {"volumes": vols.tolist(), "energies": ens.tolist(),
                        "fit": {"v0": fit.v0, "b0": fit.b0, "b1": fit.b1, "e0": fit.e0},
                        "epsilon": epsilon(fit, r), "nu": nu(fit, r), "delta_mev": delta(fit, r),
                        "settings": {"basis": args.basis, "grid": args.grid, "kspacing": args.kspacing,
                                     "energy_shift_ev": args.energy_shift_ev},
                        "time_s": time.time() - t0}
        out.write_text(json.dumps(results, indent=1))
        x = results[cfg]
        print(f"{cfg:16s} {fit.v0:9.4f} {r.v0:9.4f} {fit.b0 * EV_ANG3_GPA:9.2f} {r.b0 * EV_ANG3_GPA:8.2f} "
              f"{fit.b1:6.2f} {r.b1:6.2f} {x['epsilon']:6.3f} {x['nu']:6.3f} {x['delta_mev']:7.3f} "
              f"{x['time_s']:6.0f}", flush=True)


if __name__ == "__main__":
    main()
