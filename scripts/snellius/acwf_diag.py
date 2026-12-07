"""One ACWF EOS with extra Settings, keeping the seven points even when the fit has no minimum.

    python scripts/snellius/acwf_diag.py Au-X/FCC tier2 tight out.json [key=value ...]

key=value pairs are siesta_kokkos.Settings fields (e.g. relativity=none, basis_radius_ang=3.7), plus
kspacing=<1/Angstrom> for the k-mesh (default 0.10). Dictionary fields take label:value pairs separated by
commas (frozen_core_electrons=W:60).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from siesta_kokkos_tools.acwf import epsilon, fit_birch_murnaghan, load_reference, nu, run_eos


def _value(s: str):
    for conv in (int, float):
        try:
            return conv(s)
        except ValueError:
            pass
    return s


def main() -> None:
    cfg, basis, grid, out = sys.argv[1:5]
    extra = {k: ({kk: _value(vv) for kk, vv in (p.split(":", 1) for p in v.split(","))} if ":" in v else _value(v))
             for k, v in (a.split("=", 1) for a in sys.argv[5:])}
    kspacing = float(extra.pop("kspacing", 0.10))
    ref = load_reference()[cfg]
    el, conf = cfg.split("-X/")
    t0 = time.time()
    vols, ens = run_eos(el, conf, ref, basis=basis, grid=grid, kspacing=kspacing, **extra)
    res = {"config": cfg, "basis": basis, "grid": grid, "settings": extra, "kspacing": kspacing,
           "volumes": vols.tolist(), "energies": ens.tolist(), "time_s": time.time() - t0}
    try:
        fit = fit_birch_murnaghan(vols, ens)
        res.update(fit={"v0": fit.v0, "b0": fit.b0, "b1": fit.b1, "e0": fit.e0},
                   epsilon=epsilon(fit, ref), nu=nu(fit, ref), v0_err_pct=100 * (fit.v0 / ref.v0 - 1))
    except ValueError as exc:
        res["fit_error"] = str(exc)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("volumes", "energies")}))


if __name__ == "__main__":
    main()
