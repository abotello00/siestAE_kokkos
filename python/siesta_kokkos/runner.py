"""Locate and run the compiled ``siesta_kokkos_run`` engine.

Theory:
    All physics runs in the C++/Kokkos executable; Python writes its JSON input and reads its JSON output.

Algorithm:
    The executable is taken from ``$SIESTA_KOKKOS_RUN`` if set, else from the repository build directories
    (``build/cpu-openmp``, ``build/gpu-cuda``, ``build/gpu-hip``, ``build/gpu-sycl``, ``build/cpu-serial``,
    ``build/lin-openmp``, ``build/lin-cuda``), else from ``PATH``. Each call runs it in a subprocess with
    ``OMP_PROC_BIND=false`` (unless set) and an optional thread count.

Invariants:
    - A failed run raises :class:`EngineError` with the engine's error message; no partial results.

SIESTA/AE Mapping:
    Plays the role of launching the ``siesta`` binary on an input file.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILD_DIRS = ("cpu-openmp", "gpu-cuda", "gpu-hip", "gpu-sycl", "cpu-serial", "lin-openmp", "lin-cuda")


class EngineError(RuntimeError):
    """The engine exited with an error.

    Theory:
        Input validation (geometry, basis, configuration) happens in C++; its message is passed on verbatim.

    Algorithm:
        Raised by :func:`run_engine` when the subprocess returns a non-zero status.

    Invariants:
        - ``str(err)`` contains the engine's ``Error:`` line when there is one.

    SIESTA/AE Mapping:
        SIESTA's ``die()`` messages.
    """


def find_engine() -> Path:
    """Return the path of the ``siesta_kokkos_run`` executable.

    Theory:
        One executable serves every backend; which one is in use is chosen at build time.

    Algorithm:
        ``$SIESTA_KOKKOS_RUN``, then the repository build directories in a fixed order, then ``PATH``.

    Returns:
        Path to an existing executable.

    Invariants:
        - Raises ``FileNotFoundError`` with build instructions if none is found.

    SIESTA/AE Mapping:
        The ``siesta`` binary on ``PATH``.
    """
    env = os.environ.get("SIESTA_KOKKOS_RUN")
    if env:
        p = Path(env).expanduser()
        if p.is_file():
            return p
        raise FileNotFoundError(f"SIESTA_KOKKOS_RUN={env} does not exist")
    for d in _BUILD_DIRS:
        p = REPO_ROOT / "build" / d / "siesta_kokkos_run"
        if p.is_file():
            return p
    which = shutil.which("siesta_kokkos_run")
    if which:
        return Path(which)
    raise FileNotFoundError(
        "siesta_kokkos_run not found. Build it with `make build-openmp` (or `cmake --preset cpu-openmp && "
        "cmake --build --preset cpu-openmp`) or set SIESTA_KOKKOS_RUN to its path."
    )


def _env(threads: int | None) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("OMP_PROC_BIND", "false")
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(int(threads))
    return env


def run_engine(args: list[str], *, threads: int | None = None) -> dict[str, Any]:
    """Run the engine with command-line arguments and return its parsed JSON output.

    Theory:
        Every engine mode prints a single JSON document on standard output.

    Algorithm:
        ``subprocess.run`` with captured output; JSON is parsed from the first ``{`` on standard output.

    Parameters:
        args: Arguments after the executable name, e.g. ``["--run-scf", "case.json"]``.
        threads: Number of host threads (``OMP_NUM_THREADS``); ``None`` keeps the environment's value.

    Returns:
        The parsed JSON object.

    Invariants:
        - Raises :class:`EngineError` on a non-zero exit status.

    SIESTA/AE Mapping:
        ``siesta < input.fdf > output``.
    """
    proc = subprocess.run(
        [str(find_engine()), *args], capture_output=True, text=True, env=_env(threads), check=False
    )
    if proc.returncode != 0:
        msg = "\n".join(line for line in proc.stderr.splitlines() if "Error" in line) or proc.stderr[-2000:]
        raise EngineError(f"siesta_kokkos_run {' '.join(args)} failed (exit {proc.returncode}): {msg.strip()}")
    text = proc.stdout
    start = text.find("{")
    if start < 0:
        raise EngineError(f"no JSON output from siesta_kokkos_run {' '.join(args)}")
    result: dict[str, Any] = json.loads(text[start:])
    return result


def run_case(case: dict[str, Any], mode: str = "--run-scf", *, extra: list[str] | None = None,
             threads: int | None = None) -> dict[str, Any]:
    """Write a ``case.json`` to a temporary file, run one engine mode on it, return the JSON output.

    Theory:
        ``case.json`` is the engine's complete input: a ``structure`` block in Bohr and a ``config`` block.

    Algorithm:
        Temporary directory, :func:`run_engine`, clean-up.

    Parameters:
        case: Case dictionary (see :meth:`siesta_kokkos.Calculation.to_case`).
        mode: Engine mode flag (``--run-scf``, ``--optimize-basis``, ``--check-symmetry``).
        extra: Additional flags such as ``["--profile-scf"]``.
        threads: Number of host threads.

    Returns:
        The parsed JSON output.

    Invariants:
        - The temporary file is removed even when the run fails.

    SIESTA/AE Mapping:
        Running SIESTA on a generated input file.
    """
    with tempfile.TemporaryDirectory(prefix="siesta_kokkos_") as tmp:
        path = Path(tmp) / "case.json"
        path.write_text(json.dumps(case), encoding="utf-8")
        return run_engine([mode, str(path), *(extra or [])], threads=threads)
