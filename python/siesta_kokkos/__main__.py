"""``python -m siesta_kokkos input.fdf``: same as the ``siesta-kokkos`` command.

Theory:
    Runs :func:`siesta_kokkos.cli.main` so the command works without installing console scripts.

Algorithm:
    Delegates to :func:`siesta_kokkos.cli.main` and exits with its status.

Invariants:
    - Identical behaviour to ``siesta-kokkos``.

SIESTA/AE Mapping:
    ``siesta < input.fdf``.
"""

from __future__ import annotations

import sys

from siesta_kokkos.cli import main

sys.exit(main())
