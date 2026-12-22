"""Offline gate for the Ep116 development replay's own glue: Ep116's CPU end-to-end gate (scripted core, simulated user, real
lifecycle) run with the replay's `DevRun` class in place of `StagedRun`, so that the live-progress wrapper of the case stage is
exercised. It says nothing about the 7B.

    python scripts/ep116_dev_cpu_gate.py --out <scratch dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import ep116_cpu_e2e as e2e  # noqa: E402
import lifecycle_ep116_dev_run as dv  # noqa: E402
import lifecycle_ep116_run as k116  # noqa: E402

_configure = k116.configure


def configure(order=None) -> None:
    _configure(order)
    k116.k108.Run = dv.DevRun


k116.configure = configure

if __name__ == "__main__":
    sys.exit(e2e.main())
