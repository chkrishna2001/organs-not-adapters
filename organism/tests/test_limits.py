"""The lifted limits reach every module that reads them (in a fresh interpreter: they are module globals)."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

CHECK = """
import importlib
from organism.loop import limits
for name, (value, modules) in limits.LIFTED.items():
    for m in modules.split():
        assert hasattr(importlib.import_module('organism.loop.' + m), name), (name, m)
limits.lift()
for name, (value, modules) in limits.LIFTED.items():
    for m in modules.split():
        assert getattr(importlib.import_module('organism.loop.' + m), name) == value, (name, m)
"""


def test_every_lifted_limit_reaches_the_modules_that_read_it():
    r = subprocess.run([sys.executable, "-c", CHECK], cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
