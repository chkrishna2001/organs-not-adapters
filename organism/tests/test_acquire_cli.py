"""acquire_cli.main's exit code: 0 for any completed run (registered or not),
nonzero only for a crash (an uncaught exception)."""
import importlib.util
import sys
from pathlib import Path

import pytest

from organism.loop.orchestrator import AcquisitionResult

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
for _p in (str(_SCRIPTS), str(_SCRIPTS.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_SPEC = importlib.util.spec_from_file_location(
    "acquire_cli", Path(__file__).resolve().parents[2] / "scripts" / "acquire_cli.py"
)
acquire_cli = importlib.util.module_from_spec(_SPEC)
sys.modules["acquire_cli"] = acquire_cli
_SPEC.loader.exec_module(acquire_cli)


def _run(monkeypatch, tmp_path, result=None, exc=None):
    def fake_run_one(**kwargs):
        if exc is not None:
            raise exc
        return result

    monkeypatch.setattr(acquire_cli, "run_one", fake_run_one)
    out = tmp_path / "r.json"
    return acquire_cli.main(["--skill", "agent_scope", "--gate", "json_aware", "--result-json", str(out)])


def test_not_registered_is_a_valid_completed_outcome_exit_0(monkeypatch, tmp_path):
    res = AcquisitionResult(registered=False, reason="exhausted 3 remediation rounds")
    assert _run(monkeypatch, tmp_path, result=res) == 0
    assert '"registered": false' in (tmp_path / "r.json").read_text()


def test_crash_propagates_not_swallowed_into_exit_0(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError):
        _run(monkeypatch, tmp_path, exc=RuntimeError("boom"))
