"""The local Kaggle watcher's requeue: a kernel stuck QUEUED is deleted and pushed again under a new name (2026-12-09). Kaggle, the push and the clock are faked; nothing touches the network."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import watch_kaggle_kernel as w  # noqa: E402

TEMPLATE = "{python} scripts/kaggle_push_dev_population.py --timeout-sec 60 --slug-suffix -5{r} --owner me"


class FakeKaggle:
    """Kernel statuses by name; deletes and pushes are recorded."""

    def __init__(self, statuses: dict[str, list[str]], push_ok: bool = True, delete_ok: bool = True):
        self.statuses = {k: list(v) for k, v in statuses.items()}
        self.push_ok, self.delete_ok = push_ok, delete_ok
        self.deleted: list[str] = []
        self.pushed: list[list[str]] = []
        self.pulled: list[str] = []

    def status(self, kernel: str) -> str:
        seq = self.statuses[kernel]
        return seq.pop(0) if len(seq) > 1 else seq[0]

    def run(self, cmd: list[str]) -> tuple[int, str]:
        if cmd[1:5] == ["-m", "kaggle", "kernels", "delete"]:
            self.deleted.append(cmd[-1])
            return (0, f"Kernel {cmd[-1]} deleted successfully") if self.delete_ok else (1, "403 Forbidden")
        if "pull-results" in cmd:
            self.pulled.append(cmd[cmd.index("pull-results") + 1])
            out = Path(cmd[cmd.index("--out-dir") + 1])
            (out / "hf").mkdir(parents=True, exist_ok=True)
            return 0, "pulled"
        if cmd[1] == "-c":  # hf_state
            return 1, "no repo"
        raise AssertionError(cmd)

    def subprocess_run(self, cmd, **kw):
        self.pushed.append(cmd)
        suffix = cmd[cmd.index("--slug-suffix") + 1]
        out = f"PSSM token minted, expires in 120 min\npushed me/dev{suffix} from local commit abc, time limit 60s\n"
        return SimpleNamespace(returncode=0 if self.push_ok else 1, stdout=out if self.push_ok else "", stderr="")


needs_ctl = pytest.mark.skipif(not w.KAGGLE_CTL.exists(), reason="needs Infrastructure/kaggle/kaggle_ctl.py, which is not in this repository")


@pytest.fixture
def fake(monkeypatch):
    def install(kaggle: FakeKaggle):
        monkeypatch.setattr(w, "kernel_status", kaggle.status)
        monkeypatch.setattr(w, "run", kaggle.run)
        monkeypatch.setattr(w.subprocess, "run", kaggle.subprocess_run)
        clock = [1_000_000.0]
        monkeypatch.setattr(w.time, "time", lambda: clock[0])
        monkeypatch.setattr(w.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
        return kaggle
    return install


def test_repush_command_fills_python_and_suffix():
    cmd = w.repush_command(TEMPLATE, 2)
    assert cmd[0] == sys.executable
    assert cmd[cmd.index("--slug-suffix") + 1] == "-5-r2"


def test_requeue_deletes_then_pushes_under_the_new_name(fake):
    k = fake(FakeKaggle({"me/dev-5": ["queued"]}))
    logs: list[str] = []
    assert w.requeue("me/dev-5", "hf/dev-5", TEMPLATE, 1, logs.append) == ("me/dev-5-r1", "hf/dev-5-r1")
    assert k.deleted == ["me/dev-5"]
    assert k.pushed[0][k.pushed[0].index("--slug-suffix") + 1] == "-5-r1"


def test_requeue_leaves_a_kernel_that_has_started(fake):
    k = fake(FakeKaggle({"me/dev-5": ["running"]}))
    assert w.requeue("me/dev-5", "hf/dev-5", TEMPLATE, 1, lambda s: None) is None
    assert k.deleted == [] and k.pushed == []


def test_requeue_does_not_push_when_the_delete_fails(fake):
    k = fake(FakeKaggle({"me/dev-5": ["queued"]}, delete_ok=False))
    assert w.requeue("me/dev-5", "hf/dev-5", TEMPLATE, 1, lambda s: None) is None
    assert k.pushed == []


def test_requeue_reports_a_failed_push(fake):
    fake(FakeKaggle({"me/dev-5": ["queued"]}, push_ok=False))
    assert w.requeue("me/dev-5", "hf/dev-5", TEMPLATE, 1, lambda s: None) is None


def _main(monkeypatch, tmp_path, *extra):
    argv = ["watch", "me/dev-5", "hf/dev-5", str(tmp_path / "out"), str(tmp_path / "watch.log"),
            str(tmp_path / "DONE"), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    w.main()
    return (tmp_path / "DONE").read_text(encoding="utf-8"), (tmp_path / "watch.log").read_text(encoding="utf-8")


@needs_ctl
def test_main_follows_the_repushed_kernel_to_its_results(fake, monkeypatch, tmp_path):
    k = fake(FakeKaggle({"me/dev-5": ["queued"], "me/dev-5-r1": ["running", "running", "complete"]}))
    done, log = _main(monkeypatch, tmp_path, "--requeue-minutes", "20", "--repush", TEMPLATE)
    assert done == "complete"
    assert k.deleted == ["me/dev-5"] and len(k.pushed) == 1
    assert k.pulled == ["me/dev-5-r1"]
    assert "watching me/dev-5-r1 (attempt 2), HF hf/dev-5-r1" in log


@needs_ctl
def test_main_stops_pushing_after_requeue_max(fake, monkeypatch, tmp_path):
    k = fake(FakeKaggle({"me/dev-5": ["queued"], "me/dev-5-r1": ["queued"]}))
    done, _ = _main(monkeypatch, tmp_path, "--requeue-minutes", "20", "--repush", TEMPLATE, "--requeue-max", "1",
                    "--queued-minutes", "100")
    assert done == "still-queued"
    assert k.deleted == ["me/dev-5"] and len(k.pushed) == 1


@needs_ctl
def test_main_without_requeue_never_deletes(fake, monkeypatch, tmp_path):
    k = fake(FakeKaggle({"me/dev-5": ["queued"]}))
    done, _ = _main(monkeypatch, tmp_path, "--queued-minutes", "30")
    assert done == "still-queued" and k.deleted == [] and k.pushed == []


def test_repush_needs_the_suffix_placeholder(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["watch", "a/b", "h/b", str(tmp_path), str(tmp_path / "l"), str(tmp_path / "d"),
                                      "--requeue-minutes", "20", "--repush", "python push.py --slug-suffix -5"])
    with pytest.raises(SystemExit):
        w.main()
