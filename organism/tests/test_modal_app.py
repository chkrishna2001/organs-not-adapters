"""The Modal app's own logic, with a stand-in for the `modal` package: settings, the access code, and that no key or code is
written into the source. Nothing here shows that Modal accepts the app: that takes a deploy."""
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

APP = Path(__file__).resolve().parents[2] / "deploy" / "modal_app.py"
CODE = "my-own-long-code"


def _load(monkeypatch, **env):
    fake = MagicMock()
    fake.is_local.return_value = True
    monkeypatch.setitem(sys.modules, "modal", fake)
    for name in ("ORGANISM_CORE_MODEL", "ORGANISM_CORE_REVISION", "ORGANISM_CORE_GPU", "ORGANISM_TRAIN_GPU",
                 "ORGANISM_ACCESS_CODE", "ORGANISM_SERVER_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    spec = importlib.util.spec_from_file_location("modal_app_under_test", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, fake


def test_the_defaults_and_what_the_containers_are_given(monkeypatch):
    app, fake = _load(monkeypatch, ORGANISM_ACCESS_CODE=CODE)
    assert app.MODEL["name"] == "llama-3.3-70b-awq" and app.MODEL["gpu"] == "A100-80GB" and app.TRAIN_GPU == "T4"
    given = fake.Secret.from_dict.call_args.args[0]
    assert given["ORGANISM_ACCESS_CODE"] == CODE and len(given["ORGANISM_SERVER_KEY"]) == 48


def test_the_server_key_is_new_at_every_deploy(monkeypatch):
    keys = [_load(monkeypatch, ORGANISM_ACCESS_CODE=CODE)[0].passed["ORGANISM_SERVER_KEY"] for _ in range(2)]
    assert keys[0] != keys[1]


@pytest.mark.parametrize("code", ["", "short", "has a space in it", "has#a-hash-in-it"])
def test_no_deploy_without_the_deployers_own_access_code(monkeypatch, code):
    with pytest.raises(SystemExit, match="ORGANISM_ACCESS_CODE"):
        _load(monkeypatch, ORGANISM_ACCESS_CODE=code)


def test_model_and_gpus_are_settings(monkeypatch):
    app, _ = _load(monkeypatch, ORGANISM_ACCESS_CODE=CODE, ORGANISM_CORE_MODEL="qwen3-coder-30b", ORGANISM_CORE_GPU="H100",
                   ORGANISM_TRAIN_GPU="L4")
    assert app.MODEL["repo"] == "Qwen/Qwen3-Coder-30B-A3B-Instruct" and app.MODEL["gpu"] == "H100" and app.TRAIN_GPU == "L4"
    own = app.settings({"ORGANISM_CORE_MODEL": "someone/model", "ORGANISM_CORE_REVISION": "abc", "ORGANISM_CORE_GPU": "H200"})
    assert own["model"]["repo"] == "someone/model" and own["model"]["name"] == "someone/model"
    with pytest.raises(SystemExit):
        app.settings({"ORGANISM_CORE_MODEL": "someone/model"})
    with pytest.raises(SystemExit):
        app.settings({"ORGANISM_CORE_MODEL": "no-such-name"})


def test_every_listed_model_is_pinned_to_a_commit(monkeypatch):
    app, _ = _load(monkeypatch, ORGANISM_ACCESS_CODE=CODE)
    assert all(len(m["revision"]) == 40 and m["license"] for m in app.MODELS.values())


def test_the_bundle_for_the_image_holds_the_demo_and_no_weights(monkeypatch):
    app, _ = _load(monkeypatch, ORGANISM_ACCESS_CODE=CODE)
    root = Path(app.bundle())
    assert (root / "organism" / "agent" / "intake.py").exists() and (root / "organism" / "demo" / "server.py").exists()
    assert not [p for p in root.rglob("*") if p.suffix in (".pt", ".safetensors")]
