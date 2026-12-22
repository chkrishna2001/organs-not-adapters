"""Offline tests for Ep97: the four tool fixes, the serving stage, the journey driver and the analysis (no model, no
GPU). The journey tests run the REAL driver, acquisition, card/check/serving stages, route_query, answer_with_organ,
SessionLogger and InputSupply with a scripted core, a fake organ and a fake embedder."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep97_analyze as an  # noqa: E402
import lifecycle_ep97_journey_run as m  # noqa: E402
import organism.loop.answer_check as ac  # noqa: E402
import organism.loop.core_owned as co  # noqa: E402
import organism.registry.registry as registry_module  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.tests.test_ep96_driver import (FakeOrgan, FakeProgress, ScriptedCore, fake_train,  # noqa: E402
                                             passing_gate, truth)

EXACT_CONFIDENCE = 0.9619999999999999


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    monkeypatch.setattr(registry_module, "embed_texts", lambda texts: np.ones((len(texts), 4)) / 2.0)


class ServingCore(ScriptedCore):
    """Adds the serving decision. `serve` is cycled: "check", "card", "stop N" or "garbage"."""

    def __init__(self, serve=("check", "stop 2"), **kw):
        kw.setdefault("check_choice", ("adopt 1", "adopt 2"))
        super().__init__(**kw)
        self.serve_script, self.serve_i = list(serve), 0

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        if prompt.startswith("You decide how the organ"):
            self.prompts.append(prompt)
            want = self.serve_script[self.serve_i % len(self.serve_script)]
            self.serve_i += 1
            if want == "garbage":
                return "??"
            text = {"check": "revise the answer check", "card": "revise the card"}.get(
                want, want.replace("stop ", "serve configuration "))
            return self._pick(prompt, text)
        if prompt.startswith("You own the capability card"):  # cycled, so each skill starts at the first choice
            self.prompts.append(prompt)
            want = self.card_choice[self.card_i % len(self.card_choice)]
            self.card_i += 1
            return self._pick(prompt, {"publish": "publish version", "new": "write a new version",
                                       "none": "publish no card"}.get(want, want))
        return super().generate(prompt, temperature, max_new_tokens)


def run(tmp_path, core, monkeypatch, organ=FakeOrgan):
    import organism.loop.orchestrator as orch

    monkeypatch.setattr(orch, "Organ", organ)

    def factory(*a, **k):
        return co.make_core_owned_register(*a, **k, organ_cls=organ,
                                           calibrate_fn=lambda o, p: orch.ConfidenceCalibration())

    j = m.run_id(170, core, tmp_path, FakeProgress(), lambda n: SessionLogger(n, sessions_dir=tmp_path / "sessions"),
                 "cpu", base_gate=passing_gate, gate_answer_fn=lambda model, tok, q, d: truth(q), train_fn=fake_train,
                 organ_cls=organ, register_factory=factory)
    j["status"] = "done"
    for stage in j["stages"].values():
        assert stage["acq"]["status"] == "done", stage["acq"]
    for key in ("before_status", "probe_status", "first_status", "audit_status"):
        assert j[key] == "done", j.get(key + "_traceback")
    return json.loads(json.dumps(j))


def scores(stage, skill):
    return [c["scores"][skill][0] for c in stage["serve"]["configs"]]


def serving_prompt(p: str) -> bool:
    """A call the served path itself makes: routing one card, the standard verifier, or a judge the core wrote."""
    return (p.startswith("You are a strict capability-matching function") or "strict verifier" in p
            or p.startswith("Say YES only when right."))


def test_ids_fresh_and_blocks_disjoint():
    assert m.IDS == [170, 171, 172, 173]
    b = m.blocks(170, "config_format")
    groups = [[e.query for e in b[k]] for k in ("seeds", "user_val", "serve", "eval120", "probes")] + [b["inputs"]]
    assert [len(g) for g in groups] == [5, 30, 30, 120, 20, 4000]
    assert sum(len(set(g)) for g in groups) == len(set().union(*map(set, groups))) == len(b["all_queries"])


def test_low_score_revise_check_and_nothing_held_out_reaches_the_core(tmp_path, monkeypatch):
    core = ServingCore()
    j = run(tmp_path, core, monkeypatch)
    date, cfg = j["stages"]["date_format"], j["stages"]["config_format"]
    assert scores(date, "date_format") == [0, 30] and date["serve"]["served"] == 2
    assert scores(cfg, "config_format") == [0, 30] and scores(cfg, "date_format") == [30, 30]
    assert date["serve"]["ended"] == "core_stopped"
    assert date["published_card"]["answer_check"]["kind"] == ac.ACCEPT_ALL
    assert all(p["exact"] for p in j["probes"]) and not any(p["exact"] for p in j["first_config_probes"]["date_format"])
    # no held-out request or user answer in any decision or writing prompt
    held = []
    for s in m.SKILLS:
        b = m.blocks(170, s)
        held += [x for k in ("user_val", "serve", "eval120", "probes") for e in b[k] for x in (e.query, e.answer)]
    decisions = [p for p in core.prompts if not serving_prompt(p)]
    assert any(p.startswith("You decide how the organ") for p in decisions)
    assert not [x for x in held if any(x in p for p in decisions)]
    assert an.leak_scan([j], tmp_path / "sessions")["hits"] == []
    serve_prompt = next(p for p in decisions if p.startswith("You decide how the organ"))
    assert "date_format: 0 of 30 requests" in serve_prompt and "rejected by the judgement" in serve_prompt
    ids = [{**j, "id": i} for i in m.IDS]
    s = an.summarize(ids, True)
    assert [s["verdicts"][k]["verdict"] for k in ("J", "U", "R", "T-config", "T-date")] == ["PASS"] * 5, s["ids"]["170"]
    assert s["ids"]["170"]["serve"]["date_format"]["fresh_exact_first"] == 0
    assert s["verdicts"]["U"] == {"eligible": 8, "recovered": 8, "verdict": "PASS"}


def test_leak_scan_finds_a_planted_request(tmp_path):
    q = m.blocks(170, "config_format")["serve"][0].query
    (tmp_path / "x.jsonl").write_text(json.dumps({"prompt": f"look: {q}"}) + "\n", encoding="utf-8")
    ids = [{"stages": {"config_format": {"held_out_queries": [q]}}}]
    assert an.leak_scan(ids, tmp_path)["hits"] == [q]
    (tmp_path / "config_format_id170_learn_1.jsonl").write_text(json.dumps({"prompt": q}), encoding="utf-8")
    j = {"id": 170, "status": "done", **ids[0]}
    assert an.invalidate_leaks([j], tmp_path)["170"]["hits"] == [q] and j["status"] == "leak"


def test_core_may_stop_on_a_zero_score(tmp_path, monkeypatch):
    j = run(tmp_path, ServingCore(serve=("stop 1",), check_choice=("adopt 1",)), monkeypatch)
    assert scores(j["stages"]["date_format"], "date_format") == [0]
    assert j["stages"]["date_format"]["published_card"]["answer_check"]["kind"] == ac.STANDARD
    o = an.journey_outcome(j, True)
    assert o["serve"]["date_format"]["stopped_below_bar_with_revisions_left"] and not o["success"]
    assert an.u_verdict(list(o["serve"].values()))["verdict"] == "FAIL"


def test_revised_card_is_scored_and_an_earlier_configuration_can_be_restored(tmp_path, monkeypatch):
    # first card routes nothing -> score 0; the revision writes a good card and publishes it
    core = ServingCore(serve=("card", "stop 2"), cards=("bad", "good"), check_choice=("adopt 2",),
                       card_choice=("publish version 1", "publish version 2"))
    j = run(tmp_path, core, monkeypatch)
    date = j["stages"]["date_format"]
    assert scores(date, "date_format") == [0, 30] and [c["version"] for c in date["serve"]["configs"]] == [1, 2]
    assert date["published_card"]["description"] == "handles date_format"
    write = [p for p in core.prompts if p.startswith("You are writing the capability card") and "served on" in p]
    assert write and "date_format: 0 of 30 requests" in write[0]
    # a worse revision, then the core goes back to configuration 1
    core = ServingCore(serve=("check", "stop 1"), check_choice=("adopt 2", "adopt 1"))
    j = run(tmp_path / "b", core, monkeypatch)
    date = j["stages"]["date_format"]
    assert scores(date, "date_format") == [30, 0] and date["serve"]["served"] == 1
    assert date["published_card"]["answer_check"]["kind"] == ac.ACCEPT_ALL
    assert date["check"]["adopted"] == 2  # the report names the served check, not the last one tried
    assert all(p["exact"] for p in j["probes"])


def test_withdrawn_card_scores_zero(tmp_path, monkeypatch):
    core = ServingCore(serve=("card", "stop 2"), check_choice=("adopt 2",),
                       card_choice=("publish version", "publish no card"))
    j = run(tmp_path, core, monkeypatch)
    date = j["stages"]["date_format"]
    assert scores(date, "date_format") == [30, 0] and date["serve"]["configs"][1]["version"] is None
    assert date["published_card"] is None


def test_revision_cap_leaves_only_stopping(tmp_path, monkeypatch):
    core = ServingCore(serve=("check", "check", "check", "stop 4"), check_choice=("adopt 2",))
    j = run(tmp_path, core, monkeypatch)
    serve = j["stages"]["date_format"]["serve"]
    assert len(serve["configs"]) == 4 and serve["ended"] == "revision_cap" and serve["served"] == 4
    last = [p for p in core.prompts if p.startswith("You decide how the organ") and "Revisions left: 0" in p][0]
    assert "revise the" not in last


def test_unreadable_serving_decision_keeps_the_last_adopted_configuration(tmp_path, monkeypatch):
    j = run(tmp_path, ServingCore(serve=("garbage",), check_choice=("adopt 2",)), monkeypatch)
    date = j["stages"]["date_format"]
    assert date["serve"]["ended"] == "no_decision" and date["serve"]["served"] == 1
    assert date["published_card"]["answer_check"]["kind"] == ac.ACCEPT_ALL


class ExactOrgan(FakeOrgan):
    def confidence(self, q):
        return EXACT_CONFIDENCE


def test_confidence_is_shown_exactly_and_the_floor_can_be_changed(tmp_path, monkeypatch):
    class Floors(ServingCore):
        floors = ()

        def generate(self, prompt, temperature=0.0, max_new_tokens=256):
            if "Choose the confidence floor" in prompt:
                self.prompts.append(prompt)
                assert max_new_tokens >= len(repr(EXACT_CONFIDENCE))
                if "at the current floor 1.0" in prompt:  # the shown value, taken as the new floor
                    return re.search(r"min ([0-9.]+),", prompt).group(1)
                return "1.0"
            return super().generate(prompt, temperature, max_new_tokens)

    core = Floors(serve=("stop 1",), check_choice=("change the confidence floor", "adopt 2"))
    j = run(tmp_path, core, monkeypatch, organ=ExactOrgan)
    date = j["stages"]["date_format"]
    assert date["check"]["floors"] == [1.0, EXACT_CONFIDENCE]
    assert date["published_card"]["answer_check"]["floor"] == EXACT_CONFIDENCE
    assert scores(date, "date_format") == [30]
    assert any(repr(EXACT_CONFIDENCE) in p and "rejected by the floor: its confidence" in p for p in core.prompts)


def test_floor_changes_are_capped(tmp_path, monkeypatch):
    class Changer(ServingCore):
        def generate(self, prompt, temperature=0.0, max_new_tokens=256):
            if "Using the measurements" in prompt:
                self.prompts.append(prompt)
                return self._pick(prompt, "change the confidence floor" if "change the confidence floor" in prompt
                                  else "adopt check 2")
            return super().generate(prompt, temperature, max_new_tokens)

    j = run(tmp_path, Changer(serve=("stop 1",)), monkeypatch)
    assert len(j["stages"]["date_format"]["check"]["floors"]) == 1 + co.MAX_FLOOR_CHANGES


@pytest.mark.parametrize("raw,why", [
    ("no card", "no opening brace"),
    ('{"description": "d"', "no closing brace"),
    ('{"description": "d", "example_queries": ["a","b","c"], "io_format": "x",}', "JSON error"),  # raw newlines parse from Ep99
    ('{"description": "d", "extra": 1}', "keys must be exactly"),
    ('{"description": "d", "example_queries": ["a"], "io_format": "f"}', "exactly 3"),
    ('{"description": " ", "example_queries": ["a","b","c"], "io_format": "f"}', '"description" must be'),
])
def test_unreadable_card_is_explained(raw, why):
    card, error = co.read_card(raw)
    assert card is None and why in error


def test_card_error_reaches_the_core(tmp_path, monkeypatch):
    core = ServingCore(serve=("stop 1",), cards=("junk", "good"), card_choice=("new", "publish version 2"),
                       check_choice=("adopt 2",))
    run(tmp_path, core, monkeypatch)
    for start in ("You own the capability card", "You are writing the capability card"):
        assert any(p.startswith(start) and "there is no opening brace" in p for p in core.prompts)
