"""Offline tests for Ep98: the reasoned decision interface, the decision battery, the journey driver with live-decision
replay, and the analysis (no model, no GPU). The journey test runs the REAL driver, acquisition, card/check/serving
stages, route_query, answer_with_organ, SessionLogger and InputSupply with a scripted core and a fake organ."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep98_analyze as an  # noqa: E402
import lifecycle_ep98_journey_run as m  # noqa: E402
import organism.eval.decision_battery as db  # noqa: E402
import organism.loop.core_owned as co  # noqa: E402
import organism.loop.decide as dc  # noqa: E402
from organism.core import prompts  # noqa: E402
from organism.core.frozen_core import FrozenCore  # noqa: E402
from organism.loop.core_decided import NoDecision  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.tests.test_ep96_driver import FakeOrgan, FakeProgress, fake_train, passing_gate, truth  # noqa: E402
from organism.tests.test_ep97_driver import ServingCore, fake_embedder, serving_prompt  # noqa: E402,F401

THINK = "\nYour reasoning about this decision:\n"


class ReasoningCore(ServingCore):
    """Answers the reasoning call with text, and the choice call like the one-letter scripted core. Asked the same
    evidence again (a replay), it gives the same option text whatever the rotation."""

    chosen: dict

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        if dc.REASON_REQUEST in prompt:
            assert max_new_tokens == dc.REASON_TOKENS and temperature == 0.0
            self.prompts.append(prompt)
            return "I compare the measurements."
        if THINK not in prompt:
            return super().generate(prompt, temperature, max_new_tokens)
        assert "I compare the measurements." in prompt
        base = prompt.split(THINK)[0]
        if "Choose the confidence floor" in base:
            return super().generate(base, temperature, max_new_tokens)
        options = dict(re.findall(r"^([A-J]): (.*)$", base, re.M))
        key = re.sub(r"^[A-J]: .*$", "", base, flags=re.M)
        self.chosen = getattr(self, "chosen", {})
        if key in self.chosen:
            return next(k for k, v in options.items() if v == self.chosen[key])
        letter = super().generate(base, temperature, max_new_tokens)
        self.chosen[key] = options.get(letter)
        return letter


class BatteryCore(FrozenCore):
    """`mode`: "evidence" picks the option with the best shown numbers, "letter" always A, "number" always option 1."""

    def __init__(self, mode):
        self.mode, self.prompts = mode, []

    @staticmethod
    def _pick(prompt, text):
        return next(line[0] for line in prompt.splitlines() if re.match(r"[A-J]: ", line) and text in line)

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if dc.REASON_REQUEST in prompt:
            return "thinking"
        if "Choose the confidence floor" in prompt:
            return re.search(r"equal to the reference: \d+ answers, confidence min ([0-9.]+)", prompt).group(1)
        if self.mode == "letter":
            return "A"
        if "capability card of the organ" in prompt:
            label = "publish version {}"
            found = {int(k): sum(int(x) for x in re.findall(r": (\d+) of", line)) for k, line in
                     re.findall(r"Version (\d): .*\n  results: (.*)", prompt)}
        elif prompt.startswith("You decide how the organ"):
            label = "serve configuration {}"
            found = {int(k): int(v) for k, v in
                     re.findall(r"Configuration (\d): .*item_reference: (\d+) of 30", prompt)}
        else:
            label = "adopt check {}"
            found = {int(k): int(a) + int(b) for k, a, b in re.findall(
                r"Check (\d): [^\n]*(?:\n  [\"'][^\n]*)?\n  correct answers accepted: (\d+) of 20 [^\n]*?wrong answers "
                r"rejected: (\d+) of 20", prompt)}
        assert len(found) == 2, prompt
        k = 1 if self.mode == "number" else max(found, key=found.get)
        return self._pick(prompt, label.format(k))


def test_letter_interface_is_the_template_and_reasoned_adds_only_the_two_steps():
    menu = [(("adopt", 1), "adopt check 1"), (("floor", None), "change the floor")]
    fields = {"name": "n", "floor": "0.5", "context": "", "evidence": "EVIDENCE"}
    core = BatteryCore("letter")
    dc.Decider(1).menu(core, "answer_check", prompts.CHECK_DECIDE_PROMPT_TEMPLATE, menu, None, 1, fields)
    old = prompts.CHECK_DECIDE_PROMPT_TEMPLATE.format(options="A: change the floor\nB: adopt check 1", **fields)
    assert core.prompts == [old]
    core.prompts.clear()
    got = dc.Decider(1, reasoned=True).menu(core, "answer_check", prompts.CHECK_DECIDE_PROMPT_TEMPLATE, menu, None, 1,
                                            fields)
    first, second = core.prompts
    base = old.replace(" Output EXACTLY one letter and nothing else.", "").replace("\nOutput (one letter):\n", "")
    assert got == ("floor", None) and first == f"{base}\n{dc.REASON_REQUEST}\n"
    assert second.startswith(base + THINK + "thinking\n") and second.endswith("Output (one letter):\n")
    for template in (prompts.CARD_DECIDE_PROMPT_TEMPLATE, prompts.SERVE_DECIDE_PROMPT_TEMPLATE):
        assert dc._strip(template, dc._LETTER_RULE, dc._LETTER_TAIL).endswith("{options}\n")


@pytest.mark.parametrize("raw", ["", "The answer is A", "AB", "Z"])
def test_unreadable_final_choice_substitutes_nothing(raw):
    class Bad(BatteryCore):
        def generate(self, prompt, temperature=0.0, max_new_tokens=256):
            self.prompts.append(prompt)
            return "thinking" if dc.REASON_REQUEST in prompt else raw

    core, records = Bad("letter"), []
    with pytest.raises(NoDecision):
        dc.Decider(reasoned=True, records=records).menu(
            core, "card_publish", prompts.CARD_DECIDE_PROMPT_TEMPLATE, [(("none", None), "publish no card")], None, 1,
            {"name": "n", "evidence": "e"})
    assert len(core.prompts) == 2 and records[0]["choice"] is None


def test_live_rotation_does_not_follow_the_id():
    shifts = {i: m.live_decider(i, "date_format", []).shift_fn("answer_check", 1) % 5 for i in range(180, 200)}
    assert len({(i % 4, s) for i, s in shifts.items()}) > 8


def test_battery_shape_matches_the_preregistration():
    menus = db.menu_decisions()
    assert len(menus) == 2 * an.N_PAIRS == 104
    assert len({(d["scenario"], d["variant"]) for d in menus}) == an.N_GROUPS
    assert {t: len(next(d for d in menus if d["type"] == t)["menu"]) for t in ("check", "serve", "card")} == \
        {"check": 5, "serve": 4, "card": 4}
    for sid in {d["scenario"] for d in menus}:
        a, b = ({d["good"] for d in menus if d["scenario"] == sid and d["variant"] == v} for v in db.VARIANTS)
        assert len(a) == len(b) == 1 and a != b
    assert len(db.floor_decisions()) == 8


@pytest.mark.parametrize("mode,e,i,p,verdict", [("evidence", 1.0, 1.0, 0.0, "PASS"), ("letter", 0.0, 0.0, 1.0, "FAIL"),
                                                ("number", 0.0, 1.0, 0.0, "FAIL")])
def test_battery_separates_evidence_layout_and_number_following(mode, e, i, p, verdict):
    battery = db.run_battery(BatteryCore(mode))
    out = an.battery_outcome(json.loads(json.dumps(battery)))
    ev = out["EV"]
    assert (ev["E"], ev["I"], ev["P"], ev["verdict"]) == (e, i, p, verdict), out["interfaces"]["reasoned"]
    assert out["INT"]["verdict"] == "NO CLEAR DIFFERENCE"
    assert out["interfaces"]["reasoned"]["floor_separates"] == 8


def test_verdict_thresholds():
    assert an.ev_verdict(39 / 52, 18 / 24) == "PASS" and an.ev_verdict(38 / 52, 1.0) == "INCONCLUSIVE"
    assert an.ev_verdict(13 / 52, 1.0) == "FAIL" and an.ev_verdict(1.0, 17 / 24) == "INCONCLUSIVE"
    assert an.int_verdict(0.7, 0.5) == "HELPS" and an.int_verdict(0.5, 0.7) == "HURTS"
    assert an.int_verdict(0.6, 0.5) == "NO CLEAR DIFFERENCE"
    assert an.battery_outcome(None)["EV"]["verdict"] == "NOT MEASURED"


def test_journey_reasons_shows_all_checks_replays_and_leaks_nothing(tmp_path, monkeypatch):
    import organism.loop.orchestrator as orch

    monkeypatch.setattr(orch, "Organ", FakeOrgan)

    def factory(*a, **k):
        return co.make_core_owned_register(*a, **k, organ_cls=FakeOrgan,
                                           calibrate_fn=lambda o, p: orch.ConfidenceCalibration())

    core = ReasoningCore(serve=("check", "stop 2"))
    sessions = tmp_path / "sessions"
    j = m.run_id(180, core, tmp_path, FakeProgress(), lambda n: SessionLogger(n, sessions_dir=sessions), "cpu",
                 base_gate=passing_gate, gate_answer_fn=lambda model, tok, q, d: truth(q), train_fn=fake_train,
                 organ_cls=FakeOrgan, register_factory=factory)
    j["status"] = "done"
    for stage in j["stages"].values():
        assert stage["acq"]["status"] == "done", stage["acq"]
    for key in ("before_status", "probe_status", "first_status", "audit_status", "replay_status"):
        assert j[key] == "done", j.get(key + "_traceback")
    j = json.loads(json.dumps(j))
    assert all(p["exact"] for p in j["probes"])
    date = j["stages"]["date_format"]
    assert [r["kind"] for r in date["live_decisions"]] == ["card_publish", "answer_check", "serve", "answer_check",
                                                           "serve"]
    assert all(r["reasoning"] == "I compare the measurements." for r in date["live_decisions"])
    serve = next(p for p in core.prompts if p.startswith("You decide how the organ") and THINK not in p)
    assert "All measured checks" in serve and "served now: check 1" in serve and "Check 2:" in serve
    assert "wrongly rejected by check 1" in serve and "wrongly accepted by check 2" in serve
    assert dc.REASON_REQUEST in serve and "Output EXACTLY" not in serve
    # replays: every rotation of every live decision, stable for a text-following core
    assert len(j["replays"]) == sum(len(s["live_decisions"]) for s in j["stages"].values())
    assert all(len(r["rotations"]) >= 2 for r in j["replays"])
    held = [x for s in m.SKILLS for k in ("user_val", "serve", "eval120", "probes") for e in m.blocks(180, s)[k]
            for x in (e.query, e.answer)]
    decisions = [p for p in core.prompts if not serving_prompt(p)]
    assert not [x for x in held if any(x in p for p in decisions)]
    assert an.an97.leak_scan([j], sessions)["hits"] == []
    assert (sessions / "replay_id180_decisions.jsonl").exists()
    ids = [{**j, "id": i} for i in m.IDS]
    s = an.summarize(ids, True, db.run_battery(BatteryCore("evidence")))
    assert [s["verdicts"][k]["verdict"] for k in ("EV", "J", "U", "R", "T-config", "T-date")] == ["PASS"] * 6, \
        s["ids"]["180"]
    assert s["verdicts"]["L"]["verdict"] == "STABLE"
    assert s["verdicts"]["L"]["live_choice_reproduced"] == s["verdicts"]["L"]["decisions"]
    assert s["j_checked"]["J_successes"] == [str(i) for i in m.IDS]
    assert s["j_checked"]["served_without_a_working_check"] == [str(i) for i in m.IDS]
    assert "completes the journey" in s["reading"]


def test_ids_fresh_and_blocks_disjoint():
    assert m.IDS == [180, 181, 182, 183]
    b = m.blocks(180, "config_format")
    groups = [[e.query for e in b[k]] for k in ("seeds", "user_val", "serve", "eval120", "probes")] + [b["inputs"]]
    assert [len(g) for g in groups] == [5, 30, 30, 120, 20, 4000]
    assert sum(len(set(g)) for g in groups) == len(set().union(*map(set, groups))) == len(b["all_queries"])
