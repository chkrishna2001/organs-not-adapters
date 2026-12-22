"""Offline tests for Ep96: the core-owned card and answer check, the journey driver and the analysis (no model, no GPU).
The journey test runs the REAL driver, acquisition, card/check stages, route_query, answer_with_organ, SessionLogger and
InputSupply with a scripted core, a fake organ and a fake embedder."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep96_analyze as an  # noqa: E402
import lifecycle_ep96_journey_run as m  # noqa: E402
import organism.loop.answer_check as ac  # noqa: E402
import organism.loop.core_owned as co  # noqa: E402
import organism.registry.registry as registry_module  # noqa: E402
from organism.core.frozen_core import FrozenCore  # noqa: E402
from organism.eval.skills import config_format as true_cfg  # noqa: E402
from organism.eval.skills import krishna_date_format  # noqa: E402
from organism.loop.gate import GateResult  # noqa: E402
from organism.loop.orchestrator import answer_with_organ  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.registry.registry import CapabilityCard, Registry  # noqa: E402

ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
GOOD_PROGRAM = """```python
def check(query, answer):
    m = re.search(r"(\\d{4})-(\\d{2})-(\\d{2})", query)
    if m:
        return answer == m.group(3) + "-" + m.group(2) + "-" + m.group(1)
    v = dict(p.split("=") for p in query.split(": ", 1)[1].split())
    return answer == "<zog=%s;flim=%s;quib=%s>" % (v["zog"], v["flim"], v["quib"])
```"""


def truth(q):
    found = ISO.search(q)
    return krishna_date_format(found.group(0)) if found else true_cfg(q.split(": ", 1)[1])


def skill_of(q):
    return "date_format" if ISO.search(q) else "config_format" if "config block" in q else None


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    monkeypatch.setattr(registry_module, "embed_texts", lambda texts: np.ones((len(texts), 4)) / 2.0)


class ScriptedCore(FrozenCore):
    """The router says YES iff the card's description names the query's skill. Decisions are scripted by option text."""
    amplify_input_supply = None

    def __init__(self, cards=("good",), card_choice=("publish",), check_choice=("write program", "adopt 3"),
                 floor="0.5"):
        self.card_script, self.card_choice = list(cards), list(card_choice)
        self.check_choice, self.floor = list(check_choice), floor
        self.cards_i = self.card_i = self.check_i = 0
        self.prompts = []

    @staticmethod
    def _pick(prompt, wanted):
        return next(line[0] for line in prompt.splitlines() if re.match(r"[A-J]: ", line) and wanted in line)

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if "You are a strict capability-matching function" in prompt[:60]:
            card, query = prompt.rsplit("Capability card:\n", 1)[1].split("\nQuery: ")
            skill = skill_of(query)
            return "YES" if skill and f"handles {skill}" in card else "NO"
        if "must NOT handle" in prompt:
            return "1. Tell me a joke\n2. What time is it?"
        if prompt.startswith("You are writing the capability card"):
            name = re.search(r'name is "(\w+)"', prompt).group(1)
            if "Versions of the card already tested" not in prompt:
                self.cards_i = 0
            kind = self.card_script[min(self.cards_i, len(self.card_script) - 1)]
            self.cards_i += 1
            if kind == "junk":
                return "no card"
            desc = f"handles {name}" if kind == "good" else "does something"
            return "```json\n" + json.dumps({"description": desc, "example_queries": ["a", "b", "c"],
                                             "io_format": "text"}) + "\n```"
        if prompt.startswith("You own the capability card"):
            want = self.card_choice[min(self.card_i, len(self.card_choice) - 1)]
            if want == "garbage":
                return "maybe"
            self.card_i += 1
            text = {"publish": "publish version", "new": "write a new version", "none": "publish no card"}.get(want, want)
            return self._pick(prompt, text)
        if "Choose the confidence floor" in prompt:
            return self.floor
        if "Using the measurements, choose" in prompt:
            want = self.check_choice[self.check_i % len(self.check_choice)]
            self.check_i += 1
            if want == "garbage":
                return "?"
            text = {"write program": "write a Python check", "write judge": "write new judging"}.get(
                want, want.replace("adopt ", "adopt check "))
            return self._pick(prompt, text)
        if prompt.startswith("Write a Python function check"):
            return GOOD_PROGRAM
        if prompt.startswith("Write the instructions for a judge"):
            return "Say YES only when right."
        if prompt.startswith("Say YES only when right."):
            q = re.search(r'Query: "(.*)"', prompt).group(1)
            return "YES" if f'Organ answer: "{truth(q)}"' in prompt else "NO"
        if "strict verifier" in prompt:
            return "NO"
        if "labelling inputs that the user supplied" in prompt:
            return "60"
        for name, value in (("batch size", "32"), ("learning rate", "0.002"), ("weight decay", "0.05"),
                            ("number of planned epochs", "20")):
            if f"Choose the {name} for" in prompt:
                return value
        if "choosing the size" in prompt:
            return "B"
        raise AssertionError(prompt[:200])

    def amplify(self, seeds, n_target, rule_override=None, extra_seen_queries=None):
        sup = self.amplify_input_supply
        sup.begin(fresh=not extra_seen_queries)
        return sup.amplify(self, "r", "s", truth, None, "code", 1, n_target,
                           {e.query for e in seeds} | set(extra_seen_queries or ()))


class FakeOrgan:
    def __init__(self, checkpoint=None, calibration=None, device="cpu"):
        self.calibration = calibration

    def generate(self, q):
        return truth(q)

    def confidence(self, q):
        return 0.9


class FakeProgress:
    deadline = None

    def start_cell(self, *a): pass
    def end_cell(self, *a): pass
    def update(self, *a, **k): pass


def fake_train(model, tok, train_pairs, val_pairs, cfg, ckpt, **kw):
    Path(ckpt).mkdir(parents=True, exist_ok=True)
    (Path(ckpt) / "best.pt").write_bytes(str(ckpt).encode())
    return SimpleNamespace(num_params=model.num_params(), epochs_trained=3, steps_trained=9, wall_clock_seconds=0.1,
                           best_val_loss=0.2, stop_reason="x", supervisor_log=[],
                           checkpoint_path=str(Path(ckpt) / "best.pt"))


def passing_gate(model, tok, seeds, val, device):
    return GateResult(passed=True, seed_accuracy=1.0, val_accuracy=1.0, seed_accuracy_threshold=0.9,
                      val_accuracy_threshold=0.8)


def run(tmp_path, core, monkeypatch):
    import organism.loop.orchestrator as orch

    monkeypatch.setattr(orch, "Organ", FakeOrgan)

    def factory(*a, **k):
        return co.make_core_owned_register(*a, **k, organ_cls=FakeOrgan,
                                           calibrate_fn=lambda o, p: orch.ConfidenceCalibration())

    j = m.run_id(160, core, tmp_path, FakeProgress(), lambda n: SessionLogger(n, sessions_dir=tmp_path), "cpu",
                 base_gate=passing_gate, gate_answer_fn=lambda model, tok, q, d: truth(q), train_fn=fake_train,
                 organ_cls=FakeOrgan, register_factory=factory)
    j["status"] = "done"
    for s, stage in j["stages"].items():
        assert stage["acq"]["status"] == "done", stage["acq"]
    for key in ("before_status", "probe_status", "audit_status"):
        assert j[key] == "done", j.get(key + "_traceback")
    return json.loads(json.dumps(j))


def test_ids_fresh_blocks_disjoint_and_test_inputs_unlabeled():
    assert m.IDS == [160, 161, 162, 163]
    b = m.blocks(160, "date_format")
    groups = [[e.query for e in b["seeds"]], b["inputs"], [e.query for e in b["user_val"]],
              [e.query for e in b["eval120"]], [e.query for e in b["probes"]]]
    assert sum(len(set(g)) for g in groups) == len(set().union(*map(set, groups))) == len(b["all_queries"])
    sup = m.InputSupply(["a", "b", "c", "d"])
    sup.calls = [{"labeled": [["a", "x", True], ["b", None, False]]}]
    sup.consumed = set()  # a fresh re-amplify resets consumed; earlier labelled inputs still do not count as unused
    assert m.unlabeled_inputs(sup) == ["c", "d"]


def test_card_parsing_is_strict_and_negatives_parsed():
    good = {"description": "d", "example_queries": ["a", "b", "c"], "io_format": "f"}
    assert co.parse_card("x ```json\n" + json.dumps(good) + "\n```") == good
    for bad in ({**good, "extra": 1}, {**good, "example_queries": ["a", "b"]}, {**good, "description": " "},
                {"description": "d"}):
        assert co.parse_card(json.dumps(bad)) is None
    assert co.parse_card("{not json}") is None and co.parse_card("") is None
    assert co.parse_negatives('1. "A?"\n- B\n\nB\nseed', {"seed"}) == ["A?", "B"]


def test_decoys_are_wrong_and_deterministic():
    items = [(f"q{i}", truth(f"{1990 + i}-0{1 + i % 8}-1{i % 9}")) for i in range(12)]
    decoys = co.make_decoys(items, "s")
    assert len(decoys) == 12 and decoys == co.make_decoys(items, "s")
    assert all(a != dict(items)[q] for q, a in decoys)


def test_program_check_and_failures_reject():
    ok = "def check(query, answer):\n    return query == answer"
    assert ac.program_verdict(ok, "a", "a") == (True, None)
    for code in ("def check(q, a):\n    return 'yes'", "def check(q, a):\n    raise ValueError()", "nonsense("):
        accepted, err = ac.program_verdict(code, "a", "a")
        assert not accepted and err
    assert not ac.run_check(None, {"kind": ac.REFUSE_ALL}, "q", "a", {})
    assert not ac.run_check(None, {"kind": "unknown"}, "q", "a", {})


def test_card_check_changes_production_answering(tmp_path):
    card = CapabilityCard(name="x", description="d", example_queries=["a"], io_format="f", checkpoint="c",
                          answer_check={"kind": ac.ACCEPT_ALL, "text": "", "floor": 0.95})
    organ = SimpleNamespace(generate=lambda q: "ans", confidence=lambda q: 0.9)
    assert not answer_with_organ("q", card, {"x": organ}, None).verified
    card.answer_check["floor"] = 0.8
    assert answer_with_organ("q", card, {"x": organ}, None).verified
    reg = Registry(cards_dir=tmp_path)
    reg.add(card)
    assert Registry(cards_dir=tmp_path).get("x").answer_check == card.answer_check
    assert "answer_check" not in FrozenCore._render_card(card.to_dict())


def test_journey_core_revises_publishes_and_adopts(tmp_path, monkeypatch):
    core = ScriptedCore(cards=("junk", "bad", "good"), card_choice=("new", "new", "publish"))
    core.card_choice = ["new", "new", "publish version 3"] * 2
    j = run(tmp_path, core, monkeypatch)
    date, cfg = j["stages"]["date_format"], j["stages"]["config_format"]
    assert [v["card"] is None for v in date["card"]["versions"]] == [True, False, False]
    assert date["card"]["versions"][1]["test"]["own"] == [0, 20]
    assert date["card"]["published_version"] == 3 and date["published_card"]["description"] == "handles date_format"
    # the second card is tested against the first card's stored requests
    assert cfg["card"]["versions"][2]["test"]["earlier"] == [20, 20]
    assert len(date["published_card"]["routing_tests"]) == 20
    assert date["published_card"]["answer_check"]["kind"] == ac.PROGRAM
    assert [c["kind"] for c in date["check"]["checks"]] == [ac.STANDARD, ac.ACCEPT_ALL, ac.PROGRAM]
    assert date["check"]["checks"][0]["measure"]["accepted_right"] == 0
    assert all(p["exact"] for p in j["probes"] + j["probes_before"]) and all(j["persistence"])
    assert j["audit"]["date_format"]["served"]["rejected_wrong"] == j["audit"]["date_format"]["served"]["n_wrong"] == 120
    # the core never sees held-out queries (validation, evaluation, probes), nor the out-of-scope queries before routing
    held = set(date["held_out_queries"] + cfg["held_out_queries"])
    owned = [p for p in core.prompts if not p.startswith("You are a strict")]
    assert not any(q in p for p in owned for q in held)
    assert not any(q in p for p in owned for q in m.ep86.OUT_OF_SCOPE)
    ids = [{**j, "id": i} for i in m.IDS]
    s = an.summarize(ids, True)
    assert [s["verdicts"][k]["verdict"] for k in ("R", "A", "J", "T-config", "T-date")] == ["PASS"] * 5, \
        s["ids"]["160"]
    assert s["earlier_skill"] == {"still_working": 4, "answered_before": 4}
    assert s["ids"]["160"]["cards"]["date_format"]["published_is_best_tested"]


def test_journey_no_card_is_recorded_and_fails(tmp_path, monkeypatch):
    j = run(tmp_path, ScriptedCore(cards=("bad",), card_choice=("none",)), monkeypatch)
    assert j["stages"]["date_format"]["published_card"] is None and j["stages"]["date_format"]["registered"]
    assert not any(p["routed_organ"] for p in j["probes"])
    o = an.journey_outcome(j, True)
    assert o["valid"] and not o["success"] and not o["R"]["success"] and not o["A"]["success"]
    assert "no published card" in o["A"]["fail_reasons"][0]


def test_version_cap_removes_the_new_version_option(tmp_path, monkeypatch):
    class Greedy(ScriptedCore):
        def generate(self, prompt, temperature=0.0, max_new_tokens=256):
            if prompt.startswith("You own the capability card"):
                want = "write a new version" if "write a new version" in prompt else "publish version 6"
                return self._pick(prompt, want)
            return super().generate(prompt, temperature, max_new_tokens)

    j = run(tmp_path, Greedy(cards=("bad",)), monkeypatch)
    assert len(j["stages"]["date_format"]["card"]["versions"]) == co.MAX_CARD_VERSIONS
    assert j["stages"]["date_format"]["card"]["published_version"] == 6  # a failing card the core publishes is published


@pytest.mark.parametrize("core,section", [(ScriptedCore(card_choice=("garbage",)), "card"),
                                          (ScriptedCore(floor="high"), "check"),
                                          (ScriptedCore(check_choice=("garbage",)), "check")])
def test_unparseable_decisions_substitute_nothing(tmp_path, monkeypatch, core, section):
    j = run(tmp_path, core, monkeypatch)
    stage = j["stages"]["date_format"]
    assert stage[section]["no_decision"]
    if section == "card":
        assert stage["published_card"] is None
    else:
        assert stage["published_card"]["answer_check"]["kind"] == ac.REFUSE_ALL
        assert not any(p["verified"] for p in j["probes"])


def test_check_cap_and_judging_instructions(tmp_path, monkeypatch):
    core = ScriptedCore(check_choice=("write judge", "write judge", "write judge", "write judge", "adopt 6"))
    j = run(tmp_path, core, monkeypatch)
    check = j["stages"]["date_format"]["check"]
    assert len(check["checks"]) == co.MAX_CHECKS and check["adopted"] == 6
    last = [p for p in core.prompts if "Using the measurements" in p and "Check 6:" in p]
    assert last and "write new judging" not in last[0]
    assert check["checks"][-1]["measure"]["rejected_wrong"] == check["checks"][-1]["measure"]["n_wrong"]
