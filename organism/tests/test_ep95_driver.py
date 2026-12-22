"""Offline tests for the Ep95 core-decided lifecycle, driver and analysis (no model, no GPU). The journey test runs the REAL
run_core_decided_acquisition, SessionLogger, Registry-free fakes, InputSupply and gate wrapper with a fake core."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep95_analyze as an  # noqa: E402
import lifecycle_ep95_journey_run as m  # noqa: E402
import organism.loop.core_decided as cd  # noqa: E402
from organism.eval.skills import config_format as true_cfg  # noqa: E402
from organism.eval.skills import krishna_date_format  # noqa: E402
from organism.loop.gate import GateResult  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402

ISO = __import__("re").compile(r"\d{4}-\d{2}-\d{2}")


def truth(q):
    found = ISO.search(q)
    return krishna_date_format(found.group(0)) if found else true_cfg(q.split(": ", 1)[1])


def test_ids_fresh_and_blocks_disjoint():
    assert m.IDS == [150, 151, 152, 153]
    for skill in m.SKILLS:
        b = m.blocks(150, skill)
        groups = [[e.query for e in b["seeds"]], b["inputs"], [e.query for e in b["user_val"]],
                  [e.query for e in b["eval120"]], [e.query for e in b["probes"]]]
        assert [len(g) for g in groups] == [5, 4000, 30, 120, 20]
        assert sum(len(set(g)) for g in groups) == len(set().union(*map(set, groups))) == len(b["all_queries"])
        assert all(truth(e.query) == e.answer for e in b["seeds"] + b["user_val"] + b["eval120"] + b["probes"])
        assert all(truth(q) == b["truth"][q] for q in b["inputs"][:50])
        assert m.blocks(151, skill)["inputs"] != b["inputs"]


def test_parsers_are_strict():
    assert cd.parse_whole(" 1,000. ", 2, 4000) == 1000
    for bad in ("1000 examples", "about 5", "1", "4001", "", "2.5", "-5", "١٠"):
        assert cd.parse_whole(bad, 2, 4000) is None, bad
    assert cd.parse_decimal("0.001.", 1e-5, 1e-2) == 0.001
    assert cd.parse_decimal("1e-3", 1e-5, 1e-2) == 0.001
    assert cd.parse_decimal("0", 0.0, 0.3) == 0.0
    for bad in ("0.5", "1/1000", "0,001", "nan", "-0.001", "0.001 is good"):
        assert cd.parse_decimal(bad, 1e-5, 1e-2) is None, bad


def test_size_menu_respects_locked_bound_and_remediation_rotation():
    assert cd.SIZE_OPTIONS == [1_000_000, 2_000_000, 3_000_000, 5_000_000]
    names = [a for a, _ in cd.REMEDIATIONS]
    assert [a for a, _ in cd.remediation_menu(0, 10)] == names
    assert [a for a, _ in cd.remediation_menu(2, 10)] == names[2:] + names[:2]
    assert [a for a, _ in cd.remediation_menu(150 % 4, 0)] == ["resize", "give_up", "reamplify"]


class FakeCore:
    """Answers every decision from a script; amplify() goes through the real InputSupply with the true function."""
    amplify_input_supply = None

    def __init__(self, amount="40", action="more_data", settings=None, size="B", supervise="A"):
        self.amount, self.action, self.size, self.supervise = amount, action, size, supervise
        self.settings = {"batch size": "32", "learning rate": "0.002", "weight decay": "0.05",
                         "number of planned epochs": "20", **(settings or {})}
        self.prompts = []

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if "labelling inputs that the user supplied" in prompt:
            return self.amount
        for name, value in self.settings.items():
            if f"Choose the {name} for" in prompt:
                return value
        if "choosing the size" in prompt:
            return self.size
        if "failed its registration test" in prompt:
            wanted = dict(cd.REMEDIATIONS)[self.action]
            return next(line[0] for line in prompt.splitlines() if line.endswith(wanted))
        if "supervising the training" in prompt:
            return self.supervise
        return "converts things"

    def amplify(self, seeds, n_target, rule_override=None, extra_seen_queries=None):
        sup = self.amplify_input_supply
        sup.begin(fresh=not extra_seen_queries)
        return sup.amplify(self, "r", "s", truth, None, "code", 1, n_target,
                           {e.query for e in seeds} | set(extra_seen_queries or ()))


class FakeProgress:
    deadline = None

    def start_cell(self, *a): pass
    def end_cell(self, *a): pass
    def update(self, *a, **k): pass


class FakeRegistry:
    def __init__(self, cards_dir=None):
        pass

    def list(self):
        return []


SEEN_CONFIGS = []


def fake_train(model, tok, train_pairs, val_pairs, cfg, ckpt, **kw):
    SEEN_CONFIGS.append((cfg.batch_size, cfg.lr, cfg.weight_decay, cfg.max_epochs, kw["hard_max_epochs"], len(train_pairs)))
    return SimpleNamespace(num_params=model.num_params(), epochs_trained=3, steps_trained=9, wall_clock_seconds=0.1,
                           best_val_loss=0.2, stop_reason="supervisor_stop", supervisor_log=[], checkpoint_path="x")


def failing_gate(model, tok, seeds, val, device):
    return GateResult(passed=False, seed_accuracy=0.0, val_accuracy=0.0, seed_accuracy_threshold=0.9,
                      val_accuracy_threshold=0.8)


def passing_gate(model, tok, seeds, val, device):
    return GateResult(passed=True, seed_accuracy=1.0, val_accuracy=1.0, seed_accuracy_threshold=0.9,
                      val_accuracy_threshold=0.8)


def run(tmp_path, core, base_gate=failing_gate, answer=lambda *a: "<bad>"):
    SEEN_CONFIGS.clear()
    route = lambda q, reg, c: SimpleNamespace(organ=None, stage="retrieval_floor")  # noqa: E731
    return m.run_id(150, core, tmp_path, FakeProgress(), lambda n: SessionLogger(n, sessions_dir=tmp_path), "cpu",
                    route_fn=route, registry_cls=FakeRegistry, base_gate=base_gate, gate_answer_fn=answer,
                    train_fn=fake_train)


def test_core_choices_reach_training_and_rounds_are_capped(tmp_path):
    core = FakeCore()
    j = run(tmp_path, core)
    for skill in m.SKILLS:
        stage = j["stages"][skill]
        assert stage["acq"]["status"] == "done", stage["acq"]
        assert stage["acq"]["reason"] == f"round safety cap {cd.MAX_ROUNDS} reached"
        assert [t["pool_size"] for t in stage["trace"]["trainings"]] == [40 * k for k in range(1, 7)]
        assert stage["trace"]["trainings"][0]["settings"] == {"batch_size": 32, "lr": 0.002, "weight_decay": 0.05,
                                                              "max_epochs": 20}
        assert an.validity(stage) == (True, None)
        assert stage["label_audit"] == {"offered": 240, "accepted": 240, "accepted_correct": 240}
    assert SEEN_CONFIGS[0] == (32, 0.002, 0.05, 20, 150, 36 + 5)
    # the user's held-out examples never reach the core
    held = set(j["stages"]["config_format"]["held_out_queries"])
    assert not any(q in p for p in core.prompts for q in held)
    assert any("user validation acc" in p and "User validation examples (not shown): accuracy 0%" in p for p in core.prompts)
    s = an.summarize([{**j, "status": "done"}], True)
    assert s["verdicts"]["T-config"]["successes"] == 0 and s["decisions"]["every_amount_identical"]


def test_gate_needs_user_validation_and_registration_succeeds(tmp_path, monkeypatch):
    registered = []
    monkeypatch.setattr(cd, "_register_new_organ", lambda *a, **k: registered.append(a[2]))
    j = run(tmp_path, FakeCore(), base_gate=passing_gate)  # base gate passes, the organ is wrong on the user's examples
    assert not j["stages"]["date_format"]["registered"] and not registered
    right = lambda model, tok, q, device: truth(q)  # noqa: E731
    j = run(tmp_path, FakeCore(), base_gate=passing_gate, answer=right)
    assert registered == m.SKILLS
    out = an.skill_outcome(j["stages"]["config_format"])
    assert out["learned"] and out["E_final"] == 1.0 and out["rounds"] == 1


@pytest.mark.parametrize("core,kind", [(FakeCore(amount="lots"), "data_amount"),
                                       (FakeCore(settings={"learning rate": "high"}), "lr"),
                                       (FakeCore(size="Z"), "organ_size")])
def test_no_decision_substitutes_nothing(tmp_path, core, kind):
    j = run(tmp_path, core)
    stage = j["stages"]["date_format"]
    assert stage["trace"]["no_decision"]["kind"] == kind and not stage["registered"] and not SEEN_CONFIGS
    assert not an.skill_outcome(stage)["learned"]


@pytest.mark.parametrize("action,rounds", [("give_up", 1), ("reamplify", 6), ("resize", None)])
def test_other_actions(tmp_path, action, rounds):
    core = FakeCore(action=action, size="A")
    j = run(tmp_path, core)
    stage = j["stages"]["config_format"]
    assert stage["acq"]["status"] == "done", stage["acq"]
    sizes = [t["organ_target_params"] for t in stage["trace"]["trainings"]]
    if rounds:
        assert len(sizes) == rounds
    else:
        assert sizes[:3] == [1_000_000, 2_000_000, 1_000_000]  # "A" excluding the current size
    if action == "give_up":
        assert stage["acq"]["reason"] == "core chose to stop"


def test_timeout_is_recorded_and_journey_continues(tmp_path):
    class Slow(FakeCore):
        def amplify(self, seeds, n_target, **kw):
            raise m.base.CellTimeout("cell exceeded")

    j = run(tmp_path, Slow())
    assert [j["stages"][s]["acq"]["status"] for s in m.SKILLS] == ["timeout", "timeout"]
    assert j["probe_status"] == "done" and len(j["probes"]) == 40 and len(j["persistence"]) == 40


def test_journey_success_and_verdict_rules():
    rows = [["q", "a", "a"]] * 120
    stage = {"registered": True, "rounds": [{"E": rows, "passed": True}], "acq": {"status": "done"}, "pool": [],
             "supply": [], "trace": {}}
    probes = [{"skill": s, "routed_organ": s, "verified": True, "exact": True} for s in an.SKILLS for _ in range(20)]
    j = {"id": 150, "status": "done", "stages": {s: stage for s in an.SKILLS}, "probes": probes,
         "gap_checks": {"empty_registry": {"organ": None}, "before_config": {"organ": None}},
         "oos": [{"organ": None}] * 5, "persistence": [True] * 40}
    assert an.journey_outcome(j, True)["success"]
    assert not an.journey_outcome(j, False)["success"]
    assert "wrong-organ route" in an.journey_outcome(
        {**j, "probes": probes[:-1] + [{**probes[-1], "routed_organ": "date_format", "exact": False}]}, True)["fail_reasons"]
    assert [an.decide(s, n) for s, n in ((3, 4), (1, 4), (0, 3), (2, 4), (1, 3))] == [
        "PASS", "FAIL", "FAIL", "INCONCLUSIVE", "INCONCLUSIVE"]
