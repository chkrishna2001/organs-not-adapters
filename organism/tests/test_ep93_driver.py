"""Offline tests for scripts/lifecycle_ep93_ladder_run.py and scripts/lifecycle_ep93_analyze.py (no model, no GPU)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep93_analyze as an  # noqa: E402
import lifecycle_ep93_ladder_run as m  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.skills import config_format as true_cfg  # noqa: E402
from organism.loop.gate import GateResult  # noqa: E402


def test_ids_fresh_and_orders_are_a_latin_square():
    used = (set(range(0, 3)) | set(range(10, 18)) | set(range(20, 32)) | set(range(40, 44)) | set(range(50, 54))
            | set(range(60, 64)) | set(range(70, 74)) | set(range(80, 84)) | set(range(90, 94)) | set(range(100, 104))
            | set(range(110, 114)) | set(range(120, 124)) | {900})
    assert not used & set(m.IDS) and m.IDS == [130, 131, 132, 133]
    cols = list(zip(*[m.ORDERS[i] for i in m.IDS]))
    assert all(sorted(c) == ["A", "B", "C", "D"] for c in cols) and all(sorted(m.ORDERS[i]) == ["A", "B", "C", "D"] for i in m.IDS)


def test_blocks_sizes_prefix_and_pairwise_disjoint():
    b = m.blocks(130)
    assert (len(b["seeds20"]), len(b["inputs"]), len(b["val30"]), len(b["eval120"]), len(b["z"])) == (20, 500, 30, 120, 2000)
    assert b["seeds5"] == b["seeds20"][:5]
    sets = [{e.query for e in b["seeds20"]}, set(b["inputs"]), {e.query for e in b["val30"]},
            {e.query for e in b["eval120"]}, {e.query for e in b["z"]}]
    assert sum(len(s) for s in sets) == len(set().union(*sets)) == len(b["all_queries"])
    assert all(true_cfg(e.query.split(": ", 1)[1]) == e.answer for e in b["val30"] + b["eval120"] + b["z"][:20])
    assert m.blocks(130)["inputs"] == b["inputs"] and m.blocks(131)["inputs"] != b["inputs"]


# ---- the gate -----------------------------------------------------------------------------------------------------------

def base_gate(model, tok, seeds, val, device, passed=True):
    return GateResult(passed=passed, seed_accuracy=1.0, val_accuracy=1.0, seed_accuracy_threshold=0.8, val_accuracy_threshold=0.8)


def good_answer(model, tok, q, device):
    return true_cfg(q.split(": ", 1)[1])


def test_ladder_gate_decision_logging_and_item_count():
    eval_items = m.blocks(130)["eval120"]
    items = m.blocks(130)["val30"]
    sink: list = []
    wrong_first = {e.query for e in items[:10]}  # 10 of 30 wrong -> 0.667 < 0.8
    ans = lambda mo, t, q, d: "<bad>" if q in wrong_first else good_answer(mo, t, q, d)  # noqa: E731
    gate = m.make_ladder_gate(lambda s, v: items, eval_items, sink, base_gate=base_gate, answer_fn=ans)
    val = [Example(q, a) for q, a in [(e.query, e.answer) for e in eval_items[:3]]]
    g = gate(None, None, [], val, "cpu")
    assert g.passed is False and abs(g.val_accuracy - 20 / 30) < 1e-9
    r = sink[0]
    assert r["n_gate_items"] == 30 and r["passed"] is False and r["base_passed"] is True
    assert len(r["E"]) == 120 and len(r["V"]) == 3 and an.acc(r["E"]) == 1.0  # E answers are read-only and unaffected
    ok = m.make_ladder_gate(lambda s, v: items, eval_items, [], base_gate=base_gate, answer_fn=good_answer)
    assert ok(None, None, [], val, "cpu").passed is True
    bad_base = m.make_ladder_gate(lambda s, v: items, eval_items, [], base_gate=lambda *a: base_gate(*a, passed=False),
                                  answer_fn=good_answer)
    assert bad_base(None, None, [], val, "cpu").passed is False


def test_organ_params_from_session_best_effort(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"event": "x"}) + "\n" + json.dumps({"event": "train_result", "organ_target_params": 2000000}) + "\n")
    assert m.organ_params_from_session(p) == [2000000]
    assert m.organ_params_from_session(tmp_path / "missing.jsonl") == []


def test_train_direct_uses_baseline_size_no_supervisor_and_scores_e(tmp_path):
    b = m.blocks(130)
    seen = {}

    def fake_train(model, tok, train_pairs, val_pairs, cfg, ckpt, **kw):
        seen.update(n_train=len(train_pairs), n_val=len(val_pairs), kw=kw, cfg=cfg)
        return SimpleNamespace(num_params=model.num_params(), epochs_trained=7, stop_reason="patience", best_val_loss=0.1)

    r = m.train_direct(b["z"][:500], b["eval120"], "z", tmp_path, "cpu", train_fn=fake_train, answer_fn=good_answer)
    assert seen["n_train"] + seen["n_val"] == 500 and seen["n_val"] == 50 and "supervisor" not in seen["kw"]
    assert seen["kw"]["hard_max_epochs"] == m.ep86.HARD_MAX_EPOCHS and seen["cfg"].max_wall_clock_seconds == m.MAX_TRAIN_WALL_CLOCK_S
    assert abs(r["organ_params"] - m.BASELINE_SIZE) / m.BASELINE_SIZE < 0.2
    assert r["E_accuracy"] == 1.0 and r["epochs"] == 7 and len(r["E"]) == 120


# ---- the journey with fakes -------------------------------------------------------------------------------------------

class FakeProgress:
    deadline = None

    def start_cell(self, *a): pass
    def end_cell(self, *a): pass
    def update(self, *a, **k): pass


class FakeRegistry:
    def __init__(self, cards_dir=None):
        pass


class FakeCore:
    amplify_input_supply = None
    amplify_value_fill = None
    amplify_diversity = None

    def amplify(self, seeds, n_target, **kw):
        sup = self.amplify_input_supply
        if sup is not None:
            sup.begin(fresh=not kw.get("extra_seen_queries"))
            return sup.amplify(self, "r", "s", lambda q: true_cfg(q.split(": ", 1)[1]), None, "code", 1, n_target,
                               {e.query for e in seeds})
        pool = [Example(f"Build a config block from: zog=a{i} flim=b{i} quib=c{i}", true_cfg(f"zog=a{i} flim=b{i} quib=c{i}"))
                for i in range(n_target)]
        return SimpleNamespace(rule="r", examples=pool, n_requested=n_target, n_generated=n_target, n_survived=n_target,
                               survival_rate=1.0, mode="direct", synthesis_attempts=3, code=None, batch_failures=[])


def fake_acquire(core, registry, seeds, skill, cfg, checkpoints_root=None, device="cpu", logger=None, hard_max_epochs=0,
                 gate_fn=None, describe_fn=None):
    if skill == "date_format":
        return SimpleNamespace(registered=True, reason=None, amplify_mode="code", gate=None)
    res = core.amplify(seeds, n_target=12)
    val = res.examples[-2:]
    g = gate_fn(None, None, seeds, val, "cpu")
    return SimpleNamespace(registered=g.passed, reason=None if g.passed else "failed", amplify_mode=res.mode, gate=g)


def make_logger_for(tmp_path):
    return lambda name: SimpleNamespace(path=tmp_path / f"{name}.jsonl", log=lambda *a, **k: None)


def run_fake_id(tmp_path, answer_fn=good_answer):
    def fake_train(model, tok, tp, vp, cfg, ckpt, **kw):
        return SimpleNamespace(num_params=model.num_params(), epochs_trained=3, stop_reason="patience", best_val_loss=0.2)

    return m.run_id(130, FakeCore(), tmp_path, FakeProgress(), make_logger_for(tmp_path), "cpu", acquire_fn=fake_acquire,
                    registry_cls=FakeRegistry, base_gate=base_gate, gate_answer_fn=answer_fn, train_fn=fake_train)


def test_run_id_arms_data_supply_and_gate_items(tmp_path):
    j = run_fake_id(tmp_path)
    assert set(j["stages"]) == {"A", "B", "C", "D"} and set(j["z"]) == {"Z1", "Z2"} and j["date_control"]["registered"]
    st = j["stages"]
    assert [len(st[a]["seeds"]) for a in "ABCD"] == [5, 20, 5, 5]
    assert st["A"]["supply"] == st["B"]["supply"] == []
    inputs = set(m.blocks(130)["inputs"])
    for arm in "CD":
        pool_q = {q for q, _a in st[arm]["pool"][0]["examples"]}
        assert pool_q and pool_q <= inputs and st[arm]["supply"][0]["kept"] == len(pool_q)
    assert [r["n_gate_items"] for a in "ABC" for r in st[a]["rounds"]] == [20, 20, 20]
    assert [r["n_gate_items"] for r in st["D"]["rounds"]] == [30]
    assert all(st[a]["registered"] and an.stage_outcome(st[a])["success"] for a in "ABCD")
    assert FakeCore.amplify_input_supply is None  # class default untouched; supply reset after each arm
    assert j["z"]["Z2"]["n_examples"] == 2000 and j["z"]["Z1"]["n_examples"] == 500
    assert [a for a in j["order"]] == m.ORDERS[130]


def test_run_id_records_failures_without_stopping(tmp_path):
    def boom_acquire(core, registry, seeds, skill, *a, **k):
        if skill == "config_format" and len(seeds) == 20:
            raise RuntimeError("boom")
        return fake_acquire(core, registry, seeds, skill, *a, **k)

    def fake_train(model, tok, tp, vp, cfg, ckpt, **kw):
        raise RuntimeError("zboom")

    j = m.run_id(130, FakeCore(), tmp_path, FakeProgress(), make_logger_for(tmp_path), "cpu", acquire_fn=boom_acquire,
                 registry_cls=FakeRegistry, base_gate=base_gate, gate_answer_fn=good_answer, train_fn=fake_train)
    assert j["stages"]["B"]["registered"] is False and j["stages"]["B"]["acq"]["status"] == "error"
    assert j["stages"]["A"]["registered"] and "error" in j["z"]["Z1"] and "error" in j["z"]["Z2"]


# ---- analysis ---------------------------------------------------------------------------------------------------------

def rows(n_right, n=120):
    b = m.blocks(130)["eval120"][:n]
    return [[e.query, e.answer, e.answer if i < n_right else "<bad>"] for i, e in enumerate(b)]


def stage(arm="A", registered=True, e_right=120, n_seeds=None, passed=True, gate_items=20):
    n_seeds = n_seeds or {"B": 20}.get(arm, 5)
    return {"arm": arm, "seeds": [["q", "a"]] * n_seeds, "registered": registered,
            "rounds": [{"E": rows(e_right), "passed": passed, "n_gate_items": gate_items}], "pool": [], "supply": []}


def test_stage_outcome_success_and_silent_failure():
    assert an.stage_outcome(stage(e_right=96))["success"] is True  # 0.8 exactly
    assert an.stage_outcome(stage(e_right=95))["success"] is False
    o = an.stage_outcome(stage(e_right=40))
    assert o["silent_failure"] is True and o["success"] is False
    o = an.stage_outcome(stage(registered=False, e_right=120))
    assert o["success"] is False and o["silent_failure"] is False and o["E_final"] == 1.0
    assert an.stage_outcome({"registered": False, "rounds": []})["E_final"] is None


def test_decide_arm_rule():
    assert an.decide_arm(3, 0) == "ADVANCE" and an.decide_arm(4, 2) == "ADVANCE"
    assert an.decide_arm(3, 2) == "INCONCLUSIVE" and an.decide_arm(2, 0) == "INCONCLUSIVE"
    assert an.decide_arm(0, 0) == "NO EVIDENCE" and an.decide_arm(1, 2) == "NO EVIDENCE"


def supply_stage(arm, ttr_ok=True, subset=True, n_seeds=5, gate_items=20):
    inputs = m.blocks(130)["inputs"]
    pool_q = inputs[:10] if subset else ["Build a config block from: zog=x flim=y quib=z"] * 1
    labeled = [[q, true_cfg(q.split(": ", 1)[1]), True] for q in inputs[:12]]
    labeled[11][1] = "<bad>"
    labeled[11][2] = False
    if not ttr_ok:
        pool_q = ["Build a config block from: zog=aa flim=aa quib=aa"] * 10
    s = stage(arm, n_seeds=n_seeds, gate_items=gate_items)
    s["supply"] = [{"labeled": labeled}]
    s["pool"] = [{"examples": [[q, "x"] for q in pool_q]}]
    return s


def test_manipulation_checks():
    assert an.manipulation("A", stage("A"))["ok"] and not an.manipulation("A", stage("A", n_seeds=6))["ok"]
    assert an.manipulation("B", stage("B"))["ok"] and not an.manipulation("B", stage("B", n_seeds=5))["ok"]
    assert an.manipulation("C", supply_stage("C"))["ok"]
    assert not an.manipulation("C", supply_stage("C", subset=False))["ok"]
    assert not an.manipulation("C", supply_stage("C", ttr_ok=False))["ok"]
    assert an.manipulation("D", supply_stage("D", gate_items=30))["ok"] and not an.manipulation("D", supply_stage("D"))["ok"]
    assert an.manipulation("C", stage("C"))["ok"] is False  # no supply log


def test_label_audit_against_the_true_function():
    a = an.label_audit(supply_stage("C"))
    assert a == {"offered": 12, "accepted": 11, "accepted_correct": 11, "label_correct_before_filter": 11, "accepted_precision": 1.0}


def make_id(i, arms, z1, z2, date=True, status="done"):
    return {"id": i, "status": status, "date_control": {"registered": date}, "stages": arms,
            "z": {"Z1": {"E_accuracy": z1}, "Z2": {"E_accuracy": z2}}}


def arm_stages(succ):
    out = {}
    for arm in "ABCD":
        out[arm] = supply_stage(arm, gate_items=30 if arm == "D" else 20) if arm in "CD" else stage(arm)
        if arm in "CD":
            out[arm]["seeds"] = [["q", "a"]] * 5
        ok = succ.get(arm, False)
        out[arm]["registered"] = True
        out[arm]["rounds"][0]["E"] = rows(120 if ok else 10)
    return out


def test_summarize_advances_when_z2_open_and_c_succeeds():
    ids = [make_id(130 + i, arm_stages({"C": True, "D": True}), 0.4, 0.95) for i in range(4)]
    s = an.summarize(ids)
    assert s["z2_gate_open"] and not s["z1_succeeds"]
    assert s["arms"]["A"]["success"] == 0 and s["arms"]["C"]["success"] == 4 and s["arms"]["B"]["success"] == 0
    assert s["decisions"]["C"]["verdict"] == "ADVANCE" and s["decisions"]["B"]["verdict"] == "NO EVIDENCE"
    assert s["advancing_arms"] == ["C", "D"] and s["decisions"]["C"]["partial_effect"] == "large partial effect"
    assert s["arms"]["A"]["silent_failures"] == 4 and s["date_control_registered"] == 4


def test_summarize_does_not_interpret_when_organ_training_binds():
    ids = [make_id(130 + i, arm_stages({"C": True}), 0.1, 0.5) for i in range(4)]
    s = an.summarize(ids)
    assert not s["z2_gate_open"] and s["advancing_arms"] == []
    assert all(d["verdict"].startswith("NOT INTERPRETED") for d in s["decisions"].values())


def test_summarize_intervention_not_realized_and_incomplete_ids():
    ids = [make_id(130 + i, arm_stages({"C": True}), 0.9, 0.9) for i in range(4)]
    for j in ids[:2]:
        j["stages"]["C"]["supply"] = []  # supply log missing in 2 ids
    ids.append({"id": 134, "status": "not_run"})
    s = an.summarize(ids)
    assert s["decisions"]["C"]["verdict"] == "INTERVENTION NOT REALIZED" and s["ids_done"] == 4 and s["ids_not_done"] == [134]


def test_split_by_longest_and_wrong_classes():
    st = stage("A", e_right=60)
    sp = an.split_by_longest([st])
    assert set(sp) <= {"E <=3", "E >=4"} and sum(v["n"] for v in sp.values()) == 120
    assert sum(an.wrong_classes([{"status": "done", "stages": {"A": st}}], "A").values()) == 60
