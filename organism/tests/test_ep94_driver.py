"""Offline tests for scripts/lifecycle_ep94_volume_run.py and scripts/lifecycle_ep94_analyze.py (no model, no GPU). The journey
tests run the REAL run_core_managed_acquisition and SessionLogger with a fake core and fake training."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep94_analyze as an  # noqa: E402
import lifecycle_ep94_volume_run as m  # noqa: E402
import organism.loop.core_lifecycle as lifecycle  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.eval.skills import config_format as true_cfg  # noqa: E402
from organism.loop.gate import GateResult  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402


def truth(q):
    return true_cfg(q.split(": ", 1)[1])


def test_ids_fresh_orders_alternate_and_first_pools():
    used = (set(range(0, 3)) | set(range(10, 18)) | set(range(20, 32)) | set(range(40, 44)) | set(range(50, 54))
            | set(range(60, 64)) | set(range(70, 74)) | set(range(80, 84)) | set(range(90, 94)) | set(range(100, 104))
            | set(range(110, 114)) | set(range(120, 124)) | set(range(130, 134)) | {900})
    assert not used & set(m.IDS) and m.IDS == [140, 141, 142, 143]
    assert [m.ORDERS[i][0] for i in m.IDS] == ["L", "F", "L", "F"] and all(sorted(m.ORDERS[i]) == ["F", "L"] for i in m.IDS)
    assert m.FIRST_POOL == {"L": 100, "F": 2000}


def test_blocks_sizes_and_pairwise_disjoint():
    b = m.blocks(140)
    assert (len(b["seeds"]), len(b["inputs"]), len(b["eval120"]), len(b["z"])) == (5, 4000, 120, 2000)
    sets = [{e.query for e in b["seeds"]}, set(b["inputs"]), {e.query for e in b["eval120"]}, {e.query for e in b["z"]}]
    assert sum(len(s) for s in sets) == len(set().union(*sets)) == len(b["all_queries"])
    assert all(truth(e.query) == e.answer for e in b["seeds"] + b["eval120"] + b["z"][:20])
    assert m.blocks(140)["inputs"] == b["inputs"] and m.blocks(141)["inputs"] != b["inputs"]


# ---- the journey: real lifecycle, fake core and training ------------------------------------------------------------------

class FakeProgress:
    deadline = None

    def start_cell(self, *a): pass
    def end_cell(self, *a): pass
    def update(self, *a, **k): pass


class FakeRegistry:
    def __init__(self, cards_dir=None):
        pass


class FakeCore:
    """Chooses organ size A and a fixed remediation letter; amplify goes through the real InputSupply with a true program."""
    amplify_input_supply = None
    amplify_value_fill = None
    amplify_diversity = None

    def __init__(self, remediation="A"):
        self.remediation = remediation

    def generate(self, prompt, temperature=0.0, max_new_tokens=4):
        return "A" if "choosing the size" in prompt else self.remediation

    def amplify(self, seeds, n_target, rule_override=None, extra_seen_queries=None):
        sup = self.amplify_input_supply
        sup.begin(fresh=not extra_seen_queries)
        return sup.amplify(self, "r", "s", truth, None, "code", 1, n_target, {e.query for e in seeds} | set(extra_seen_queries or ()))


def fake_train(model, tok, train_pairs, val_pairs, cfg, ckpt, **kw):
    return SimpleNamespace(num_params=model.num_params(), epochs_trained=3, steps_trained=9, wall_clock_seconds=0.1,
                           best_val_loss=0.2, stop_reason="patience", supervisor_log=[{"decision": "continue"}])


def failing_gate(model, tok, seeds, val, device):
    return GateResult(passed=False, seed_accuracy=0.0, val_accuracy=0.0, seed_accuracy_threshold=0.8, val_accuracy_threshold=0.8)


def run_real(tmp_path, monkeypatch, remediation="A", save=lambda: None, j=None):
    monkeypatch.setattr(lifecycle, "train", fake_train)
    return m.run_id(140, FakeCore(remediation), tmp_path, FakeProgress(), lambda n: SessionLogger(n, sessions_dir=tmp_path),
                    "cpu", registry_cls=FakeRegistry, base_gate=failing_gate, gate_answer_fn=lambda *a: "<bad>",
                    train_fn=fake_train, save=save, j=j)


@pytest.mark.parametrize("letter,l_pools,f_pools", [("A", [100, 600, 1100], [2000, 2500, 3000]),
                                                    # with 500 left the large top-up leaves the menu, so a second "B" is reamplify at the same size
                                                    ("B", [100, 1600, 3100], [2000, 3500, 3500])])
def test_real_lifecycle_pool_ladders_per_arm(tmp_path, monkeypatch, letter, l_pools, f_pools):
    saves = []
    holder: dict = {}
    j = run_real(tmp_path, monkeypatch, remediation=letter, save=lambda: saves.append(sorted(holder.get("stages", {}))), j=holder)
    assert j is holder and len(saves) == 4 and saves[0] == ["L"]  # every finished cell is saved at once
    for arm, want in (("L", l_pools), ("F", f_pools)):
        st = j["stages"][arm]
        assert st["acq"]["status"] == "done", st["acq"]
        assert [r["pool_size"] for r in st["trace"]["rounds"]] == want and st["trace"]["largest_pool"] == want[-1]
        assert len(st["trace"]["remediation"]) == 2 and len(st["rounds"]) == 3
        assert [r["n_gate_items"] for r in st["rounds"]] == [20, 20, 20] and len(st["rounds"][0]["E"]) == 120
        assert an.manipulation(arm, st)["ok"], an.manipulation(arm, st)
    assert j["z"]["Z1100"]["n_examples"] == 1100 and j["z"]["Z2"]["n_examples"] == 2000
    assert FakeCore.amplify_input_supply is None
    s = an.summarize([{**j, "status": "done"}])
    assert s["arms"]["L"]["largest_pool"] == [l_pools[-1]] and sum(s["arms"]["L"]["remediation_choices"].values()) == 2


def test_run_id_records_errors_without_stopping(tmp_path):
    def boom(*a, **k):
        raise RuntimeError("boom")

    j = m.run_id(141, FakeCore(), tmp_path, FakeProgress(), lambda n: SessionLogger(n, sessions_dir=tmp_path), "cpu",
                 acquire_fn=boom, registry_cls=FakeRegistry, train_fn=boom)
    assert all(j["stages"][a]["acq"]["status"] == "error" for a in "LF") and all("error" in v for v in j["z"].values())
    assert j["stages"]["L"]["trace"]["largest_pool"] is None


def test_lifecycle_trace_missing_file():
    assert m.lifecycle_trace(None)["rounds"] == [] and m.lifecycle_trace("no/such/file")["largest_pool"] is None


# ---- analysis -------------------------------------------------------------------------------------------------------------

def rows(n_right):
    return [[e.query, e.answer, e.answer if i < n_right else "<bad>"] for i, e in enumerate(m.blocks(140)["eval120"])]


def stage(arm, ok=True, status="done", first=None):
    inputs = m.blocks(140)["inputs"]
    n = first or (2000 if arm == "F" else 100)
    pool_q = inputs[:n]
    return {"arm": arm, "seeds": [["q", "a"]] * 5, "registered": ok, "acq": {"status": status},
            "rounds": [{"E": rows(120 if ok else 5), "passed": ok, "n_gate_items": 20}],
            "supply": [{"mode": "code", "labeled": [[q, truth(q), True] for q in pool_q]}],
            "pool": [{"examples": [[q, truth(q)] for q in pool_q]}]}


def make_ids(l=(), f=(), z2=(1, 1, 1, 1)):
    return [{"id": 140 + i, "status": "done", "stages": {"L": stage("L", i in l), "F": stage("F", i in f)},
             "z": {"Z1100": {"E_accuracy": 0.1}, "Z2": {"E_accuracy": 0.95 if z2[i] else 0.1}}} for i in range(4)]


def test_decide_thresholds_and_invalid_cells():
    assert [an.decide(s, 4) for s in range(5)] == ["FAIL", "FAIL", "INCONCLUSIVE", "PASS", "PASS"]
    assert an.decide(1, 3) == "INCONCLUSIVE" and an.decide(0, 3) == "FAIL" and an.decide(3, 3) == "PASS"


def test_readings():
    s = an.summarize(make_ids(f=(0, 1, 2)))
    assert s["z2_gate_open"] and s["decisions"] == {"L": "FAIL", "F": "PASS"} and "volume decision" in s["reading"]
    assert "including the volume decision" in an.summarize(make_ids(l=(0, 1, 2), f=(0, 1, 2, 3)))["reading"]
    assert "besides volume" in an.summarize(make_ids())["reading"]
    assert "L is INCONCLUSIVE" in an.summarize(make_ids(l=(0, 1), f=(0, 1, 2)))["reading"]
    assert an.summarize(make_ids(f=(0, 1)))["reading"] == "no reading: F is INCONCLUSIVE"
    closed = an.summarize(make_ids(f=(0, 1, 2, 3), z2=(1, 1, 0, 0)))
    assert not closed["z2_gate_open"] and all(v.startswith("NOT INTERPRETED") for v in closed["decisions"].values())


def test_manipulation_checks():
    assert an.manipulation("L", stage("L"))["ok"] and an.manipulation("F", stage("F"))["ok"]
    assert not an.manipulation("F", stage("F", first=1500))["ok"] and an.manipulation("L", stage("L", first=50))["ok"]
    bad = stage("L")
    bad["pool"].append({"examples": [["Build a config block from: zog=x flim=y quib=z", "a"]]})  # an invented later query
    assert not an.manipulation("L", bad)["ok"]
    assert not an.manipulation("L", {"supply": [], "pool": []})["ok"]
    ids = make_ids(f=(0, 1, 2, 3))
    for j in ids[:2]:
        j["stages"]["F"] = stage("F", first=500)
    assert an.summarize(ids)["decisions"]["F"] == "INTERVENTION NOT REALIZED"


def test_errors_are_invalid_timeouts_count_and_unfinished_ids():
    ids = make_ids(f=(0, 1, 2))
    ids[0]["stages"]["L"] = stage("L", ok=False, status="error")
    ids[1]["stages"]["L"] = stage("L", ok=False, status="timeout")
    ids[3]["status"] = "error"  # the id broke later; its finished stages still count
    ids.append({"id": 144, "status": "not_run"})
    s = an.summarize(ids)
    a = s["arms"]["L"]
    assert (a["stages"], a["valid"], a["timeouts"]) == (4, 3, 1) and s["decisions"]["L"] == "FAIL"
    assert s["decisions"]["F"] == "PASS" and s["ids_done"] == 3 and s["ids_not_done"] == [143, 144]
