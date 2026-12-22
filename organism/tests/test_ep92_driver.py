"""Offline tests for scripts/lifecycle_ep92_routing_run.py and scripts/lifecycle_ep92_analyze.py (no model, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep92_analyze as an  # noqa: E402
import lifecycle_ep92_routing_run as m  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402


class FakeProgress:
    deadline = None

    def start_cell(self, *a): pass
    def end_cell(self, *a): pass
    def update(self, *a, **k): pass


def test_ids_fresh_and_nine_skills():
    used = (set(range(0, 3)) | set(range(10, 18)) | set(range(20, 32)) | set(range(40, 44)) | set(range(50, 54))
            | set(range(60, 64)) | set(range(70, 74)) | set(range(80, 84)) | set(range(90, 94)) | set(range(100, 104))
            | set(range(110, 114)) | {900})
    assert not used & set(m.IDS) and m.IDS == [120, 121, 122, 123]
    assert len(m.SKILLS) == 9 and m.SKILLS == list(SKILL_GENERATORS)


def test_eval_sets_shape_disjoint_from_seeds_and_deterministic():
    seeds = {s: m.ep86.seeds_for(s, 120) for s in m.SKILLS}
    p, n = m.eval_sets("date_format", 120, seeds)
    assert len(p) == 20 and len(set(p)) == 20 and len(n) == 8 * 2 + len(m.ep86.OUT_OF_SCOPE) == 21
    assert not set(p) & {e.query for e in seeds["date_format"]}
    assert all("Krishna" in q for q in p) and not any("Krishna" in q for q in n)  # negatives come from other skills
    assert m.eval_sets("date_format", 120, seeds) == (p, n)
    p2, _ = m.eval_sets("date_format", 121, {s: m.ep86.seeds_for(s, 121) for s in m.SKILLS})
    assert p2 != p


def test_card_for_matches_selfcheck_card():
    from organism.loop.card_selfcheck import _card
    seeds = m.ep86.seeds_for("rot13_cipher", 120)
    assert m.card_for("rot13_cipher", "d", seeds) == _card("rot13_cipher", "d", seeds)


def _unit_with(raw_by_strategy, errors=()):
    """Run a unit with fakes: raw_fn says YES iff the card description is in the strategy's accepting set and the query is
    an in-skill (Krishna) query."""
    def write_fn(strat, core, seeds, skill):
        if strat in errors:
            raise RuntimeError("boom")
        return f"desc-{strat}", {"accepted": strat == "S1"}

    def raw_fn(core, query, card):
        yes = raw_by_strategy[card["description"][5:]](query)
        return {"raw": "YES" if yes else "NO", "yes": yes}

    return m.run_unit("date_format", 120, object(), FakeProgress(), raw_fn=raw_fn, write_fn=write_fn)


def test_run_unit_counts_recall_and_false_yes_per_strategy():
    unit = _unit_with({"S0": lambda q: False, "S1": lambda q: "Krishna" in q,
                       "S2": lambda q: True, "S3": lambda q: "Krishna" in q and q.endswith("0")})
    s = unit["strategies"]
    assert (s["S0"]["recall"], s["S0"]["false_yes"]) == (0, 0)
    assert (s["S1"]["recall"], s["S1"]["false_yes"]) == (20, 0)
    assert (s["S2"]["recall"], s["S2"]["false_yes"]) == (20, 21)
    assert unit["status"] == "done" and len(s["S1"]["P"]) == 20 and len(s["S1"]["N"]) == 21
    assert an.routable(s["S1"]) and not an.routable(s["S0"]) and not an.routable(s["S2"])


def test_run_unit_records_error_and_continues():
    unit = _unit_with({s: (lambda q: True) for s in ("S0", "S1", "S2", "S3")}, errors=("S2",))
    assert "error" in unit["strategies"]["S2"] and "recall" in unit["strategies"]["S3"]
    assert not an.routable(unit["strategies"]["S2"])


# ---- analysis ----------------------------------------------------------------------------------------------------------

def cell(recall, false_yes, accepted=False):
    return {"recall": recall, "false_yes": false_yes, "report": {"accepted": accepted}}


def unit(skill, id_, s0, s1, s2, s3):
    return {"skill": skill, "id": id_, "status": "done",
            "strategies": {"S0": s0, "S1": s1, "S2": s2, "S3": s3}}


GOOD, BAD = cell(20, 0), cell(3, 0)


def test_routable_thresholds():
    assert an.routable(cell(18, 1)) and not an.routable(cell(17, 0)) and not an.routable(cell(20, 2))
    assert not an.routable({"error": "x"}) and not an.routable(None)


def test_decide_rule():
    assert an.decide(10, 18, 0) == "ADVANCE" and an.decide(10, 18, 2) == "ADVANCE"
    assert an.decide(10, 18, 3) == "INCONCLUSIVE"  # gain is enough but it breaks too many S0 cards
    assert an.decide(10, 12, 0) == "NO EVIDENCE" and an.decide(10, 9, 0) == "NO EVIDENCE"
    assert an.decide(10, 15, 0) == "INCONCLUSIVE"


def test_summarize_counts_and_date_format_and_best():
    units = [unit("date_format", i, BAD, BAD, BAD, GOOD) for i in range(4)]
    units += [unit("rot13_cipher", i, GOOD, GOOD, GOOD, GOOD) for i in range(4)]
    s = an.summarize(units)
    assert s["routable"] == {"S0": 4, "S1": 4, "S2": 4, "S3": 8}
    assert s["date_format_routable"] == {"S0": 0, "S1": 0, "S2": 0, "S3": 4}
    assert s["best_strategy"] == "S3" and s["any_strategy_date_format_at_least_3_of_4"] is True
    assert s["decisions"]["S3"]["verdict"] == "INCONCLUSIVE"  # gain of 4 cards: above 2, below 8
    assert s["decisions"]["S1"]["verdict"] == "NO EVIDENCE"
    assert s["decisions"]["S3"]["cards_S0_routes_that_X_breaks"] == 0


def test_summarize_counts_broken_cards_and_incomplete_units():
    units = [unit("a", i, GOOD, BAD, GOOD, GOOD) for i in range(3)]
    units.append({"skill": "b", "id": 120, "status": "not_run"})
    units.append({"skill": "c", "id": 120, "status": "done", "strategies": {"S0": GOOD}})
    s = an.summarize(units)
    assert s["units_complete"] == 3 and s["units_total"] == 5 and len(s["units_incomplete"]) == 2
    assert s["decisions"]["S1"]["cards_S0_routes_that_X_breaks"] == 3


def test_s1_accepted_vs_routable():
    units = [unit("a", 1, BAD, cell(20, 0, True), BAD, BAD), unit("a", 2, BAD, cell(3, 0, True), BAD, BAD),
             unit("a", 3, BAD, cell(20, 0, False), BAD, BAD)]
    s = an.summarize(units)["s1_selfcheck_accepted_vs_routable"]
    assert s == {"accepted": 2, "accepted_and_routable": 1, "routable": 2}


def test_summarize_advance_end_to_end():
    units = [unit("a", i, BAD, BAD, BAD, GOOD) for i in range(9)] + [unit("b", i, GOOD, GOOD, GOOD, GOOD) for i in range(3)]
    d = an.summarize(units)["decisions"]
    assert d["S3"] == {"verdict": "ADVANCE", "routable_S0": 3, "routable_X": 12, "cards_S0_routes_that_X_breaks": 0}
