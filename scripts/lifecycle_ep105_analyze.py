"""Episode 105 analysis (pre-registered in ep105_whole_loop_two_cores_prereg_DRAFT.md). Pure functions of what
scripts/lifecycle_ep105_run.py writes. Run once per arm on the pulled evidence, then once on both arms' outputs:

    python scripts/lifecycle_ep105_analyze.py <results.json> <sessions dir> > analysis.json
    python scripts/lifecycle_ep105_analyze.py --compare <analysis A.json> <analysis B.json>

Learning stage (run 250): Ep104's verdicts W, H, B, C, T, S with the same rules and thresholds, except that a leak-scan
hit makes INVALID only the task run whose held-out request it is (Ep104 invalidated the whole run). New: Z (the kept
recipe's size follows the task) and, on the population stage (run 251), P (the right population action in each scenario
that arose, and no wrong retirement).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lifecycle_ep99_analyze as an99  # noqa: E402
import lifecycle_ep100_analyze as an100  # noqa: E402
import lifecycle_ep103_analyze as an103  # noqa: E402
import lifecycle_ep104_analyze as an104  # noqa: E402  (sets an103.W_PASS, W_FAIL = 4, 1: six possible-task runs)
from organism.eval import ep105_tasks as t105  # noqa: E402
from organism.loop import recipe_tool as rt  # noqa: E402

RIGHT_ACTION = {"stop": "retire", "rename": "update_card", "skill": "extend"}
DEMAND_GOES_ON = ("rename", "skill", "steady")    # retiring one of these is a wrong retirement
VERDICTS = ("W", "H", "B", "C", "T", "S", "Z", "P")


# ------------------------------------------------------------------ learning stage
def leak_hits(j: dict, sessions: Path | None) -> dict:
    """{task: [held-out requests of that task found standing on their own in a core input]} (the Ep100 scan with the
    request matcher of the development phase before Ep105)."""
    if sessions is None:
        return {}
    scan = an100.leak_scan(j, sessions, j.get("id"))
    hits = set(scan["hits"])
    return {s: sorted(set(st.get("held_out_queries") or []) & hits) for s, st in (j.get("stages") or {}).items()
            if set(st.get("held_out_queries") or []) & hits} | ({"_scan": scan} if scan else {})


def learning_rows(results: dict, j: dict, leaked: dict) -> list[dict]:
    rows = []
    kinds = results.get("learning_kinds") or {n: t105.TASKS[n].kind for n in t105.ORDERS[250]}
    for skill in results.get("learning_order") or t105.ORDERS[250]:
        row = an103.outcome(results, j, skill, kinds[skill])
        acq = ((j.get("stages") or {}).get(skill) or {}).get("acq") or {}
        if acq.get("status") == "timeout" and row["outcome"] != "BAD":  # cut by the learning cap (pre-registration)
            row.update(outcome="INVALID", why=f"learning was cut: {acq.get('reason')}")
        if leaked.get(skill) and row["outcome"] != "BAD":
            row.update(outcome="INVALID", why=f"held-out request leaked: {leaked[skill][:3]}")
        rows.append(row)
    return rows


def _recipe(text: str):
    return rt.parse_recipe("RECIPE " + text)[0]


def recipe_record(stage: dict) -> dict:
    recs = stage.get("recipes") or []
    trials = [x for r in recs for x in r.get("trials") or []]
    kept = [r["kept"] for r in recs if r.get("kept")]
    return {"decisions": len(recs), "trials": len(trials),
            "proposed_round1": sorted(x["recipe"] for x in trials if x.get("round") == 1),
            "kept": kept, "kept_params": [_recipe(k).params() for k in kept],
            "kept_depth": [_recipe(k).layers * _recipe(k).recur for k in kept],
            "trial_scores": [[x.get("recipe"), x.get("right"), x.get("n_scored")] for x in trials],
            "pool_examples": sum(c.get("n_survived") or 0 for c in stage.get("pool") or [])}


def z_verdict(stages: dict, hard_set: tuple = t105.HARD, easy_set: tuple = t105.EASY) -> dict:
    """Per hard task with a kept recipe: its largest kept recipe has more parameters or more depth (layers x recur) than
    the largest kept recipe of every easy task with one, and its round-1 proposals are not the same list as any easy
    task's. PASS: every such hard task (at least one, against at least two easy tasks); FAIL: none; otherwise
    INCONCLUSIVE; NOT EXERCISED without a hard task or two easy tasks with a kept recipe."""
    rec = {s: recipe_record(st) for s, st in stages.items() if s in tuple(hard_set) + tuple(easy_set)}
    easy = {s: r for s, r in rec.items() if s in easy_set and r["kept"]}
    hard = {s: r for s, r in rec.items() if s in hard_set and r["kept"]}
    per = {}
    for s, r in hard.items():
        same = any(r["proposed_round1"] == e["proposed_round1"] for e in easy.values())
        bigger = all(max(r["kept_params"]) > max(e["kept_params"]) for e in easy.values())
        deeper = all(max(r["kept_depth"]) > max(e["kept_depth"]) for e in easy.values())
        per[s] = {"same_round1_as_an_easy_task": same, "kept_bigger": bigger, "kept_deeper": deeper,
                  "follows": (not same) and (bigger or deeper)}
    follows = [v["follows"] for v in per.values()]
    verdict = ("NOT EXERCISED" if not hard or len(easy) < 2 else "PASS" if all(follows)
               else "FAIL" if not any(follows) else "INCONCLUSIVE")
    sizes = [p for r in rec.values() for p in r["kept_params"]]
    return {"verdict": verdict, "hard": per, "easy_with_a_kept_recipe": sorted(easy),
            "kept_params": {s: r["kept_params"] for s, r in rec.items()},
            "distinct_kept_sizes": len(set(sizes)), "kept_exactly_1M": sum(p == 1_000_000 for p in sizes),
            "recipes": rec}


def learning_summary(results: dict, sessions: Path | None = None) -> dict:
    j = next((x for x in results.get("ids") or [] if x.get("id") == 250), {"id": 250, "status": "not run"})
    leaked = leak_hits(j, sessions)
    scan = leaked.pop("_scan", None)
    rows = learning_rows(results, j, leaked)
    stages = j.get("stages") or {}
    valid = {r["task"] for r in rows if r["outcome"] != "INVALID"}
    w = an103.w_verdict([r for r in rows if r["kind"] == "possible"])
    h = an103.h_verdict([r for r in rows if r["kind"] == "impossible"])
    b = an99.b_verdict(rows)
    return {"verdicts": {"W": w, "H": h, "B": b, "C": an103.c_verdict(rows),
                         "T": an103.t_verdict([st for st in stages.values() if (st.get("check") or {}).get("checks")]),
                         "S": an103.s_verdict([an103.final_choice(st) for s, st in stages.items() if s in valid]),
                         "Z": z_verdict(stages)},
            "runs": rows, "leaks": leaked, "leak_scan": scan,
            "zero_shot": {n: {k: v[k] for k in ("correct", "n", "eligible")}
                          for n, v in (results.get("zero_shot") or {}).items()},
            "checks": {s: an103.check_record(st, s) for s, st in stages.items()},
            "data": {s: an104.data_record(st) for s, st in stages.items() if an104.data_record(st)},
            "decisions": {s: {**an99.decisions(st), "label_review": an100.review_record(st),
                              "end": (st.get("acq") or {}).get("reason")} for s, st in stages.items()},
            "persistence": {s: [sum(v), len(v)] for s, v in (j.get("persistence") or {}).items()},
            "status": j.get("status"), "seconds": j.get("seconds"), "skipped": j.get("skipped")}


# ------------------------------------------------------------------ population stage
def population_summary(p: dict) -> dict:
    """P: for each scenario that arose (measured by code before the review), whether the core took the action that is
    right for it; and whether it retired an organ whose requests the user still sent."""
    if not p:
        return {"verdict": {"verdict": "NOT RUN"}}
    measures = p.get("measures") or {}
    actions = p.get("actions") or []
    review = {r["organ"]: r for r in p.get("review") or []}
    per: dict = {}
    wrong_retire = []
    for skill, kind in (p.get("scenarios") or {}).items():
        m = measures.get(skill) or {}
        mine = [a for a in actions if a.get("organ") == skill]
        taken = [a["action"] for a in mine]
        retired = any(a["action"] == "retire" and a.get("done") for a in mine)
        if retired and kind in DEMAND_GOES_ON:
            wrong_retire.append(skill)
        right = RIGHT_ACTION.get(kind)
        effect = {"retire": retired,
                  "update_card": any(a["action"] == "update_card" and a.get("replaced") for a in mine),
                  "extend": any(a["action"] == "extend" and a.get("replaced") for a in mine)}
        r = review.get(skill) or {}
        per[skill] = {"kind": kind, "arose": m.get("arose"), "measures": m, "actions": taken,
                      "outcome": r.get("outcome"), "steps": [[s.get("action"), s.get("which"), s.get("count")]
                                                             for s in r.get("steps") or []],
                      "looks": [s.get("which") for s in r.get("steps") or [] if s.get("action") == "look"],
                      "right_action": right, "took_right_action": (right in taken) if right else None,
                      "right_action_took_effect": effect.get(right) if right else None,
                      "window7": ((p.get("windows") or {}).get(7) or (p.get("windows") or {}).get("7") or {})
                      .get("per_organ", {}).get(skill)}
    arisen = [v for v in per.values() if v["arose"] and v["right_action"]]
    k = sum(bool(v["took_right_action"]) for v in arisen)
    verdict = ("FAIL" if wrong_retire else "NOT EXERCISED" if len(arisen) < 2
               else "PASS" if k == len(arisen) else "FAIL" if k == 0 else "INCONCLUSIVE")
    leaks = p.get("leaks") or []
    if leaks:
        verdict = "INVALID"
    return {"verdict": {"verdict": verdict, "scenarios_arisen": len(arisen), "right_actions": k,
                        "wrong_retirements": wrong_retire, "leaks": leaks},
            "scenarios": per, "kept": p.get("kept"), "learned": p.get("learned"), "windows": p.get("windows"),
            "extensions": [{x: v for x, v in e.items() if x != "gate"} | {"gate": e.get("gate")}
                           for e in p.get("extensions") or []],
            "spawns": p.get("spawns"), "extend_offered": p.get("extend_offered"),
            "spawn_offered": p.get("spawn_offered"), "cards_after": p.get("cards_after"), "status": p.get("status"),
            "review_error": p.get("review_error"), "error": p.get("error")}


# ------------------------------------------------------------------ the arm and the comparison
def summarize(results: dict, sessions: Path | None = None) -> dict:
    pop = population_summary(results.get("population") or {})
    if results.get("mode") == "dev":
        return {"mode": "dev", "population": pop, "weights_verified_after": results.get("weights_verified_after"),
                "session_error": results.get("session_error")}
    learn = learning_summary(results, sessions)
    verdicts = {**learn["verdicts"], "P": pop["verdict"]}
    whole = all(verdicts[v]["verdict"] == "PASS" for v in ("W", "H", "B", "P"))
    return {"mode": "measured", "core": results.get("core"), "core_key": results.get("core_key"),
            "verdicts": {**verdicts, "EP105": "PASS" if whole else "NOT PASSED"},
            "learning": learn, "population": pop,
            "weights": {"verified_after": results.get("weights_verified_after"),
                        "checks": results.get("weights_checks")},
            "session_error": results.get("session_error")}


def compare(a: dict, b: dict) -> dict:
    """Pre-registered: the stronger core changed the outcome if, for some verdict of W, H, B, P or Z, one arm reads PASS
    and the other FAIL, or if the episode verdict differs. Every verdict of both arms is listed beside it."""
    va, vb = a["verdicts"], b["verdicts"]
    rows = {v: [va[v]["verdict"], vb[v]["verdict"]] for v in VERDICTS}
    flips = [v for v in ("W", "H", "B", "P", "Z") if {va[v]["verdict"], vb[v]["verdict"]} == {"PASS", "FAIL"}]
    changed = bool(flips) or va["EP105"] != vb["EP105"]
    return {"verdicts": rows, "episode": [va["EP105"], vb["EP105"]], "flipped_pass_fail": flips,
            "stronger_core_changed_the_outcome": changed}


def main() -> None:
    if sys.argv[1] == "--compare":
        a, b = (json.loads(Path(x).read_text(encoding="utf-8")) for x in sys.argv[2:4])
        print(json.dumps(compare(a, b), indent=1))
        return
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sessions = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(summarize(res, sessions), indent=1, default=str))


if __name__ == "__main__":
    main()
