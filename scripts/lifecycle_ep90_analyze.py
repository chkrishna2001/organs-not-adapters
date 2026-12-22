"""Episode 90 analysis (pre-registered in ep90_value_copy_diagnostic_prereg_DRAFT.md): applies Q1-Q4 to the evidence
written by scripts/lifecycle_ep90_valuediag_run.py. Task-aware on purpose (parses `key=value`); an instrument that
never feeds back into the loop. Pure functions of the evidence; run once on the pulled results.json:

    python scripts/lifecycle_ep90_analyze.py kaggle-results-ep90-valuediag/hf/evidence/results.json

Thresholds are fixed in the pre-registration; every underlying number is reported so others can be applied.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

CONFIG_KEYS = ("zog", "flim", "quib")
WELL_FORMED = re.compile(r"<zog=([^;<>=\s]+);flim=([^;<>=\s]+);quib=([^;<>=\s]+)>")
KV = re.compile(r"(\w+)=(\w+)")
DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")

# pre-registered thresholds
Q1_VALUE_COPY, Q1_ASSIGNMENT, Q1_FORMAT = 0.60, 0.60, 0.50
Q2_TTR_FRACTION, Q2_LEN_TVD, Q2_CHAR_TVD, Q2_MIN_LETTERS = 0.5, 0.20, 0.10, 20
Q3_GAP, Q3_R_MIN, Q3_R_FAIL = 0.40, 0.60, 0.30
Q3_SUPPORTED_AT_LEAST, Q3_NOT_SUPPORTED_AT_MOST = 3, 1


def parse_config_query(query: str) -> dict:
    """{key: value} from the key=value pairs of a config_format query ({} unless all three keys are present)."""
    d = dict(KV.findall(query))
    return d if all(k in d for k in CONFIG_KEYS) else {}


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _kind(got: str, gold: str) -> str:
    if gold.startswith(got) and got != gold:
        return "truncated"
    if got.startswith(gold) and got != gold:
        return "extended"
    return "substituted" if len(got) == len(gold) else "length_change"


def classify_answer(query: str, gold: str, got: str) -> dict:
    """Q1 classes, checked in order: correct | format | assignment | value_copy (with per-value sub-labels)."""
    if got == gold:
        return {"class": "correct"}
    m = WELL_FORMED.fullmatch(got or "")
    if not m:
        return {"class": "format"}
    given = parse_config_query(query)
    gold_m = WELL_FORMED.fullmatch(gold)
    out = dict(zip(CONFIG_KEYS, m.groups()))
    inputs = set(given.values())
    corrupted = [k for k in CONFIG_KEYS if out[k] not in inputs]
    if not corrupted:
        return {"class": "assignment"}
    gold_vals = dict(zip(CONFIG_KEYS, gold_m.groups())) if gold_m else given
    return {"class": "value_copy",
            "corrupted": [{"key": k, "got": out[k], "gold": gold_vals[k], "kind": _kind(out[k], gold_vals[k]),
                           "edit": min(edit_distance(out[k], gold_vals[k]), 2)} for k in corrupted]}


def q1_reading(counts: Counter) -> str:
    wrong = counts["format"] + counts["assignment"] + counts["value_copy"]
    if wrong == 0:
        return "no wrong answers"
    if counts["value_copy"] / wrong >= Q1_VALUE_COPY:
        return "value-copy dominant"
    if counts["assignment"] / wrong >= Q1_ASSIGNMENT:
        return "assignment dominant"
    if counts["format"] / wrong >= Q1_FORMAT:
        return "format dominant"
    return "mixed"


def _tvd(p: Counter, q: Counter) -> float:
    sp, sq = sum(p.values()) or 1, sum(q.values()) or 1
    return 0.5 * sum(abs(p[k] / sp - q[k] / sq) for k in set(p) | set(q))


def _len_bucket(v: str) -> int:
    return min(len(v), 6)


def variety_report(values: list[str], reference: list[str]) -> dict:
    """Q2 numbers for a list of pool values against generator reference values. The reference TTR is computed on the
    first len(values) reference values so the two type-token ratios use the same sample size."""
    n = len(values)
    ref_matched = reference[:n]
    ttr = len(set(values)) / n if n else None
    ref_ttr = len(set(ref_matched)) / len(ref_matched) if ref_matched else None
    lens = Counter(_len_bucket(v) for v in values)
    ref_lens = Counter(_len_bucket(v) for v in reference)
    chars = Counter(c for v in values for c in v)
    ref_chars = Counter(c for v in reference for c in v)
    letters = len({c for c in chars if "a" <= c <= "z"})
    len_tvd, char_tvd = round(_tvd(lens, ref_lens), 4), round(_tvd(chars, ref_chars), 4)
    narrower = bool(n and (ttr < Q2_TTR_FRACTION * ref_ttr or len_tvd > Q2_LEN_TVD or char_tvd > Q2_CHAR_TVD
                           or letters < Q2_MIN_LETTERS))
    return {"n_values": n, "ttr": None if ttr is None else round(ttr, 4),
            "ref_ttr_matched": None if ref_ttr is None else round(ref_ttr, 4),
            "length_share": {k: round(v / n, 4) for k, v in sorted(lens.items())} if n else {},
            "ref_length_share": {k: round(v / len(reference), 4) for k, v in sorted(ref_lens.items())},
            "length_tvd": len_tvd, "char_tvd": char_tvd, "distinct_letters": letters, "narrower": narrower}


def reference_values(n_queries: int = 5000) -> list[str]:
    """Values of `n_queries` generator queries (instrument): generate_config_format_pairs(n, Random('ep90:ref'))."""
    from organism.eval.skills import generate_config_format_pairs
    out: list[str] = []
    for q, _ in generate_config_format_pairs(n_queries, random.Random("ep90:ref")):
        out.extend(parse_config_query(q).values())
    return out


def pool_queries(stage: dict) -> list[str]:
    seen: dict[str, None] = {}
    for call in stage.get("pool", []):
        for q, _a in call["examples"]:
            seen.setdefault(q, None)
    return list(seen)


def _wrong(items: list) -> list:
    return [x for x in items if x[2] != x[1]]


def _acc(items: list) -> float | None:
    return sum(1 for x in items if x[2] == x[1]) / len(items) if items else None


def best_round(rounds: list[dict]) -> dict | None:
    """Highest original-gate val accuracy; ties go to the earliest round."""
    best = None
    for r in rounds:
        if best is None or r["base_val_accuracy"] > best["base_val_accuracy"]:
            best = r
    return best


def q3_stage(stage: dict) -> dict:
    r = best_round(stage.get("rounds", []))
    if r is None or not r.get("R100"):
        return {"valid": False, "reason": "no rounds or no R100"}
    o = _acc(r["O20"] + r["O100"])
    rr = _acc(r["R100"])
    reading = ("supported" if rr - o >= Q3_GAP and rr >= Q3_R_MIN else
               "not vocabulary-bound" if rr < Q3_R_FAIL else "neither")
    return {"valid": True, "round": r["round"], "R": round(rr, 4), "O": round(o, 4), "V": _acc(r["V"]),
            "n_R": len(r["R100"]), "n_O": len(r["O20"]) + len(r["O100"]), "reading": reading}


def analyze_config_stage(stage: dict, reference: list[str]) -> dict:
    classes: Counter = Counter()
    kinds: Counter = Counter()
    edits: Counter = Counter()
    for r in stage.get("rounds", []):
        for k in ("O20", "O100"):
            for q, gold, got in _wrong(r[k]):
                c = classify_answer(q, gold, got)
                classes[c["class"]] += 1
                for cv in c.get("corrupted", []):
                    kinds[cv["kind"]] += 1
                    edits[cv["edit"]] += 1
    qs = pool_queries(stage)
    pool_vals = [v for q in qs for v in parse_config_query(q).values()]
    seed_vals = set(stage.get("seed_values", []))
    var = variety_report(pool_vals, reference)
    var["share_equal_seed_value"] = round(sum(1 for v in pool_vals if v in seed_vals) / len(pool_vals), 4) if pool_vals else None
    # oracle value coverage: share of the O20 values (first round) that occur in the pool's value set
    o20 = stage["rounds"][0]["O20"] if stage.get("rounds") else []
    o_vals = [v for q, _g, _a in o20 for v in parse_config_query(q).values()]
    pool_set = set(pool_vals)
    var["oracle_value_coverage"] = round(sum(1 for v in o_vals if v in pool_set) / len(o_vals), 4) if o_vals else None
    return {"q1_counts": dict(classes), "q1_reading": q1_reading(classes), "q1_value_kinds": dict(kinds),
            "q1_value_edit": {str(k): v for k, v in edits.items()}, "q2": var, "q3": q3_stage(stage),
            "accuracy_by_round": [{"round": r["round"], "V": _acc(r["V"]), "O20": _acc(r["O20"]), "O100": _acc(r["O100"]),
                                   "R100": _acc(r["R100"]) if r.get("R100") else None,
                                   "base_val_accuracy": r["base_val_accuracy"], "oracle_accuracy": r["oracle_accuracy"]}
                                  for r in stage.get("rounds", [])]}


def analyze_date_stage(stage: dict) -> dict:
    qs = pool_queries(stage)
    parts = [DATE.search(q) for q in qs]
    parts = [m.groups() for m in parts if m]
    rounds = stage.get("rounds", [])
    last = rounds[-1] if rounds else None
    return {"accuracy_by_round": [{"round": r["round"], "V": _acc(r["V"]), "O20": _acc(r["O20"]), "O100": _acc(r["O100"])}
                                  for r in rounds],
            "first_wrong_on_fresh": [x for r in rounds[-1:] for x in (_wrong(r["O20"]) + _wrong(r["O100"]))[:10]] if last else [],
            "pool": {"n_queries": len(qs), "distinct_years": len({p[0] for p in parts}),
                     "distinct_months": len({p[1] for p in parts}), "distinct_days": len({p[2] for p in parts})}}


def q3_overall(stage_readings: list[dict]) -> dict:
    valid = [s for s in stage_readings if s["valid"]]
    n_support = sum(1 for s in valid if s["reading"] == "supported")
    verdict = ("supported" if n_support >= Q3_SUPPORTED_AT_LEAST else
               "not supported" if n_support <= Q3_NOT_SUPPORTED_AT_MOST else "inconclusive")
    return {"verdict": verdict, "stages_supporting": n_support, "stages_valid": len(valid), "stages_total": len(stage_readings),
            "stages_not_vocabulary_bound": sum(1 for s in valid if s["reading"] == "not vocabulary-bound")}


def analyze(results: dict) -> dict:
    reference = reference_values()
    out: dict = {"config": {}, "date": {}}
    stages_cfg, readings = [], []
    for rep in results["replicates"]:
        if rep.get("status") != "done":
            continue
        for skill, stage in rep["stages"].items():
            if stage["acq"].get("status") == "timeout" or stage["acq"].get("status") == "error":
                if skill == "config_format":
                    readings.append({"valid": False, "reason": f"stage {stage['acq'].get('status')}"})
                continue
            if skill == "config_format":
                a = analyze_config_stage(stage, reference)
                out["config"][str(rep["rep"])] = a
                stages_cfg.append(a)
                readings.append(a["q3"])
            else:
                out["date"][str(rep["rep"])] = analyze_date_stage(stage)
    pooled: Counter = Counter()
    for a in stages_cfg:
        pooled.update(a["q1_counts"])
    out["q1_pooled"] = {"counts": dict(pooled), "reading": q1_reading(pooled)}
    out["q2_narrower_stages"] = {"narrower": sum(1 for a in stages_cfg if a["q2"]["narrower"]), "of": len(stages_cfg)}
    out["q3"] = q3_overall(readings)
    return out


def main() -> None:
    results = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    print(json.dumps(analyze(results), indent=1))


if __name__ == "__main__":
    main()
