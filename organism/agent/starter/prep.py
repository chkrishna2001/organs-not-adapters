"""Build a training file from the files you have, saying exactly what went in. Yours to copy and change.

    python prep.py --answered FILE [FILE ...] [--refuse FILE ...] [--labelled FILE ...]
                   [--keep-back N] [--keep-back-refuse M] [--seed 0] [--out data/train.jsonl]

--answered   rows {"input", "output"} with the USER's answers (data/task_examples.jsonl, data/user_examples_*.jsonl, ...)
--refuse     rows {"input"} of requests that must be refused; each is written with the answer REFUSE
--labelled   rows {"input", "output"} whose output is yours or a script's (label.py output), not the user's
--keep-back  N of the user's answered rows (and M of the refuse rows) are set aside in data/kept.jsonl and
             data/kept_refuse.jsonl, left out of the training file, so you can score an organ on them (gatecheck.py)

Nothing is dropped or changed. The report lists what was found: rows by source, the answers present, exact duplicates, inputs
given two different answers (with file and line), and kept-back inputs that also stand in the training file.
"""
import argparse
import json
import random
import sys
from collections import Counter

REFUSE = "REFUSE"


def read(path, role):
    """[(input, output or None, "file:line")]. Errors name the file, the line and what was found there."""
    rows = []
    try:
        text = open(path, encoding="utf-8").read()
    except OSError as exc:
        raise SystemExit(f"{path}: cannot be read ({exc.strerror}). Files in data/: run `ls data`.")
    if text.lstrip().startswith("["):
        try:
            items = list(enumerate(json.loads(text), 1))
        except ValueError as exc:
            raise SystemExit(f"{path}: starts with [ but is not one JSON array: {exc}")
    else:
        items = []
        for n, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                items.append((n, json.loads(line)))
            except ValueError as exc:
                raise SystemExit(f"{path} line {n}: not JSON ({exc}). The line is: {line[:160]!r}")
    for n, d in items:
        where = f"{path}:{n}"
        if not isinstance(d, dict) or not isinstance(d.get("input"), str):
            raise SystemExit(f'{where}: every row needs an "input" text; got {json.dumps(d)[:160]}')
        if role == "refuse":
            rows.append((d["input"], None, where))
            continue
        if not isinstance(d.get("output"), str):
            hint = (' This file holds requests without answers: give it under --refuse if they must be refused, or '
                    'run them through label.py first.' if "output" not in d else "")
            raise SystemExit(f'{where}: under --{role} every row needs an "output" text; got {json.dumps(d)[:160]}.{hint}')
        rows.append((d["input"], d["output"], where))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answered", nargs="+", action="append", default=[])  # repeated flags add up
    ap.add_argument("--refuse", nargs="+", action="append", default=[])  # repeated flags add up
    ap.add_argument("--labelled", nargs="+", action="append", default=[])  # repeated flags add up
    ap.add_argument("--keep-back", type=int, default=0)
    ap.add_argument("--keep-back-refuse", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/train.jsonl")
    ap.add_argument("--kept", default="data/kept.jsonl")
    ap.add_argument("--kept-refuse", default="data/kept_refuse.jsonl")
    a = ap.parse_args()
    for role in ("answered", "refuse", "labelled"):      # --answered A --answered B reads both files, not only the last
        setattr(a, role, [path for group in getattr(a, role) for path in group])
    if not (a.answered or a.refuse or a.labelled):
        raise SystemExit("nothing to build from: give at least one of --answered, --refuse, --labelled (see --help)")
    pools = {"answered": [], "refuse": [], "labelled": []}
    for role in pools:
        for path in getattr(a, role):
            got = read(path, role)
            print(f"{path}: {len(got)} rows read as {role}")
            pools[role] += got
    rng = random.Random(a.seed)
    kept = {"answered": [], "refuse": []}
    for role, n in (("answered", a.keep_back), ("refuse", a.keep_back_refuse)):
        if n > len(pools[role]):
            raise SystemExit(f"--keep-back asked for {n} {role} rows but only {len(pools[role])} were read")
        if n:
            order = list(range(len(pools[role])))
            rng.shuffle(order)
            away = set(order[:n])
            kept[role] = [r for i, r in enumerate(pools[role]) if i in away]
            pools[role] = [r for i, r in enumerate(pools[role]) if i not in away]
    train = ([(q, x, "answered", w) for q, x, w in pools["answered"]] + [(q, x, "labelled", w) for q, x, w in pools["labelled"]]
             + [(q, REFUSE, "refuse", w) for q, _x, w in pools["refuse"]])
    if not train:
        raise SystemExit("the training file would be empty")
    rng.shuffle(train)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"input": q, "output": x}) + "\n" for q, x, _s, _w in train)
    if kept["answered"]:
        with open(a.kept, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps({"input": q, "output": x}) + "\n" for q, x, _w in kept["answered"])
    if kept["refuse"]:
        with open(a.kept_refuse, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps({"input": q}) + "\n" for q, _x, _w in kept["refuse"])

    by_source = Counter(s for _q, _x, s, _w in train)
    print(f"\nwrote {a.out}: {len(train)} rows (" + ", ".join(f"{k} {v}" for k, v in sorted(by_source.items())) + ")")
    if kept["answered"] or kept["refuse"]:
        print(f"kept back (not in {a.out}): {len(kept['answered'])} answered rows -> {a.kept}, "
              f"{len(kept['refuse'])} refuse rows -> {a.kept_refuse}")
    answers = Counter(x for _q, x, _s, _w in train)
    top = ", ".join(f"{k!r} {v} ({v / len(train):.0%})" for k, v in answers.most_common(8))
    print(f"answers: {len(answers)} different; the most common are {top}")
    lens = sorted(len(q) for q, _x, _s, _w in train)
    print(f"input length in characters: shortest {lens[0]}, median {lens[len(lens) // 2]}, longest {lens[-1]}")
    seen, dup, conflicts = {}, 0, []
    for q, x, s, w in train:
        if q in seen:
            if seen[q][0] == x:
                dup += 1
            else:
                conflicts.append((q, seen[q], (x, w)))
        else:
            seen[q] = (x, w)
    print(f"exact duplicates of an input with the same answer: {dup}")
    print(f"inputs given two different answers: {len(conflicts)}")
    for q, (x1, w1), (x2, w2) in conflicts[:5]:
        print(f"  {q[:90]!r}: {x1!r} ({w1}) and {x2!r} ({w2})")
    if len(conflicts) > 5:
        print(f"  ... and {len(conflicts) - 5} more")
    leaked = [q for q, _x, _w in kept["answered"] + kept["refuse"] if q in seen]
    if kept["answered"] or kept["refuse"]:
        print(f"kept-back inputs that also stand in {a.out}: {len(leaked)}" + (f" (first: {leaked[0][:80]!r})" if leaked else ""))
    if not by_source.get("refuse"):
        print("no refuse rows are in the training file: an organ trained on it has no example of an answer REFUSE")


if __name__ == "__main__":
    sys.exit(main())
