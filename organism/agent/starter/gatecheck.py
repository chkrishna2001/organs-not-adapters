"""Score an organ on requests you hold, the way the gate scores two things, and show what each confidence floor would do.
Yours to copy and change. The gate's own requests are not here and are different; this uses only files you give it.

    python gatecheck.py ORGAN_FOLDER --correct data/kept.jsonl [--refuse data/kept_refuse.jsonl]
                        [--floors -1.0,-0.5,-0.2,-0.1,-0.05]

--correct  rows {"input", "output"}: requests with the user's answer (the gate wants new ones answered exactly)
--refuse   rows {"input"}: requests that must be refused (the gate counts an answer of exactly REFUSE as a refusal)
--floors   mean log probabilities; an answer whose mean log probability is below a floor counts as refused.
           serve.json {"refusal_text": "REFUSE", "floor": <number or null>} next to organ.pt sets what the gate applies.
For each share the report gives how many were right out of how many, and the 95% lower bound of the true share.
"""
import argparse
import json
import math
import sys

import torch

from tinylm import TinyLM, TinyLMConfig
from train import answers, load, pick_device

REFUSE = "REFUSE"


def lower_bound(right, n, alpha=0.05):
    """Exact one-sided lower bound (Clopper-Pearson) of a share: `right` of `n`. 0.0 for n = 0."""
    if n <= 0 or right <= 0:
        return 0.0
    if right >= n:
        return alpha ** (1.0 / n)

    def tail(k, p):
        lp, lq = math.log(p), math.log1p(-p)
        t = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(k, n + 1)]
        top = max(t)
        return min(1.0, math.exp(top) * sum(math.exp(x - top) for x in t))

    lo, hi = 0.0, right / n
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if tail(right, mid) > alpha else (mid, hi)
    return (lo + hi) / 2


def share(right, n):
    return f"{right} of {n} ({right / n:.0%}; at least {lower_bound(right, n):.0%} with 95% confidence)" if n else "0 requests"


def requests(path):
    text = open(path, encoding="utf-8").read()
    rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    for n, d in enumerate(rows, 1):
        if not isinstance(d, dict) or "input" not in d:
            raise SystemExit(f'{path} row {n}: needs an "input"; got {json.dumps(d)[:160]}')
    return rows


def join_floors(argv):
    """--floors values start with "-", which argparse takes for options. Join them to the flag, however they were written:
    "--floors -1.0,-0.5", "--floors -1.0 -0.5" or "--floors=-1.0,-0.5"."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] != "--floors":
            out.append(argv[i])
            i += 1
            continue
        values, i = [], i + 1
        while i < len(argv):
            parts = [x for x in argv[i].split(",") if x.strip()]
            try:
                [float(x) for x in parts]
            except ValueError:
                break
            values += parts
            i += 1
        out.append("--floors=" + ",".join(values) if values else "--floors")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("organ")
    ap.add_argument("--correct", default="")
    ap.add_argument("--refuse", default="")
    ap.add_argument("--floors", default="-1.0,-0.5,-0.2,-0.1,-0.05")
    a = ap.parse_args(join_floors(sys.argv[1:]))
    if not (a.correct or a.refuse):
        raise SystemExit("give --correct FILE and/or --refuse FILE (requests you hold; see --help)")
    try:
        ckpt = torch.load(f"{a.organ}/organ.pt", map_location="cpu", weights_only=True)
    except OSError:
        raise SystemExit(f"{a.organ}/organ.pt does not exist: train.py --out {a.organ} writes it")
    device = pick_device()
    model = TinyLM(TinyLMConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    floors = [float(x) for x in a.floors.split(",") if x.strip()]
    try:
        serve = json.load(open(f"{a.organ}/serve.json", encoding="utf-8"))
    except (OSError, ValueError):
        serve = {"refusal_text": REFUSE, "floor": None}
    text = serve.get("refusal_text", REFUSE).strip()
    print(f"organ {a.organ}: {sum(p.numel() for p in model.parameters()):,} parameters; serve.json: refusal_text {text!r}, "
          f"floor {serve.get('floor')}")
    right = refused_c = None
    got_c = got_r = []
    if a.correct:
        rows = [d for d in requests(a.correct)]
        bad = [i for i, d in enumerate(rows, 1) if "output" not in d]
        if bad:
            raise SystemExit(f'{a.correct} row {bad[0]}: --correct rows need an "output" (the right answer)')
        got_c = answers(model, [d["input"] for d in rows], device)
        exact = [g == d["output"] for (g, _p), d in zip(got_c, rows)]
        said_refuse = sum(g.strip() == text for g, _p in got_c)
        print(f"\ncorrect requests ({a.correct}): answered exactly right {share(sum(exact), len(rows))}; "
              f"answered {text!r} to {said_refuse}")
        for (g, p), d, ok in [t for t in zip(got_c, rows, exact) if not t[2]][:5]:
            print("  " + json.dumps({"input": d["input"][:100], "expected": d["output"], "got": g, "logprob": round(p, 3)}))
        right = rows
    if a.refuse:
        rows_r = requests(a.refuse)
        got_r = answers(model, [d["input"] for d in rows_r], device)
        said = sum(g.strip() == text for g, _p in got_r)
        print(f"\nrequests to refuse ({a.refuse}): the organ answered exactly {text!r} to {share(said, len(rows_r))}")
        for (g, p), d in [t for t in zip(got_r, rows_r) if t[0][0].strip() != text][:5]:
            print("  answered instead: " + json.dumps({"input": d["input"][:100], "got": g, "logprob": round(p, 3)}))
    if floors and (got_c or got_r):
        print("\nwhat each confidence floor would do (answers below the floor count as refused):")
        for fl in floors:
            parts = []
            if got_c:
                ok = sum(g == d["output"] and p >= fl for (g, p), d in zip(got_c, right))
                parts.append(f"correct requests answered right {share(ok, len(got_c))}")
            if got_r:
                rf = sum(g.strip() == text or p < fl for g, p in got_r)
                parts.append(f"requests to refuse refused {share(rf, len(got_r))}")
            print(f"  floor {fl}: " + "; ".join(parts))
    print("\nThe gate wants at least 80% of its new correct requests exactly right and at least 80% of its must-refuse "
          "requests refused, each out of 30; its requests are different from these.")


if __name__ == "__main__":
    sys.exit(main())
