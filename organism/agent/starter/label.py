"""Have the core (you, asked from a script) read each request and give the answer the user's examples show. Yours to copy and
change: this is one way to label requests; a program you write is another, and scoring both on answers kept back
(--check) is how you can tell them apart.

    python label.py --examples data/task_examples.jsonl --inputs data/task_inputs.jsonl --out data/labelled.jsonl
                    [--shots 24] [--k 1] [--check data/kept.jsonl] [--seed 0]

--examples  rows {"input", "output"} (the user's answers) used as worked examples in each question
--inputs    rows {"input"} to label; the result rows are {"input", "output", "agree": "<same answers>/<k>"}
--k         how many separate readings per request (with several, the most common answer is kept and `agree` says how many
            gave it); each reading uses a different set of worked examples
--check     rows {"input", "output"} of the user's answers kept out of --examples: they are labelled the same way and the
            report says how many your labels equal, with the 95% lower bound of the true share
Each request costs k questions to the core. Nothing is dropped: a request the core did not answer is written with output "".
"""
import argparse
import json
import math
import random
import sys
from collections import Counter

from corellm import ask_many


def rows_of(path):
    text = open(path, encoding="utf-8").read()
    rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    for n, d in enumerate(rows, 1):
        if not isinstance(d, dict) or not isinstance(d.get("input"), str):
            raise SystemExit(f'{path} row {n}: needs an "input" text; got {json.dumps(d)[:160]}')
    return rows


def lower_bound(right, n, alpha=0.05):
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


def prompt(shots, q):
    lines = ["Give the answer to the last request, in exactly the form the worked examples use. Reply with the answer only.", ""]
    for s in shots:
        lines += [f"Request: {s['input']}", f"Answer: {s['output']}", ""]
    lines += [f"Request: {q}", "Answer:"]
    return "\n".join(lines)


def clean(reply):
    out = (reply or "").strip().splitlines()
    out = out[0].strip() if out else ""
    return out[len("Answer:"):].strip() if out.startswith("Answer:") else out


def label(examples, inputs, k, shots_n, seed):
    prompts, owner = [], []
    for i, q in enumerate(inputs):
        for j in range(k):
            rng = random.Random(f"{seed}:{i}:{j}")
            prompts.append(prompt(rng.sample(examples, min(shots_n, len(examples))), q))
            owner.append(i)
    replies = ask_many(prompts, max_tokens=64, temperature=0.0 if k == 1 else 0.7)
    got = [[] for _ in inputs]
    for i, r in zip(owner, replies):
        got[i].append(clean(r))
    out = []
    for q, answers in zip(inputs, got):
        best, n = Counter(answers).most_common(1)[0]
        out.append({"input": q, "output": best, "agree": f"{n}/{k}"})
    return out, prompts[0] if prompts else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", required=True)
    ap.add_argument("--inputs", default="")
    ap.add_argument("--out", default="data/labelled.jsonl")
    ap.add_argument("--shots", type=int, default=24)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--check", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not (a.inputs or a.check):
        raise SystemExit("give --inputs FILE to label and/or --check FILE to score the labelling (see --help)")
    examples = rows_of(a.examples)
    bad = [i for i, d in enumerate(examples, 1) if not isinstance(d.get("output"), str)]
    if bad:
        raise SystemExit(f'{a.examples} row {bad[0]}: worked examples need an "output"')
    if a.inputs:
        inputs = [d["input"] for d in rows_of(a.inputs)]
        out, sample = label(examples, inputs, a.k, a.shots, a.seed)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in out)
        empty = sum(1 for r in out if not r["output"])
        print(f"labelled {len(out)} requests -> {a.out}; no answer for {empty}")
        print("answers given: " + ", ".join(f"{x!r} {n}" for x, n in Counter(r["output"] for r in out).most_common(8)))
        if a.k > 1:
            print("readings that agreed: " + ", ".join(f"{x} of {a.k}: {n}" for x, n in
                                                       sorted(Counter(int(r["agree"].split("/")[0]) for r in out).items())))
        print("the question asked for the first request:\n" + "\n".join("  | " + ln for ln in sample.splitlines()[-8:]))
    if a.check:
        kept = rows_of(a.check)
        miss = [i for i, d in enumerate(kept, 1) if not isinstance(d.get("output"), str)]
        if miss:
            raise SystemExit(f'{a.check} row {miss[0]}: --check rows need the user\'s "output"')
        got, _ = label(examples, [d["input"] for d in kept], a.k, a.shots, a.seed + 1)
        right = sum(g["output"] == d["output"] for g, d in zip(got, kept))
        print(f"\nyour labels equal the user's answer for {right} of {len(kept)} answers kept back "
              f"(at least {lower_bound(right, len(kept)):.0%} with 95% confidence)")
        for g, d in [t for t in zip(got, kept) if t[0]["output"] != t[1]["output"]][:5]:
            print("  " + json.dumps({"input": d["input"][:90], "user": d["output"], "yours": g["output"]}))


if __name__ == "__main__":
    sys.exit(main())
