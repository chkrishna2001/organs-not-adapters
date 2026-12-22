"""Evidence tools of the core guide (tools 1, 4, 5, 6, 7, 8, 9 of docs/research/core-data-research-record.md section 7).

Pure functions on plain data (no model, no GPU), so each can be tried offline. Every function returns lines of facts for
the core to read. None of them removes an example, picks a label, ranks the core's options or says what to do.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Optional

from organism.loop import cases as cs

CONFIDENCE = 0.05          # a 95% one-sided lower bound
TOP_SHOWN = 8
LABELS_SHOWN = 6


# ---------------------------------------------------------------------------------------------- statistics
def lower_bound(right: int, n: int, alpha: float = CONFIDENCE) -> float:
    """Exact (Clopper-Pearson) one-sided lower confidence bound of an accuracy: `right` of `n`. 0.0 for n = 0."""
    if n <= 0 or right <= 0:
        return 0.0
    if right >= n:
        return alpha ** (1.0 / n)
    lo, hi = 0.0, right / n
    for _ in range(60):             # P(X >= right | n, p) = alpha, solved for p by bisection
        mid = (lo + hi) / 2
        if _tail(right, n, mid) > alpha:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def _tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), in log space."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(k, n + 1)]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


# ---------------------------------------------------------------------------------------------- tool 1: the gate scale
def gate_scale_line(have: dict, needs: dict) -> str:
    """What the registration test needs of each kind, and what the user has supplied (both dicts of kind -> count).
    `needs` comes from the harness's settings and is printed as they are."""
    parts = []
    for kind, need in needs.items():
        got = have.get(kind, 0)
        parts.append(f"{kind}: {got} supplied, {need} used by the registration test" +
                     (f" ({need - got} short)" if got < need else ""))
    return "What the registration test uses, and what the user has supplied so far - " + "; ".join(parts)


# ---------------------------------------------------------------------------------------------- tool 6: kept-back table
def kept_back_table(methods: dict[str, dict[str, str]], answers: dict[str, str],
                    case_of: Optional[dict[str, list]] = None) -> tuple[list[str], dict[str, dict[int, tuple]]]:
    """Per labelling method: the kept-back answers it equals, with the 95% lower bound, in all and per case.
    `methods[name]` maps an input to the label that method gives it (inputs it did not label are skipped).
    Returns (lines, {method: {cell number: (right, n)}})."""
    lines, per_method = [], {}
    for name, labels in methods.items():
        rows = [(q, a) for q, a in answers.items() if q in labels]
        n, right = len(rows), sum(labels[q] == a for q, a in rows)
        lo = lower_bound(right, n)
        line = (f"labelling '{name}': equals the user's answer for {right} of {n} kept-back answers"
                f" (with 95% confidence the true share is at least {lo:.0%})" if n else
                f"labelling '{name}': none of the kept-back answers was labelled by it")
        by_case: dict[int, list] = {}
        if case_of:
            for q, a in rows:
                for c in case_of.get(q, []):
                    cell = by_case.setdefault(c, [0, 0])
                    cell[1] += 1
                    cell[0] += labels[q] == a
        per_method[name] = {c: (r, k) for c, (r, k) in by_case.items()}
        if by_case:
            line += "; per case: " + ", ".join(f"case {c}: {r} of {k}" for c, (r, k) in sorted(by_case.items()))
        unsorted = [q for q, _a in rows if not case_of.get(q)] if case_of else []
        if case_of and unsorted:
            line += f"; {len(unsorted)} of them fit no listed case or were not sorted"
        lines.append(line)
    if lines:
        lines.append("What this lets you conclude: all right out of n kept-back answers means the true share is at least "
                     f"about {CONFIDENCE ** (1 / 10):.0%} at n=10, {CONFIDENCE ** (1 / 30):.0%} at n=30 (a few misses "
                     "lower it); a case with one kept-back answer says little.")
    return lines, per_method


# ---------------------------------------------------------------------------------------------- tool 7: pool report
def pool_report(pool: list[tuple], case_of: Optional[dict[str, list]] = None, n_cells: int = 0) -> list[str]:
    """`pool` is [(input, label, provenance)] with provenance one of "user", "confirmed", "invented" (the user's own
    examples and answers, the user's confirmations of the core's items, the core's own inputs). Counts by label, by case,
    by provenance, duplicates and lengths. Nothing is removed."""
    if not pool:
        return ["pool: empty"]
    n = len(pool)
    inputs = [p[0] for p in pool]
    dup = n - len(set(inputs))
    labels = Counter(p[1] for p in pool)
    prov = Counter(p[2] for p in pool)
    lens = sorted(len(q) for q in inputs)
    lines = [f"pool: {n} examples; by source: " + ", ".join(f"{k} {v}" for k, v in sorted(prov.items())) +
             f"; exact duplicates of an input: {dup}",
             f"input length in characters: shortest {lens[0]}, median {lens[n // 2]}, longest {lens[-1]}"]
    top = labels.most_common(LABELS_SHOWN)
    lines.append(f"labels: {len(labels)} different; the most common are " +
                 ", ".join(f"{k!r} {v} ({v / n:.0%})" for k, v in top))
    if case_of is not None and n_cells:
        hits = Counter()
        for q in inputs:
            for c in case_of.get(q, []):
                hits[c] += 1
        sorted_n = sum(q in case_of for q in inputs)
        lines.append(f"cases: {sorted_n} of {n} inputs are sorted into cases; examples per case: " +
                     ", ".join(f"{c}: {hits.get(c, 0)}" for c in range(1, n_cells + 1)))
    return lines


# ---------------------------------------------------------------------------------------------- tool 4: distinguishing inputs
def disagreements(methods: dict[str, dict[str, str]], inputs: list[str], limit: int = TOP_SHOWN) -> tuple[list[str], list[str]]:
    """Inputs on which the labelling methods give different labels, with the labels. Returns (lines, the inputs)."""
    rows = []
    for q in inputs:
        got = {name: m[q] for name, m in methods.items() if q in m}
        if len(got) >= 2 and len(set(got.values())) > 1:
            rows.append((q, got))
    lines = [f"inputs on which the labelling methods differ: {len(rows)} of {len(inputs)}"]
    for q, got in rows[:limit]:
        lines.append(f"  {q[:100]!r}: " + "; ".join(f"{k}: {v!r}" for k, v in got.items()))
    if len(rows) > limit:
        lines.append(f"  ... and {len(rows) - limit} more")
    return lines, [q for q, _g in rows]


# ---------------------------------------------------------------------------------------------- tool 5: suspect labels
def suspects(folds: list[dict[str, str]], labels: dict[str, str], limit: int = TOP_SHOWN) -> list[str]:
    """`folds` are the predictions of trial trainings on inputs they were NOT trained on (one dict per training: input ->
    the organ's reply). An input whose label the trial organs disagree with in every training they predicted it in is listed.
    Nothing is removed or changed; the core may ask the user about the top items."""
    seen, wrong = Counter(), Counter()
    for fold in folds:
        for q, pred in fold.items():
            if q in labels:
                seen[q] += 1
                wrong[q] += pred != labels[q]
    scored = sorted(((wrong[q] / seen[q], seen[q], q) for q in seen if wrong[q]), key=lambda t: (-t[0], -t[1], t[2]))
    always = [t for t in scored if t[0] == 1.0]
    lines = [f"labels the trial organs disagree with when they had not trained on the input: {len(scored)} of {len(seen)} "
             f"inputs predicted ({len(always)} in every training that predicted them)"]
    for frac, k, q in scored[:limit]:
        lines.append(f"  {q[:100]!r}: label {labels[q]!r}; organs disagreed in {int(round(frac * k))} of {k} trainings")
    lines.append("An organ also misses inputs it has too little data for, so a long list can be a data volume, not wrong "
                 "labels; the user's answer is the test.")
    return lines


# ---------------------------------------------------------------------------------------------- tool 8: probe table
RECIPE_FIELDS = ("layers", "width", "heads", "recur", "lr", "epochs", "batch", "wd", "seed")


def probe_table(trials: list[dict]) -> list[str]:
    """The tried recipes of one label set side by side, each as the settings in which it differs from the first of them
    and its score on the examples held out of training. Nothing is ranked."""
    ok = [t for t in trials if t.get("fits") and not t.get("error") and t.get("right") is not None]
    if len(ok) < 2:
        return []
    base = ok[0]["recipe"]
    lines = ["tried recipes side by side (what differs from recipe %d; score on examples held out of training):" % ok[0]["number"]]
    for t in ok:
        r = t["recipe"]
        diff = [f"{f}={getattr(r, f)}" for f in RECIPE_FIELDS if getattr(r, f, None) != getattr(base, f, None)]
        user = f", the user's own answers {t['user_right']} of {t['n_user']}" if t.get("n_user") else ""
        lines.append(f"  recipe {t['number']}: {', '.join(diff) or 'the same as recipe %d' % ok[0]['number']}; "
                     f"{t['right']} of {t['n_scored']} exact{user}")
    return lines


# ---------------------------------------------------------------------------------------------- tool 9: learnability dossier
def dossier(method_lines: list[str], probe_lines: list[str], curve_lines: list[str], extra: Optional[list[str]] = None) -> str:
    """Everything tried, for a refusal reply: the labelling methods and their kept-back scores, the tried recipes, the
    score against data volume. The core writes the refusal; this is only what it may quote."""
    parts = [("Labelling methods tried and their kept-back scores", method_lines),
             ("Recipes tried", probe_lines), ("Score against data volume", curve_lines)]
    if extra:
        parts.append(("Other", extra))
    out = ["What has been tried (for a refusal, say what you tried, what the scores were, and what the user could supply):"]
    for title, lines in parts:
        out.append(f"{title}:" + ("" if lines else " nothing yet"))
        out += [f"  {x}" for x in lines]
    return "\n".join(out)


def singletons_line(case_list: cs.CaseList) -> str:
    return case_list.singleton_lines()[-1]


def call_each(fn: Callable[[str], str], inputs: list[str]) -> dict[str, str]:
    """A labelling given as a function, run on inputs; an input it cannot label is left out."""
    out = {}
    for q in inputs:
        try:
            out[q] = fn(q)
        except Exception:  # noqa: BLE001 -- the function does not parse this input
            pass
    return out
