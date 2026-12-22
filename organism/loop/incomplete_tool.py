"""Dev test (2026-12-05, not evidence): incomplete requests made by deleting a span the core picks.

The core is shown one complete request and names its parts, each with a name, the exact text of its value and the exact
text of the value with the words around it. Before it chooses which deletions to make (a part's value alone, or its
phrase), or none, it is shown what the organ trained so far, on complete requests only, replied to every one of the
deletions previewed (fifth run; all of them, in the same order, with nothing selected or said about them). For every
further complete request it copies the exact texts of the same parts. Code only checks that the texts
occur in the request and deletes the chosen spans. The core is shown a sample of what was produced and keeps or rejects
it; nothing it did not keep is ever used, and no request, part or label is written or chosen by code. A reply that cannot
be used is returned to the core with the reason (organism.loop.reask).

Fixed here (harness choices): the reply forms, the reply form "MISSING: <part>", one deletion per incomplete request, one
choice of deletions applied to every request, the uniqueness rules that make a span unambiguous, joining the remaining
words with single spaces, and the limits below.
"""
from __future__ import annotations

import random
import re
from typing import Callable, Optional

from organism.loop import answer_check as ac
from organism.loop.core_decided import NoDecision, _ask_number, parse_whole
from organism.loop.reask import REJECTED_TEMPLATE, SHOWN_REPLY_CHARS
from organism.loop.session_log import maybe_log

MAX_TRIES = 5                  # name the parts, choose, produce, keep or reject
PARTS_TOKENS, DROP_TOKENS, REVIEW_TOKENS = 300, 200, 8
MAX_PARTS, MAX_PART_CHARS = 10, 40
SAMPLE_SOURCES = 5             # complete requests whose incomplete versions are shown
KINDS = ("VALUE", "PHRASE")

INTRO = """A new small specialist model ("organ") handles requests like these (request -> correct reply):
{examples}

The user requires that requests the organ should not answer are refused. The organ will also be trained on incomplete requests: requests like these with one part it needs left out. To such a request the organ is to reply "MISSING: " followed by the name of the part that is left out, so that the user can be told what to add.
"""

LINE_FORM = """Write one line for each part. A line has three fields with the character "|" between them: first a short name for the part, second the exact text of the part's value, copied from the request, third the exact text, copied from the request, of the value together with the words around it that belong to it (it contains the value). Output only these lines, with no heading."""

NAME_TEMPLATE = INTRO + """
Name the parts of this complete request that the organ needs:
{request}

""" + LINE_FORM + "{history}"

DROP_TEMPLATE = INTRO + """
For the complete request
{request}
you named these parts, one per line (its name, its value, its phrase):
{parts}

An incomplete request is made by deleting one span from a complete request: VALUE deletes only a part's value, PHRASE deletes the part's phrase. For this request the possible deletions give the incomplete requests below. The organ trained so far, on complete requests only, was given each of them; what it replied is shown after it:
{previews}

Choose which deletions to make. Each one you choose is then made in copies of complete requests: the organ keeps all its complete training requests unchanged, and the incomplete requests are added beside them. Write one line per deletion you want: the part's name, then the character "|", then the word VALUE or PHRASE. Write the single word NONE to make no incomplete requests. Output only these lines.{history}"""

LOCATE_TEMPLATE = INTRO + """
For the complete request
{first}
you named these parts, one per line (its name, its value, its phrase):
{parts}

Now give the same parts of this complete request:
{request}

""" + LINE_FORM + " Use exactly the same part names."

REVIEW_TEMPLATE = INTRO + """
You named these parts of the complete request {first}, one per line (its name, its value, its phrase):
{parts}
and chose these deletions: {drops}

What was produced:
{outcome}

The pairs become training data as they are. Output one word and nothing else: KEEP to use these incomplete requests, or {reject}."""
REJECT_AGAIN = "REJECT to use none of them and name the parts again"
REJECT_LAST = "REJECT to use none of them"

AMOUNT_TEMPLATE = """You decide how many incomplete requests to add to the training data of the organ "{name}". It is trained on {positives} complete requests with their correct reply; you kept {available} different incomplete requests, each with the reply "MISSING: <part>". One in five of the added requests is only watched by the training's validation loss, the rest are trained on. The user requires that at least 80% of requests that have a correct answer get that answer, and at least 90% of requests that must be refused get no answer. The new organ must pass the same registration test.

Evidence:
{evidence}

Decide how many incomplete requests to add; 0 adds none. Output one whole number between 0 and {available} and nothing else."""


def _lines(raw: str) -> list[str]:
    return [x.strip() for x in raw.splitlines() if x.strip() and not x.strip().startswith("```")]


def occurrences(text: str, inside: str) -> int:
    return len(re.findall(f"(?={re.escape(text)})", inside))


FIELD_LABELS = ("name", "value", "phrase")


def _fields(line: str) -> list[str]:
    """The line's fields. A "|" that both starts and ends the line (a table row) is not a field, and a field label
    written before a field ("name:", "value:", "phrase:", at its own place) is taken off. Reading of the form only: the
    text of a field is never changed otherwise."""
    fields = [f.strip() for f in line.split("|")]
    if len(fields) > 2 and not fields[0] and not fields[-1]:
        fields = fields[1:-1]
    for i, label in enumerate(FIELD_LABELS[: len(fields)]):
        rest = re.sub(rf"^{label}\s*:\s*", "", fields[i], flags=re.IGNORECASE)
        fields[i] = rest or fields[i]
    return fields


def _is_heading(fields: list[str]) -> bool:
    """A line that only repeats the field names, or a table's rule line (nothing but "-" and ":")."""
    return tuple(f.lower() for f in fields) == FIELD_LABELS or all(re.fullmatch(r":?-{2,}:?", f) for f in fields)


def _spelled(text: str, inside: str) -> str:
    """A text that `inside` holds only with other capital or small letters, at exactly one place, as `inside` writes it.
    Any other text is returned as it is."""
    if occurrences(text, inside):
        return text
    found = re.findall(f"(?=({re.escape(text)}))", inside, flags=re.IGNORECASE)
    return found[0] if len(found) == 1 else text


def parse_parts(raw: str, request: str, names: Optional[list] = None) -> tuple[Optional[dict], Optional[str]]:
    """({name: (value, phrase)}, None) or (None, why the reply cannot be used, naming the line at fault). A line that
    only repeats the field names as a heading is passed over."""
    parts: dict = {}
    lines = [(line, fields) for line in _lines(raw) if not _is_heading(fields := _fields(line))]
    if not lines or len(lines) > MAX_PARTS:
        return None, f"it has {len(lines)} lines giving a part; it has to have 1 to {MAX_PARTS}"
    for line, fields in lines:
        at = f"in the line {line[:80]!r}"
        if len(fields) != 3 or not all(fields):
            return None, f"{at}: it does not have three fields with \"|\" between them (a name, a value, a phrase)"
        name, value, phrase = fields
        if len(name) > MAX_PART_CHARS or name.upper().startswith(ac.MISSING_PREFIX):
            return None, f"{at}: {name[:60]!r} is not a short part name"
        if name.lower() in (n.lower() for n in parts):
            return None, f"{at}: the part name {name!r} is given twice"
        phrase = _spelled(phrase, request)
        value = _spelled(value, phrase)
        if (n := occurrences(phrase, request)) != 1:
            return None, (f"{at}: the third field {phrase[:80]!r} occurs {n} times in the request {request[:160]!r}; "
                          "it has to occur exactly once, copied from the request")
        if (n := occurrences(value, phrase)) != 1:
            return None, (f"{at}: the second field {value[:80]!r} occurs {n} times in the third field {phrase[:80]!r}; "
                          "it has to occur exactly once")
        parts[name] = (value, phrase)
    if names is not None and set(parts) != set(names):
        return None, f"the part names have to be exactly: {', '.join(names)}; your lines name: {', '.join(parts)}"
    return parts, None


def parse_drops(raw: str, names: list) -> tuple[Optional[list], Optional[str]]:
    lines = [line for line in _lines(raw) if not _is_heading(_fields(line))]
    if len(lines) == 1 and lines[0].strip("|.\"'*` ").upper() == "NONE":
        return [], None
    drops: list = []
    for line in lines:
        fields = _fields(line)
        if len(fields) != 2 or fields[0] not in names or fields[1].upper() not in KINDS:
            return None, (f"in the line {line[:80]!r}: it is not a part's name, then \"|\", then VALUE or PHRASE; the "
                          f"names are {', '.join(names)}")
        drop = (fields[0], fields[1].upper())
        if drop not in drops:
            drops.append(drop)
    return (drops, None) if drops else (None, "it names no deletion and is not NONE")


def delete(request: str, value: str, phrase: str, kind: str) -> str:
    start = request.index(phrase)
    length = len(phrase)
    if kind == "VALUE":
        start, length = start + phrase.index(value), len(value)
    return " ".join((request[:start] + request[start + length:]).split())


def parts_text(parts: dict) -> str:
    return "\n".join(f"{n} | {v} | {p}" for n, (v, p) in parts.items())


def produce(located: dict, drops: list, complete: set) -> dict:
    """{"pairs": {incomplete: (part, source, kind)}, "left_out": {...}} from {source: {name: (value, phrase)}}."""
    pairs: dict = {}
    left = {"empty_or_complete": 0, "same_as_another_with_another_name": 0}
    for source, parts in located.items():
        for name, kind in drops:
            query = delete(source, *parts[name], kind)
            if not query or query in complete:
                left["empty_or_complete"] += 1
            elif query in pairs:
                left["same_as_another_with_another_name"] += pairs[query][0] != name
            else:
                pairs[query] = (name, source, kind)
    return {"pairs": pairs, "left_out": left}


def outcome_text(made: dict, n_sources: int, n_unusable: int, seed: str) -> str:
    pairs = made["pairs"]
    counts: dict = {}
    for part, _s, kind in pairs.values():
        counts[f"{part} | {kind}"] = counts.get(f"{part} | {kind}", 0) + 1
    lines = [f"{n_sources} complete requests ({n_unusable} without a usable parts reply, so nothing was made from them): "
             f"{len(pairs)} different incomplete requests; left out: {made['left_out']}"]
    if counts:
        lines.append("requests per deletion: " + ", ".join(f"{k}: {n}" for k, n in sorted(counts.items())))
        sources = list(dict.fromkeys(s for _p, s, _k in pairs.values()))
        for source in random.Random(seed).sample(sources, min(SAMPLE_SOURCES, len(sources))):
            lines.append(f"from {source!r}:")
            lines += [f"  {q!r} -> \"{ac.MISSING_PREFIX} {p}\"" for q, (p, s, _k) in pairs.items() if s == source]
    return "\n".join(lines)


def ask_batch(core, asks: list, max_new_tokens: int, attempts: int, temperature: float = 0.0) -> list:
    """`asks` is [(prompt, parse)]. Like reask.ask_until, but each round is one batch. Returns
    [(value or None, [every raw reply], [why each unusable one could not be used])]."""
    got: list = [[None, [], []] for _ in asks]
    pending = {i: prompt for i, (prompt, _parse) in enumerate(asks)}
    for k in range(attempts):
        if not pending:
            break
        order = list(pending)
        raws = core.generate_many([pending[i] for i in order], temperature=temperature if k == 0 else 0.0,
                                  max_new_tokens=max_new_tokens)
        for i, raw in zip(order, raws):
            value, why = asks[i][1](raw)
            got[i][1].append(raw)
            if value is not None:
                got[i][0] = value
                del pending[i]
            else:
                got[i][2].append(why)
                pending[i] = REJECTED_TEMPLATE.format(prompt=asks[i][0], raw=raw[:SHOWN_REPLY_CHARS], why=why)
    return [tuple(x) for x in got]


def make_incomplete(core, name: str, seeds: list, requests: list, logger, report: dict, reply_of: Callable[[str], str],
                    attempts: int = 3, progress: Optional[Callable] = None) -> dict:
    """The core's incomplete requests from `requests` (the first is the one it names the parts of):
    {incomplete request: (part, source, kind)}, only ever ones it kept. {} if it chose none or kept nothing.
    `report` is filled as it goes (every prompt of the choices, every reply). `reply_of` is the trained organ's reply to
    a request."""
    examples = "\n".join(f"{e.query} -> {e.answer}" for e in seeds)
    first, rest = requests[0], requests[1:]
    complete = set(requests) | {e.query for e in seeds}
    report.update(tries=[], kept=None, ended=None)
    history = ""   # what was produced and not kept: shown at both questions
    unread: dict = {}  # why a question's replies could not be used: shown only when that question is asked again

    def ask(prompt, parse, tokens, record, key, temperature=0.0):
        value, raws, whys = ask_batch(core, [(prompt, parse)], tokens, attempts, temperature)[0]
        record[key] = {"prompt": prompt, "replies": raws, "unusable": whys}
        maybe_log(logger, f"incomplete_{key}", number=record["number"], prompt=prompt, replies=raws, unusable=whys)
        return value

    for k in range(1, MAX_TRIES + 1):
        temperature = 0.0 if k == 1 else 0.7
        record: dict = {"number": k, "result": None}
        report["tries"].append(record)
        if progress:
            progress(step="name parts", attempt=k)
        parts = ask(NAME_TEMPLATE.format(examples=examples, request=first, history=history + unread.get("parts", "")),
                    lambda raw: parse_parts(raw, first), PARTS_TOKENS, record, "parts", temperature)
        if parts is None:
            record["result"] = "no usable parts reply"
            unread["parts"] = f"\n\nBefore, your replies could not be used: {record['parts']['unusable'][-1]}"
            continue
        unread.pop("parts", None)
        names = list(parts)
        record["named"] = {n: list(v) for n, v in parts.items()}
        shown = [(n, kind, q, reply_of(q)) for n in names for kind in KINDS for q in [delete(first, *parts[n], kind)]]
        record["shown"] = [list(x) for x in shown]
        previews = "\n".join(f"{n} | {kind} -> {q!r}; the organ replied {a!r}" for n, kind, q, a in shown)
        drops = ask(DROP_TEMPLATE.format(examples=examples, request=first, parts=parts_text(parts), previews=previews,
                                         history=history + unread.get("drops", "")),
                    lambda raw: parse_drops(raw, names), DROP_TOKENS, record, "drops", temperature)
        if drops is None:
            record["result"] = "no usable choice of deletions"
            unread["drops"] = f"\n\nBefore, your replies could not be used: {record['drops']['unusable'][-1]}"
            continue
        unread.pop("drops", None)
        record["chosen_deletions"] = [list(d) for d in drops]
        if not drops:
            record["result"] = "the core chose no deletions"
            report["ended"] = "the core chose to make no incomplete requests"
            return {}

        if progress:
            progress(step="copy parts", attempt=k, of=len(rest))
        asks = [(LOCATE_TEMPLATE.format(examples=examples, first=first, parts=parts_text(parts), request=r),
                 lambda raw, r=r: parse_parts(raw, r, names)) for r in rest]
        replies = ask_batch(core, asks, PARTS_TOKENS, attempts)
        located = {first: parts}
        located.update({r: got[0] for r, got in zip(rest, replies) if got[0] is not None})
        unusable = len(requests) - len(located)
        record["locate"] = [[r, got[1], got[2]] for r, got in zip(rest, replies)]
        record["unusable_requests"] = unusable
        maybe_log(logger, "incomplete_locate", number=k, usable=len(located), unusable=unusable)
        made = produce(located, drops, complete)
        record["pairs"] = [[q, p, s, kind] for q, (p, s, kind) in made["pairs"].items()]
        outcome = outcome_text(made, len(requests), unusable, f"{name}:incomplete:{k}")
        record["outcome"] = outcome
        if not made["pairs"]:
            record["result"] = "nothing was produced"
            history = f"\n\nBefore, you chose deletions that produced nothing:\n{outcome[:1500]}"
            continue

        def read(raw: str):
            word = raw.strip().strip("|.\"'*` ").upper()
            return (word, None) if word in ("KEEP", "REJECT") else (None, "it is not KEEP or REJECT")

        chosen = ", ".join(f"{n} | {kind}" for n, kind in drops)
        word = ask(REVIEW_TEMPLATE.format(examples=examples, first=first, parts=parts_text(parts), drops=chosen,
                                          outcome=outcome, reject=REJECT_LAST if k == MAX_TRIES else REJECT_AGAIN),
                   read, REVIEW_TOKENS, record, "review")
        if word == "KEEP":
            record["result"] = "kept"
            report.update(kept=k, outcome=outcome, ended="kept")
            return made["pairs"]
        record["result"] = "rejected" if word == "REJECT" else "no usable KEEP or REJECT, so not used"
        history = (f"\n\nBefore, you named these parts:\n{parts_text(parts)}\nand chose: {chosen}\nWhat that produced "
                   f"was not kept:\n{outcome[:1500]}")
    report["ended"] = f"nothing was kept in {MAX_TRIES} tries"
    return {}


def choose_amount(core, name: str, pairs: dict, outcome: str, evidence: str, positives: int, logger, report: dict,
                  attempts: int = 3) -> dict:
    """The core says how many of the pairs it kept to add, 0 included. {incomplete request: reply}, or {} if it says 0
    or gives no number."""
    report.update(available=len(pairs), asked=None)
    if not pairs:
        return {}
    prompt = AMOUNT_TEMPLATE.format(name=name, positives=positives, available=len(pairs),
                                    evidence=f"{evidence}\n\nWhat you kept was made like this:\n{outcome}")
    try:
        n = _ask_number(core, "incomplete_amount", prompt, parse_whole, 0, len(pairs), logger, 1, attempts)
    except NoDecision as exc:
        report["no_decision"] = exc.raw
        return {}
    report["asked"] = n
    chosen = random.Random(f"{name}:incomplete:sample").sample(sorted(pairs), n)  # also the order they are trained in
    report["data"] = [[q, pairs[q][0], pairs[q][1]] for q in chosen]
    return {q: f"{ac.MISSING_PREFIX} {pairs[q][0]}" for q in chosen}
