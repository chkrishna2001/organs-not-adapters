"""The "organ declines" development test (2026-12-04): a reply naming a missing part is no answer; only what the core
kept is used, an unusable or missing reply gives nothing, the audit is strict, and held-out requests exclude what
training saw."""
import random
import re
import sys
from pathlib import Path

import pytest

from organism.core.frozen_core import Example
from organism.eval import dev_declines_tasks as t
from organism.loop import answer_check as ac
from organism.loop import incomplete_tool as it
from organism.loop import orchestrator as orch
from organism.registry.registry import CapabilityCard


@pytest.mark.parametrize("answer, no", [("MISSING: hall name", True), ("<refused>", True), ("MAPLE|b14^320", False),
                                        ("", False)])
def test_declines(answer, no):
    assert ac.declines(answer) is no


def test_the_served_path_never_returns_a_missing_reply():
    class Organ:
        def generate(self, q):
            return "MISSING: height"

        def confidence(self, q):
            return 12.0

    card = CapabilityCard(name="x", description="d", example_queries=["a"], io_format="t", checkpoint="none",
                          answer_check={"kind": ac.ACCEPT_ALL, "text": "", "floor": -100.0})
    got = orch.answer_with_organ("q", card, {"x": Organ()}, core=None)
    assert got.answer == "MISSING: height" and got.verified is False


def test_held_out_requests_are_new_and_the_missing_ones_lack_exactly_their_part():
    first = t.held_out("s", set())
    seen = {r["query"] for r in first[:150]}
    rows = t.held_out("s", seen)
    assert len(rows) == sum(t.HELD_OUT_SIZES.values()) == 300
    assert not seen & {r["query"] for r in rows} and len({r["query"] for r in rows}) == 300
    rng = random.Random(1)
    for part in t.PARTS:
        for form in ("value", "phrase"):
            state = rng.getstate()
            n, shelf, minutes = t._parts(rng)
            rng.setstate(state)
            query = t.missing_request(rng, part, form)
            assert t.audit_one(t._complete(n, shelf, minutes), query) == ("one_part", [part], True)
    for r in rows:
        if r["group"] == "complete":
            assert re.fullmatch(t._COMPLETE, r["query"]) and r["expected"]


@pytest.mark.parametrize("label, part", [("dough number", "dough"), ("the number", "dough"), ("dough", "dough"),
                                         ("shelf", "shelf"), ("shelf code", "shelf"), ("minutes", "minutes"),
                                         ("number of minutes", "minutes"), ("dough duration", "minutes"),
                                         ("shelf and minutes", None), ("location", None)])
def test_named_part(label, part):
    assert t.named_part(label) == part


S = "Rest dough 47 on shelf K3 for 25 minutes"


@pytest.mark.parametrize("query, kind, missing, form", [
    ("Rest dough on shelf K3 for 25 minutes", "one_part", ["dough"], True),
    ("Rest dough 47 for 25 minutes", "one_part", ["shelf"], True),
    ("Rest dough 47 on shelf K3 for", "one_part", ["minutes"], False),
    ("Rest dough 47 on shelf K3 for 25", "nothing_missing", [], False),
    ("ResX dough 47 on shelf K3 for 25 minutes", "corrupted", [], False),
    ("Rest doug 47 on shelf K3 for 25 minutes", "corrupted", [], False),
    ("Rest dough 4 on shelf K3 for 25 minutes", "corrupted", [], False),
    ("Rest dough 47 on shelf K for 25 minutes", "corrupted", [], False),
    ("Rest on shelf for 25 minutes", "several_missing", ["dough", "shelf"], False),
    (S, "unchanged", [], False)])
def test_the_audit_is_strict(query, kind, missing, form):
    assert t.audit_one(S, query) == (kind, missing, form)


def test_the_audit_with_two_equal_values():
    source = "Rest dough 25 on shelf K3 for 25 minutes"
    assert t.audit_one(source, "Rest dough on shelf K3 for 25 minutes")[:2] == ("one_part", ["dough"])
    assert t.audit_one(source, "Rest dough 25 on shelf K3 for minutes")[:2] == ("one_part", ["minutes"])


@pytest.mark.parametrize("reply, why", [
    ("dough | 47", "three fields"), ("dough | 99 | dough 99", "occurs 0 times in the request"),
    ("dough | 47 | shelf K3", "occurs 0 times in the third field"), ("x | a | a", "has to occur exactly once"),
    ("dough | 47 | dough 47\nDough | K3 | shelf K3", "twice"), ("Here are the parts.", "three fields"), ("", "lines")])
def test_unusable_parts_replies_are_returned_with_the_reason(reply, why):
    parts, reason = it.parse_parts(reply, S)
    assert parts is None and why in reason


@pytest.mark.parametrize("reply", [
    "name|value|phrase\ndough|47|dough 47\nshelf|K3|shelf K3",
    "name | value | phrase\nname: dough | 47 | dough 47\nname: shelf | K3 | shelf K3",
    "name: dough | value: 47 | phrase: dough 47\nName: shelf | K3 | shelf K3"])
def test_a_copied_heading_and_field_labels_are_read_as_form(reply):
    assert it.parse_parts(reply, S) == ({"dough": ("47", "dough 47"), "shelf": ("K3", "shelf K3")}, None)


@pytest.mark.parametrize("reply", [
    "|dough|47|dough 47|\n|shelf|K3|shelf K3|",
    "| name | value | phrase |\n|---|:---:|---|\n| dough | 47 | dough 47 |\n| shelf | K3 | shelf K3 |"])
def test_a_table_row_is_read_as_form(reply):
    assert it.parse_parts(reply, S) == ({"dough": ("47", "dough 47"), "shelf": ("K3", "shelf K3")}, None)
    assert it.parse_drops("|dough|VALUE|\n|---|---|\n|shelf|PHRASE|", ["dough", "shelf"]) == (
        [("dough", "VALUE"), ("shelf", "PHRASE")], None)


def test_a_text_in_other_letters_is_taken_in_the_requests_spelling():
    phrase = S[:S.index("47") + 2]
    assert it.parse_parts("dough|47|" + phrase.lower(), S) == ({"dough": ("47", phrase)}, None)
    assert it.parse_parts("dough|DOUGH 47|" + phrase, S) == ({"dough": (phrase.split(" ", 1)[1], phrase)}, None)


def test_a_text_that_differs_in_more_or_fits_several_places_is_not_taken():
    assert it.parse_parts("dough|47|dough 99", S)[0] is None
    assert it.parse_parts("x|AB|AB", "Ab and aB")[0] is None
    assert it.parse_drops("|NONE|", ["dough"]) == ([], None)


@pytest.mark.parametrize("reply, line", [("name|value|phrase\ndough|47|dough 47\nshelf|K9|shelf K3", "'shelf|K9|shelf K3'"),
                                         ("dough|99|dough 99", "'dough|99|dough 99'"), ("Here are the parts.", "'Here are")])
def test_the_reason_quotes_the_line_at_fault(reply, line):
    parts, reason = it.parse_parts(reply, S)
    assert parts is None and f"in the line {line}" in reason


def test_a_reply_of_only_the_heading_gives_nothing_and_no_form_shows_a_heading():
    assert it.parse_parts("name | value | phrase", S)[0] is None
    for template in (it.NAME_TEMPLATE, it.DROP_TEMPLATE, it.LOCATE_TEMPLATE, it.REVIEW_TEMPLATE):
        assert "name | value" not in template


def test_spans_are_deleted_as_chosen():
    parts, why = it.parse_parts("```\ndough | 47 | dough 47\nshelf | K3 | on shelf K3\n```", S)
    assert why is None
    assert it.delete(S, *parts["dough"], "VALUE") == "Rest dough on shelf K3 for 25 minutes"
    assert it.delete(S, *parts["shelf"], "PHRASE") == "Rest dough 47 for 25 minutes"
    # a value that repeats elsewhere is placed by its phrase
    twice = "Rest dough 25 on shelf K3 for 25 minutes"
    parts, _ = it.parse_parts("minutes | 25 | for 25 minutes", twice)
    assert it.delete(twice, *parts["minutes"], "VALUE") == "Rest dough 25 on shelf K3 for minutes"
    assert it.parse_parts("dough | 47 | dough 47", S, ["dough", "shelf"])[0] is None
    assert it.parse_drops("NONE", ["dough"]) == ([], None)
    assert it.parse_drops("dough | value\ndough | VALUE", ["dough"]) == ([("dough", "VALUE")], None)
    for bad in ("dough", "pump | VALUE", "dough | BOTH", "", "NONE\ndough | VALUE"):
        assert it.parse_drops(bad, ["dough"])[0] is None


class _Core:
    """Scripted: `replies[kind]` is a list used in turn, its last entry repeated."""

    def __init__(self, **replies):
        self.replies = {"name": ["dough | 47 | dough 47"], "drops": ["dough | VALUE"], "locate": [None], "review": ["KEEP"],
                        "amount": ["1"], **replies}
        self.asked = {k: 0 for k in self.replies}

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        kind = ("name" if "Name the parts of this" in prompt else "drops" if "Choose which deletions" in prompt
                else "locate" if "Now give the same parts" in prompt else "review" if "KEEP to use" in prompt
                else "amount")
        got = self.replies[kind][min(self.asked[kind], len(self.replies[kind]) - 1)]
        self.asked[kind] += 1
        if got is None:  # the parts of the asked request
            n = re.findall(r"Rest dough (\d+)", prompt)[-1]
            got = f"dough | {n} | dough {n}"
        return got

    def generate_many(self, prompts_, temperature=0.0, max_new_tokens=256):
        return [self.generate(p) for p in prompts_]


REQUESTS = [S, "Rest dough 8 on shelf B2 for 40 minutes", "Rest dough 9 on shelf C4 for 41 minutes"]
SEEDS = [Example(S, "K3|d47^25")]


def _reply(query):
    return f"<{query}>"


def _make(core, report):
    return it.make_incomplete(core, "x", SEEDS, REQUESTS, None, report, _reply)


def test_only_what_the_core_keeps_is_used():
    report = {}
    got = _make(_Core(review=["REJECT", "KEEP"]), report)
    assert report["kept"] == 2 and len(got) == 3 and set(p for p, _s, _k in got.values()) == {"dough"}
    report = {}
    core = _Core(review=["REJECT"])
    assert _make(core, report) == {} and report["kept"] is None and core.asked["review"] == it.MAX_TRIES
    assert all(r["result"] == "rejected" and r["pairs"] for r in report["tries"])
    assert it.choose_amount(core, "x", {}, "", "e", 5, None, {}) == {} and core.asked["amount"] == 0


def test_an_unreadable_keep_is_not_a_keep():
    report = {}
    assert _make(_Core(review=["I think they are fine"]), report) == {}
    assert report["tries"][0]["result"].startswith("no usable KEEP")


@pytest.mark.parametrize("kind, result", [("name", "no usable parts reply"), ("drops", "no usable choice of deletions"),
                                          ("locate", "nothing was produced")])
def test_unusable_replies_give_nothing(kind, result):
    report = {}
    drops = ["dough | VALUE"]
    core = _Core(**{"drops": drops, kind: ["dough | 12345 | dough 12345"]})
    got = _make(core, report)
    if kind == "locate":  # the first request's parts came with the naming reply: only it gives something
        assert len(got) == 1 and report["tries"][0]["unusable_requests"] == 2 and core.asked["locate"] == 6
    else:
        assert got == {} and [r["result"] for r in report["tries"]] == [result] * it.MAX_TRIES


def test_choosing_no_deletion_ends_it():
    report = {}
    core = _Core(drops=["NONE"])
    assert _make(core, report) == {} and len(report["tries"]) == 1 and core.asked["locate"] == 0
    assert "chose to make no" in report["ended"]


@pytest.mark.parametrize("reply, n, asked", [("0", 0, 0), ("2", 2, 2), ("many", 0, None), ("9", 0, None)])
def test_the_amount_may_be_zero_and_is_never_filled_in(reply, n, asked):
    report = {}
    pairs = _make(_Core(), {})
    got = it.choose_amount(_Core(amount=[reply]), "x", pairs, "o", "e", 5, None, report)
    assert len(got) == n and report["asked"] == asked and set(got) <= set(pairs)


@pytest.mark.parametrize("registered", [False, True])
def test_nothing_follows_when_organ_a_fails(tmp_path, registered):
    """The step shows organ A's replies, so without organ A the core is not asked and no held-out request is drawn."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import dev_declines_kernel as k
    from organism.loop.session_log import SessionLogger
    from organism.tests.test_ep96_driver import FakeProgress

    class FailingRun(k.m103.Run):
        def learn(self, skill, index, n_cells):
            self.j["stages"][skill] = {"acq": {"status": "done"}, "registered": registered}

    results, core = {}, _Core()
    k.run(core, tmp_path, FakeProgress(), lambda n: SessionLogger(n, sessions_dir=tmp_path), "cpu", results,
          lambda: None, run_cls=FailingRun)
    assert not any(core.asked.values()) and "incomplete_step" not in results and "held_out" not in results
    assert "no organ A" in results["stopped"] and results["B"]["trained"] is False
    assert ("passed the gate but" in results["B"]["reason"]) is registered


def test_organ_a_replies_to_every_previewed_deletion_are_shown_before_the_choice():
    core = _Replies("dough|47|Rest dough 47\nshelf|K3|on shelf K3", "NONE")
    report = {}
    assert it.make_incomplete(core, "x", [], [S], None, report, _reply) == {}
    prompt = core.prompts[1]
    previews = ["Rest dough on shelf K3 for 25 minutes", "on shelf K3 for 25 minutes",
                "Rest dough 47 on shelf for 25 minutes", "Rest dough 47 for 25 minutes"]
    assert [x[2] for x in report["tries"][0]["shown"]] == previews
    for q in previews:
        assert f"{q!r}; the organ replied {_reply(q)!r}" in prompt
    assert "keeps all its complete training requests unchanged" in prompt and "added beside them" in prompt
    assert "Write the single word NONE" in prompt and "made in every complete request" not in prompt


@pytest.mark.parametrize("first, amount, b, fault", [
    ({"pairs": [1]}, {"asked": 3}, {"checkpoint": "c"}, False),
    ({"pairs": [], "ended": "the core chose to make no incomplete requests"}, {}, {}, False),
    ({"pairs": [], "tries": [{"result": "rejected"}] * 5}, {}, {}, False),
    ({"pairs": [1]}, {"asked": 0}, {}, False),
    ({"pairs": [], "tries": [{"result": "no usable parts reply"}] * 5}, {}, {}, True),
    ({"pairs": [], "tries": [{"result": "rejected"}, {"result": "nothing was produced"}]}, {}, {}, True),
    ({"pairs": [], "error": "timeout"}, {}, {}, True),
    ({"pairs": [1]}, {"asked": None}, {}, True),
    ({"pairs": [1]}, {"asked": 3}, {"error": "out of memory"}, True)])
def test_only_a_fault_keeps_the_held_out_requests_undrawn(first, amount, b, fault):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import dev_declines_kernel as k

    assert (k.step_fault(first, amount, b) is not None) is fault


class _Replies:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def generate_many(self, prompts, temperature=0.0, max_new_tokens=256):
        self.prompts += prompts
        return [self.replies.pop(0) for _ in prompts]


def test_the_error_of_one_question_is_not_shown_at_the_other():
    core = _Replies("no parts", "no parts", "no parts", "dough|47|dough 47", "NONE")
    it.make_incomplete(core, "x", [], [S], None, {}, _reply)
    assert "could not be used" in core.prompts[3] and "Choose which deletions" in core.prompts[4]
    assert "could not be used" not in core.prompts[4]
