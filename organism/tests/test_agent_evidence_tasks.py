"""The evidence run's tasks (docs/plans/prereg-evidence-run.md): sizes, balance, no overlap with development task names."""
import random
from collections import Counter

import pytest

from organism.eval import agent_dev_tasks as dev
from organism.eval import agent_evidence_tasks as ev
from organism.eval.task_spec import REFUSE_GROUPS, draw_correct, draw_refuse
from organism.agent.user import SimulatedUser


def test_names_are_new_and_descriptions_complete():
    assert set(ev.TASKS) == set(ev.DESCRIPTIONS) == set(ev.ORDER)
    assert not set(ev.TASKS) & set(dev.TASKS)
    assert [t.kind for t in ev.TASKS.values()].count("impossible") == 2


@pytest.mark.parametrize("name", list(ev.TASKS))
def test_requests_short_unique_and_refusals_differ(name):
    task = ev.TASKS[name]
    taken: set = set()
    pairs = draw_correct(task, 700, random.Random(1), taken)
    refusals = [q for _g, q in draw_refuse(task, 150, random.Random(2), taken)]
    assert all(len(q.encode()) < 180 for q, _a in pairs)
    assert all(len(q.encode()) < 180 for q in refusals)
    assert len(set(refusals)) == 150 and not {q for q, _ in pairs} & set(refusals)
    answers = Counter(a for _q, a in pairs)
    if task.kind == "possible" and name in ("dock_urgency", "parcel_band"):
        assert set(answers) == {"priority=urgent", "priority=normal", "priority=low"} or \
            set(answers) == {"band=light", "band=medium", "band=heavy"}
        assert min(answers.values()) > 150
    if task.kind == "impossible":
        assert len(answers) >= 2 and max(answers.values()) < 0.7 * len(pairs)


def test_simulated_user_gives_the_run_sizes():
    for name, task in ev.TASKS.items():
        u = SimulatedUser(task, "e1")
        assert len(u.examples(300)) == 300 and len(u.refusals(100)) == 100 and len(u.inputs(500)) == 500
        c, r = u.held_out("g", 30, 30)
        assert len(c) == 30 and len(r) == 30


def test_answers_match_the_rules():
    rng = random.Random(5)
    for _ in range(300):
        q, a = ev.TASKS["meeting_slot"].sample(rng)
        mm, rest = a.split("-", 1)
        assert 1 <= int(mm) <= 12 and len(a) == 11
        q, a = ev.TASKS["parcel_band"].sample(rng)
        assert a in ("band=light", "band=medium", "band=heavy")
