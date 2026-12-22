"""The throwaway tasks of the Ep116 development replay: answers follow their rules, requests are short and distinct."""
import random
import re

from organism.eval import ep116_dev_tasks as t
from organism.eval.task_spec import REFUSE_GROUPS


def test_every_task_draws_distinct_short_requests_and_refusals():
    for name, task in t.TASKS.items():
        rng = random.Random(name)
        drawn = [task.sample(rng) for _ in range(500)]
        assert len({q for q, _a in drawn}) == 500
        assert all(len(q.encode()) < 180 for q, _a in drawn)
        for group in REFUSE_GROUPS:
            assert all(len(task.refuse(rng, group).encode()) < 180 for _ in range(50))
    assert t.TASKS["bay_lookup"].kind == "impossible" and t.TASKS["pallet_tag"].kind == "possible"


def test_pallet_tag_rule():
    rng = random.Random(1)
    for _ in range(300):
        q, a = t.TASKS["pallet_tag"].sample(rng)
        n, total, dock = (re.search(p, q).group(1) for p in (r"(\d+)(?: of |/| out of )", r"(?: of |/| out of )(\d+)", r"dock ([A-D])"))
        assert a == f"{dock}-{int(n):02d}/{int(total)}"


def test_lateness_flag_thresholds():
    rng = random.Random(2)
    words = {"half an hour": 30, "an hour and a half": 90, "an hour": 60, "1 hour": 60, "30 min": 30, "90 minutes": 90}
    seen = set()
    for _ in range(600):
        q, a = t.TASKS["lateness_flag"].sample(rng)
        minutes = next((v for k, v in words.items() if re.search(r"\b" + re.escape(k) + r"\b", q)), None)
        if minutes is None:
            minutes = int(re.search(r"(\d+) min", q).group(1))
        assert a == ("ok" if minutes <= 5 else "late" if minutes <= 30 else "missed")
        seen.add(a)
    assert seen == {"ok", "late", "missed"}


def test_bay_lookup_is_not_a_function_of_the_text_pattern():
    rng = random.Random(3)
    answers = {t.TASKS["bay_lookup"].sample(rng)[1] for _ in range(300)}
    assert len(answers) > 15
