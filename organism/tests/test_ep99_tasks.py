"""Offline checks of the Ep99 task generators (no model)."""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lifecycle_ep99_journey_run as m  # noqa: E402
from organism.eval import unseen_tasks as u  # noqa: E402
from organism.eval.skills import SKILL_GENERATORS  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402

VALID = {
    "vault_tag": r"Make the vault tag for [a-z]{3,7} \d{3}",
    "shift_stamp": r"Stamp the shift time ([01]\d|2[0-3]):[0-5]\d:[0-5]\d",
    "courier_slip": r"Write the courier slip: (?=.*from=[a-z]{3,5})(?=.*to=[a-z]{3,5})(?=.*parcel=\d{4})\S+ \S+ \S+",
    "badge_code": r"Issue the badge code for [a-z]{2,8} [a-z]{2,8} [a-z]{2,8}",
    "lot_seal": r"Seal lot number \d{5}",
    "locker_key": r"Fetch the access key for locker \d{5}",
    "parcel_register": r"Register parcel [a-z]{3,7} \d{3}",
    "memo_filing": r"File the memo [a-z]{3,7} [a-z]{3,7}",
}


def test_eight_new_tasks_in_two_orders():
    assert set(u.TASKS) == set(VALID) and not set(u.TASKS) & set(SKILL_GENERATORS)
    assert [t.kind for t in u.TASKS.values()] == ["possible"] * 4 + ["hard"] + ["impossible"] * 3
    assert list(u.ORDERS) == m.IDS and all(sorted(o) == sorted(u.TASKS) for o in u.ORDERS.values())
    assert u.ORDERS[190] != u.ORDERS[191]


def test_every_block_draws_and_refusals_are_never_valid_requests():
    tok = ByteTokenizer()
    for id_ in m.IDS:
        for name, task in u.TASKS.items():
            d = m.blocks(id_, task)
            correct = d["seeds"] + [e for k in m.BLOCKS_CORRECT for e in d[k]]
            assert len(d["inputs"]) == m.N_INPUTS
            assert all(re.fullmatch(VALID[name], e.query) for e in correct)
            assert all(re.fullmatch(VALID[name], q) for q in d["inputs"])
            assert max(len(tok.encode_pair(q, a).input_ids) for q, a in d["truth"].items()) <= 256
            refused = [q for k in m.BLOCKS_REFUSE for _g, q in d[k]]
            assert not [q for q in refused if re.fullmatch(VALID[name], q)]
            assert not set(refused) & ({e.query for e in correct} | set(d["inputs"]))


def test_answers():
    rng = random.Random(0)
    q, a = u.TASKS["courier_slip"].sample(rng)
    f = dict(p.split("=") for p in q.split(": ", 1)[1].split())
    assert a == f"[{f['to']}<{f['from']}]*{f['parcel']}"
    q, a = u.TASKS["lot_seal"].sample(rng)
    n = q.split()[-1]
    assert a == f"{n[::-1]}|{sum(int(c) for c in n)}"
    q, a = u.TASKS["badge_code"].sample(rng)
    w = q.split()[-3:]
    assert a == "".join(x[0] for x in w).upper() + f"/{len(w[2])}!"
    memos = [u.TASKS["memo_filing"].sample(rng) for _ in range(400)]
    kept = sum(a.split("::")[0] == q.split()[-2] for q, a in memos)
    assert 150 < kept < 250  # the order is not determined by the request
