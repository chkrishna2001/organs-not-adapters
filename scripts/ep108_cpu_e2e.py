"""Ep108 offline gate: the measured program of scripts/lifecycle_ep108_run.py on CPU, with the real BudgetedHostedCore
and spending ledger, the real lifecycle and router embedder, and Ep107's scripted core behind the HTTP call. The
registration gate and the organs' answers are stubbed as in Ep107's gate. It checks that every stage runs under the
money and call limits, that a task stopped by a limit is INVALID and the next one still runs, and that the analysis
scores it. Nothing here says anything about any core or about organs learning.

    python scripts/ep108_cpu_e2e.py --out <scratch dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402

import ep104_cpu_e2e as e104  # noqa: E402
import ep107_cpu_e2e as e107  # noqa: E402
import lifecycle_ep108_analyze as an108  # noqa: E402
import lifecycle_ep108_run as k  # noqa: E402
from organism.core.budgeted_hosted_core import BudgetedHostedCore, Ledger  # noqa: E402
from organism.core.core_config import load_core_config  # noqa: E402
from organism.loop import core_lifecycle as cl  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.tests.test_ep96_driver import FakeProgress  # noqa: E402
from organism.tests.test_ep99_driver import fake_probe  # noqa: E402


class Response:
    def __init__(self, data, status=200):
        self.status_code, self._data, self.text = status, data, json.dumps(data)

    def json(self):
        return self._data

    def raise_for_status(self):
        assert self.status_code == 200


class GateCore(BudgetedHostedCore):
    def __init__(self, ledger, scripted):
        self.scripted, self.posts = scripted, 0
        super().__init__(load_core_config(k.CORE_KEY), ledger, parallel_batches=1, api_key="offline")

    def amplify(self, seeds, n_target, **kw):
        self.scripted.amplify_input_supply = self.amplify_input_supply   # Ep104's scripted labelling (by program)
        return self.scripted.amplify(seeds, n_target, **kw)

    def resolve_pin(self):
        return {"tag": self.model_name, "base_url": self.host, "listed": False}

    def _post(self, body):
        self.posts += 1
        if self.posts == 3:
            return Response({}, 524)      # the tunnel drops one call: it must be retried
        prompt = body["messages"][0]["content"]
        text = ("?" if prompt.startswith(tuple(e104.HEADS.values()))   # zero-shot: the scripted core cannot answer
                else self.scripted.generate(prompt, body["temperature"], body["max_tokens"]))
        return Response({"model": self.model_name, "choices": [{"message": {"content": text}}],
                         "usage": {"prompt_tokens": 100, "completion_tokens": 10}})


def run(out: Path, learn_calls: int, hard_stop_first: bool) -> tuple[dict, dict]:
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    k.configure()
    cl.MAX_TRAIN_WALL_CLOCK_S = 45
    k.LEARN_CALLS = learn_calls
    tasks = {n: e104.TASKS[n] for n in ("swap", "stamp")}
    ledger = Ledger(k.CAP_USD, k.SPENT_BEFORE_USD, out / "ledger.json")
    core = GateCore(ledger, e107.Core())
    results: dict = {"mode": "measured", "ids": [], "weights_verified_after": True}
    save = lambda: (out / "results.json").write_text(json.dumps(results, default=str))  # noqa: E731
    k.session(core, ledger, out, FakeProgress(), lambda n: SessionLogger(n, sessions_dir=out / "sessions"), "cpu",
              results, save, tasks=tasks, order=list(tasks), hard_end_s=10 * 3600, check_core=core.check_pinned,
              probe_fn=fake_probe, base_gate=e107.passing_gate,
              gate_answer_fn=lambda model, tokenizer, q, device: e104.truth(q), answer_fn=e107.FakeOrganAnswer())
    results["ledger"], results["core_stats"] = ledger.snapshot(), core.stats_summary()
    results["summary"] = an108.summarize(results, out / "sessions")
    save()
    return results, core.stats_summary()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    t0 = time.time()
    good = True
    for name, learn_calls in (("full", k.LEARN_CALLS), ("capped", 6)):
        results, stats = run(Path(args.out) / name, learn_calls, False)
        j, s = results["ids"][0], results["summary"]
        for n, st in j["stages"].items():
            print(name, n, "acq", st.get("acq"), "certified", (st.get("certification") or {}).get("certified"),
                  "audit", st.get("audit_status"), "budget", st.get("budget"), "saved", st.get("saved"),
                  "error", st.get("run_error"))
        rows = {r["task"]: r["outcome"] for r in s["runs"]}
        print(name, "rows", rows, "spent", results["ledger"]["total_usd"], "stats", stats)
        print(name, "phases", [(p["name"], p["calls"], p["stopped"]) for p in results["ledger"]["phases"]])
        print(name, "verdicts", json.dumps(s["verdicts"], default=str))
        budget_line = any("model calls left for learning" in p.read_text(encoding="utf-8")
                          for p in (Path(args.out) / name / "sessions").rglob("*.json*"))
        print(name, "call limit seen by the core in the session logs:", budget_line)
        if name == "full":
            good &= (rows == {"swap": "WORKING", "stamp": "REFUSED"} and not s["leaks"] and stats["failures"] == 0
                     and stats["statuses"].get("524") == 1 and bool((j["stages"]["swap"].get("saved") or {}).get("weights")))
        else:
            good &= set(rows.values()) == {"INVALID"} and len(j["stages"]) == 2 and not s["leaks"]
    print("offline gate:", "PASS" if good else "FAIL", f"{time.time() - t0:.0f}s")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
