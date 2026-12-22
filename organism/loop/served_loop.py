"""Ep97 (pre-registered in ep97_served_score_prereg_DRAFT.md): after the core has adopted a card and an answer check,
fixed code scores the whole served path on the user's held-out examples and the core, given only the counts, may revise
the card, the confidence floor or the check, or stop with any configuration it has had scored.

This module never receives a held-out request, an expected answer or which requests failed: `score_fn()` returns
{skill: (correct, total)} and nothing else. Code publishes what the core chooses and never prefers a configuration by its
score. An unparseable decision ends the stage with the configuration scored last, which the core had itself adopted.
"""
from __future__ import annotations

import json
from typing import Callable, Optional

from organism.core import prompts
from organism.loop.core_decided import NoDecision
from organism.loop.decide import Decider
from organism.loop.session_log import maybe_log

MAX_REVISIONS = 3  # so at most 4 scorings in a serving stage (ORGANISM-SPEC section 7.7 allows 3 remediation rounds)


def counts_text(scores: dict) -> str:
    """{name: [correct, n]} or, from Ep99, [correct, n, refused, n_refuse] for a skill also scored on requests that
    must be refused."""
    parts = []
    for name, v in scores.items():
        if len(v) == 2:
            parts.append(f"{name}: {v[0]} of {v[1]} requests")
        else:
            parts.append(f"{name}: {v[0]} of {v[1]} requests answered correctly, {v[2]} of {v[3]} requests that must be "
                         "refused were refused")
    return "; ".join(parts)


_KIND_SHORT = {"standard": "standard judgement", "accept_all": "no judgement", "instructions": "your judging instructions",
               "program": "your Python check"}


def _label(c: dict) -> str:
    if c["version"] is None:
        return "no card published"
    if c["check"] is None:  # Ep103
        return f"card version {c['version']}, no setting adopted: nothing served"
    organ = f"organ {c['check']['organ']}, " if "organ" in c["check"] else ""  # Ep102
    return (f"card version {c['version']}, {organ}check {c['check_number']} ({_KIND_SHORT[c['check']['kind']]}), "
            f"confidence floor {float(c['check']['floor'])!r}")


def serve_menu(configs: list[dict], left: int, skill_name: Optional[str] = None,
               score_text: Optional[Callable] = None) -> list[tuple[tuple, str]]:
    """With `score_text` (Ep101) each stop option carries this skill's counts of that configuration."""
    menu: list[tuple[tuple, str]] = []
    for c in configs:
        text = f"stop here and serve configuration {c['number']}"
        if score_text is not None:
            text += f" (user counts: {score_text({skill_name: c['scores'][skill_name]})})"
        menu.append((("stop", c["number"]), text))
    if left > 0:
        menu.append((("card", None), "revise the card (write and test a new version, then choose what to publish); "
                                     "the result is then scored"))
        if configs[-1]["version"] is not None:
            menu.append((("check", None), "revise the answer check or the confidence floor (then choose what to "
                                          "adopt); the result is then scored"))
    return menu


def serve_fields(skill_name: str, configs: list[dict], versions: list[dict], check_tool, left: int,
                 summarize_test: Callable[[dict], str], full_evidence: bool,
                 score_text: Optional[Callable] = None) -> dict:
    """The serving decision's evidence. With `full_evidence` every measured check is shown, not only the served one."""
    c = configs[-1]
    if c["version"] is None:
        current = "No card is published: the organ receives no request."
        if full_evidence:
            current += f"\nAnswer check: {check_tool.describe_all(None)}"
    else:
        v = versions[c["version"] - 1]
        if c["check"] is None:  # Ep103
            check = "none adopted: nothing is served for this skill"
            if full_evidence:
                check += f"\n{check_tool.describe_all(None)}"
        else:
            check = check_tool.describe_all(c["check"]) if full_evidence else check_tool.describe(c["check"])
        current = (f"Card (version {c['version']}): {json.dumps(v['card'])}\n"
                   f"  routing test results: {summarize_test(v['test'])}\n"
                   f"Answer check: {check}")
    history = "\n".join(f"Configuration {x['number']}: {_label(x)} -> {(score_text or counts_text)(x['scores'])}"
                        for x in configs)
    return {"name": skill_name, "number": c["number"], "current": current, "history": history, "left": left}


def serve_and_revise(core, skill_name: str, registry, card_tool, check_tool, version: int, check: dict,
                     score_fn: Callable[[], dict], shift: int, report: dict, summarize_test: Callable[[dict], str],
                     logger=None, max_revisions: int = MAX_REVISIONS, decider: Optional[Decider] = None,
                     template: Optional[str] = None, score_text: Optional[Callable] = None) -> None:
    """`card_tool` and `check_tool` are the core_owned tools that produced `version` and `check`; the registry already
    holds that configuration."""
    decider = decider or Decider(shift)
    configs: list[dict] = []
    report.update(configs=configs, decisions=[], served=None, ended=None, no_decision=None)

    def number_of(spec: dict) -> int:
        return next(c["number"] for c in check_tool.checks if c["kind"] == spec["kind"] and c["text"] == spec["text"])

    def publish(v: Optional[int], spec: Optional[dict]) -> None:
        if v is None or spec is None:  # Ep103: with no setting adopted nothing is served
            registry.remove(skill_name)
            return
        card = card_tool.card(v)
        card.answer_check = dict(spec)
        card.checkpoint = spec.get("checkpoint", card.checkpoint)  # Ep102: the check names the organ it was chosen for
        registry.add(card)

    def score(v: Optional[int], spec: dict) -> None:
        publish(v, spec)
        scores = {k: [int(x) for x in v] for k, v in score_fn().items()}
        off = v is None or spec is None
        c = {"number": len(configs) + 1, "version": v, "check": None if off else dict(spec),
             "check_number": None if off else number_of(spec), "scores": scores}
        configs.append(c)
        if v is not None:
            with_what = ("with no setting adopted" if off
                         else f"with check {c['check_number']}, floor {float(spec['floor'])!r}")
            card_tool.versions[v - 1].setdefault("served", []).append(
                f"{(score_text or counts_text)(scores)} ({with_what})")
        maybe_log(logger, "served_score", skill_name=skill_name, configuration=c["number"], version=v,
                  check=c["check"], scores=scores)

    def serve(number: int) -> None:
        c = configs[number - 1]
        publish(c["version"], c["check"])
        report["served"] = number
        # the card and check reports name what is served, which may be an earlier configuration
        card_tool.report["published_version"] = c["version"]
        if c["check"] is not None:
            check_tool.report.update(floor=c["check"]["floor"], adopted=c["check_number"])
        elif c["version"] is not None:
            check_tool.report.update(floor=None, adopted=None)

    def stop_without_decision(kind: str, raw: str) -> None:
        report.update(ended="no_decision", no_decision={"kind": kind, "raw_output": raw})
        maybe_log(logger, "no_decision", kind=kind, raw_output=raw, stage="serve")
        serve(configs[-1]["number"])

    version_now, check_now = version, None if check is None else dict(check)
    revisions = 0
    score(version_now, check_now)
    while True:
        last = configs[-1]
        left = max_revisions - revisions
        try:
            action, which = decider.menu(
                core, "serve", template or prompts.SERVE_DECIDE_PROMPT_TEMPLATE,
                serve_menu(configs, left, skill_name, score_text), logger, last["number"],
                serve_fields(skill_name, configs, card_tool.versions, check_tool, left, summarize_test,
                             decider.full_evidence, score_text))
        except NoDecision as exc:
            stop_without_decision(exc.kind, exc.raw)
            return
        report["decisions"].append({"after_configuration": last["number"], "action": action, "which": which})
        if action == "stop":
            report["ended"] = "core_stopped" if left > 0 else "revision_cap"
            serve(which)
            return
        revisions += 1
        try:
            if action == "card":
                publish(last["version"], last["check"])
                version_now = card_tool.choose(write_first=True)
                if version_now is not None:
                    check_tool.set_card(card_tool.card(version_now).to_dict())
            else:
                check_now = check_tool.choose(
                    context=f"\nThe configuration scored last, served on the user's held-out requests: "
                            f"{(score_text or counts_text)(last['scores'])}.\n")
        except NoDecision as exc:
            stop_without_decision(exc.kind, exc.raw)
            return
        score(version_now, check_now)
