"""A scripted stand-in for the 7B, to drive the page on a CPU: the Ep116 offline gate's core (scripts/ep116_cpu_e2e.py),
which plays one made-up task, "swap". Its asks and decisions are fixed in advance and the organ's answers are stubbed with
the task's rule, so NOTHING shown with it says anything about a real model. The organ is trained for real, briefly.
"""
from __future__ import annotations

import time

import ep104_cpu_e2e as e104
import ep107_cpu_e2e as e107
import ep116_cpu_e2e as e116
from organism.loop import core_lifecycle as cl
from organism.tests.test_ep99_driver import fake_probe

TRAIN_SECONDS = 45      # one CPU training
CALL_SECONDS = 0.15     # so that progress can be seen


class Core(e116.Core):
    def __init__(self):
        super().__init__()
        self.review_prompts = []

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        time.sleep(CALL_SECONDS)
        return super().generate(prompt, temperature=temperature, max_new_tokens=max_new_tokens)


def build(real_gate: bool = False):
    """(core, run arguments)."""
    import ui.chat.engine as engine

    engine_configure = engine.configure

    def configure():
        engine_configure()
        cl.MAX_TRAIN_WALL_CLOCK_S = TRAIN_SECONDS

    engine.configure = configure
    engine.train_cap = lambda: TRAIN_SECONDS
    kwargs = {"probe_fn": fake_probe}
    if not real_gate:
        kwargs.update(base_gate=e107.passing_gate, gate_answer_fn=lambda model, tokenizer, q, device: e104.truth(q),
                      answer_fn=e107.FakeOrganAnswer())
    return Core(), kwargs
