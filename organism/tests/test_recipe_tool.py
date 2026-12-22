"""Offline tests of the open recipe and the side-by-side trial tool (organism/loop/recipe_tool.py), the unbounded sizing,
TinyLM's weight-shared recursion, and the acquisition loop's `recipe_fn` (no model core, no GPU)."""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import organism.loop.core_decided as cd  # noqa: E402
import organism.loop.recipe_tool as rt  # noqa: E402
from organism.core import prompts  # noqa: E402
from organism.core.frozen_core import Example  # noqa: E402
from organism.loop.decide import REASON_REQUEST  # noqa: E402
from organism.loop.input_supply import InputSupply  # noqa: E402
from organism.loop.session_log import SessionLogger  # noqa: E402
from organism.organs.model import TinyLM, TinyLMConfig  # noqa: E402
from organism.organs.sizing import config_for_params, count_params  # noqa: E402
from organism.organs.tokenizer import ByteTokenizer  # noqa: E402
from organism.organs.trainer import TrainConfig, generate_answer  # noqa: E402

LINE = "RECIPE layers=2 width=32 heads=2 recur=1 lr=0.003 epochs=3 batch=16 wd=0.01"


def test_parse_recipe_reads_the_form_and_explains_faults():
    r, why = rt.parse_recipe(LINE)
    assert why is None and r == rt.Recipe(2, 32, 2, 1, 0.003, 3, 16, 0.01)
    assert rt.parse_recipe("**RECIPE layers: 2, width: 32, heads: 2, recur: 1, lr: 3e-3, epochs: 3, batch: 16, wd: 0**")[0]
    for bad, part in ((LINE.replace(" wd=0.01", ""), "lacks wd"), (LINE.replace("heads=2", "heads=3"), "even"),
                      (LINE.replace("width=32", "width=26"), "even"), (LINE + " because", "not key=value"),
                      (LINE.replace("epochs=3", "epochs=151"), "past 150"), (LINE.replace("lr=0.003", "lr=0"), "above"),
                      (LINE.replace("layers=2", "layers=2.5"), "whole"), (LINE.replace("recur=1", "loops=1"), "unknown"),
                      ("layers=2 width=32", "does not start with RECIPE"), (LINE + " lr=0.1", "twice")):
        r, why = rt.parse_recipe(bad)
        assert r is None and part in why, (bad, why)
        assert bad.strip()[:40] in why or part == "does not start with RECIPE"  # the reason quotes the line at fault


def test_parse_recipes_counts_and_ignores_other_lines():
    raw = f"Here are my recipes:\nRECIPE layers=<whole number> ...\n{LINE}\n{LINE.replace('layers=2', 'layers=4')}"
    got, why = rt.parse_recipes(raw, 2, 3)
    assert got is None and "does not start" not in why  # a repeated form line is a RECIPE line and is unreadable
    got, why = rt.parse_recipes(f"Here are my recipes:\n{LINE}\n{LINE.replace('layers=2', 'layers=4')}", 2, 3)
    assert why is None and [r.layers for r in got] == [2, 4]
    assert "1 RECIPE lines, and 2 to 3" in rt.parse_recipes(LINE, 2, 3)[1]
    assert "4 RECIPE lines" in rt.parse_recipes("\n".join([LINE] * 4), 2, 3)[1]


def test_parse_keep():
    assert rt.parse_keep("KEEP 2", 3, False) == (2, None)
    assert rt.parse_keep(" keep #3. ", 3, True) == (3, None)
    assert rt.parse_keep("TRY", 3, True) == ("TRY", None)
    assert rt.parse_keep("TRY", 3, False)[0] is None
    assert rt.parse_keep("KEEP 4", 3, True)[0] is None
    assert rt.parse_keep("I keep recipe 2", 3, True)[0] is None


def test_sizing_has_no_fixed_bounds_and_counts_without_building():
    for target in (50_000, 1_000_000, 40_000_000):
        cfg = config_for_params(target)
        assert abs(count_params(cfg) - target) / target < 0.2
    assert config_for_params(500_000).d_model > 0
    with pytest.raises(ValueError):
        config_for_params(0)
    for cfg in (TinyLMConfig(), TinyLMConfig(d_model=48, n_layers=3, n_heads=4, d_ff=100, tie_embeddings=False),
                TinyLMConfig(d_model=64, n_layers=2, n_heads=4, d_ff=256, n_recur=3)):
        assert count_params(cfg) == TinyLM(cfg).num_params()
    r = rt.Recipe(3, 64, 4, 2, 0.001, 5, 8, 0.0)
    # the formula the core is shown: 12 L W^2 + 11 L W + 261 W
    assert r.params() == 12 * 3 * 64 ** 2 + 11 * 3 * 64 + 261 * 64 == TinyLM(r.config()).num_params()


def test_recursion_reuses_weights():
    torch.manual_seed(0)
    one = TinyLM(TinyLMConfig(d_model=32, n_layers=2, n_heads=2, d_ff=128))
    three = TinyLM(TinyLMConfig(d_model=32, n_layers=2, n_heads=2, d_ff=128, n_recur=3))
    three.load_state_dict(one.state_dict())
    ids = torch.randint(0, 256, (2, 10))
    assert one.num_params() == three.num_params()
    assert not torch.allclose(one(ids)[0], three(ids)[0])
    # a checkpoint's saved config round-trips the new field
    assert TinyLMConfig(**three.config.__dict__).n_recur == 3


def test_score_exact_equals_generate_answer():
    torch.manual_seed(1)
    model, tok = TinyLM(TinyLMConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)), ByteTokenizer()
    queries = [f"q{i} {'x' * (i % 4)}" for i in range(20)]
    outputs = [generate_answer(model, tok, q, "cpu") for q in queries]
    pairs = [(q, o if i % 3 else o + "!") for i, (q, o) in enumerate(zip(queries, outputs))]
    want = sum(generate_answer(model, tok, q, "cpu") == a for q, a in pairs)
    assert rt.score_exact(model, tok, pairs, "cpu") == want


def test_physical_check_on_cpu():
    c = rt.physical_check(rt.Recipe(1, 32, 2, 2, 0.001, 1, 4, 0.0), 20, "cpu")
    assert c["fits"] and c["free_mb"] is None and c["step_seconds"] > 0 and c["params"] == count_params(
        rt.Recipe(1, 32, 2, 2, 0.001, 1, 4, 0.0).config())


# ------------------------------------------------------------------ the tool with a scripted core
class ToolCore:
    """Proposes from a script; keeps what the script says; logs every prompt."""

    def __init__(self, proposals: list, keeps: list):
        self.proposals, self.keeps = list(proposals), list(keeps)
        self.prompts: list = []

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if REASON_REQUEST in prompt:
            return "Some reasoning."
        if "Output (one line):" in prompt and "KEEP <recipe number>" in prompt:
            return self.keeps.pop(0)
        return self.proposals.pop(0)


def fake_run(deadline_s=1800):
    return SimpleNamespace(deadline=1000.0 + deadline_s, now=lambda: 1000.0, evidence=lambda *a: "pool: 50 examples")


def examples(n, tag="p"):
    return [Example(f"{tag}{i} abc", f"{tag}{i}") for i in range(n)]


def physical(recipe, seq_len, device):
    fits = recipe.width < 1000
    return {"params": recipe.params(), "free_mb": 4000, "fits": fits, "peak_mb": 10 if fits else None,
            "why": None if fits else "its weights, gradients and optimizer state alone need about 99,999 MB"}


TRAINED: list = []


def fake_train(model, tok, train_pairs, val_pairs, cfg, ckpt, **kw):
    TRAINED.append({"train": list(train_pairs), "val": list(val_pairs), "cfg": cfg, "kw": kw,
                    "width": model.config.d_model})
    rows = [{"step": 10, "epoch": 1, "train_loss": 0.5, "val_loss": 0.6, "best_val_loss": 0.6}]
    return SimpleNamespace(epochs_trained=2, steps_trained=20, wall_clock_seconds=4.0, stop_reason="wall_clock_cap",
                           loss_rows=rows, best_val_loss=0.6, supervisor_log=[], checkpoint_path="x",
                           num_params=model.num_params(), best_step=10, best_epoch=1)


def test_tool_trials_scores_on_set_aside_own_data_and_keeps_the_cores_choice(tmp_path):
    TRAINED.clear()
    seeds, own = examples(5, "s"), examples(100)
    big = LINE.replace("width=32", "width=2048").replace("heads=2", "heads=16")
    core = ToolCore([f"Sure:\n{LINE}\n{LINE.replace('layers=2', 'layers=4')}", f"{LINE}\n{big}\nRECIPE x"
                     , f"{LINE}\n{big}"], ["KEEP 9", "TRY", "KEEP 4", "KEEP 2"])
    scores = iter([3, 17, 5])
    records: list = []
    tool = rt.RecipeTool("cpu", records, attempts=3, train_fn=fake_train, physical_fn=physical,
                         score_fn=lambda m, t, pairs, d: next(scores))
    cfg = TrainConfig(seed=7)
    got = tool(core, fake_run(), None, 1, own, seeds, cfg, tmp_path)
    assert got.layers == 4  # recipe 2, as the core said
    rec = records[0]
    assert [s["kind"] for s in rec["steps"]] == ["recipe_propose", "recipe_keep", "recipe_propose", "recipe_keep"]
    assert rec["kept_number"] == 2 and len(rec["trials"]) == 4
    # set-aside: 20 of the core's own 100, never a seed, never trained on in a trial; trial train holds the seeds
    assert rec["n_score"] == 20 and rec["n_trial_train"] == 85 and rec["n_train_full"] == 105
    for t in TRAINED:
        scored = {q for q, _a in t["val"]}
        assert len(scored) == 20 and not scored & {q for q, _a in t["train"]}
        assert not scored & {e.query for e in seeds} and {e.query for e in seeds} <= {q for q, _a in t["train"]}
        assert t["cfg"].max_wall_clock_seconds == rt.TRIAL_SECONDS and t["cfg"].seed == 7
        assert t["kw"]["save_checkpoints"] is False and t["kw"]["hard_max_epochs"] == cd.HARD_MAX_EPOCHS
    assert len(TRAINED) == 3  # the recipe that does not fit is not trained
    assert [t["width"] for t in TRAINED] == [32, 32, 32]
    # the keep prompt shows the table with scores, time and the physical facts; nothing ranks or suggests
    keep = [p for p in core.prompts if "KEEP <recipe number>" in p][-1]
    assert "score 3 of 20 exact (15%)" in keep and "score 17 of 20 exact (85%)" in keep
    assert "does not fit, not trained" in keep and "99,999 MB" in keep
    assert "score 3 of 20 exact (15%) at its lowest loss on them (0.6, epoch 1)" in keep
    assert "could not be used: there is no recipe 9" in [p for p in core.prompts if "KEEP" in p][1]
    # the RECIPE x line was returned with the reason, then the proposal was read
    assert any("RECIPE x' holds text that is not key=value" in p for p in core.prompts)
    # reasoning comes first, with the question in the prompt; no old bound is an anchor
    first = core.prompts[0]
    assert REASON_REQUEST in first and "Question: which 2 or 3 recipes do you want to try now?" in first
    for p in core.prompts:
        assert not re.search(r"1,000,000|1000000|20,000,000|20000000", p)
        assert "Output" not in p.split("Question:")[0] or REASON_REQUEST not in p


def test_tool_rejects_keeping_an_untrained_recipe_and_offers_no_try_when_out_of_batches(tmp_path):
    TRAINED.clear()
    big = LINE.replace("width=32", "width=2048").replace("heads=2", "heads=16")
    core = ToolCore([f"{LINE}\n{big}"], ["KEEP 2", "KEEP 1"])
    tool = rt.RecipeTool("cpu", [], attempts=2, train_fn=fake_train, physical_fn=physical,
                         score_fn=lambda *a: 4, max_batches=1)
    assert tool(core, fake_run(), None, 1, examples(60), examples(3, "s"), TrainConfig(), tmp_path).width == 32
    keeps = [p for p in core.prompts if "KEEP <recipe number>" in p and REASON_REQUEST not in p]
    assert "TRY" not in keeps[0] and "recipe 2 cannot be kept: it was not trained" in keeps[1]


def test_tool_with_too_few_examples_asks_one_recipe_without_trials(tmp_path):
    TRAINED.clear()
    core = ToolCore([LINE], [])
    records: list = []
    tool = rt.RecipeTool("cpu", records, train_fn=fake_train, physical_fn=physical, score_fn=lambda *a: 0)
    assert tool(core, fake_run(), None, 1, examples(10), examples(5, "s"), TrainConfig(), tmp_path).layers == 2
    assert not TRAINED and records[0]["steps"][0]["kind"] == "recipe_only"


def test_unreadable_proposal_is_no_decision(tmp_path):
    core = ToolCore(["no idea"] * 3, [])
    with pytest.raises(cd.NoDecision):
        rt.RecipeTool("cpu", [], attempts=3, train_fn=fake_train, physical_fn=physical, score_fn=lambda *a: 0)(
            core, fake_run(), None, 1, examples(60), examples(3, "s"), TrainConfig(), tmp_path)


def test_real_trial_trains_and_scores_a_tiny_recipe(tmp_path):
    """The real trainer and scorer, one second per trial on CPU."""
    core = ToolCore([f"{LINE}\n{LINE.replace('recur=1', 'recur=2')}"], ["KEEP 2"])
    records: list = []
    tool = rt.RecipeTool("cpu", records, trial_seconds=1)
    rng = random.Random(0)
    own = [Example(f"x{w}", w[::-1]) for w in ("".join(rng.choice("abc") for _ in range(3)) + str(i) for i in range(60))]
    got = tool(core, fake_run(), None, 1, own, own[:0] + examples(2, "s"), TrainConfig.from_yaml(
        "organism/configs/training.yaml"), tmp_path)
    assert got.recur == 2
    for t in records[0]["trials"]:
        assert t["fits"] and t["steps"] > 0 and 0 <= t["right"] <= t["n_scored"] == 12 and t["full_seconds"] > 0
    assert not list(tmp_path.rglob("*.pt"))  # trials write no checkpoint


def test_unsaved_training_returns_the_state_at_its_lowest_validation_loss(tmp_path, monkeypatch):
    """train(save_checkpoints=False), as trials run it, ends holding the state best.pt would hold, not the last one."""
    import organism.organs.trainer as tr_mod
    losses, snaps = iter([0.9, 0.4, 0.7, 0.8, 0.95]), []

    def scripted_loss(model, loader, device):
        snaps.append({k: v.clone() for k, v in model.state_dict().items()})
        return next(losses)

    monkeypatch.setattr(tr_mod, "evaluate_loss", scripted_loss)
    cfg = TrainConfig(seed=1, lr=0.01, batch_size=4, max_epochs=5, eval_every_n_steps=5)
    pairs = [(f"q{i}", f"a{i}") for i in range(20)]
    model = TinyLM(TinyLMConfig(d_model=16, n_layers=1, n_heads=2, d_ff=64, context_len=32))
    res = tr_mod.train(model, ByteTokenizer(), pairs, pairs[:4], cfg, tmp_path, device="cpu",
                       supervisor=lambda _r: "continue", supervise_every_evals=10 ** 9, save_checkpoints=False)
    assert res.steps_trained == 25 and len(snaps) == 5 and res.best_val_loss == 0.4
    assert (res.best_step, res.best_epoch) == (10, 2)
    now = model.state_dict()
    assert all(torch.equal(now[k], snaps[1][k]) for k in now)  # the state at the 2nd eval, the lowest
    assert not all(torch.equal(now[k], snaps[-1][k]) for k in now)
    assert not list(tmp_path.rglob("*.pt"))


# ------------------------------------------------------------------ the acquisition loop with a recipe
class LoopCore:
    amplify_input_supply = None

    def __init__(self):
        self.prompts: list = []

    def generate(self, prompt, temperature=0.0, max_new_tokens=256):
        self.prompts.append(prompt)
        if "labelling inputs that the user supplied" in prompt:
            return "40"
        if "failed its registration test" in prompt:
            return next(line[0] for line in prompt.splitlines() if line.endswith(cd.RECIPE_RESIZE[1]))
        if "supervising the training" in prompt:
            return "A"
        return "?"

    def amplify(self, seeds, n_target, rule_override=None, extra_seen_queries=None):
        sup = self.amplify_input_supply
        sup.begin(fresh=not extra_seen_queries)
        return sup.amplify(self, "r", "s", lambda q: q.upper(), None, "code", 1, n_target,
                           {e.query for e in seeds} | set(extra_seen_queries or ()))


def test_loop_trains_the_kept_recipe_every_round(tmp_path):
    TRAINED.clear()
    recipes = [rt.Recipe(2, 32, 2, 1, 0.003, 7, 16, 0.01), rt.Recipe(3, 48, 4, 2, 0.001, 9, 8, 0.0)]
    calls: list = []

    def recipe_fn(core, run, logger, round_number, train_examples, seeds, cfg, ckpt_dir):
        calls.append((round_number, len(train_examples), cfg.seed))
        return recipes[min(round_number, 2) - 1]

    def gate(model, tok, seeds, val, device):
        return cd.UserGateResult(passed=False, seed_accuracy=0.0, val_accuracy=0.0, seed_accuracy_threshold=0.9,
                                 val_accuracy_threshold=0.8, user_val_accuracy=0.0)

    core = LoopCore()
    sup = InputSupply([f"word{i}" for i in range(300)])
    core.amplify_input_supply = sup
    res = cd.run_core_decided_acquisition(
        core, None, examples(3, "s"), "upper", sup, gate, 30, "organism/configs/training.yaml", tmp_path,
        deadline=10 ** 12, logger=SessionLogger("t", sessions_dir=tmp_path), train_fn=fake_train, max_rounds=3,
        recipe_fn=recipe_fn, retrain_options=True, vary_seed=True,
        size_fn=lambda *a, **k: pytest.fail("size_fn must not be used with a recipe"))
    assert res.reason == "round safety cap 3 reached"
    assert [c[0] for c in calls] == [1, 2, 3] and [c[2] for c in calls] == [0, 1, 2]
    assert [t["width"] for t in TRAINED] == [32, 48, 48]
    assert (TRAINED[0]["cfg"].batch_size, TRAINED[0]["cfg"].lr, TRAINED[0]["cfg"].max_epochs) == (16, 0.003, 7)
    assert TRAINED[0]["cfg"].max_wall_clock_seconds == cd.cl.MAX_TRAIN_WALL_CLOCK_S
    remediation = [p for p in core.prompts if "failed its registration test" in p][0]
    assert cd.RECIPE_RESIZE[1] in remediation and "choose the training settings again" not in remediation
    assert "recipe of each round (round: recipe):\n  1: layers=2 width=32" in remediation
    assert not any("Choose the batch size" in p for p in core.prompts)


def test_recipe_prompts_hold_no_anchor_value():
    """The recipe head and questions name no size, setting or bound the core could copy (the only numbers are the
    facts filled in, the formula's constants, the trial count and the epoch cap)."""
    text = prompts.RECIPE_HEAD_TEMPLATE + prompts.RECIPE_PROPOSE_QUESTION + prompts.RECIPE_PROPOSE_RULE \
        + prompts.RECIPE_KEEP_QUESTION + prompts.RECIPE_KEEP_RULE + prompts.RECIPE_ONLY_RULE
    assert set(re.findall(r"\d+", text)) == {"260", "256", "12", "11", "2", "261", "16"}
