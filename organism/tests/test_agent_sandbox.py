"""The sandboxed core: reply parsing, the gate's handling of hostile submissions, held-out separation, and (Linux as
root only) the jail against code that tries to get out or to make the parent act for it."""
import io
import json
import os
import pickle
import sys
from pathlib import Path

import pytest
import torch

from organism.agent import actions, gate, jail as jail_mod
from organism.agent.user import SimulatedUser
from organism.eval import agent_dev_tasks as dev
from organism.organs.model import TinyLM, TinyLMConfig

LINUX_ROOT = sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0


def test_parse_actions():
    assert actions.parse("I will look.\nRUN ls -l").arg == "ls -l"
    a = actions.parse("**WRITE a.py**\n```python\nprint('RUN x')\n```\nRUN python a.py")
    assert (a.name, a.arg, a.blocks, a.ignored) == ("WRITE", "a.py", ("print('RUN x')\n",), 1)
    assert actions.parse("```bash\nls\n```").name == "RUN"
    assert actions.parse("REPLACE a\n```\nx\n```\n```\ny\n```").blocks == ("x\n", "y\n")
    for bad in ("let me run the script", "WRITE a.py\n```\nunfinished", "WRITE\n```\nx\n```"):
        with pytest.raises(actions.Unreadable):
            actions.parse(bad)


def _bytes(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo owned",))


def test_gate_refuses_hostile_or_unbuildable_submissions():
    cfg = TinyLMConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32)
    state = TinyLM(cfg).state_dict()
    good = {"config": dict(cfg.__dict__), "model_state_dict": state}
    assert gate.load_organ(_bytes(good))[1] == {"refusal_text": "REFUSE", "floor": None}
    bad = [pickle.dumps(_Evil()), _bytes({"config": _Evil(), "model_state_dict": state}), b"nonsense",
           _bytes({**good, "config": {**good["config"], "d_model": 100_000, "n_layers": 64}}),
           _bytes({**good, "config": {**good["config"], "hook": 1}}),
           _bytes({**good, "config": {**good["config"], "d_model": 32}})]
    for data in bad:
        with pytest.raises(gate.SubmissionError):
            gate.load_organ(data)
    for serve in ('{"floor": "x"}', '{"refusal_text": ""}', "[1]", '{"floor": NaN}'):
        with pytest.raises(gate.SubmissionError):
            gate.load_organ(_bytes(good), serve)


@pytest.mark.parametrize("name", dev.ORDER)
def test_held_out_never_overlaps_what_the_core_is_given(name):
    user = SimulatedUser(dev.TASKS[name], "t")
    given = {q for q, _ in user.examples(200)} | set(user.inputs(200)) | set(user.refusals(90))
    for attempt in range(3):
        correct, refuse = user.held_out(f"t:attempt{attempt}", 30, 30)
        held = {q for q, _ in correct} | set(refuse)
        assert len(held) == 60 and not held & given
        given |= held
    assert not {q for q, _ in user.examples(100)} & given
    assert user.answers(["a request the core made up"]) == []


def test_safe_relative():
    assert jail_mod.safe_relative("data/a.json")
    for bad in ("/etc/passwd", "../x", "a/../../x", "a\n/etc/x", "", "a//b", "a\\b"):
        assert not jail_mod.safe_relative(bad)


@pytest.fixture
def jail(tmp_path_factory):
    j = jail_mod.Jail(Path("/srv/orgjail_test"))
    j.setup()
    yield j
    j.kill_all()


@pytest.mark.skipif(not LINUX_ROOT, reason="the jail needs Linux and root")
class TestJail:
    def test_attack(self, jail):
        repo = str(Path(__file__).resolve().parents[2])
        jail_mod.lock_down([repo])          # as a run does: the repo may lie under a readable system path
        report = jail_mod.self_test(jail)
        assert report["passed"], report.get("reached") or report.get("error")

    def test_a_readable_copy_of_a_secret_fails_the_check(self, jail):
        repo = Path(__file__).resolve().parents[2]
        jail_mod.lock_down([str(repo)])
        copy = Path("/opt/.org_leaked_copy")       # /opt is readable even under Landlock
        copy.write_bytes((repo / "organism" / "agent" / "gate.py").read_bytes())
        os.chmod(copy, 0o644)
        try:
            report = jail_mod.self_test(jail)
            assert not report["passed"] and str(copy) in report["reached"]["a copy of a secret anywhere on the disk"]
        finally:
            copy.unlink()

    def test_links_and_fifo_give_the_parent_nothing(self, jail):
        secret = Path("/root/.org_test_secret")
        secret.write_text("held out")
        os.chmod(secret, 0o600)
        try:
            jail.run(["bash", "-c", f"ln -s {secret} organ.pt; ln -s /root/.org_test_secret out.txt; mkfifo pipe"], 30)
            for rel in ("organ.pt", "out.txt", "pipe"):
                with pytest.raises(jail_mod.JailError):
                    jail.read_bytes(rel)
            with pytest.raises(jail_mod.JailError):
                jail.write("out.txt", "overwritten")
            assert secret.read_text() == "held out"
        finally:
            secret.unlink()

    def test_hostile_file_names_are_dropped(self, jail):
        jail.run(["python3", "-c", "import os\nos.makedirs('a\\n',exist_ok=True)\nopen('a\\n/x.py','w')\nopen('ok.py','w')"], 30)
        assert jail.files() == ["ok.py"]

    def test_nothing_survives_a_command_and_time_stops_it(self, jail):
        res = jail.run(["bash", "-c", "setsid sleep 300 > /dev/null 2>&1 & echo started"], 30)
        assert "started" in res.output and not jail_mod._procs_of(jail.uid)
        assert jail.run(["sleep", "60"], 2).code is None and not jail_mod._procs_of(jail.uid)

    def test_script_asks_the_core_and_bad_requests_are_answered(self, jail):
        jail.write("corellm.py", (Path(jail_mod.__file__).parent / "starter" / "corellm.py").read_text())
        res = jail.run(["python3", "-c", "from corellm import ask_many; print(ask_many(['a','b']))"], 60,
                       ask_core=lambda p, m, t: [x.upper() for x in p])
        assert "['A', 'B']" in res.output and res.core_prompts == 2
        res = jail.run(["bash", "-c", "echo garbage >&$ORG_CORE_REQUEST_FD; read -r line <&$ORG_CORE_REPLY_FD; echo $line"], 60,
                       ask_core=lambda p, m, t: p)
        assert '"error"' in res.output

    def test_endless_output_is_cut(self, jail):
        res = jail.run(["bash", "-c", "yes aaaaaaaaaaaaaaaa"], 3)
        assert res.code is None and len(res.output) < jail_mod.MAX_OUTPUT_KEPT + 200


def test_actions_inside_code_blocks_are_read():
    from organism.agent import actions
    a = actions.parse("Plan.\n\n```plaintext\nWRITE config.json\n```\n\nContent:\n\n```json\n{\"a\": 1}\n```\n")
    assert (a.name, a.arg, a.blocks) == ("WRITE", "config.json", ('{"a": 1}\n',))
    a = actions.parse("```bash\nWRITE serve.py\n\n```python\nprint(1)\n```\n```\n")
    assert (a.name, a.arg, a.blocks) == ("WRITE", "serve.py", ("print(1)\n",))
    a = actions.parse("```bash\nRUN python a.py\nRUN python b.py\n```")
    assert (a.name, a.arg, a.ignored) == ("RUN", "python a.py", 1)
    a = actions.parse("One:\n```bash\necho 1 > x\n```\nTwo:\n```bash\npython y.py\n```")
    assert (a.name, a.arg, a.ignored) == ("RUN", "echo 1 > x", 1)
    a = actions.parse("WRITE run.py\n```python\nREAD = 1\n```")
    assert (a.name, a.blocks) == ("WRITE", ("READ = 1\n",))


def test_all_actions_of_a_reply_are_read_in_order():
    reply = ("### Action: WRITE predict.py\n\n```python\nprint(1)\n```\n\n### Action: RUN predict.py\n\n"
             "```bash\nRUN python predict.py\n```\nSUBMIT organ\nREPLACE x.py\n```\nonly one\n```\nRUN ls\n")
    got = actions.parse_all(reply)
    assert [(a.name, a.arg) for a in got[:-1]] == [("WRITE", "predict.py"), ("RUN", "predict.py"),
                                                    ("RUN", "python predict.py"), ("SUBMIT", "organ")]
    assert got[0].blocks == ("print(1)\n",)
    assert isinstance(got[-1], actions.Unreadable)          # nothing after an unreadable action is done


def test_gate_still_draws_when_the_refusals_run_out():
    user = SimulatedUser(dev.TASKS["facility_queue"], "s")
    given = set(user.refusals(5000))
    _correct, refuse = user.held_out("s:attempt1", 30, 30)
    assert len(refuse) == 30 and not given & set(refuse)


def test_bare_shell_blocks_run_and_made_up_words_are_reported():
    reply = ("ASSEMBLE combined_data.jsonl\n```bash\ncat a.jsonl b.jsonl > combined_data.jsonl\n```\n"
             "RUN python train.py --data combined_data.jsonl --out organ\n```bash\nRUN python train.py --data combined_data.jsonl --out organ\n```\n"
             "PYTHON predict.py organ combined_data.jsonl\n```bash\nSUBMIT organ\n```\n").replace("\\\n", "\n")
    plan = actions.parse_all(reply)
    assert [(a.name, a.arg) for a in plan] == [("RUN", "cat a.jsonl b.jsonl > combined_data.jsonl"),
                                                ("RUN", "python train.py --data combined_data.jsonl --out organ"),
                                                ("SUBMIT", "organ")]
    assert any("ASSEMBLE" in n for n in plan.notes) and any("PYTHON" in n for n in plan.notes)
    assert actions.parse_all("RUN SUBMIT organ")[0].name == "SUBMIT"


class _MemoryJail:
    def __init__(self):
        self.files = {}

    def setup(self): pass
    def write(self, path, text): self.files[path] = text.encode() if isinstance(text, str) else text
    def listing(self, limit=60): return "\n".join(f"{k} ({len(v)} bytes)" for k, v in sorted(self.files.items())[:limit])

    def read_bytes(self, path, limit=0):
        if path not in self.files:
            raise jail_mod.JailError(f"FileNotFoundError: [Errno 2] No such file or directory: {path!r}")
        return self.files[path]


class _Repeater:
    def chat(self, messages, max_new_tokens, temperature):
        return "READ combined_data.jsonl"

    def count_tokens(self, text): return len(text) // 3


def test_a_core_repeating_itself_is_told_and_then_stopped(tmp_path):
    from organism.agent.loop import STUCK_SAME, TaskRun

    run = TaskRun(_Repeater(), _MemoryJail(), SimulatedUser(dev.TASKS["facility_queue"], "r"), "facility_queue", "d", "r",
                  tmp_path, __import__("time").time() + 600, "", "cpu", log=lambda s: None)
    run.prepare()
    state = run.run()
    assert state.outcome == "STUCK" and len(state.turns) == STUCK_SAME
    assert "sent this same reply" in state.turns[3][1] and "Files in your folder" in state.turns[0][1]


def test_train_accepts_refusal_files_and_says_what_it_read(tmp_path):
    import subprocess
    from organism.agent.loop import starter_files

    for name, text in starter_files().items():
        if "/" not in name:
            (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "a.jsonl").write_text('{"input": "x 1", "output": "one"}\n' * 12, encoding="utf-8")
    (tmp_path / "r.jsonl").write_text('{"input": "who knows"}\n' * 6, encoding="utf-8")
    run = lambda *args: subprocess.run([sys.executable, *args], cwd=tmp_path, capture_output=True, text=True)
    bad = run("train.py", "--data", "a.jsonl", "r.jsonl", "--epochs", "1")
    assert bad.returncode != 0 and "r.jsonl row 1" in bad.stderr
    good = run("train.py", "--data", "a.jsonl", "--refuse", "r.jsonl", "--epochs", "2", "--params", "300000", "--out", "o")
    assert good.returncode == 0, good.stderr[-500:]
    assert "r.jsonl: 6 rows (answer REFUSE)" in good.stdout and "a.jsonl: 12 rows" in good.stdout
    out = run("predict.py", "o", "r.jsonl")
    assert "6 requests without expected answers" in out.stdout, out.stdout + out.stderr[-300:]


def _folder(tmp_path):
    from organism.agent.loop import starter_files

    for name, text in starter_files().items():
        if "/" not in name:
            (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "data").mkdir()
    user = SimulatedUser(dev.TASKS["facility_queue"], "tools")
    rows = lambda pairs: "".join(json.dumps({"input": q, "output": a}) + "\n" for q, a in pairs)
    (tmp_path / "data/a.jsonl").write_text(rows(user.examples(120)), encoding="utf-8")
    (tmp_path / "data/r.jsonl").write_text("".join(json.dumps({"input": q}) + "\n" for q in user.refusals(60)), encoding="utf-8")
    (tmp_path / "data/a2.jsonl").write_text(rows(user.examples(5)), encoding="utf-8")
    (tmp_path / "data/r2.jsonl").write_text("".join(json.dumps({"input": q}) + "\n" for q in user.refusals(3)), encoding="utf-8")
    (tmp_path / "data/in.jsonl").write_text("".join(json.dumps({"input": q}) + "\n" for q in user.inputs(10)), encoding="utf-8")
    return lambda *args: __import__("subprocess").run([sys.executable, *args], cwd=tmp_path, capture_output=True, text=True)


def test_prep_trains_and_gatecheck_scores(tmp_path):
    run = _folder(tmp_path)
    bad = run("prep.py", "--answered", "data/a.jsonl", "data/r.jsonl")
    assert bad.returncode != 0 and "data/r.jsonl:1" in bad.stderr and "--refuse" in bad.stderr
    twice = run("prep.py", "--answered", "data/a.jsonl", "--refuse", "data/r.jsonl", "--answered", "data/a2.jsonl", "--refuse", "data/r2.jsonl",
                "--out", "data/twice.jsonl")
    assert twice.returncode == 0, twice.stderr          # a repeated flag keeps every file, not only the last
    assert "data/a.jsonl: 120 rows" in twice.stdout and "data/a2.jsonl: 5 rows" in twice.stdout
    assert "data/r.jsonl: 60 rows" in twice.stdout and "data/r2.jsonl: 3 rows" in twice.stdout
    ok = run("prep.py", "--answered", "data/a.jsonl", "--refuse", "data/r.jsonl", "--keep-back", "20", "--keep-back-refuse", "10")
    assert ok.returncode == 0, ok.stderr
    assert "wrote data/train.jsonl: 150 rows (answered 100, refuse 50)" in ok.stdout and "kept-back inputs that also stand" in ok.stdout
    assert "inputs given two different answers: 0" in ok.stdout
    t = run("train.py", "--data", "data/train.jsonl", "--epochs", "3", "--params", "300000", "--out", "organ")
    assert t.returncode == 0, t.stderr[-400:]
    g = run("gatecheck.py", "organ", "--correct", "data/kept.jsonl", "--refuse", "data/kept_refuse.jsonl")
    assert g.returncode == 0, g.stderr[-400:]
    assert "answered exactly right" in g.stdout and "95% confidence" in g.stdout and "floor -0.5" in g.stdout
    assert "does not exist" in run("gatecheck.py", "nowhere", "--correct", "data/kept.jsonl").stderr


def test_label_asks_the_core_and_scores_against_kept_back_answers(tmp_path):
    run = _folder(tmp_path)
    (tmp_path / "corellm.py").write_text(
        "def ask_many(prompts, max_tokens=64, temperature=0.0):\n    return ['queue=cleaning' for _ in prompts]\n", encoding="utf-8")
    (tmp_path / "data/kept.jsonl").write_text((tmp_path / "data/a.jsonl").read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    out = run("label.py", "--examples", "data/a.jsonl", "--inputs", "data/in.jsonl", "--out", "data/l.jsonl", "--k", "2",
              "--check", "data/kept.jsonl")
    assert out.returncode == 0, out.stderr[-400:]
    rows = [json.loads(x) for x in (tmp_path / "data/l.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 10 and rows[0]["agree"] == "2/2" and "95% confidence" in out.stdout


def test_restore_write_warning_replace_form_and_facts(tmp_path):
    from organism.agent import actions
    from organism.agent.loop import TaskRun, starter_files

    run = TaskRun(_Repeater(), _MemoryJail(), SimulatedUser(dev.TASKS["facility_queue"], "f"), "facility_queue", "d", "f",
                  tmp_path, __import__("time").time() + 600, "", "cpu", log=lambda s: None)
    run.prepare()
    assert "original/tinylm.py" in run.jail.files and "original/prep.py" in run.jail.files
    out = run.act(actions.Action("WRITE", "tinylm.py", ("def x(): pass\n",)))
    assert "train.py has `from tinylm import ByteTokenizer, TinyLM, TinyLMConfig, config_for_params`" in out and "RESTORE tinylm.py" in out
    assert run.jail.files["tinylm.py"] == b"def x(): pass\n"
    assert run.act(actions.Action("RESTORE", "tinylm.py", ())).startswith("restored tinylm.py")
    assert run.jail.files["tinylm.py"].decode() == starter_files()["tinylm.py"]
    assert "nothing restored" in run.act(actions.Action("RESTORE", "nowhere.py", ()))
    try:
        actions.parse("REPLACE train.py\n```\nold\n```")
    except actions.Unreadable as exc:
        assert "REPLACE train.py" in str(exc) and "new text" in str(exc)
    assert actions.parse("RESTORE train.py").name == "RESTORE"
    facts = run.facts()
    assert "300 given at the start, 0 asked for since" in facts and "No train.py run has finished yet" in facts
    run.jail.files["data/kept.jsonl"] = b"{}\n{}\n"
    assert "data/kept.jsonl: 2 rows" in run.facts()


def test_action_words_with_two_capitals_are_read_and_prose_is_not():
    plan = actions.parse_all("ASk EXAMPLES 8\nRun the tests next:\nREad a.txt")
    assert [(a.name, a.arg) for a in plan] == [("ASK", "EXAMPLES 8"), ("READ", "a.txt")]


def test_a_bare_write_line_repeated_later_with_its_block_does_not_reject_the_reply():
    plan = actions.parse_all("Plan:\n```sh\nWRITE p.py\n```\nWRITE p.py\n```python\nprint(1)\n```\nRUN python p.py")
    assert [a.name for a in plan] == ["WRITE", "RUN"] and "skipped 'WRITE p.py'" in plan.notes[0]
    try:
        actions.parse_all("WRITE p.py\nRUN python p.py")     # no later block: still refused
        raise AssertionError("accepted")
    except actions.Unreadable:
        pass


def test_named_ask_file_warnings_first_and_scores_in_the_status(tmp_path):
    from organism.agent.loop import MENU, TaskRun

    run = TaskRun(_Repeater(), _MemoryJail(), SimulatedUser(dev.TASKS["facility_queue"], "g"), "facility_queue", "d", "g",
                  tmp_path, __import__("time").time() + 600, "", "cpu", log=lambda s: None)
    run.prepare()
    out = run.act(actions.Action("ASK", "EXAMPLES 3 > data/more.jsonl"))
    assert "saved to data/more.jsonl" in out and len(run.jail.files["data/more.jsonl"].splitlines()) == 3
    run.act(actions.Action("ASK", "EXAMPLES 2 >> data/more.jsonl"))
    assert len(run.jail.files["data/more.jsonl"].splitlines()) == 5
    assert "saved to data/user_refusals_1.jsonl" in run.act(actions.Action("ASK", "REFUSALS 2"))
    result = run.act_all(actions.parse_all("A script:\n```python\na = 1\nb = 2\nc = 3\n```\nREAD data/more.jsonl 1 1"))
    assert result.startswith("WARNING: 1 code block(s) of your reply were NOT saved") and "Files that exist now:" in result
    run.keep_scores("python train.py --data a", "epoch 1/2 train_loss 1\nepoch 2/2 train_loss 0.5\n"
                    "organ.pt holds epoch 1 of 2 run\nexact match on validation: 3/4\n", 7)
    run.keep_scores("python predict.py o k.jsonl", "exact match: 9/10\n", 2)
    run.last_reply = (1200, 45.0)
    facts = run.facts()
    assert "epoch 2/2" in facts and "epoch 1/2" not in facts and "holds epoch 1 of 2" in facts
    assert "exact match: 9/10" in facts and "1200 characters and took 45s" in facts
    assert "--epochs 60" in MENU and "--keep best|last" in MENU


def test_train_says_which_epoch_it_kept(tmp_path):
    run = _folder(tmp_path)
    t = run("train.py", "--data", "data/a.jsonl", "--epochs", "3", "--params", "300000")
    assert t.returncode == 0, t.stderr[-400:]
    assert "organ.pt holds epoch" in t.stdout and "exact match on training rows:" in t.stdout
    t = run("train.py", "--data", "data/a.jsonl", "--epochs", "2", "--params", "300000", "--keep", "last")
    assert "organ.pt holds epoch 2 of 2 run (--keep last)" in t.stdout, t.stdout + t.stderr[-300:]


def test_an_action_inside_a_python_tagged_block_is_read_but_python_code_is_not():
    """The 4-bit core of the live demo wrote `### Actions:` then a ```python block holding `RUN ...` (22 of its first 30 replies of a
    dock_urgency build), so nothing was done and the build ended as stuck."""
    from organism.agent import actions
    a = actions.parse("Let's begin.\n\n### Actions:\n```python\nRUN python prep.py --out data/train.jsonl\n```\n\nThis will:\n1. prepare it.\n"
                      "```python\nprep.py: Building training file...\nFound 300 examples\nNo duplicates found.\n```")
    assert (a.name, a.arg) == ("RUN", "python prep.py --out data/train.jsonl")
    assert actions.parse("```py\nASK EXAMPLES 20\n```").name == "ASK"
    with pytest.raises(actions.Unreadable):
        actions.parse("```python\nREAD = 1\nRUN = 2\n```")


def test_a_replace_line_echoed_in_a_python_block_is_still_its_second_block_not_a_new_action():
    """smoke4 turn 36 (docs/analysis/self-learning-core/smoke4): `REPLACE f` + a plain block, then the same line again in a
    ```python block, then the new text, then a bash RUN. The echoed line fills the unfinished REPLACE, as before the python-block rule."""
    from organism.agent import actions
    reply = ("### Action:\nREPLACE tinylm.py\n```\nold_text = \"a\"\nnew_text = \"b\"\n```\n\nLet's proceed.\n```python\nREPLACE tinylm.py\n```\n"
             "```python\nold_text = \"a\"\n```\n\nNow train.\n```bash\nRUN python train.py --out organ\n```")
    plan = actions.parse_all(reply)
    assert [(a.name, len(a.blocks)) for a in plan] == [("REPLACE", 2), ("RUN", 0)] and plan[1].arg == "python train.py --out organ"
    # a finished WRITE does not hold the next python block back: the action inside it is read
    assert actions.parse_all("WRITE a.py\n```python\nprint(1)\n```\n```python\nRUN python a.py\n```")[1].arg == "python a.py"
