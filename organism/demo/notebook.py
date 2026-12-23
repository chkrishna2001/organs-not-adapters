"""Builds the demo notebook: one .ipynb that carries the demo's code inside itself, so opening it needs no git clone, no
download of the code and no account. Not part of the bundle (the notebook cannot build itself).

    python -m organism.demo.notebook --out notebooks/organism_live_demo.ipynb

The bundle is every module of `organism` that the demo's entry points import (found by reading their import lines), plus the
few data files they read. It contains no organ, no weights and no card: `check_bundle` fails the build otherwise.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENTRY_MODULES = ("organism.demo.launch", "organism.demo.server", "organism.demo.core", "organism.demo.scripted",
                 "organism.agent.session", "organism.agent.loop", "organism.agent.jail_launch", "organism.core.vllm_core", "organism.demo.gpu")
DATA_FILES = ("organism/configs/core.yaml", "organism/guide/core_guide.md", "organism/demo/static/index.html",
              "organism/demo/static/example_prompt.txt")
DATA_DIRS = ("organism/agent/starter",)
FORBIDDEN_SUFFIXES = (".pt", ".pth", ".safetensors", ".bin", ".ckpt", ".npz", ".npy", ".pkl")
UNPACK_DIR = "/root/organism_demo"


def module_file(name: str) -> Path | None:
    base = REPO.joinpath(*name.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def imports_of(path: Path) -> set:
    """Every `organism` module a file imports, anywhere in it (also inside functions)."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names if a.name.split(".")[0] == "organism"}
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "organism" and not node.level:
            found.add(node.module)
            found |= {f"{node.module}.{a.name}" for a in node.names}      # `from pkg import submodule`
    return found


def collect_files() -> dict:
    """{path relative to the repo: text}, newlines normalised."""
    todo, seen = list(ENTRY_MODULES), set()
    files: dict = {}
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        path = module_file(name)
        if path is None:                     # `from pkg import name` where name is not a module
            continue
        parts = name.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts))]      # the parent packages' __init__
        files[path.relative_to(REPO).as_posix()] = path.read_text(encoding="utf-8")
        todo += sorted(imports_of(path))
    for rel in DATA_FILES:
        files[rel] = (REPO / rel).read_text(encoding="utf-8")
    for rel in DATA_DIRS:
        for p in sorted((REPO / rel).iterdir()):
            if p.is_file():
                files[p.relative_to(REPO).as_posix()] = p.read_text(encoding="utf-8")
    return dict(sorted(files.items()))


def check_bundle(files: dict) -> None:
    """The bundle must hold code and text only: no organ, weights, card or record of an earlier run."""
    bad = [p for p in files if p.lower().endswith(FORBIDDEN_SUFFIXES) or "/organs/" in p and p.endswith(".json")
           or p.startswith(("docs/", "runs/", "data/")) or "kept/" in p or p.endswith(("serve.json", "gate.json", "card.json"))]
    if bad:
        raise ValueError(f"the bundle must not hold organs, weights, cards or run records: {bad}")
    for rel, text in files.items():
        if not isinstance(text, str) or "\x00" in text:
            raise ValueError(f"{rel} is not a text file")


def pack(files: dict) -> tuple:
    """(base64 of the zlib-compressed JSON, sha256 of the JSON)."""
    raw = json.dumps(files, sort_keys=True).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii"), hashlib.sha256(raw).hexdigest()


UNPACK_CELL = '''#@title 1. Unpack the demo's code (it is inside this notebook: nothing is cloned or downloaded) {{display-mode: "form"}}
import base64, hashlib, json, os, zlib
from pathlib import Path

BUNDLE = "{blob}"
EXPECTED_SHA256 = "{sha}"

raw = zlib.decompress(base64.b64decode(BUNDLE))
assert hashlib.sha256(raw).hexdigest() == EXPECTED_SHA256, "the notebook's code is damaged"
files = json.loads(raw)
root = Path("{root}")
for rel, text in files.items():
    dst = root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")
weights = [p for p in files if p.lower().endswith((".pt", ".pth", ".safetensors", ".bin"))]
print(f"unpacked {{len(files)}} text files ({{len(raw) // 1024}} KB) into {{root}}; sha256 {{EXPECTED_SHA256[:12]}}")
print("files that hold trained weights:", weights or "none: every organ in this demo is trained live, in this session")
'''

RUN_CELL = '''#@title 2. Start the demo (set-up takes about 10 minutes; keep this cell running) {{display-mode: "form"}}
# It installs uv and vLLM, downloads the 4-bit core (about 5.5 GB), loads it, attacks the sandbox, and opens a Cloudflare tunnel.
# Below, it prints an address and an access code. Open the address in a browser tab.
# Nothing is built until you say yes on the page. A build has no time limit: press Stop to end it. Colab's session limits still apply.
import os, subprocess, sys
os.chdir("{root}")
env = {{**os.environ, "PYTHONPATH": "{root}", "PYTHONUNBUFFERED": "1"}}
# the launcher's lines are copied into this cell's output here: a child process's own output does not show in Colab
proc = subprocess.Popen([sys.executable, "-u", "-m", "organism.demo.launch"], env=env,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
try:
    for line in proc.stdout:
        print(line, end="", flush=True)
except KeyboardInterrupt:
    proc.terminate()
'''

INTRO = """# Organism: watch a frozen core build its own organs

You give a task in a chat. A frozen 7B language model (the *core*) first checks whether it can do the task itself, then whether
an organ it already built can. If neither, it proposes a build (organ size, training rows and where they come from, time, what
it needs from you) and waits for your yes or no. On yes it writes its own scripts in a sandbox, trains a small model (an
*organ*) from scratch and submits it to a gate. Then you ask for answers.

**What to expect, honestly**

* **No trained organ is anywhere in this notebook.** The organs you see are trained live, here, by the core, in a few minutes each.
* **The three tasks were picked after seeing results**: nine everyday tasks were each built several times with fresh seeds by this same core on a T4 (the screening of 2026-12-22), and these three passed the gate most often: Dock urgency 5 of 5 builds, Facility queue 4 of 7, Parcel band 1 of 9 (0 of 4 after a fix to how the core's replies are read, which it often wrapped in a code block that was not read). The other six passed 0 or 1 times. Parcel band is the weak one and is likely to fail in front of you; a failure is shown with its gate score. Those records were made with fixed time limits and without the check-and-propose steps, which have **not been run with a real core**. A build can fail, and every attempt is shown. This demo is not the pre-registered evidence.
* **"A task of your own" is untested.** You type the task, some examples, and held-out answered and must-refuse requests; the core never sees the held-out ones and the same gate judges them. It may fail, and then the page shows the score. It was not screened.
* **The gate here is the demo's own**, with held-out and must-refuse requests kept in the server process, out of the core's reach. It is not the pre-registered gate.
* **The core is a 4-bit (AWQ) Qwen2.5-7B-Instruct**, because the full 7B does not fit one T4. Every earlier measurement used the full 7B, so this core is unmeasured.
* The 7B answering directly from the same examples does just as well on these tasks. The demo shows the core *building, certifying and then using its own small organs*, not an accuracy win.

**To run:** choose a **T4 GPU** runtime (Colab: Runtime > Change runtime type), then run the two cells below in order. Needs internet.
"""


PROMPT_INTRO = """## Get your examples written and checked by your own AI assistant

Only needed for **a task of your own** (which is experimental and can fail). You can do this while the set-up runs. Copy all of
the text below into ChatGPT, Claude or another assistant, and replace the line under **MY TASK** with your task. It will agree
the rules with you, write the examples, check the labels with you and give you four blocks to paste into the page's boxes 1
to 4. Read the lines before you paste them. This prompt has **not been tried with any assistant yet**.
"""


def prompt_markdown() -> str:
    """The notebooks' copy of the page's example prompt."""
    text = (REPO / "organism" / "demo" / "static" / "example_prompt.txt").read_text(encoding="utf-8")
    return PROMPT_INTRO + "\n```text\n" + text.replace("{TASK}", "[Describe your task here, including the exact form of the answer.]") + "```\n"


def build_notebook() -> dict:
    files = collect_files()
    check_bundle(files)
    blob, sha = pack(files)

    def code(source: str) -> dict:
        return {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
                "source": source.splitlines(keepends=True)}

    return {"nbformat": 4, "nbformat_minor": 4,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "cells": [{"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)},
                      code(UNPACK_CELL.format(blob=blob, sha=sha, root=UNPACK_DIR)),
                      {"cell_type": "markdown", "metadata": {}, "source": prompt_markdown().splitlines(keepends=True)},
                      code(RUN_CELL.format(root=UNPACK_DIR))]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "notebooks" / "organism_live_demo.ipynb"))
    args = ap.parse_args()
    nb = build_notebook()
    Path(args.out).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    files = collect_files()
    print(f"wrote {args.out}: {len(files)} files bundled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
