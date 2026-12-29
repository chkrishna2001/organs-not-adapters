# Organs, not adapters

Code for the paper **"Organs, not adapters: a frozen 7B model that builds, trains and gates its own small models"** by Krishna Chirravuri.

A frozen "core" language model builds, trains, tests and manages a small separate model, an *organ*, for each new skill. The organ is trained from scratch, talks to the core only in text, and is registered only if it passes a deterministic gate on held-out answers and a must-refuse set that neither the core nor the training sees.

## Results

**Paper page:** https://krishna.chirravuris.com/papers/organs-not-adapters/ ([all papers](https://krishna.chirravuris.com/papers/))

**Zenodo record:** https://zenodo.org/records/25534967 (DOI [10.5281/zenodo.25534967](https://doi.org/10.5281/zenodo.25534967))

The paper and the run records behind its numbers are in the Zenodo record, including the negative results and the limits. This repository holds code only. Read the results there, not from anything you get by running the code again: a new run is not the pre-registered run.

The task generators and their keyed-hash secrets are in `organism/eval/`, so they are public now. A new evidence run needs new tasks.

## Layout

| Path | Contents |
|---|---|
| `organism/agent/` | the sandboxed core: its actions, the jail, the simulated user, the registration gate, the starter scripts it is given |
| `organism/core/` | backends for the frozen core (local, vLLM, hosted) |
| `organism/demo/` | the live demo (server, page, notebook builder) |
| `organism/organs/` | the organ model, tokenizer and trainer |
| `organism/loop/` | earlier harness-driven versions of the lifecycle |
| `organism/eval/` | task generators and the simulated user for earlier runs |
| `organism/guide/` | the guides the core can read |
| `organism/configs/` | core, organ and threshold settings |
| `organism/tests/` | tests |
| `scripts/` | the development run, the controls, the post-run audit, the run watcher and the Kaggle launchers |

`ui/` holds two earlier local demo pages. Not included: the scripts for the cost timing, the organ reuse test and the hosted-core run's serving setup, and older notebooks that needed a private repository.

## Install

Python 3.11 or newer.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Run

The sandbox needs Linux and root. Run commands from the repository root with `PYTHONPATH=.`.

Offline check on a CPU, with a scripted core in place of a model. It exercises the plumbing and says nothing about any model:

```bash
python scripts/agent_dev_run.py --out /tmp/e2e --scripted --minutes 10
```

With the frozen 7B (`qwen2.5-7b` in `organism/configs/core.yaml`) on GPUs; this also needs `pip install vllm`. The paper's runs used two T4 GPUs:

```bash
python scripts/agent_dev_run.py --out runs/agent_dev --minutes 200
```

The controls (direct answer, and a fixed pipeline), offline:

```bash
python scripts/controls_run.py --out /tmp/c --runs facility_queue:r1 --smoke
```

`scripts/kaggle_push_agent_dev.py` and `scripts/kaggle_push_controls.py` run the same on Kaggle with your own account (`--owner`, `KAGGLE_API_TOKEN`). They embed files from the last git commit.

Hosted-core entries in `core.yaml` whose address is `example.invalid` are placeholders: put your own OpenAI-compatible endpoint there.

## Live demo

A chat page in which the core builds an organ for one of three listed tasks, or for a task of your own, then routes and answers requests with it. Development work, **not part of the paper and not evidence**. It also changes the core loop (`organism/agent/`); the code as it stood before the demo was added is the tag `paper-snapshot`.

The listed tasks (dock_urgency, facility_queue, parcel_band) are the three that passed most often in an earlier screening, so they are not a fair sample, and the stand-in user is the task generator.

| Setup | Tested | Result or status |
|---|---|---|
| Modal, Llama 3.3 70B (4-bit) core, the three listed tasks | yes, one launch each (2026-12-22) | 3 of 3 built and registered; 11 of 12 chat requests right, 3 of 3 not-built requests refused |
| Modal, same core, tasks of your own | yes, 4 runs (2026-12-22); **not working yet** | **0 of 4 passed**. The example files were written by an AI assistant, not independent data |
| 4-bit Qwen2.5-7B core on one T4 (on Kaggle, standing in for Colab) | yes (2026-12-21 and 22) | fresh builds passed: dock_urgency 5 of 5, facility_queue 4 of 7, **parcel_band 1 of 9 (0 of 4 after the reply-reading fix)** |
| The Colab notebook on Colab itself | **this build: no** | an earlier version run by the author built a working dock_urgency organ; a task of their own did not pass (reported by the author, not recorded). The notebook uses the 7B, not Modal, and cannot hold the 70B |
| Hosted OpenAI-compatible API as the core | **no** | only a local fake server in the unit tests |

- **Colab, any GPU:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chkrishna2001/organs-not-adapters/blob/main/notebooks/organism_colab_gpu.ipynb) `notebooks/organism_colab_gpu.ipynb`. It downloads the tag `demo-basic-2` of this repository (the basic demo: you pick a task, or type your own, and the core builds an organ for it, with no self-check first) and picks a core by GPU memory: 7B 4-bit from 14 GB, 14B 4-bit from 21 GB, Llama 70B 4-bit from 75 GB, or your choice. Only the 7B 4-bit has been run on the GPU size the notebook would use it on, and on Kaggle, not Colab. The table inside the notebook says what was run.
- **The core says what is missing** (the code on `main`: the server, the Modal app below and `notebooks/organism_whats_missing.ipynb`, not the two basic notebooks). It reads the task description alone and names what it leaves out; you answer or say it does not matter. It answers five requests and you mark the wrong ones. None wrong: it does the task itself (**Build anyway** is still offered). One wrong, or you can only show the missing piece: examples are handed over, an existing organ is checked, and it proposes a build that waits for your yes. The core chooses size and rows again while it builds; if the finished organ differs from the proposal in either, you are shown both and asked before it is used. The question itself was tried once on the 4-bit 7B (13 short tasks): it named the gap in all 5 that had one and also flagged 2 of 5 complete ones. **The flow has not been run with a real core**, only with a scripted one. It replaces an earlier step on `main` that asked the core whether it could do the task; on a free Colab T4 it said yes every time.
- A build has **no time limit** and no single command has one; press **Stop** to end it. If the core gives up, the build ends. If it gets stuck repeating itself, it starts again. When it asks you for more examples it waits until you answer, and takes however many you give.
- The pass counts above were measured earlier, with fixed time limits and without the steps of "The core decides". The code behind the paper's runs is the `paper-snapshot` tag.
- **Colab, T4, self-contained:** `notebooks/organism_live_demo.ipynb` carries the `demo-basic-2` code inside itself. To rebuild it, run `python -m organism.demo.notebook` in a checkout of that tag, not of `main`.
- **Your own Modal account, with a bigger core:** one command, `modal deploy deploy/modal_app.py` with your own access code; see [deploy/README.md](deploy/README.md). It costs money, and this app has **not been deployed or run**. (`scripts/modal_demo_run.py` is the script behind the earlier Modal runs.)
- **Your own endpoint (untested):** `python -m organism.demo.server --core-url https://<host>/v1 --core-model <id>`, key on stdin. The sandbox needs a Linux root machine with a GPU.

## Tests

```bash
python -m pytest
```

Three tests of the Kaggle watcher need a helper tool that is not in this repository and are skipped. The Modal app also needs `pip install modal`. The sandbox tests need Linux and root.

## Licence

Apache-2.0. See `LICENSE` and `NOTICE`.
