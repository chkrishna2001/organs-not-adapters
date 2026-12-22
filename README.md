# Organs, not adapters

Code for the paper **"Organs, not adapters: a frozen 7B model that builds, trains and gates its own small models"** by Krishna Chirravuri.

A frozen "core" language model builds, trains, tests and manages a small separate model, an *organ*, for each new skill. The organ is trained from scratch, talks to the core only in text, and is registered only if it passes a deterministic gate on held-out answers and a must-refuse set that neither the core nor the training sees.

## Results

**Zenodo record:** https://zenodo.org/records/25534967 (DOI [10.5281/zenodo.25534967](https://doi.org/10.5281/zenodo.25534967))

The paper and the run records behind its numbers are in the Zenodo record, including the negative results and the limits. This repository holds code only. Read the results there, not from anything you get by running the code again: a new run is not the pre-registered run.

The task generators and their keyed-hash secrets are in `organism/eval/`, so they are public now. A new evidence run needs new tasks.

## Layout

| Path | Contents |
|---|---|
| `organism/agent/` | the sandboxed core: its actions, the jail, the simulated user, the registration gate, the starter scripts it is given |
| `organism/core/` | backends for the frozen core (local, vLLM, hosted) |
| `organism/organs/` | the organ model, tokenizer and trainer |
| `organism/loop/` | earlier harness-driven versions of the lifecycle |
| `organism/eval/` | task generators and the simulated user for earlier runs |
| `organism/guide/` | the guides the core can read |
| `organism/configs/` | core, organ and threshold settings |
| `organism/tests/` | tests |
| `scripts/` | the development run, the controls, the post-run audit, the run watcher and the Kaggle launchers |

Not included: the scripts for the cost timing, the organ reuse test and the hosted-core run's serving setup, and the demo notebooks.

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

## Tests

```bash
python -m pytest
```

Some tests belong to code or data that is not in this repository (the web demo, the episode drivers and early experiments) and fail here for that reason. The sandbox tests need Linux and root.

## Licence

Apache-2.0. See `LICENSE` and `NOTICE`.
