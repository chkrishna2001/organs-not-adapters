# PROJECT_STATE: organs-not-adapters

Last updated 2026-12-24 by pinning the public notebooks to the basic demo.

## Purpose & shape

Public code for "Organs, not adapters": a frozen LLM core builds small models (organs). Python package `organism/`, default branch `main`, tests with `python -m pytest`. See [README.md](../README.md) for setup, the live demo and what has and has not been run.

## Done

- Paper code (tag `paper-snapshot`).
- Live demo: server, page, Colab notebooks, Modal app.
- The two Colab notebooks run the basic demo (three listed tasks and a task of your own, no self-check), from tag `demo-basic` (commit `0253393`). `main` carries the newer check-then-propose flow.

## In progress

Nothing in this repository's notes.

## Remaining

- Run the pinned notebooks on a Colab GPU.

## Last session

Pinned `notebooks/organism_colab_gpu.ipynb` to `demo-basic` and restored `notebooks/organism_live_demo.ipynb` to that tag's version. `test_demo.py` and `test_modal_app.py` on `main`: 52 passed, 2 skipped. `test_demo.py` in a fresh clone of the tag: 30 passed, 2 skipped. No GPU run.

## Next task

Open the Colab link from the README on a GPU runtime, build one listed task, and record whether it registers.

## Decisions & gotchas

- Public posts link the notebooks on `main`. Do not move the `demo-basic` tag or rebuild the self-contained notebook from `main`; a test in `test_demo.py` guards both pins.
- A newer flow for visitors goes in a new notebook file.
