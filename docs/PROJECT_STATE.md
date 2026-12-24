# PROJECT_STATE: organs-not-adapters

Last updated 2026-12-24 by building the "what is missing?" flow and its notebook.

## Purpose & shape

Public code for "Organs, not adapters": a frozen LLM core builds small models (organs). Python package `organism/`, default branch `main`, tests with `python -m pytest`. See [README.md](../README.md) for setup, the live demo and what has and has not been run.

## Done

- Paper code (tag `paper-snapshot`).
- Live demo: server, page, Colab notebooks, Modal app.
- The two Colab notebooks run the basic demo (three listed tasks and a task of your own, no self-check), from tag `demo-basic` (commit `0253393`). `main` carries the newer "what is missing?" flow.

## In progress

Nothing in this repository's notes.

## Remaining

- Run the pinned notebooks on a Colab GPU.

## Last session

On `main`, the self-check is replaced: the core reads the description alone and names what is missing, the person answers, the core answers 5 requests, the person marks wrong ones; only then examples, an organ check and a proposal. New `notebooks/organism_whats_missing.ipynb`. Full suite on Windows: 1397 passed, 15 skipped; the page clicked through with a scripted core. Not run with a real core. Code fixes the number of requests (5), that one wrong answer means examples, and the order of the steps.

## Next task

Open the Colab link from the README on a GPU runtime, build one listed task, and record whether it registers.

## Decisions & gotchas

- Public posts link the notebooks on `main`. Do not move the `demo-basic` tag or rebuild the self-contained notebook from `main`; a test in `test_demo.py` guards both pins.
- A newer flow for visitors goes in a new notebook file.
