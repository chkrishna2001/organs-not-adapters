# PROJECT_STATE: organs-not-adapters

Last updated 2026-12-24 by making the build proposal match what gets built.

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

One run of `organism_whats_missing.ipynb` on a Colab T4 showed a proposal of size "1000" and 2,000 rows against a build of 58,912 parameters on 400 rows. Now the proposal shows the size the builder really makes (and the core is told the smallest it makes), and an organ that passes the gate but differs in size or rows from the proposal is registered only if the person accepts it. No size or row limit added; the demo holds no 1M-20M range (the builder's smallest is 58,912, the gate scores up to 300M). Tests: full suite 1402 passed, 15 skipped on Windows; the two sandbox build tests pass on Linux (one had been broken since the previous commit). Not run on a real core.

## Next task

Open the Colab link from the README on a GPU runtime, build one listed task, and record whether it registers.

## Decisions & gotchas

- Public posts link the notebooks on `main`. Do not move the `demo-basic` tag or rebuild the self-contained notebook from `main`; a test in `test_demo.py` guards both pins.
- A newer flow for visitors goes in a new notebook file.
