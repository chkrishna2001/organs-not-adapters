# PROJECT_STATE: organs-not-adapters

Last updated 2026-12-24 by fixing the basic demo's floors bug (tag `demo-basic-2`).

## Purpose & shape

Public code for "Organs, not adapters": a frozen LLM core builds small models (organs). Python package `organism/`, default branch `main`, tests with `python -m pytest`. See [README.md](../README.md) for setup, the live demo and what has and has not been run.

## Done

- Paper code (tag `paper-snapshot`).
- Live demo: server, page, Colab notebooks, Modal app.
- The two Colab notebooks run the basic demo (three listed tasks and a task of your own, no self-check), from tag `demo-basic-2` (`demo-basic` plus the floors fix; `demo-basic` is commit `0253393`). `main` carries the newer "what is missing?" flow.

## In progress

Nothing in this repository's notes.

## Remaining

- Run the pinned notebooks on a Colab GPU.

## Last session

A Colab T4 run of the basic demo showed `starter/gatecheck.py` in tag `demo-basic` refusing its documented `--floors -1.0,...`; the core repeated it until the attempt stopped as stuck. Branch `fix/demo-basic-floors` (tag `demo-basic-2`) is `demo-basic` plus that one fix and its test; the two basic notebooks point to it. `demo-basic` is unchanged. Push the tag together with or before `main`, or the Colab notebook cannot clone. Tests at the tag: 1370 passed, 18 skipped on Windows; on Linux the fixed script scores a real tiny organ and the two sandbox build tests pass. Not run on a GPU after the fix.

## Next task

Open the Colab link from the README on a GPU runtime, build one listed task, and record whether it registers.

## Decisions & gotchas

- Public posts link the notebooks on `main`. Do not move the `demo-basic` tag or rebuild the self-contained notebook from `main`; a test in `test_demo.py` guards both pins.
- A newer flow for visitors goes in a new notebook file.
