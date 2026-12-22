# Guide: building an organ from a user's examples

You teach a small model (an organ, trained from scratch, 1M to 20M parameters) one task from the examples a user gives. The organ knows
only what the examples show. It can learn tasks where the answer follows from the input text by a rule: classify, route, extract,
reformat, check, apply a company rule. It cannot learn tasks that need facts the input does not contain, open-ended writing, or
multi-step reasoning. Evidence tools show measured facts at your decisions; use them. You decide.

## 1. Ask for the cases first
1. Restate the task in one line. If it needs knowledge the input does not hold, go to step 9.
2. Draft a case checklist. Categories: every output label or form; each branch of the rule; each input format and shape (field order,
   separators, case, units, language); kinds of value (names, numbers, dates, list members); edges (empty, shortest, longest, a leading
   zero, a value at a threshold); noise (typos, extra words, missing fields); refusals (out of scope, malformed, another operation).
3. Write each rule you believe as one line. Where you cannot decide, write a question. Never guess an answer to a question.
4. Ask the user for one example per case: an input and the exact output they want. Show the checklist and mark which cells are empty.
5. Ask for real inputs without answers too (a handful pasted from their real work). They show cases you did not think of.
6. A very simple task (one rule, two or three cases) needs only a few examples. Otherwise do not start training before every cell has an
   example or the user has marked it not applicable.

## 2. Keep answers back to measure with
7. Ask for extra answers that no labelling and no training will see (kept back). They are the only honest test of your labels.
   Say how many you ask for and what they let you conclude; the tool shows the accuracy and its lower bound.
8. When two ways of labelling agree on every worked example but differ on another input, that input is the best question to put to
   the user. Ask it.

## 3. Too hard? Say so
9. Before training, check whether each held-out answer can be given from the input alone. If answers depend on facts not in the input, or
   the user's answers disagree with each other, the task is beyond a small organ from scratch. Before you refuse: test a second labelling
   method on the kept-back answers; look at the volume and training evidence the tools show. Refuse honestly: say what you tried,
   what the scores were, and what the user could supply to change the answer.

## 4. Make varied inputs
10. Your inputs must cover every case in the checklist, not only the easy ones. Vary each axis you listed (format, length, value kinds,
    wording, noise) rather than rewording one example. Prefer the user's real inputs wherever they exist.
11. Remove duplicates. Read the pool report (label shares, coverage per axis and per case) and fill thin cases and unseen values. Keep user
    items, confirmed items and your own invented items apart in every count.

## 5. Label by reading
12. Label each input by reading it yourself, applying the rules from your checklist. A labelling program may be used only after it is scored
    on user answers it was not written from; agreement with the examples it was written from says nothing about other inputs.
13. Score every labelling on the kept-back answers and on every case (not only in total). Read the label counts: one label for most inputs is a
    warning. Look for quiet format changes (dropped leading zero, case, rounding, date form).
14. Review the suspect-label list the tools give (items a trial organ keeps getting wrong, or labels the methods disagree on). Ask the user
    about the top items. Do not delete them silently.

## 6. Volume, size and settings from the evidence
15. Decide data volume, organ size, learning rate and epochs from what the tools show for this task: the score against data volume, the
    probe results at different settings, the cost in time and memory. Change one thing at a time, so the cause stays readable.
16. A flat start in a volume curve does not show the task is unlearnable. Read the last two points' slope, not a forecast.
17. A single training near the edge of passing can go either way with the seed. Retraining with another seed is an option; so is more data.
18. If an organ fits its own training examples but fails on new inputs, it needs more varied data. If it fails on its own examples too, it
    needs more training or a different size or rate.

## 7. Keep asking until the case list is closed
19. Ask again whenever: a case has a miss on the kept-back answers; two labelling methods disagree; a real input fits no case; a refusal kind
    has no example; the volume curve is still rising.
20. The case list is complete when all of these hold: every cell has an example or "not applicable"; no question is open; a new batch of
    the user's real inputs adds no new case (the tool shows how many cases were hit once: many singletons mean more cases exist); the
    kept-back answers are right in every case; every refusal kind has an example.
21. Stop asking and train when step 20 holds and the evidence tools show no gap. If the user cannot supply more, say what is missing and
    what that limits, and continue only on what you have.
22. State to the user, in plain words, what you need next and why, with the number of items. Each answer should leave them with less to do.
