"""Prompts of the organ population review (development phase before Ep105, organ_population_dev.md). Kept apart from
prompts.py so that parallel work on prompts.py does not collide; every template here states facts and options only and
suggests no action.
"""
from __future__ import annotations

PROMPTS_POPULATION_VERSION = "population-dev-2026-12-08"

_PREAMBLE = (
    "You manage a population of organs: small trained models, each answering one kind of user request. For every user "
    "request, the router (you, reading each organ's card) sends it to at most one organ, and the organ's answer reaches "
    "the user only if it passes that organ's answer check; a request no organ takes gets no answer. Traffic is counted in "
    "windows, consecutive periods of user requests; window {last} is the most recent. After every answer the user says "
    "whether it was right or wrong, and the user says so when a request they expected answered got no answer. You are "
    "reviewing the organ \"{name}\" ({status}). You can look at more evidence, ask the user, or act on this organ; code "
    "carries out exactly the action you choose. A new or changed organ only goes into service after it passes the "
    "registration gate and the user's own held-out checks, which you never see.")

REVIEW_TEMPLATE = _PREAMBLE + """

Population now:
{overview}
{shown}
Choose EXACTLY ONE next action for the organ "{name}". Output EXACTLY one letter and nothing else.

Options:
{options}

Output (one letter):
"""

ASK_COUNT_TEMPLATE = _PREAMBLE + """

Population now:
{overview}
{shown}
You chose to ask the user for the right answers to the requests listed under "Near requests" above, taken in the order listed ({available} listed). How many of them, from {low} to {high}, do you show the user?"""

EXTEND_COUNT_TEMPLATE = _PREAMBLE + """

Population now:
{overview}
{shown}
You chose to extend the organ "{name}". A new organ of the same size is trained on its training data ({n_train} examples) plus added requests: requests from user traffic whose nearest card is "{name}" (except requests that were refused without complaint from the user), then unlabelled requests the user supplied. You label them from its seed examples and the user's answers; requests the user answered keep the user's answer. Training settings are chosen by you as for any training. The card, its answer check and its floor stay as they are.
{pool_text}
How many requests, from {low} to {high}, are labelled and added (traffic first, newest first, then the supplied ones in order)?"""

# option texts: facts about what code does, nothing about which to choose
LOOK_USAGE = "look at how many requests reached \"{name}\", window by window"
LOOK_SCORES = "look at the user's feedback on \"{name}\", window by window"
LOOK_OVERLAPS = "look at requests that the card of \"{name}\" and another organ's card both said YES to"
LOOK_NEAR = ("look at recent requests whose nearest card is \"{name}\" and that got a wrong answer or no answer, with "
             "\"{name}\"'s own reply to each")
ASK = ("ask the user for the right answers to some of the near requests listed above (you say how many); the user "
       "answers each or says it should be refused")
KEEP = "keep \"{name}\" serving as it is"
RETIRE = ("retire \"{name}\": its card leaves routing, its trained model is kept, and it can be restored later")
EXTEND = ("extend \"{name}\": train a new organ of the same size on its training data plus labelled near requests (you "
          "say how many); it replaces \"{name}\" only if it passes the registration gate and the user's held-out checks "
          "for \"{name}\", and no other serving organ that met the user's checks stops meeting them; otherwise "
          "\"{name}\" stays as it is")
SPAWN = ("spawn a new organ: learn a new skill from the user's answers above, as for any new skill (data, size, "
         "training, gate, card and the user's checks); \"{name}\" stays as it is")
RESTORE = "restore \"{name}\": put its card back into routing"
LEAVE_RETIRED = "leave \"{name}\" retired"

# 2026-12-08: the core may rewrite a serving organ's card (organ_population_dev.md, section 9)
LOOK_UNROUTED = ("look at recent requests whose nearest card is \"{name}\" and that no organ took, with how close each was "
                 "to the card and \"{name}\"'s own reply to each")
UPDATE_CARD = ("rewrite the card of \"{name}\" (you write the new text); it replaces the current card only if it passes "
               "the routing test and the user's held-out checks; otherwise the current card stays")

UPDATE_CARD_TEMPLATE = _PREAMBLE + """

Population now:
{overview}
{shown}
You chose to rewrite the card of "{name}". The router is a frozen language model: for each user request it reads one card at a time and answers YES or NO. These are the router's instructions:
---
{router_instructions}
---
The router sees a card in this layout:
- name: <organ name>
  description: <text>
  example_queries: <list of requests>
  io_format: <text>

The current card of "{name}":
{card}

The new card replaces the current one only if fixed code finds all of this, running the production routing over every serving card with the new card in place of the current one: the {n_own} requests the current card was tested with go to "{name}" at least as often as with the current card; no request another serving card was tested with ({n_other} in all) goes to "{name}" unless it already did; the {n_negative} requests from traffic that the user expected no answer to go to no organ at least as often; and then every serving organ still passes the user's held-out checks. Otherwise the current card stays, and you are told which condition failed. You will also be told how many of the requests listed above that the user expected answered would now go to "{name}"; that count does not decide anything.

Question: what new card do you write for "{name}"? The card is one JSON object with exactly these keys: "description" (a string), "example_queries" (a list of exactly 3 strings) and "io_format" (a string)."""

CARD_REASON_REQUEST = ("Before writing the card, write your reasoning about this question in plain text, in at most 200 "
                       "words. You will be asked for the card afterwards.")
CARD_FINAL = "\nYour reasoning about this question:\n{reasoning}\n\nNow write the card. Output only the JSON object.\n"
