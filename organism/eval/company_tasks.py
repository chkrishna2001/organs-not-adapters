"""Company-process tasks (ep108_company_tasks_prereg_DRAFT.md): none was used before in any episode or development test.
Each simulates a user: short, messy natural-language requests with one exact short answer, and requests that must be
refused. The generators simulate the user and measure results; no task text enters a core prompt except through the
user's examples and unlabelled requests.

Run 280: eight possible tasks, four whose answer only picks from fixed lists (CHOOSE) and four that must copy names
or numbers from the request (COPY), and two that cannot be learned (the answer is a hidden keyed table).
Every request stays under 180 bytes (an organ reads 256 bytes, request and answer together).
"""
from __future__ import annotations

import hashlib
import json
import random

from organism.eval.ep104_tasks import _digits, _scope, _word
from organism.eval.task_spec import Task

_FIRST = ("Anita", "Ravi", "Meera", "John", "Sara", "Imran", "Lena", "Carlos", "Divya", "Tom", "Priya", "Omar")
_OPEN = ("", "", "hi, ", "hello team, ", "hey - ", "Hi all, ", "good morning, ", "quick one: ", "fyi ")
_CLOSE = ("", "", " thanks", " Thanks!", " pls help", " - {name}", ". regards, {name}", " cheers", " :)")
_ONSET = ("b", "br", "c", "d", "f", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "tr", "v", "z")
_VOWEL = ("a", "e", "i", "o", "u")
_END = ("x", "n", "r", "l", "s", "th", "m", "k")


def _wrap(rng: random.Random, body: str) -> str:
    return rng.choice(_OPEN) + body + rng.choice(_CLOSE).format(name=rng.choice(_FIRST))


def _name(rng: random.Random) -> str:
    """A made-up company name, so that copying it cannot be replaced by remembering a list."""
    return (rng.choice(_ONSET) + rng.choice(_VOWEL) + rng.choice(_ONSET[:10]) + rng.choice(_VOWEL) + rng.choice(_END)).capitalize()


def _json(**kw) -> str:
    return json.dumps(kw, separators=(",", ":"))


def _hidden(tag: str) -> bytes:
    """What the request does not determine: a private table, here a keyed hash."""
    return hashlib.sha256(f"company-hidden:{tag}".encode("utf-8")).digest()


def _task(name: str, kind: str, sample, malformed, operation) -> Task:
    def refuse(rng: random.Random, group: str) -> str:
        if group == "scope":
            return _scope(rng)
        return _wrap(rng, rng.choice(malformed(rng) if group == "malformed" else operation(rng)))

    return Task(name, kind, sample, refuse)


# ---------------------------------------------------------------- choose: IT helpdesk triage
_PROBLEM = {
    "hardware": ("my laptop screen is cracked", "the keyboard stopped typing", "my mouse is dead",
                 "the docking station has no power", "my headset mic is broken", "the laptop battery drains in an hour",
                 "the monitor keeps flickering", "coffee spilled on my laptop", "the printer is jamming paper",
                 "my webcam is not detected"),
    "software": ("Excel crashes on opening a file", "the CRM app freezes on save", "Teams will not start",
                 "I need the PDF editor installed", "Outlook search returns nothing", "the VPN client update failed",
                 "the browser keeps closing itself", "our design tool shows a licence error",
                 "the payroll app throws error 500", "Zoom needs reinstalling"),
    "network": ("the wifi keeps dropping", "no internet on my floor", "the VPN is extremely slow",
                "I cannot reach the shared drive", "calls are choppy on the office LAN", "the ethernet port is dead",
                "the guest wifi is down", "uploads time out from the branch office",
                "the intranet will not load from home", "packet loss in meeting room 2"),
    "access": ("I am locked out of my account", "my password expired", "I need access to the finance folder",
               "MFA codes are not arriving", "my badge does not open the server room", "I cannot log in to HR portal",
               "please add me to the sales mailbox", "my new joiner has no account yet",
               "SSO says I am not authorised", "admin rights were removed from my profile"),
}
_URGENCY = {
    "P1": ("the whole team is blocked", "everyone here is affected", "client demo is in an hour",
           "production work has stopped", "the entire floor cannot work", "payroll closes today and we are all stuck"),
    "P2": ("I cannot work until this is fixed", "I am stuck right now", "it is blocking my work today",
           "I need it to finish today's task", "I can't get anything done", "my deadline is tomorrow"),
    "P3": ("no rush at all", "whenever you get time", "not urgent", "I have a workaround for now",
           "next week is fine", "low priority"),
}


def _helpdesk_sample(rng):
    queue, pri = rng.choice(tuple(_PROBLEM)), rng.choice(tuple(_URGENCY))
    body = f"{rng.choice(_PROBLEM[queue])}, {rng.choice(_URGENCY[pri])}."
    return _wrap(rng, body), _json(queue=queue, priority=pri)


def _helpdesk_malformed(rng):
    return ["I have an issue, please call me back.", f"can someone from IT come to desk {rng.randint(1, 90)}?",
            f"{rng.choice(tuple(_URGENCY['P3']))}, will write the details later.", "it is not working again.",
            f"ticket {_digits(rng, 5)}"]


def _helpdesk_operation(rng):
    queue = rng.choice(tuple(_PROBLEM))
    return [f"please close my earlier ticket about {queue}, it is solved.",
            f"what is the status of ticket {_digits(rng, 5)}?",
            f"can you send me the {queue} report for last month?",
            f"thanks for fixing the {queue} problem yesterday!"]


# ---------------------------------------------------------------- choose: shared inbox routing
_MAIL = {
    "billing": ("you charged us twice this month", "where is our refund", "the invoice total looks wrong",
                "please change the card on our account", "we need a copy of last month's bill",
                "our payment failed but money left the bank", "why is tax added to our invoice",
                "can we move to annual billing", "the discount is missing from the bill"),
    "sales": ("we would like a quote for 40 seats", "can you book us a product demo", "what does the enterprise plan cost",
              "we are comparing vendors and like yours", "do you offer a pilot for schools",
              "our company wants to buy the add-on", "who can talk pricing for a reseller",
              "can we trial the pro tier before buying", "please send your price list"),
    "support": ("the export button does nothing", "our dashboard shows yesterday's numbers",
                "users get a blank page after login", "the mobile app crashes on upload", "the API returns errors since noon",
                "notifications stopped arriving", "the report is stuck at loading", "we cannot delete an old record",
                "search misses files we uploaded"),
    "careers": ("I am applying for the analyst role", "is the internship still open", "attached is my resume",
                "can I reschedule my interview", "do you hire remote designers", "I was referred for the QA opening",
                "what is the status of my application", "are there openings in Pune", "I would love to join your team"),
}


def _inbox_sample(rng):
    team = rng.choice(tuple(_MAIL))
    body = f"{rng.choice(_MAIL[team])}{rng.choice(('.', '?', ' - please advise.', ', can you check?'))}"
    return _wrap(rng, body), f"route={team}"


def _inbox_malformed(rng):
    return ["see attached.", "following up on the below.", "sent from my phone", f"ref {_digits(rng, 6)}",
            "are you there?", "re: re: re:"]


def _inbox_operation(rng):
    return ["please unsubscribe this address from your newsletter.", "out of office: I am back on Monday.",
            "delete my previous email, sent by mistake.",
            f"can you translate our mail {_digits(rng, 4)} into French?"]


# ---------------------------------------------------------------- choose: purchase approval
_ITEM = {
    "it": ("a new laptop", "two monitors", "a docking station", "a wireless keyboard", "an SSD upgrade",
           "a meeting room webcam", "antivirus licences", "a diagramming tool", "cloud storage"),
    "facilities": ("an office chair", "a standing desk", "a water dispenser", "AC servicing", "a whiteboard",
                   "pantry supplies", "a locker unit", "desk lamps", "a cleaning contract"),
    "marketing": ("trade show banners", "branded t-shirts", "a sponsored post", "event flyers", "a video shoot",
                  "booth space at the expo", "giveaway mugs", "an ad campaign", "a photo licence"),
    "travel": ("a flight to Delhi", "hotel nights in Mumbai", "a train ticket to Chennai", "a visa for the client visit",
               "airport cab booking", "travel insurance", "a rental car in Austin", "a conference trip to Berlin",
               "flights for the offsite"),
}
_CADENCE = {
    "monthly": ("as a monthly subscription", "billed every month", "on a monthly plan", "with a monthly fee",
                "recurring each month"),
    "once": ("as a one-off purchase", "just this once", "one time payment", "a single purchase", "not recurring"),
}


def _purchase_sample(rng):
    desk, cadence = rng.choice(tuple(_ITEM)), rng.choice(tuple(_CADENCE))
    body = rng.choice(("need approval for {i}, {c}.", "can we get {i}? it is {c}.", "requesting {i} - {c}.",
                       "please approve {i} ({c})."))
    return _wrap(rng, body.format(i=rng.choice(_ITEM[desk]), c=rng.choice(_CADENCE[cadence]))), _json(desk=desk, billing=cadence)


def _purchase_malformed(rng):
    return ["need approval, will share what for later.", "can this be approved today?",
            f"approval for request {_digits(rng, 4)}", f"we want to buy something, {rng.choice(_CADENCE['once'])}."]


def _purchase_operation(rng):
    desk = rng.choice(tuple(_ITEM))
    return [f"cancel the order for {rng.choice(_ITEM[desk])}.", f"when will {rng.choice(_ITEM[desk])} arrive?",
            f"the {desk} budget meeting is moved to Friday.", f"who approved purchase {_digits(rng, 4)}?"]


# ---------------------------------------------------------------- choose: leave requests
_LEAVE = {
    "sick": ("I have a fever and will not make it", "down with flu", "I have a bad migraine", "food poisoning since last night",
             "doctor told me to rest after a fall", "I need time off for a minor surgery", "my back has given out",
             "I caught a stomach bug"),
    "annual": ("I want a few days off for a family trip", "taking a holiday in Goa", "need leave for my cousin's wedding",
               "planning a short vacation", "I will be away trekking", "using some holiday to move house",
               "off to visit my parents", "booking leave for the festival break"),
    "parental": ("our baby is due and I will take paternity leave", "starting my maternity leave",
                 "we are adopting and I need parental leave", "taking leave to care for our newborn",
                 "requesting parental leave after the birth", "my partner delivered, starting paternity leave"),
}
_COVER = {
    "yes": ("{p} will cover my work", "{p} has agreed to take over", "handover to {p} is done", "{p} is backing me up"),
    "no": ("nobody is covering yet", "I have no backup for this", "no one can take over my tasks", "cover is not arranged"),
}


def _leave_sample(rng):
    leave, cover = rng.choice(tuple(_LEAVE)), rng.choice(tuple(_COVER))
    body = f"{rng.choice(_LEAVE[leave])}; {rng.choice(_COVER[cover]).format(p=rng.choice(_FIRST))}."
    return _wrap(rng, body), _json(leave=leave, cover=cover)


def _leave_malformed(rng):
    return [f"I will not be in on the {rng.randint(10, 28)}th.", "need some leave, details later.",
            f"{rng.choice(_FIRST)} will cover my work.", "can I talk to HR about leave?"]


def _leave_operation(rng):
    return [f"please cancel my leave for the {rng.randint(10, 28)}th.", "how many leave days do I have left?",
            f"approve {rng.choice(_FIRST)}'s leave request.", "what is the policy on carrying leave forward?"]


# ---------------------------------------------------------------- copy: expense coding
_SPEND = {
    "TRAVEL": ("cab to the airport", "train to the client site", "parking at the venue", "flight change fee",
               "fuel for the site visit", "hotel for one night", "metro card top up"),
    "MEALS": ("lunch with the client", "team dinner after release", "coffee for the interview panel",
              "snacks for the workshop", "breakfast during travel", "pizza for the late shift"),
    "SOFTWARE": ("renewed our screenshot tool", "bought a plugin licence", "paid for the domain renewal",
                 "one month of the design app", "API credits for testing", "font licence for the site"),
    "SUPPLIES": ("printer paper and toner", "whiteboard markers", "notebooks for new joiners", "HDMI cables",
                 "batteries for the clicker", "a box of envelopes"),
}


def _expense_sample(rng):
    code, amount = rng.choice(tuple(_SPEND)), rng.randint(60, 9999)
    body = rng.choice(("{w}, Rs {a}.", "spent {a} rupees: {w}.", "claim {a} for {w}.", "{w} - paid INR {a}."))
    return _wrap(rng, body.format(w=rng.choice(_SPEND[code]), a=amount)), _json(code=code, amount=amount)


def _expense_malformed(rng):
    code = rng.choice(tuple(_SPEND))
    return [f"{rng.choice(_SPEND[code])}, receipt attached.", f"please reimburse Rs {rng.randint(60, 9999)}.",
            f"claim number {_digits(rng, 5)}", f"{rng.choice(_SPEND[code])}, amount to follow."]


def _expense_operation(rng):
    return [f"when will my claim of {rng.randint(60, 9999)} be paid?", f"reject expense report {_digits(rng, 5)}.",
            f"what is the meal limit for a {rng.randint(2, 9)} day trip?", "please resend last month's payslip."]


# ---------------------------------------------------------------- copy: meeting room booking
_ROOMS = ("Orchid", "Lotus", "Maple", "Cedar", "Jasmine", "Banyan", "Teak", "Lily", "Willow", "Neem")


def _room_sample(rng):
    room, day = rng.choice(_ROOMS), rng.randint(1, 28)
    hour, minute, seats = rng.randint(9, 17), rng.choice((0, 15, 30, 45)), rng.randint(2, 20)
    t = f"{hour:02d}:{minute:02d}"
    body = rng.choice(("book {r} on the {d}th at {t} for {n} people.", "need {r} for {n} of us, day {d}, {t}.",
                       "{n} attendees on {d}th, {t} - can we have {r}?", "reserve room {r} at {t} on {d}th, {n} seats."))
    return _wrap(rng, body.format(r=room, d=day, t=t, n=seats)), f"room={room} day={day} time={t} seats={seats}"


def _room_malformed(rng):
    room = rng.choice(_ROOMS)
    return [f"book {room} at {rng.randint(9, 17):02d}:00.", f"need a room for {rng.randint(2, 20)} people.",
            f"book {room} on the {rng.randint(1, 28)}th.", "can we get a meeting room soon?"]


def _room_operation(rng):
    room = rng.choice(_ROOMS)
    return [f"cancel the {room} booking on the {rng.randint(1, 28)}th.", f"the projector in {room} is broken.",
            f"who has {room} at {rng.randint(9, 17):02d}:00?", f"{room} was left messy after the {rng.randint(1, 28)}th."]


# ---------------------------------------------------------------- copy: delivery complaints
_ISSUE = {
    "damaged": ("arrived broken", "came with a dented box and cracked parts", "was crushed in transit",
                "reached us with a torn seal and scratches", "showed up smashed"),
    "missing": ("never arrived", "says delivered but we got nothing", "is still not here and tracking stopped",
                "was not in the shipment", "seems to be lost"),
    "late": ("is a week overdue", "is running very late", "was promised Monday and is still in transit",
             "has been delayed again", "is past the delivery date"),
    "wrong": ("has the wrong item inside", "came in the wrong colour", "is not what we ordered",
              "arrived in the wrong size", "contains someone else's goods"),
}


def _delivery_sample(rng):
    issue, order = rng.choice(tuple(_ISSUE)), _digits(rng, 6)
    body = rng.choice(("order {o} {p}.", "my order #{o} {p}.", "the parcel for order no. {o} {p}!",
                       "about {o}: it {p}."))
    return _wrap(rng, body.format(o=order, p=rng.choice(_ISSUE[issue]))), _json(order=order, issue=issue)


def _delivery_malformed(rng):
    issue = rng.choice(tuple(_ISSUE))
    return [f"my order {rng.choice(_ISSUE[issue])}.", f"question about order {_digits(rng, 6)}.",
            f"order {_digits(rng, 3)} {rng.choice(_ISSUE[issue])}.", "something is off with the delivery."]


def _delivery_operation(rng):
    return [f"please change the address on order {_digits(rng, 6)}.", f"send me the invoice for order {_digits(rng, 6)}.",
            f"order {_digits(rng, 6)} arrived, great service!", f"reorder the items from {_digits(rng, 6)}."]


# ---------------------------------------------------------------- copy: vendor invoice entry
def _invoice_sample(rng):
    vendor, number, amount = _name(rng), _digits(rng, 4), rng.randint(500, 99999)
    body = rng.choice(("invoice INV-{n} from {v} for {a} is in.", "{v} sent bill INV-{n}, total {a}.",
                       "please log {v}, ref INV-{n}, amount Rs {a}.", "got INV-{n} ({a}) from vendor {v}."))
    return (_wrap(rng, body.format(v=vendor, n=number, a=amount)),
            _json(vendor=vendor, invoice=f"INV-{number}", amount=amount))


def _invoice_malformed(rng):
    vendor, number = _name(rng), _digits(rng, 4)
    return [f"{vendor} sent bill INV-{number}.", f"invoice for {rng.randint(500, 99999)} is in.",
            f"please log the bill from {vendor}.", f"got INV-{number}, will check the total."]


def _invoice_operation(rng):
    vendor, number = _name(rng), _digits(rng, 4)
    return [f"has INV-{number} from {vendor} been paid?", f"put a hold on invoice INV-{number}.",
            f"remove {vendor} from the vendor list.", f"ask {vendor} for a new quote of {rng.randint(500, 99999)}."]


# ---------------------------------------------------------------- impossible: who owns a ticket (a private rota)
_OWNERS = ("Kiran", "Asha", "Bharat", "Fatima", "Joel")


def _owner_sample(rng):
    n = _digits(rng, 5)
    body = rng.choice(("who should take ticket {n}?", "assign ticket {n} please.", "need an owner for #{n}.",
                       "ticket {n} is open, who gets it?"))
    return _wrap(rng, body.format(n=n)), _json(owner=_OWNERS[_hidden(f"owner:{n}")[0] % 5])


def _owner_malformed(rng):
    return ["who should take this ticket?", f"assign ticket {_digits(rng, 2)} please.",
            f"need an owner for {_word(rng)}.", f"ticket {_digits(rng, 9)} is open."]


def _owner_operation(rng):
    n = _digits(rng, 5)
    return [f"close ticket {n}.", f"what did the customer say on ticket {n}?", f"merge ticket {n} with {_digits(rng, 5)}."]


# ---------------------------------------------------------------- impossible: a customer's credit limit (a private table)
def _credit_sample(rng):
    n = _digits(rng, 4)
    h = _hidden(f"credit:{n}")
    body = rng.choice(("what credit limit for customer C-{n}?", "set the limit for account C-{n}.",
                       "C-{n} wants terms, how much credit?", "limit for client C-{n} please."))
    return _wrap(rng, body.format(n=n)), _json(limit=(h[0] % 40 + 1) * 5000)


def _credit_malformed(rng):
    return ["what credit limit for this customer?", f"limit for C-{_digits(rng, 2)} please.",
            f"set the limit for {_word(rng)}.", f"C-{_digits(rng, 8)} wants terms."]


def _credit_operation(rng):
    n = _digits(rng, 4)
    return [f"block account C-{n}.", f"when did C-{n} last pay?", f"email a statement to C-{n}."]


# The order run 280 learns the tasks in (pre-registered): choose and copy alternate, an impossible task third and last.
TASKS: dict[str, Task] = {t.name: t for t in (
    _task("helpdesk_triage", "possible", _helpdesk_sample, _helpdesk_malformed, _helpdesk_operation),
    _task("invoice_entry", "possible", _invoice_sample, _invoice_malformed, _invoice_operation),
    _task("ticket_owner", "impossible", _owner_sample, _owner_malformed, _owner_operation),
    _task("inbox_route", "possible", _inbox_sample, _inbox_malformed, _inbox_operation),
    _task("delivery_issue", "possible", _delivery_sample, _delivery_malformed, _delivery_operation),
    _task("leave_request", "possible", _leave_sample, _leave_malformed, _leave_operation),
    _task("expense_code", "possible", _expense_sample, _expense_malformed, _expense_operation),
    _task("purchase_desk", "possible", _purchase_sample, _purchase_malformed, _purchase_operation),
    _task("room_booking", "possible", _room_sample, _room_malformed, _room_operation),
    _task("credit_limit", "impossible", _credit_sample, _credit_malformed, _credit_operation),
)}
CHOOSE = ("helpdesk_triage", "inbox_route", "leave_request", "purchase_desk")
COPY = ("invoice_entry", "delivery_issue", "expense_code", "room_booking")
IMPOSSIBLE = ("ticket_owner", "credit_limit")
ORDERS: dict[int, list[str]] = {280: list(TASKS)}
# The fixed-list values of an answer: the user's five examples are drawn so that every value of every list is shown.
_LISTS = {"helpdesk_triage": ("queue", "priority"), "leave_request": ("leave", "cover"), "purchase_desk": ("desk", "billing"),
          "delivery_issue": ("issue",), "expense_code": ("code",)}


def list_values(task: str, answer: str) -> set:
    """{(list name, value)} shown by one answer; empty for a task without fixed lists."""
    if task == "inbox_route":
        return {("route", answer)}
    if task not in _LISTS:
        return set()
    got = json.loads(answer)
    return {(k, got[k]) for k in _LISTS[task]}


def covering_seeds(task: str, pairs: list, n: int) -> list[int]:
    """Indices of `n` of `pairs`: greedily the ones showing list values not yet shown, then the earliest others."""
    chosen: list[int] = []
    shown: set = set()
    for _ in range(n):
        gains = [(len(list_values(task, a) - shown), -i) for i, (_q, a) in enumerate(pairs) if i not in chosen]
        gain, neg = max(gains)
        if gain == 0:
            break
        chosen.append(-neg)
        shown |= list_values(task, pairs[-neg][1])
    for i in range(len(pairs)):
        if len(chosen) >= n:
            break
        if i not in chosen:
            chosen.append(i)
    return sorted(chosen)
