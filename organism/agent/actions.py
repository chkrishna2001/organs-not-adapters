"""The core's reply format: actions, done in the order written. Parsing is lenient about decoration, strict about meaning; when a reply cannot be
read the core is told why, with its own line quoted."""
from __future__ import annotations

import re
from dataclasses import dataclass

NAMES = ("WRITE", "READ", "REPLACE", "RESTORE", "RUN", "ASK", "SUBMIT", "GIVEUP")
_ACTION = re.compile(r"^[\s#>*`\-]*(?:(?i:action)\s*:\s*[*`]*)?((?i:WRITE|READ|REPLACE|RESTORE|RUN|ASK|SUBMIT|GIVEUP))\b[\s:*`]*(.*?)\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})\s*([\w+.\-]*)\s*$")


@dataclass
class Action:
    name: str
    arg: str = ""
    blocks: tuple = ()
    ignored: int = 0          # further actions in the same reply


class Unreadable(ValueError):
    pass


def _match(line: str):
    """The action on this line, or None. An action word starts with two capitals (`ASk` is read as ASK; `Run the tests:` is prose)."""
    m = _ACTION.match(line)
    return m if m and m.group(1)[:2].isupper() else None


def _name(m) -> str:
    return m.group(1).upper()


def split(reply: str) -> list:
    """[("text", line) | ("block", language, content)] in order; an unfinished block is ("open", language, content)."""
    out, block, fence, lang = [], None, "", ""
    for line in reply.splitlines():
        m = _FENCE.match(line)
        if block is None:
            if m:
                block, fence, lang = [], m.group(1), m.group(2)
            else:
                out.append(("text", line))
        elif m and m.group(1).startswith(fence) and not m.group(2):
            out.append(("block", lang, "\n".join(block) + "\n"))
            block = None
        else:
            block.append(line)
    if block is not None:
        out.append(("open", lang, "\n".join(block)))
    return out


_WRAPPERS = ("", "plaintext", "text", "plain", "bash", "sh", "shell", "python", "py")     # python: the 4-bit core of the live demo tags its action blocks so
_CODE = re.compile(r"\s*[=(\[.,]")      # an action word in capitals followed by these starts Python code (`READ = 1`), not an action


def unwrap(parts: list) -> list:
    """An action line the core put inside a code block counts as written outside it (seen in most replies of the first 7B
    run: a block holding only `WRITE path`, then the content in the next block). Only a plain or shell block that begins
    with an action word is opened."""
    out = []
    need = got = 0                  # blocks the latest action still wants (WRITE 1, REPLACE 2) and the blocks it has
    for p in parts:
        if p[0] == "text":
            m = _match(p[1])
            if m:
                need, got = {"WRITE": 1, "REPLACE": 2}.get(_name(m), 0), 0
        elif p[1] in ("python", "py") and got < need:       # a python block that an unfinished WRITE or REPLACE is waiting for
            out.append(p)
            got += 1
            continue
        lines = p[2].strip("\n").split("\n") if p[0] != "text" and p[1] in _WRAPPERS else []
        while lines and not lines[0].strip():
            lines.pop(0)
        first = _match(lines[0]) if lines else None
        if not first or lines[0].lstrip() != lines[0] or (p[1] in ("python", "py") and _CODE.match(first.group(2))):
            out.append(p)
            got += p[0] != "text"
            continue
        rest = lines[1:]
        while rest and not rest[0].strip():
            rest.pop(0)
        out.append(("text", lines[0]))
        need, got = {"WRITE": 1, "REPLACE": 2}.get(_name(first), 0), 0
        if not rest:
            continue
        got += 1
        inner = _FENCE.match(rest[0])
        if inner:                                  # a second fence opened inside: its content is the block
            rest = rest[1:]
            if rest and _FENCE.match(rest[-1]):
                rest = rest[:-1]
            out.append(("block", inner.group(2), "\n".join(rest) + "\n"))
        elif all(_match(x) or not x.strip() for x in rest):
            out += [("text", x) for x in rest]
        else:
            out.append(("block", "", "\n".join(rest) + "\n"))
    return out


_UNKNOWN = re.compile(r"^[\s#>*`\-]*([A-Z]{4,})\s+[\w./\-`'\"]*[./_][\w./\-`'\"]*")
_SHELL = ("bash", "sh", "shell")


class Plan(list):
    """The actions of one reply in order (an Unreadable ends the list), and what was seen but is not done."""
    notes: list


def _unknown(line: str):
    m = _UNKNOWN.match(line)
    return m.group(1) if m and m.group(1).upper() not in NAMES else None


def _shell_items(content: str, notes: list) -> list:
    """A shell block outside any action: its commands are run; a line that is an action word is that action."""
    out, buf = [], []

    def flush() -> None:
        if "".join(buf).strip():
            out.append(("shell", "\n".join(buf).strip()))
        buf.clear()

    for line in content.splitlines():
        m = _match(line) if line == line.lstrip() else None
        if m and _name(m) not in ("WRITE", "REPLACE"):
            flush()
            out.append(("act", m, [], False))
        elif (word := _unknown(line)) and line == line.lstrip():
            flush()
            notes.append(f"not done: {line.strip()[:70]!r}: {word} is not an action")
        else:
            buf.append(line)
    flush()
    return out


def parse_all(reply: str) -> Plan:
    """Every action of the reply in order. A shell block with no action word before it is run (`RUN`); the same action
    twice in one reply is done once (an ASK is not: it brings new requests each time). The first action must be readable (else Unreadable is raised); a later one that cannot
    be read ends the list as that Unreadable, so it is reported and nothing after it is done."""
    parts = unwrap(split(reply))
    notes: list = []
    items: list = []                      # ("act", match, blocks, open) | ("shell", command)
    cur = None
    last_block = None
    unsaved: list = []                    # (language, lines) of code blocks that belong to no action
    for p in parts:
        if p[0] == "text":
            m = _match(p[1])
            if m:
                cur = ["act", m, [], False]
                items.append(cur)
            elif (word := _unknown(p[1])):
                notes.append(f"not done: {p[1].strip()[:70]!r}: {word} is not an action")
            continue
        need = {"WRITE": 1, "REPLACE": 2}.get(_name(cur[1]), 0) if cur else 0
        if p[0] == "open":
            if cur is not None and len(cur[2]) < need:
                cur[3] = True
            continue
        if cur is not None and (len(cur[2]) < need or (_name(cur[1]) == "RUN" and not cur[1].group(2).strip() and not cur[2])):
            cur[2].append(p[2])
            last_block = p[2]
        elif p[1] in _SHELL:
            items += _shell_items(p[2], notes)
            cur = None
        elif p[2] != last_block and len(p[2].splitlines()) > 2:
            unsaved.append(f"{p[1] or 'no language'}, {len(p[2].splitlines())} lines")
    if unsaved:
        notes.insert(0, f"{len(unsaved)} code block(s) of your reply were NOT saved or run ({'; '.join(unsaved[:6])}): a file is "
                        f"written only by a line `WRITE <file>` before its block, a command is run by `RUN <command>`")
    plan = Plan()
    seen = set()
    for at, it in enumerate(items):
        if _outline(it, items[at + 1:]):
            notes.append(f"skipped {it[1].group(0).strip()[:70]!r}: no code block follows that line (the same line later in "
                         f"your reply has one, and that one is done)")
            continue
        try:
            if it[0] == "shell":
                a = Action("RUN", it[1])
            else:
                a = _one(it[1], it[2], it[3])
        except Unreadable as exc:
            if not plan:
                raise
            plan.append(exc)
            break
        key = (a.name, a.arg, a.blocks)
        if key not in seen or a.name == "ASK":          # two asks are two batches of the user's requests
            seen.add(key)
            plan.append(a)
    plan.notes = list(dict.fromkeys(notes))
    if not plan:
        first = next((p[1] for p in parts if p[0] == "text" and p[1].strip()), reply[:100])
        unsaved = (" Your code block was not saved anywhere: a file is written only by a line `WRITE <file>` followed by the "
                   "block." if any(p[0] != "text" for p in parts) else "")
        made_up = []
        for kind, *rest in parts:
            if kind == "text":
                w = _unknown(rest[0])
                if w and w not in made_up:
                    made_up.append(w)
        said = (" Not actions, so not done: " + ", ".join(f"{w!r}" for w in made_up) + ". A command is run by a line "
                "`RUN <command>`, e.g. `RUN python prep.py --help`." if made_up else "")
        raise Unreadable(f"no action found (your reply began: {first.strip()[:120]!r}). Put one of {', '.join(NAMES)} in "
                         f"capitals at the start of a line.{said}{unsaved}")
    return plan


def _outline(item: tuple, later: list) -> bool:
    """A WRITE or REPLACE line without its block(s) that the same reply repeats further on with them: a mention of a step
    to come (an outline), not the step."""
    if item[0] != "act" or item[3]:
        return False
    need = {"WRITE": 1, "REPLACE": 2}.get(_name(item[1]), 0)
    path = lambda m: m.group(2).strip().strip("*`'\" ")
    return len(item[2]) < need and any(x[0] == "act" and _name(x[1]) == _name(item[1]) and path(x[1]) == path(item[1])
                                       and len(x[2]) >= need for x in later)


def parse(reply: str) -> Action:
    plan = parse_all(reply)
    plan[0].ignored = len(plan) - 1
    return plan[0]


def _one(m, blocks: list, open_block: bool) -> Action:
    name, arg = _name(m), m.group(2).strip().rstrip("*`").strip()
    need = {"WRITE": 1, "REPLACE": 2}.get(name, 0)
    if len(blocks) < need:
        if open_block:
            raise Unreadable(f"your {name} block was never closed (the reply may have been cut at its length limit), so "
                             f"nothing was changed. Write less in one step.")
        hint = (" The form is the line `REPLACE <file>` followed by two fenced blocks, the exact old text and then the new text:\n"
                "REPLACE train.py\n```\nold text\n```\n```\nnew text\n```\nTo give a file whole new contents, use `WRITE <file>` "
                "with one block." if name == "REPLACE" else "")
        raise Unreadable(f"{name} needs {need} fenced code block(s) after the {name} line; found {len(blocks)}.{hint}")
    if name == "RUN" and not arg:
        if not blocks:
            raise Unreadable("RUN needs a command on the same line or in a code block after it.")
        arg = blocks[0].strip()
    word = arg.split()[0] if arg.split() else ""
    if name == "RUN" and word in NAMES and word != "RUN" and "\n" not in arg:      # `RUN SUBMIT organ`
        return _one(_match(arg), blocks, open_block)
    if name in ("WRITE", "REPLACE", "READ", "SUBMIT", "RESTORE") and not arg:
        raise Unreadable(f"{name} needs a path on the same line: {m.group(0).strip()[:100]!r}")
    if name in ("WRITE", "REPLACE", "RESTORE"):
        arg = arg.split()[0].strip("`'\"")
    return Action(name, arg, tuple(blocks[:need]))
