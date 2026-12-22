"""Programmatic definitions of the eval skills: generators + graders.

Nine-skill suite for Phase 4 (eval harness), per ORGANISM-SPEC.md section 8's
Tier A / Tier B split:

Tier A (invented-convention skills -- expected amplifiable: unguessable by
the core, but pure symbol manipulation it can execute once shown):
  date_format, smart_home, tagging_dsl, config_format, structured_extraction,
  citation_format, reverse_word

Tier B (computation-boundary skills -- expected NOT amplifiable; retained as
the documented boundary, see project memory feedback_amplify_computability_ceiling):
  rot13_cipher, unit_conversion

`stack_dsl` and `base7_naming` were part of the original 8-skill mix and are
no longer in the eval stream: the first sweep run established that the
[LOCKED] <5% zero-shot rule alone selects for skills the core also cannot
amplify (a core that can't compute a transform can't generate training data
for it either), so the skill stream needed rebalancing toward skills that
are unguessable AND trivially executable -- that's what Tier A is. `rot13_cipher`
and `reverse_word` were also used standalone in Phase 1 (organ training
bypassing amplification) and Phase 2 (hand-registered organs for routing
tests).

Every skill uses invented vocabulary/schemas (not real-world conventions the
frozen core might already know) and a single canonical query template per
lessons learned in Phase 1-3 (organism.eval.skills docstrings / project
memory feedback_organ_training_design, feedback_amplify_grounding): random
tokens over dictionary words, single template over phrasing diversity --
both needed for amplification and organ training to actually work at this
scale. See ORGANISM-SPEC.md section 8's [LOCKED] requirement: each skill's
frozen-core zero-shot accuracy on 100 samples must measure <5%, or the skill
must be replaced.
"""

from __future__ import annotations

import datetime
import random
import string

_ROT13_TABLE = str.maketrans(
    string.ascii_lowercase + string.ascii_uppercase,
    string.ascii_lowercase[13:] + string.ascii_lowercase[:13] + string.ascii_uppercase[13:] + string.ascii_uppercase[:13],
)


def rot13(text: str) -> str:
    return text.translate(_ROT13_TABLE)


def reverse_word(text: str) -> str:
    return " ".join(word[::-1] for word in text.split(" "))


_ROT13_QUERY_TEMPLATES = (
    "Encode '{}' in the cipher",
    "Apply rot13 to '{}'",
    "ROT13 encode: {}",
    "Use the cipher on '{}'",
    "What is the rot13 of '{}'?",
)

_REVERSE_WORD_QUERY_TEMPLATES = (
    "Reverse the letters in '{}'",
    "Apply the reverse-word cipher to '{}'",
    "Flip each word in '{}'",
    "What does '{}' look like reversed?",
    "Reverse-word encode: {}",
)


def random_token(rng: random.Random, min_len: int = 3, max_len: int = 10) -> str:
    """A single pseudo-word of random lowercase letters (not a dictionary word).

    Random strings, rather than a finite dictionary, force an organ to learn the
    actual per-character rule instead of memorizing whole-word lookups -- and
    they also guarantee the frozen core can't have "seen" these exact strings
    paired with their transformed form during pretraining (relevant to the
    [LOCKED] zero-shot <5% requirement in ORGANISM-SPEC.md section 8).
    """
    length = rng.randint(min_len, max_len)
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(length))


def random_phrase(
    rng: random.Random,
    min_words: int = 1,
    max_words: int = 1,
    min_len: int = 3,
    max_len: int = 10,
) -> str:
    n = rng.randint(min_words, max_words)
    return " ".join(random_token(rng, min_len=min_len, max_len=max_len) for _ in range(n))


def _generate_pairs(
    n: int,
    rng: random.Random,
    transform: "callable[[str], str]",
    default_templates: tuple[str, ...],
    seen: set[str] | None,
    min_words: int,
    max_words: int,
    min_len: int,
    max_len: int,
    templates: tuple[str, ...] | None,
) -> list[tuple[str, str]]:
    """Shared (query, answer) generation loop for the random-token skills below.

    `seen` tracks phrases already used (pass the same set across train/val/test
    generation calls to guarantee no overlap between splits).
    """
    seen = seen if seen is not None else set()
    templates = templates if templates is not None else default_templates
    pairs = []
    while len(pairs) < n:
        phrase = random_phrase(
            rng, min_words=min_words, max_words=max_words, min_len=min_len, max_len=max_len
        )
        if phrase in seen:
            continue
        seen.add(phrase)
        template = rng.choice(templates)
        query = template.format(phrase)
        answer = transform(phrase)
        pairs.append((query, answer))
    return pairs


def generate_rot13_pairs(
    n: int,
    rng: random.Random,
    seen: set[str] | None = None,
    min_words: int = 1,
    max_words: int = 1,
    min_len: int = 3,
    max_len: int = 10,
    templates: tuple[str, ...] | None = None,
) -> list[tuple[str, str]]:
    """Generate n unique (query, answer) pairs for the ROT13 skill."""
    return _generate_pairs(
        n, rng, rot13, _ROT13_QUERY_TEMPLATES, seen, min_words, max_words, min_len, max_len,
        templates,
    )


def generate_reverse_word_pairs(
    n: int,
    rng: random.Random,
    seen: set[str] | None = None,
    min_words: int = 1,
    max_words: int = 1,
    min_len: int = 3,
    max_len: int = 10,
    templates: tuple[str, ...] | None = None,
) -> list[tuple[str, str]]:
    """Generate n unique (query, answer) pairs for the reverse-word skill."""
    return _generate_pairs(
        n, rng, reverse_word, _REVERSE_WORD_QUERY_TEMPLATES, seen, min_words, max_words,
        min_len, max_len, templates,
    )


# ---------------------------------------------------------------------------
# 3. date_format -- ISO date -> invented "Krishna calendar" format
# ---------------------------------------------------------------------------
# Krishna calendar format: DD-MM-YYYY (same "-" separator as ISO, just field
# order reversed). Same-separator design is deliberate -- see
# feedback_amplify_grounding / Phase 3 finding that a *different* separator
# introduced an unnecessary formatting-precision failure mode.

_DATE_QUERY_TEMPLATES = ("Convert {} to the Krishna calendar format",)


def krishna_date_format(iso_date: str) -> str:
    year, month, day = iso_date.split("-")
    return f"{day}-{month}-{year}"


def random_iso_date(rng: random.Random, start_year: int = 1950, end_year: int = 2050) -> str:
    start = datetime.date(start_year, 1, 1).toordinal()
    end = datetime.date(end_year, 12, 31).toordinal()
    return datetime.date.fromordinal(rng.randint(start, end)).isoformat()


def generate_date_format_pairs(
    n: int,
    rng: random.Random,
    seen: set[str] | None = None,
    templates: tuple[str, ...] | None = None,
) -> list[tuple[str, str]]:
    seen = seen if seen is not None else set()
    templates = templates if templates is not None else _DATE_QUERY_TEMPLATES
    pairs = []
    while len(pairs) < n:
        iso = random_iso_date(rng)
        if iso in seen:
            continue
        seen.add(iso)
        template = rng.choice(templates)
        query = template.format(iso)
        answer = krishna_date_format(iso)
        pairs.append((query, answer))
    return pairs


# ---------------------------------------------------------------------------
# 5. unit_conversion -- invented linear unit system (1 zorp = 3.7 blims)
# ---------------------------------------------------------------------------

_ZORP_TO_BLIM = 3.7
_UNIT_QUERY_TEMPLATES = ("Convert {} zorps to blims",)


def zorp_to_blim(n: int) -> str:
    return f"{n * _ZORP_TO_BLIM:.2f}"


def generate_unit_conversion_pairs(
    n: int,
    rng: random.Random,
    seen: set[str] | None = None,
    templates: tuple[str, ...] | None = None,
    min_value: int = 1,
    max_value: int = 9999,
) -> list[tuple[str, str]]:
    seen = seen if seen is not None else set()
    templates = templates if templates is not None else _UNIT_QUERY_TEMPLATES
    pairs = []
    while len(pairs) < n:
        value = rng.randint(min_value, max_value)
        key = str(value)
        if key in seen:
            continue
        seen.add(key)
        template = rng.choice(templates)
        query = template.format(value)
        answer = zorp_to_blim(value)
        pairs.append((query, answer))
    return pairs


# ---------------------------------------------------------------------------
# 6. smart_home -- fictional smart-home API: NL command -> JSON tool call
# ---------------------------------------------------------------------------
# Locations are random tokens, not a fixed list of real room names -- gives
# effectively unlimited unique (action, location) combinations (a fixed list
# of ~8 real rooms would cap unique samples at 4 actions x 8 rooms = 32,
# nowhere near enough for the 100-fresh-sample retention checks in Phase 4).

_SMART_HOME_ACTIONS = (
    ("LIGHT_ON", "Turn on the lights in the {}"),
    ("LIGHT_OFF", "Turn off the lights in the {}"),
    ("LOCK_DOOR", "Lock the door in the {}"),
    ("UNLOCK_DOOR", "Unlock the door in the {}"),
)


def smart_home_answer(action: str, location: str) -> str:
    return f'{{"cmd": "{action}", "loc": "{location}"}}'


def generate_smart_home_pairs(
    n: int,
    rng: random.Random,
    seen: set[str] | None = None,
    templates: tuple[str, ...] | None = None,  # unused; diversity is in the action, not a wrapper
    min_len: int = 4,
    max_len: int = 8,
) -> list[tuple[str, str]]:
    seen = seen if seen is not None else set()
    pairs = []
    while len(pairs) < n:
        action, phrase_template = rng.choice(_SMART_HOME_ACTIONS)
        location = random_token(rng, min_len=min_len, max_len=max_len)
        key = f"{action}|{location}"
        if key in seen:
            continue
        seen.add(key)
        query = phrase_template.format(location)
        answer = smart_home_answer(action, location)
        pairs.append((query, answer))
    return pairs


# ---------------------------------------------------------------------------
# 7. tagging_dsl -- sentence -> invented length-based tags
# ---------------------------------------------------------------------------
# Tag = word length bucket, not real part-of-speech -- keeps this rule-based
# and inferable from examples rather than testing memorized grammar
# knowledge (ORGANISM-SPEC.md section 2's [LOCKED] "not fact-memorization").

_TAGGING_QUERY_TEMPLATES = ("Tag the words in: {}",)


def tag_for_length(word: str) -> str:
    length = len(word)
    if length <= 3:
        return "ZIP"
    if length <= 6:
        return "ZOP"
    return "ZAP"


def tag_sentence(sentence: str) -> str:
    return " ".join(tag_for_length(w) for w in sentence.split(" "))


def generate_tagging_pairs(
    n: int,
    rng: random.Random,
    seen: set[str] | None = None,
    templates: tuple[str, ...] | None = None,
    min_words: int = 2,
    max_words: int = 4,
    min_len: int = 1,
    max_len: int = 10,
) -> list[tuple[str, str]]:
    seen = seen if seen is not None else set()
    templates = templates if templates is not None else _TAGGING_QUERY_TEMPLATES
    pairs = []
    while len(pairs) < n:
        phrase = random_phrase(
            rng, min_words=min_words, max_words=max_words, min_len=min_len, max_len=max_len
        )
        if phrase in seen:
            continue
        seen.add(phrase)
        template = rng.choice(templates)
        query = template.format(phrase)
        answer = tag_sentence(phrase)
        pairs.append((query, answer))
    return pairs


# ---------------------------------------------------------------------------
# 8. config_format -- shuffled invented key=value input -> fixed-order,
#    fixed-delimiter invented config block
# ---------------------------------------------------------------------------
# The three field names (zog/flim/quib) are invented, not real config keys.
# Input order is SHUFFLED per query so the organ must actually parse labels
# rather than learn a fixed positional mapping -- the fixed-order,
# fixed-delimiter OUTPUT is the invented convention to acquire.

_CONFIG_FIELDS = ("zog", "flim", "quib")
_CONFIG_QUERY_TEMPLATES = ("Build a config block from: {}",)


def config_format(phrase: str) -> str:
    """`phrase` is a space-separated `key=value` list, in any order, covering
    exactly `_CONFIG_FIELDS`. Output re-orders to the fixed canonical field
    order and wraps in the invented `<k=v;k=v;k=v>` delimiter syntax."""
    values = dict(pair.split("=", 1) for pair in phrase.split(" "))
    return "<" + ";".join(f"{f}={values[f]}" for f in _CONFIG_FIELDS) + ">"


def generate_config_format_pairs(
    n: int,
    rng: random.Random,
    seen: set[str] | None = None,
    templates: tuple[str, ...] | None = None,
    min_len: int = 2,
    max_len: int = 5,
) -> list[tuple[str, str]]:
    seen = seen if seen is not None else set()
    templates = templates if templates is not None else _CONFIG_QUERY_TEMPLATES
    pairs = []
    while len(pairs) < n:
        values = {f: random_token(rng, min_len=min_len, max_len=max_len) for f in _CONFIG_FIELDS}
        key = tuple(sorted(values.items()))
        if key in seen:
            continue
        seen.add(key)
        order = list(_CONFIG_FIELDS)
        rng.shuffle(order)
        phrase = " ".join(f"{f}={values[f]}" for f in order)
        template = rng.choice(templates)
        query = template.format(phrase)
        answer = config_format(phrase)
        pairs.append((query, answer))
    return pairs


# ---------------------------------------------------------------------------
# 9. structured_extraction -- fixed-template free text (no explicit labels)
#    -> invented-label fields in a nonstandard order
# ---------------------------------------------------------------------------
# Unlike config_format (input already labeled, order shuffled), the input
# here has NO labels at all -- the organ must learn which fixed SENTENCE
# POSITION maps to which invented output field, and reorder them (output
# order is location, action, subject -- deliberately not the sentence's own
# subject-action-location order).

_EXTRACT_QUERY_TEMPLATES = ("{} reported {} near {}",)
_EXTRACT_FIELD_ORDER = ("grix", "morv", "plek")  # grix=location, morv=subject, plek=action


def structured_extraction_answer(subject: str, action: str, location: str) -> str:
    values = {"grix": location, "morv": subject, "plek": action}
    return "{" + ", ".join(f"{f}: {values[f]}" for f in _EXTRACT_FIELD_ORDER) + "}"


def generate_structured_extraction_pairs(
    n: int,
    rng: random.Random,
    seen: set[str] | None = None,
    templates: tuple[str, ...] | None = None,
    min_len: int = 3,
    max_len: int = 8,
) -> list[tuple[str, str]]:
    seen = seen if seen is not None else set()
    templates = templates if templates is not None else _EXTRACT_QUERY_TEMPLATES
    pairs = []
    while len(pairs) < n:
        subject = random_token(rng, min_len=min_len, max_len=max_len)
        action = random_token(rng, min_len=min_len, max_len=max_len)
        location = random_token(rng, min_len=min_len, max_len=max_len)
        key = (subject, action, location)
        if key in seen:
            continue
        seen.add(key)
        template = rng.choice(templates)
        query = template.format(subject, action, location)
        answer = structured_extraction_answer(subject, action, location)
        pairs.append((query, answer))
    return pairs


# ---------------------------------------------------------------------------
# 10. citation_format -- fixed-order labeled bibliographic fields -> a
#     different-order, invented-punctuation citation style
# ---------------------------------------------------------------------------
# Input order is always author/year/title (fixed, like date_format's ISO
# input); the invented convention is the OUTPUT reordering + punctuation
# (`[year] title -- author.`), not real APA/MLA/Chicago style.

_CITATION_QUERY_TEMPLATES = ("Format the reference: author={} year={} title={}",)


def citation_format(author: str, year: int, title: str) -> str:
    return f"[{year}] {title} -- {author}."


def generate_citation_format_pairs(
    n: int,
    rng: random.Random,
    seen: set[str] | None = None,
    templates: tuple[str, ...] | None = None,
    min_len: int = 3,
    max_len: int = 8,
    min_year: int = 1950,
    max_year: int = 2050,
) -> list[tuple[str, str]]:
    seen = seen if seen is not None else set()
    templates = templates if templates is not None else _CITATION_QUERY_TEMPLATES
    pairs = []
    while len(pairs) < n:
        author = random_token(rng, min_len=min_len, max_len=max_len)
        year = rng.randint(min_year, max_year)
        title = random_token(rng, min_len=min_len, max_len=max_len)
        key = (author, year, title)
        if key in seen:
            continue
        seen.add(key)
        template = rng.choice(templates)
        query = template.format(author, year, title)
        answer = citation_format(author, year, title)
        pairs.append((query, answer))
    return pairs


def grade_exact_match(prediction: str, answer: str) -> bool:
    return prediction == answer


SKILL_GENERATORS = {
    "rot13_cipher": generate_rot13_pairs,
    "reverse_word": generate_reverse_word_pairs,
    "date_format": generate_date_format_pairs,
    "unit_conversion": generate_unit_conversion_pairs,
    "smart_home": generate_smart_home_pairs,
    "tagging_dsl": generate_tagging_pairs,
    "config_format": generate_config_format_pairs,
    "structured_extraction": generate_structured_extraction_pairs,
    "citation_format": generate_citation_format_pairs,
}

SKILL_TEMPLATES = {
    "rot13_cipher": _ROT13_QUERY_TEMPLATES,
    "reverse_word": _REVERSE_WORD_QUERY_TEMPLATES,
    "date_format": _DATE_QUERY_TEMPLATES,
    "unit_conversion": _UNIT_QUERY_TEMPLATES,
    "smart_home": (),  # diversity is in the action, not a wrapping template
    "tagging_dsl": _TAGGING_QUERY_TEMPLATES,
    "config_format": _CONFIG_QUERY_TEMPLATES,
    "structured_extraction": _EXTRACT_QUERY_TEMPLATES,
    "citation_format": _CITATION_QUERY_TEMPLATES,
}

SKILL_TRANSFORMS = {
    "rot13_cipher": rot13,
    "reverse_word": reverse_word,
    "date_format": krishna_date_format,
    "unit_conversion": zorp_to_blim,
    # smart_home, structured_extraction, citation_format omitted: their
    # transforms take multiple positional args, not a single string, so they
    # don't fit this dict's str -> str shape.
    "tagging_dsl": tag_sentence,
    "config_format": config_format,
}
