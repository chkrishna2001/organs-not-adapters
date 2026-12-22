import random

from organism.eval import skills


def test_krishna_date_format():
    assert skills.krishna_date_format("2024-03-15") == "15-03-2024"


def test_random_iso_date_is_valid_iso_format():
    rng = random.Random(1)
    for _ in range(20):
        iso = skills.random_iso_date(rng)
        year, month, day = iso.split("-")
        assert len(year) == 4 and len(month) == 2 and len(day) == 2


def test_generate_date_format_pairs_consistent():
    rng = random.Random(2)
    pairs = skills.generate_date_format_pairs(15, rng)
    assert len(pairs) == 15
    for query, answer in pairs:
        iso = query.removeprefix("Convert ").removesuffix(" to the Krishna calendar format")
        assert skills.krishna_date_format(iso) == answer


def test_zorp_to_blim():
    assert skills.zorp_to_blim(1) == "3.70"
    assert skills.zorp_to_blim(10) == "37.00"


def test_generate_unit_conversion_pairs_unique_and_consistent():
    rng = random.Random(3)
    pairs = skills.generate_unit_conversion_pairs(15, rng)
    assert len(pairs) == 15
    assert len({q for q, _ in pairs}) == 15
    for query, answer in pairs:
        value = int(query.removeprefix("Convert ").removesuffix(" zorps to blims"))
        assert skills.zorp_to_blim(value) == answer


def test_smart_home_answer_format():
    assert skills.smart_home_answer("LIGHT_ON", "kitchen") == '{"cmd": "LIGHT_ON", "loc": "kitchen"}'


def test_generate_smart_home_pairs_cover_multiple_actions():
    rng = random.Random(4)
    pairs = skills.generate_smart_home_pairs(40, rng)
    assert len(pairs) == 40
    seen_actions = {answer.split('"')[3] for _, answer in pairs}
    assert len(seen_actions) > 1  # random.choice over 4 actions should diversify in 40 samples
    for query, answer in pairs:
        assert answer.startswith('{"cmd": "') and answer.endswith("}")


def test_tag_for_length_buckets():
    assert skills.tag_for_length("a") == "ZIP"
    assert skills.tag_for_length("abc") == "ZIP"
    assert skills.tag_for_length("abcd") == "ZOP"
    assert skills.tag_for_length("abcdef") == "ZOP"
    assert skills.tag_for_length("abcdefg") == "ZAP"


def test_tag_sentence():
    assert skills.tag_sentence("cat elephant do") == "ZIP ZAP ZIP"


def test_generate_tagging_pairs_consistent():
    rng = random.Random(5)
    pairs = skills.generate_tagging_pairs(15, rng)
    assert len(pairs) == 15
    for query, answer in pairs:
        sentence = query.removeprefix("Tag the words in: ")
        assert skills.tag_sentence(sentence) == answer
        assert len(answer.split(" ")) == len(sentence.split(" "))


def test_config_format():
    assert skills.config_format("flim=12 zog=ab quib=xy") == "<zog=ab;flim=12;quib=xy>"


def test_generate_config_format_pairs_consistent():
    rng = random.Random(6)
    pairs = skills.generate_config_format_pairs(15, rng)
    assert len(pairs) == 15
    assert len({q for q, _ in pairs}) == 15
    for query, answer in pairs:
        phrase = query.removeprefix("Build a config block from: ")
        assert skills.config_format(phrase) == answer
        assert answer.startswith("<zog=") and answer.endswith(">")


def test_structured_extraction_answer_reorders_and_relabels():
    assert (
        skills.structured_extraction_answer("abc", "def", "ghi")
        == "{grix: ghi, morv: abc, plek: def}"
    )


def test_generate_structured_extraction_pairs_consistent():
    rng = random.Random(7)
    pairs = skills.generate_structured_extraction_pairs(15, rng)
    assert len(pairs) == 15
    assert len({q for q, _ in pairs}) == 15
    for query, answer in pairs:
        parts = query.split(" ")
        subj, act, loc = parts[0], parts[2], parts[4]
        assert skills.structured_extraction_answer(subj, act, loc) == answer


def test_citation_format():
    assert skills.citation_format("smith", 1999, "wibble") == "[1999] wibble -- smith."


def test_generate_citation_format_pairs_consistent():
    rng = random.Random(8)
    pairs = skills.generate_citation_format_pairs(15, rng)
    assert len(pairs) == 15
    assert len({q for q, _ in pairs}) == 15
    for query, answer in pairs:
        rest = query.removeprefix("Format the reference: author=")
        author, rest = rest.split(" year=")
        year_str, title = rest.split(" title=")
        assert skills.citation_format(author, int(year_str), title) == answer


def test_all_nine_skills_registered_consistently():
    expected = {
        "rot13_cipher", "reverse_word", "date_format", "unit_conversion",
        "smart_home", "tagging_dsl", "config_format", "structured_extraction",
        "citation_format",
    }
    assert set(skills.SKILL_GENERATORS) == expected
    assert set(skills.SKILL_TEMPLATES) == expected


def test_each_skill_generator_produces_n_unique_queries():
    rng = random.Random(7)
    for name, generator in skills.SKILL_GENERATORS.items():
        pairs = generator(10, rng)
        assert len(pairs) == 10, f"{name} did not produce 10 pairs"
        assert len({q for q, _ in pairs}) == 10, f"{name} produced duplicate queries"
