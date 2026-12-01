"""The level evals' pure logic: readability measures, thirds, the result and its report section."""

import json
from collections.abc import Sequence

import pytest
from hypothesis import given
from hypothesis import strategies as st

from parlora_core.cefr import CefrLevel
from parlora_core.languages import LanguageCode
from parlora_core.ports import Message
from parlora_server.voice.prompts import compose_prompt
from scripts.bench import levels, report
from scripts.bench.common.readability import (
    Aggregate,
    aggregate,
    count_syllables,
    grade,
    measure,
    thirds,
)
from scripts.bench.common.schema import validate_result
from tests.bench.conftest import sample_result

pytestmark = pytest.mark.unit

EN = LanguageCode("en")


@pytest.mark.parametrize(
    ("word", "count"),
    [
        ("cat", 1),
        ("the", 1),
        ("make", 1),
        ("table", 2),
        ("happy", 2),
        ("banana", 3),
        ("beautiful", 3),
        ("education", 4),
        ("I", 1),
        ("rhythm", 1),
    ],
)
def test_syllables_follow_the_vowel_group_heuristic(word: str, count: int) -> None:
    assert count_syllables(word) == count


def test_a_reply_is_measured_in_words_sentences_and_syllables() -> None:
    reply = measure("That sounds fun! Where did you go? I like the beach.")

    assert (reply.words, reply.sentences) == (11, 3)
    assert reply.syllables == 11


def test_an_empty_reply_has_no_words_and_no_sentences() -> None:
    reply = measure("  ")

    assert (reply.words, reply.sentences, reply.syllables) == (0, 0, 0)


def test_a_reply_without_final_punctuation_is_one_sentence() -> None:
    assert measure("I like the beach").sentences == 1


def test_the_grade_is_the_flesch_kincaid_formula() -> None:
    # 100 words, 5 sentences, 150 syllables: 0.39 * 20 + 11.8 * 1.5 - 15.59
    assert grade(100, 5, 150) == pytest.approx(0.39 * 20 + 11.8 * 1.5 - 15.59)


def test_a_longer_wordier_style_has_a_higher_grade() -> None:
    simple = aggregate([measure("I like it. Do you like it too?")])
    complex_ = aggregate(
        [
            measure(
                "Furthermore, comprehensive negotiations frequently necessitate "
                "considerable patience."
            )
        ]
    )

    assert complex_.words_per_sentence > simple.words_per_sentence
    assert complex_.grade > simple.grade


def test_aggregating_nothing_is_an_error() -> None:
    with pytest.raises(ValueError, match="no replies"):
        aggregate([])


def test_the_aggregate_pools_words_over_sentences_not_means_of_means() -> None:
    result = aggregate([measure("Hi."), measure("One two three four five six seven eight.")])

    assert result.replies == 2
    assert result.words_per_reply == pytest.approx(4.5)
    assert result.words_per_sentence == pytest.approx(4.5)


def test_thirds_take_the_first_and_the_last_third_of_the_replies() -> None:
    first, last = thirds(list(range(15)))

    assert first == [0, 1, 2, 3, 4]
    assert last == [10, 11, 12, 13, 14]


def test_thirds_of_fewer_than_three_replies_are_an_error() -> None:
    with pytest.raises(ValueError, match="at least three"):
        thirds([1, 2])


@given(st.lists(st.integers(), min_size=3, max_size=60))
def test_thirds_never_overlap_and_have_the_same_size(items: list[int]) -> None:
    first, last = thirds(items)

    assert len(first) == len(last) == len(items) // 3
    assert first == items[: len(first)]
    assert last == items[len(items) - len(last) :]


@given(st.text(max_size=200))
def test_measures_are_never_negative(text: str) -> None:
    reply = measure(text)

    assert reply.words >= 0
    assert reply.sentences >= 0
    assert reply.syllables >= reply.words if reply.words else reply.syllables == 0


# ---- the conversation runner -------------------------------------------------


LINES = [f"learner line {i}" for i in range(6)]


def test_the_conversation_starts_with_the_opening_and_sends_the_composed_prompt() -> None:
    requests: list[list[Message]] = []

    def chat(messages: Sequence[Message]) -> str:
        requests.append(list(messages))
        return f"Reply number {len(requests)}."

    replies = levels.run_conversation(chat, CefrLevel.A2, "Weekend plans", LINES, num_ctx=4096)

    prompt = compose_prompt(EN, CefrLevel.A2, "Weekend plans")
    assert len(requests) == len(LINES) + 1, "one opening request and one per learner line"
    assert requests[0] == [Message("system", prompt)]
    assert all(request[0] == Message("system", prompt) for request in requests)
    assert requests[-1][-1] == Message("user", LINES[-1])
    assert replies == [f"Reply number {i}." for i in range(2, len(LINES) + 2)], (
        "the opening is not measured"
    )


def test_the_history_window_bounds_the_requests_of_a_long_conversation() -> None:
    sizes: list[int] = []

    def chat(messages: Sequence[Message]) -> str:
        sizes.append(len(messages))
        return "word " * 150

    levels.run_conversation(chat, CefrLevel.B2, "Travel", ["I went there." * 20] * 12, num_ctx=1536)

    assert max(sizes) < 2 * 13, "old exchanges were dropped"


# ---- the result --------------------------------------------------------------


def replies_of(words: int, count: int = 6) -> list[str]:
    return [("ZEBRA " * words).strip() + "." for _ in range(count)]


def sample_levels(*, b2_longer: bool = True) -> dict[str, list[str]]:
    return {"a2": replies_of(5), "b2": replies_of(14 if b2_longer else 3)}


def test_level_measurements_hold_numbers_for_both_thirds() -> None:
    m = levels.level_measurements(replies_of(8, 9))

    assert m["replies"] == 9
    assert set(m["first_third"]) == set(m["last_third"]) == set(Aggregate.__dataclass_fields__)
    assert m["first_third"]["words_per_sentence"] == pytest.approx(8.0)


def test_the_levels_result_validates_and_holds_no_reply_text() -> None:
    result = levels.build_levels_result(
        sample_levels(),
        model="qwen3:4b-instruct-2507-q4_K_M",
        topic_id="synthetic-script",
        lines=18,
        machine=sample_result()["machine"],
        software={"python": "3.12.9"},
    )

    validate_result(result)
    assert result["component"] == "levels"
    assert "ZEBRA" not in json.dumps(result)
    assert {c["name"]: c["status"] for c in result["checks"]} == {"levels_differ": "pass"}


def test_levels_that_do_not_differ_warn_without_failing() -> None:
    result = levels.build_levels_result(
        sample_levels(b2_longer=False),
        model="m",
        topic_id="t",
        lines=18,
        machine=sample_result()["machine"],
        software={},
    )

    (check,) = result["checks"]
    assert check["status"] == "warn"


def test_the_report_shows_a_levels_section() -> None:
    result = levels.build_levels_result(
        sample_levels(),
        model="qwen3:4b",
        topic_id="t",
        lines=18,
        machine=sample_result()["machine"],
        software={},
    )

    text = report.render([("20261130T000000Z-levels-a2-b2-qwen3-4b.json", result)])

    assert "## Level evals" in text
    assert "A2" in text
    assert "B2" in text
    assert "words per sentence" in text.lower()
