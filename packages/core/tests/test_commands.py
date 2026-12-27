import pytest
from hypothesis import given
from hypothesis import strategies as st

from parlora_core.commands import MAX_COMMAND_WORDS, speed_command
from parlora_core.languages import LanguageCode

pytestmark = pytest.mark.unit

EN = LanguageCode("en")


@pytest.mark.parametrize(
    "text",
    [
        "slower",
        "Slower, please.",
        "SLOW DOWN",
        "Slow down, please!",
        "can you slow down",
        "Could you speak a little slower?",
        "más despacio",
        "Más despacio, por favor.",
        "mas despacio",
    ],
)
def test_slower_requests_are_recognised(text: str) -> None:
    assert speed_command(text, EN) == "slower"


@pytest.mark.parametrize(
    "text",
    ["faster", "Faster, please.", "speed up", "can you speak faster?", "más rápido", "Más rápido!"],
)
def test_faster_requests_are_recognised(text: str) -> None:
    assert speed_command(text, EN) == "faster"


@pytest.mark.parametrize(
    "text",
    [
        "My new bike is much faster than the old one.",
        "Speed is important",
        "The slower the better",
        "I like slower music",
        "slower and faster",
        "",
        "   ",
        "Hello, how are you?",
        "Could you please speak a little bit slower than before today?",
    ],
)
def test_other_utterances_are_not_commands(text: str) -> None:
    assert speed_command(text, EN) is None


def test_the_six_word_limit_is_inclusive() -> None:
    assert speed_command("could you please speak a bit slower", EN) is None  # 7 words
    assert speed_command("could you speak a bit slower", EN) == "slower"  # 6 words


def test_a_language_without_phrases_has_no_commands() -> None:
    assert speed_command("slower", LanguageCode("xx")) is None


@given(st.lists(st.sampled_from(["slower", "faster", "please", "slow", "down"]), min_size=7))
def test_text_longer_than_the_limit_never_matches(words: list[str]) -> None:
    assert len(words) > MAX_COMMAND_WORDS
    assert speed_command(" ".join(words), EN) is None


@given(st.text(max_size=80))
def test_any_text_gives_a_command_or_nothing(text: str) -> None:
    assert speed_command(text, EN) in {"slower", "faster", None}
