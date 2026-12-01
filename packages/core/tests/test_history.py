import pytest
from hypothesis import given
from hypothesis import strategies as st

from parlora_core.errors import InvalidHistoryBudget
from parlora_core.history import REPLY_RESERVE, TRIM_TARGET, HistoryWindow, estimate_tokens
from parlora_core.ports import Message

pytestmark = pytest.mark.unit

SYSTEM = Message("system", "x" * 30)  # 10 tokens


def exchanges(count: int, chars: int = 30) -> list[Message]:
    """`count` learner/tutor exchanges of `chars // 3` tokens per message."""
    turns: list[Message] = []
    for index in range(count):
        turns += [
            Message("user", f"{index:03d}" + "u" * (chars - 3)),
            Message("assistant", "a" * chars),
        ]
    return turns


def test_the_estimate_is_one_token_per_three_characters_rounded_up() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abc") == 1
    assert estimate_tokens("abcd") == 2


def test_the_budget_leaves_room_for_the_reply() -> None:
    assert HistoryWindow.for_context(4096).budget == 4096 - REPLY_RESERVE


def test_a_context_smaller_than_the_reserve_still_has_a_positive_budget() -> None:
    assert HistoryWindow.for_context(512).budget >= 1


@pytest.mark.parametrize("budget", [0, -1])
def test_a_budget_must_be_positive(budget: int) -> None:
    with pytest.raises(InvalidHistoryBudget):
        HistoryWindow(budget)


def test_everything_is_kept_under_the_budget() -> None:
    conversation = [SYSTEM, *exchanges(10)]

    assert HistoryWindow(10_000).window(conversation) == conversation


def test_the_opening_reply_stays_while_nothing_is_trimmed() -> None:
    conversation = [
        SYSTEM,
        Message("assistant", "Hello! What is your name?"),
        Message("user", "Ana."),
    ]

    assert HistoryWindow(10_000).window(conversation) == conversation


def test_old_exchanges_are_dropped_in_one_block_down_to_the_target() -> None:
    window = HistoryWindow(100)  # the system prompt is 10 tokens, each exchange 20
    conversation = [SYSTEM, *exchanges(4)]  # 90 tokens: fits
    assert window.window(conversation) == conversation

    conversation += exchanges(1)[0:2]  # 110 tokens: over the budget
    kept = window.window(conversation)

    assert kept[0] == SYSTEM
    assert sum(estimate_tokens(m.content) for m in kept) <= TRIM_TARGET * 100
    assert kept[1:] == conversation[-len(kept[1:]) :]
    assert kept[1].role == "user"
    assert len(kept) < len(conversation) - 2, "a block, not a single exchange"


def test_the_start_does_not_move_between_trims() -> None:
    window = HistoryWindow(100)
    conversation = [SYSTEM, *exchanges(5)]
    first_start = window.window(conversation)[1]

    for extra in range(1, 3):
        kept = window.window([*conversation, *exchanges(extra + 5)[10 : 10 + 2 * extra]])
        assert kept[1] == first_start


def test_only_the_latest_exchange_is_kept_when_it_alone_exceeds_the_budget() -> None:
    conversation = [SYSTEM, *exchanges(3), Message("user", "u" * 600)]

    kept = HistoryWindow(100).window(conversation)

    assert kept == [SYSTEM, conversation[-1]]


def test_a_conversation_without_a_system_message_is_windowed_too() -> None:
    conversation = exchanges(6)

    kept = HistoryWindow(60).window(conversation)

    assert kept[0].role == "user"
    assert kept == conversation[-len(kept) :]


roles = st.sampled_from(["user", "assistant"])


@st.composite
def conversations(draw: st.DrawFn) -> list[Message]:
    lengths = draw(st.lists(st.integers(1, 400), min_size=0, max_size=40))
    first = draw(roles)
    turns = []
    for index, size in enumerate(lengths):
        user_turn = (index % 2 == 0) == (first == "user")
        turns.append(Message("user" if user_turn else "assistant", "w" * size))
    return [Message("system", "s" * draw(st.integers(1, 300))), *turns]


@given(conversations(), st.integers(50, 1200))
def test_the_window_invariants_hold_as_a_conversation_grows(
    conversation: list[Message], budget: int
) -> None:
    window = HistoryWindow(budget)
    previous_start = 0
    for size in range(1, len(conversation) + 1):
        seen = conversation[:size]
        kept = window.window(seen)
        body = kept[1:]
        start = size - len(body)

        assert kept[0] == seen[0], "the system prompt is first"
        assert body == seen[start:], "the kept turns are a suffix of the conversation"
        assert start >= previous_start, "the window start only moves forward"
        if start > 1:
            assert body[0].role == "user", "a trimmed window never starts with a tutor turn"
        total = sum(estimate_tokens(m.content) for m in kept)
        latest_only = start == max(i for i, m in enumerate(seen) if m.role == "user" or i == 0)
        assert total <= budget or latest_only or len(body) <= 1
        previous_start = start
