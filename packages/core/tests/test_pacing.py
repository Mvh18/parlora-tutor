import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from parlora_core.cefr import CefrLevel
from parlora_core.errors import DomainError, InvalidPacing
from parlora_core.pacing import MAX_SPEED, MIN_SPEED, SPEED_STEP, Pacing, pacing_for

pytestmark = pytest.mark.unit

LEVELS = list(CefrLevel)
levels = st.sampled_from(LEVELS)


@pytest.mark.parametrize(
    ("level", "speed", "fallback"),
    [
        (CefrLevel.A1, 0.85, 3.0),
        (CefrLevel.A2, 0.90, 2.5),
        (CefrLevel.B1, 0.95, 2.0),
        (CefrLevel.B2, 1.00, 2.0),
        (CefrLevel.C1, 1.00, 2.0),
        (CefrLevel.C2, 1.00, 2.0),
    ],
)
def test_pacing_table(level: CefrLevel, speed: float, fallback: float) -> None:
    assert pacing_for(level) == Pacing(speed, fallback)


def test_beginner_pacing_is_slower_and_more_patient() -> None:
    pacing = pacing_for(CefrLevel.A1)

    assert (pacing.speed, pacing.fallback_secs) == (0.85, 3.0)


@given(levels, levels)
def test_a_higher_level_is_never_slower_or_more_patient(a: CefrLevel, b: CefrLevel) -> None:
    low, high = sorted([a, b])

    assert pacing_for(high).speed >= pacing_for(low).speed
    assert pacing_for(high).fallback_secs <= pacing_for(low).fallback_secs


@given(levels, st.lists(st.sampled_from(["slower", "faster"]), max_size=40))
def test_steps_stay_in_bounds_and_keep_the_fallback(level: CefrLevel, steps: list[str]) -> None:
    pacing = pacing_for(level)
    fallback = pacing.fallback_secs

    for step in steps:
        before = pacing
        pacing = before.slower() if step == "slower" else before.faster()
        assert MIN_SPEED <= pacing.speed <= MAX_SPEED
        assert pacing.fallback_secs == fallback
        if step == "slower":
            assert pacing.speed <= before.speed
        else:
            assert pacing.speed >= before.speed


def test_a_step_is_a_tenth_of_a_unit() -> None:
    assert pacing_for(CefrLevel.B2).slower().speed == 0.90
    assert pacing_for(CefrLevel.A1).faster().speed == 0.95
    assert SPEED_STEP == 0.10


def test_slower_stops_at_the_lowest_speed() -> None:
    pacing = pacing_for(CefrLevel.A1)

    for _ in range(5):
        pacing = pacing.slower()

    assert pacing.speed == MIN_SPEED == 0.70


def test_faster_stops_at_the_highest_speed() -> None:
    pacing = pacing_for(CefrLevel.C2)

    for _ in range(5):
        pacing = pacing.faster()

    assert pacing.speed == MAX_SPEED == 1.20


def test_pacing_is_immutable() -> None:
    pacing = pacing_for(CefrLevel.A2)

    with pytest.raises(AttributeError):
        pacing.speed = 1.0  # type: ignore[misc]


@pytest.mark.parametrize("speed", [1.5, 0.69, 0.0, -1.0, math.nan, math.inf])
def test_speed_outside_the_range_is_rejected(speed: float) -> None:
    with pytest.raises(InvalidPacing):
        Pacing(speed, 2.0)


@pytest.mark.parametrize("fallback", [0.0, -2.0, math.nan, math.inf])
def test_fallback_must_be_a_positive_finite_number(fallback: float) -> None:
    with pytest.raises(InvalidPacing):
        Pacing(1.0, fallback)


@pytest.mark.parametrize("value", ["1.0", None, True])
def test_pacing_values_must_be_numbers(value: object) -> None:
    with pytest.raises(InvalidPacing):
        Pacing(value, 2.0)  # type: ignore[arg-type]
    with pytest.raises(InvalidPacing):
        Pacing(1.0, value)  # type: ignore[arg-type]


def test_invalid_pacing_is_a_domain_error_and_a_value_error() -> None:
    assert issubclass(InvalidPacing, DomainError)
    assert issubclass(InvalidPacing, ValueError)
