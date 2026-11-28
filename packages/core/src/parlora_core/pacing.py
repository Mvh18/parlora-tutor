"""How fast the tutor speaks and how long it waits, by CEFR level.

Beginners need a slower voice and more time to finish a sentence, so A1-A2 get
a lower speech speed and a longer turn-end fallback (the silence after which a
turn ends even when the turn detector is unsure). `Pacing` also steps the speed
for "slower" and "faster" requests, always inside `MIN_SPEED`-`MAX_SPEED`.

The values are starting points, tuned on real calls; changing one is a code
change with a test, not a deployment setting. The 2.0 s fallback of B2 and above is
the measurement of 2026-11-15: Smart Turn judged about 4 in 10 learner pauses
unfinished with low probability (0.01-0.32), and 1.5 s cut learners while they
were thinking while 3 s felt stuck.
"""

import math
from dataclasses import dataclass, replace
from typing import Self

from parlora_core.cefr import CefrLevel
from parlora_core.errors import InvalidPacing

MIN_SPEED = 0.70
MAX_SPEED = 1.20
SPEED_STEP = 0.10


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class Pacing:
    """A speech speed (1.0 is natural) and a turn-end fallback in seconds."""

    speed: float
    fallback_secs: float

    def __post_init__(self) -> None:
        if not _is_number(self.speed) or not MIN_SPEED <= self.speed <= MAX_SPEED:
            raise InvalidPacing(f"the speed must be a number from {MIN_SPEED} to {MAX_SPEED}")
        if (
            not _is_number(self.fallback_secs)
            or not math.isfinite(self.fallback_secs)
            or self.fallback_secs <= 0
        ):
            raise InvalidPacing("the fallback must be a positive, finite number of seconds")

    def slower(self) -> Self:
        """One step slower, stopping at `MIN_SPEED`."""
        return self._stepped(-SPEED_STEP)

    def faster(self) -> Self:
        """One step faster, stopping at `MAX_SPEED`."""
        return self._stepped(SPEED_STEP)

    def _stepped(self, delta: float) -> Self:
        speed = round(min(MAX_SPEED, max(MIN_SPEED, self.speed + delta)), 2)
        return replace(self, speed=speed)


_BY_LEVEL = {
    CefrLevel.A1: Pacing(0.85, 3.0),
    CefrLevel.A2: Pacing(0.90, 2.5),
    CefrLevel.B1: Pacing(0.95, 2.0),
    CefrLevel.B2: Pacing(1.00, 2.0),
    CefrLevel.C1: Pacing(1.00, 2.0),
    CefrLevel.C2: Pacing(1.00, 2.0),
}


def pacing_for(level: CefrLevel) -> Pacing:
    """The starting pacing of a call at `level`."""
    return _BY_LEVEL[level]
