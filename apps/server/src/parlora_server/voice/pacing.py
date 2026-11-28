"""The pacing of one call, held where the voice services can read it.

`parlora_core.pacing` decides the starting speech speed and turn-end fallback of a
level; a call keeps its own copy, so a spoken "slower" changes this call only. The
text-to-speech service reads the speed again for every clause it speaks.
"""

from parlora_core.pacing import Pacing


class CallPacing:
    """The current pacing of a call: starts at its level's pacing, steps on request."""

    def __init__(self, pacing: Pacing) -> None:
        self._pacing = pacing

    @property
    def speed(self) -> float:
        return self._pacing.speed

    @property
    def fallback_secs(self) -> float:
        return self._pacing.fallback_secs

    def slower(self) -> None:
        self._pacing = self._pacing.slower()

    def faster(self) -> None:
        self._pacing = self._pacing.faster()
