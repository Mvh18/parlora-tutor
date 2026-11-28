"""Text-to-speech port."""

from collections.abc import AsyncIterator
from typing import Protocol

from parlora_core.audio import AudioChunk
from parlora_core.languages import LanguageCode


class TextToSpeech(Protocol):
    """Speaks the tutor's replies."""

    def stream_speech(
        self, text: str, *, language: LanguageCode, voice: str, speed: float = 1.0
    ) -> AsyncIterator[AudioChunk]:
        """Yield audio for `text`, spoken in `language` with `voice`, as it is synthesised.

        `speed` is a multiplier of the natural pace (1.0); each request carries its own,
        so calls never affect each other.
        """
        ...
