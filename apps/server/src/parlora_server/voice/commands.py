"""Spoken speed commands, applied to the call as the transcript goes by (design D5).

`VoiceCommandProcessor` sits between the speech-to-text service and the user
aggregator. Each transcript is checked with the core rule `speed_command`; on a match
the call's speech speed steps by one, from the next clause sent to text-to-speech.
The transcript always continues to the language model, which acknowledges the request.
Only the new speed is logged, never what the learner said.
"""

import logging

from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from parlora_core.commands import speed_command
from parlora_core.languages import LanguageCode
from parlora_server.voice.pacing import CallPacing

logger = logging.getLogger(__name__)


class VoiceCommandProcessor(FrameProcessor):
    """Steps the call's speech speed when a transcript asks for it; passes every frame on."""

    def __init__(self, pacing: CallPacing, *, language: LanguageCode) -> None:
        super().__init__()
        self._pacing = pacing
        self._language = language

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            self._apply(speed_command(frame.text, self._language))
        await self.push_frame(frame, direction)

    def _apply(self, command: str | None) -> None:
        if command is None:
            return
        before = self._pacing.speed
        if command == "slower":
            self._pacing.slower()
        else:
            self._pacing.faster()
        if self._pacing.speed != before:
            logger.info("speech speed %s", self._pacing.speed)
