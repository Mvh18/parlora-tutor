"""Turn latency of a call, logged without its content (design D8).

`TurnMetricsObserver` watches a call's frames and, for every learner turn, logs
one INFO record with:

- `voice_to_voice_s`: from the end of the learner's speech to the first bot
  audio frame sent. The end of speech is the VAD's decision time minus its
  `stop_secs`, the silence it waited out (the same anchor as Pipecat's
  `UserBotLatencyObserver`); the first audio frame sent is the output
  transport's `BotStartedSpeakingFrame`.
- `stt_s`, `llm_ttft_s`, `tts_first_audio_s`: the first speech-to-text
  processing time, LLM time to first token and text-to-speech time to first
  audio Pipecat's metrics report in the turn.
- `interrupted`: the learner spoke before the reply ended (barge-in).
- `turn_end_s`, `end_by`, `p_complete` (log only, not sent to the client): how
  long after the learner fell silent the turn was released, whether Smart Turn
  released it (`model`) or the silence timeout did (`fallback`), and Smart Turn's
  last probability that the learner had finished. They tune turn detection (9.2).
- `llm_first_clause_s`, `tts_first_chars` (log only): how long the reply took from
  its first token to its first complete clause, and that clause's length in
  characters (a count, never the text). `tts_first_audio_s` starts once the clause
  reaches the TTS, so these tell a slow synthesis from a long first clause.

A turn ends when the bot stops speaking or when the learner interrupts the reply;
a reply interrupted before any audio has no voice-to-voice latency. If the output
runs dry between two clauses long enough for Pipecat to report the bot stopped,
the turn ends there: its latency is already measured, but a barge-in after that
gap is not flagged. When the call
ends, `summary()` gives the turn count and the p50 and p95 voice-to-voice latency,
over all turns and over the turns Smart Turn released (`model_*`, the Phase 1
target), and the count and median wait of the turns the silence timeout released
(`fallback_*`: pauses Smart Turn judged unfinished, where waiting is the point).

The tutor's opening reply (the LLM runs on the system prompt alone when the client
connects) is a bot-only turn: it is logged once with its LLM time to first token,
text-to-speech time to first audio and the time to the first bot audio from the
start of its generation (`first_audio_ms`), kept in `opening`, and left out of the
turns, the client's latency message and the percentiles, which measure learner turns.

What the learner said and the tutor answered is logged only at DEBUG. The record
carries the numbers both in its message and as `extra` attributes.
"""

import logging
import math
import time
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import (
    ProcessingMetricsData,
    TextAggregationMetricsData,
    TTFBMetricsData,
    TTSUsageMetricsData,
    TurnMetricsData,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService

logger = logging.getLogger(__name__)

# The RTVI server message the call page reads the last turn's latency from.
LATENCY_MESSAGE_TYPE = "turn-latency"


@dataclass(frozen=True)
class TurnLatency:
    """The measured latencies of one turn, in seconds; None when not measured."""

    voice_to_voice_s: float | None
    stt_s: float | None
    llm_ttft_s: float | None
    tts_first_audio_s: float | None
    interrupted: bool
    turn_end_s: float | None = None
    end_by: str | None = None
    p_complete: float | None = None
    llm_first_clause_s: float | None = None
    tts_first_chars: int | None = None

    def client_message(self) -> dict[str, Any]:
        """The server message sent to the client once the bot starts speaking."""
        return {"type": LATENCY_MESSAGE_TYPE, **_milliseconds(self)}


@dataclass(frozen=True)
class CallSummary:
    turns: int
    measured: int
    interrupted: int
    p50_s: float | None
    p95_s: float | None
    model_turns: int = 0
    model_p50_s: float | None = None
    model_p95_s: float | None = None
    fallback_turns: int = 0
    fallback_wait_p50_s: float | None = None


def percentile(values: Sequence[float], q: float) -> float:
    """The `q`-th percentile (0 to 100) with linear interpolation between ranks."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarise(turns: Sequence[TurnLatency]) -> CallSummary:
    def pct(values: Sequence[float], q: float) -> float | None:
        return percentile(values, q) if values else None

    latencies = [t.voice_to_voice_s for t in turns if t.voice_to_voice_s is not None]
    model = [
        t.voice_to_voice_s for t in turns if t.end_by == "model" and t.voice_to_voice_s is not None
    ]
    fallback = [t for t in turns if t.end_by == "fallback"]
    waits = [t.turn_end_s for t in fallback if t.turn_end_s is not None]
    return CallSummary(
        turns=len(turns),
        measured=len(latencies),
        interrupted=sum(t.interrupted for t in turns),
        p50_s=pct(latencies, 50),
        p95_s=pct(latencies, 95),
        model_turns=len(model),
        model_p50_s=pct(model, 50),
        model_p95_s=pct(model, 95),
        fallback_turns=len(fallback),
        fallback_wait_p50_s=pct(waits, 50),
    )


def _milliseconds(turn: TurnLatency) -> dict[str, Any]:
    def ms(seconds: float | None) -> int | None:
        return None if seconds is None else round(seconds * 1000)

    return {
        "voice_to_voice_ms": ms(turn.voice_to_voice_s),
        "stt_ms": ms(turn.stt_s),
        "llm_ttft_ms": ms(turn.llm_ttft_s),
        "tts_first_audio_ms": ms(turn.tts_first_audio_s),
        "interrupted": turn.interrupted,
    }


def _log_values(turn: TurnLatency) -> dict[str, Any]:
    """The client's values plus how the turn was detected, for the log only."""
    return {
        **_milliseconds(turn),
        "turn_end_ms": None if turn.turn_end_s is None else round(turn.turn_end_s * 1000),
        "end_by": turn.end_by,
        "p_complete": None if turn.p_complete is None else round(turn.p_complete, 2),
        "llm_first_clause_ms": None
        if turn.llm_first_clause_s is None
        else round(turn.llm_first_clause_s * 1000),
        "tts_first_chars": turn.tts_first_chars,
    }


def _ms(seconds: float | None) -> int | None:
    return None if seconds is None else round(seconds * 1000)


def _fields(values: dict[str, Any]) -> str:
    return " ".join(f"{key}={'-' if value is None else value}" for key, value in values.items())


@dataclass
class _Turn:
    """A turn being measured: from the learner's end of speech to the reply's end."""

    user_stopped_at: float
    released: bool = False
    voice_to_voice_s: float | None = None
    stt_s: float | None = None
    llm_ttft_s: float | None = None
    tts_first_audio_s: float | None = None
    llm_first_clause_s: float | None = None
    tts_first_chars: int | None = None
    first_audio_s: float | None = None  # opening turn only
    bot_speaking: bool = False
    # The tutor's opening reply: no learner speech, `user_stopped_at` is its start.
    opening: bool = False
    turn_end_s: float | None = None
    # Smart Turn's last verdict in the turn: (is_complete, probability).
    prediction: tuple[bool, float] | None = None
    said: list[str] = field(default_factory=list)
    answered: list[str] = field(default_factory=list)

    def result(self, *, interrupted: bool) -> TurnLatency:
        return TurnLatency(
            self.voice_to_voice_s,
            self.stt_s,
            self.llm_ttft_s,
            self.tts_first_audio_s,
            interrupted,
            turn_end_s=self.turn_end_s,
            end_by=self._end_by(),
            p_complete=None if self.prediction is None else self.prediction[1],
            llm_first_clause_s=self.llm_first_clause_s,
            tts_first_chars=self.tts_first_chars,
        )

    def _end_by(self) -> str | None:
        if not self.released or self.prediction is None:
            return None
        return "model" if self.prediction[0] else "fallback"


LatencySink = Callable[[TurnLatency], Coroutine[Any, Any, None]]


class TurnMetricsObserver(BaseObserver):
    """Measures every turn of a call and logs it without its text."""

    def __init__(
        self,
        *,
        on_latency: LatencySink | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(observe_every_push=False)
        self._on_latency = on_latency
        self._clock = clock
        self._turn: _Turn | None = None
        self._learner_seen = False
        self.turns: list[TurnLatency] = []
        self.opening: TurnLatency | None = None

    async def on_push_frame(self, data: FramePushed) -> None:
        # The output transport pushes the bot speaking frames both ways; one is enough.
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        frame, turn = data.frame, self._turn
        if isinstance(frame, VADUserStartedSpeakingFrame):
            # The learner talks over the reply, or before its first audio; otherwise
            # they only paused inside the turn and it goes on.
            if turn is not None and (turn.bot_speaking or turn.released):
                self._finish(turn, interrupted=True)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._learner_stopped(turn, frame.timestamp - frame.stop_secs)
        elif turn is None:
            if isinstance(frame, LLMFullResponseStartFrame) and not self._learner_seen:
                self._learner_seen = True  # only the first reply can be the opening
                self._turn = _Turn(user_stopped_at=self._clock(), opening=True)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            if not turn.released:
                turn.released = True
                turn.turn_end_s = max(0.0, self._clock() - turn.user_stopped_at)
        elif isinstance(frame, MetricsFrame):
            _take_metrics(turn, frame, data.source)
        elif isinstance(frame, BotStartedSpeakingFrame):
            await self._bot_started(turn)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if turn.bot_speaking:
                self._finish(turn, interrupted=False)
        elif isinstance(frame, TranscriptionFrame):
            turn.said.append(frame.text)
        elif isinstance(frame, LLMTextFrame):
            turn.answered.append(frame.text)

    def summary(self) -> CallSummary:
        return summarise(self.turns)

    def log_summary(self) -> CallSummary:
        """Log the call summary at INFO and return it."""
        summary = self.summary()

        def ms(seconds: float | None) -> int | None:
            return None if seconds is None else round(seconds * 1000)

        values = {
            "turns": summary.turns,
            "measured": summary.measured,
            "interrupted": summary.interrupted,
            "p50_ms": ms(summary.p50_s),
            "p95_ms": ms(summary.p95_s),
            "model_turns": summary.model_turns,
            "model_p50_ms": ms(summary.model_p50_s),
            "model_p95_ms": ms(summary.model_p95_s),
            "fallback_turns": summary.fallback_turns,
            "fallback_wait_p50_ms": ms(summary.fallback_wait_p50_s),
        }
        logger.info("call summary %s", _fields(values), extra={"call_summary": asdict(summary)})
        return summary

    def _learner_stopped(self, turn: _Turn | None, at: float) -> None:
        self._learner_seen = True
        if turn is not None and turn.opening:
            # The learner spoke over the opener: it is dropped, their turn is measured.
            self._turn = turn = None
        if turn is None:
            self._turn = _Turn(user_stopped_at=at)
        elif not turn.released:
            turn.user_stopped_at = at  # a pause inside the turn: measure from the last stop

    async def _bot_started(self, turn: _Turn) -> None:
        if turn.bot_speaking:
            return
        turn.bot_speaking = True
        elapsed = max(0.0, self._clock() - turn.user_stopped_at)
        if turn.opening:
            turn.first_audio_s = elapsed
            return
        turn.voice_to_voice_s = elapsed
        if self._on_latency is not None:
            await self._on_latency(turn.result(interrupted=False))

    def _finish(self, turn: _Turn, *, interrupted: bool) -> None:
        self._turn = None
        result = turn.result(interrupted=interrupted)
        if turn.opening:
            self.opening = result
            values = {
                "llm_ttft_ms": _ms(result.llm_ttft_s),
                "tts_first_audio_ms": _ms(result.tts_first_audio_s),
                "first_audio_ms": _ms(turn.first_audio_s),
                "interrupted": interrupted,
            }
            logger.info("opening turn %s", _fields(values), extra={"opening_turn": values})
            return
        self.turns.append(result)
        values = _log_values(result)
        logger.info("turn %s", _fields(values), extra={"turn_latency": values})
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "turn text learner=%r tutor=%r", " ".join(turn.said), "".join(turn.answered)
            )


def _first_positive(current: float | None, value: float) -> float | None:
    """Keep the first measurement of the turn; a zero TTFB is a cancelled one."""
    return current if current is not None or value <= 0 else value


def _take_metrics(turn: _Turn, frame: MetricsFrame, source: Any) -> None:
    for data in frame.data:
        if isinstance(data, TurnMetricsData):
            turn.prediction = (data.is_complete, data.probability)
        elif isinstance(source, STTService) and isinstance(data, ProcessingMetricsData):
            turn.stt_s = _first_positive(turn.stt_s, data.value)
        elif isinstance(source, LLMService) and isinstance(data, TTFBMetricsData):
            turn.llm_ttft_s = _first_positive(turn.llm_ttft_s, data.value)
        elif isinstance(source, TTSService) and isinstance(data, TTFBMetricsData):
            turn.tts_first_audio_s = _first_positive(turn.tts_first_audio_s, data.value)
        elif isinstance(source, TTSService) and isinstance(data, TextAggregationMetricsData):
            turn.llm_first_clause_s = _first_positive(turn.llm_first_clause_s, data.value)
        elif (
            isinstance(source, TTSService)
            and isinstance(data, TTSUsageMetricsData)
            and turn.tts_first_chars is None
        ):
            turn.tts_first_chars = data.value
