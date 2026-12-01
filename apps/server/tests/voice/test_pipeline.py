"""The call pipeline with fake adapters and a scripted turn analyser (no models, no GPU)."""

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from fakes import FakeLanguageModel, FakeSpeechToText, FakeTextToSpeech
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn, SmartTurnParams
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMRunFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import SleepFrame, run_test

from parlora_core.audio import AudioChunk
from parlora_core.cefr import CefrLevel
from parlora_core.languages import LanguageCode
from parlora_core.pacing import pacing_for
from parlora_core.ports import Message
from parlora_server.config import Settings, VadSettings
from parlora_server.voice import pipeline as voice
from parlora_server.voice.pacing import CallPacing
from parlora_server.voice.prompts import compose_prompt

pytestmark = pytest.mark.unit

EN = LanguageCode("en")
RATE = 16_000
FRAME_MS = 20
PROMPT = "You are a friendly English conversation partner."


class Passthrough(FrameProcessor):
    """Stands in for the WebRTC transport: frames go straight through."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class ScriptedTurn(BaseSmartTurn):
    """Smart Turn with scripted verdicts instead of the model (1 complete, 0 incomplete)."""

    def __init__(self, verdicts: Sequence[int], fallback_secs: float = 3.0) -> None:
        super().__init__(params=SmartTurnParams(stop_secs=fallback_secs))
        self.verdicts = list(verdicts)
        self.asked = 0

    def _predict_endpoint(self, audio_array: Any) -> dict[str, Any]:
        self.asked += 1
        verdict = self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]
        return {"prediction": verdict, "probability": float(verdict)}


def audio(ms: int, loud: bool) -> list[Frame]:
    samples = RATE * FRAME_MS // 1000
    level = 3_000 if loud else 0
    chunk = (np.full(samples, level, dtype=np.int16)).tobytes()
    return [InputAudioRawFrame(chunk, RATE, 1) for _ in range(ms // FRAME_MS)]


def utterance(speech_ms: int = 600) -> list[Frame]:
    return [
        VADUserStartedSpeakingFrame(start_secs=0.2),
        *audio(speech_ms, loud=True),
        VADUserStoppedSpeakingFrame(stop_secs=0.2),
    ]


@dataclass
class Call:
    stt: FakeSpeechToText = field(default_factory=FakeSpeechToText)
    llm: FakeLanguageModel = field(default_factory=FakeLanguageModel)
    tts: FakeTextToSpeech = field(default_factory=FakeTextToSpeech)
    turn: ScriptedTurn = field(default_factory=lambda: ScriptedTurn([1]))
    prompt: str = PROMPT
    pacing: CallPacing = field(default_factory=lambda: CallPacing(pacing_for(CefrLevel.B2)))
    num_ctx: int = 4096

    def run(self, frames: Sequence[Frame]) -> Sequence[Frame]:
        built = voice.build_pipeline(
            transport_in=Passthrough(),
            transport_out=Passthrough(),
            models=voice.VoiceModels(self.stt, self.llm, self.tts),
            settings=Settings(_env_file=None, llm={"num_ctx": self.num_ctx}),
            language=EN,
            system_prompt=self.prompt,
            pacing=self.pacing,
            vad=None,
            turn_analyzer=self.turn,
        )
        params = PipelineParams(audio_in_sample_rate=RATE, audio_out_sample_rate=24_000)
        down, _ = asyncio.run(
            run_test(built.pipeline, frames_to_send=frames, pipeline_params=params)
        )
        return down


def test_one_turn_goes_from_speech_to_bot_audio() -> None:
    call = Call()

    down = call.run([*utterance(), *audio(200, loud=False), SleepFrame(0.5)])

    assert len(call.stt.calls) == 1, "the utterance is transcribed once"
    assert call.stt.calls[0].sample_rate == RATE
    assert call.llm.calls == [
        [Message("system", PROMPT), Message("user", "I went to the market yesterday.")]
    ]
    assert call.tts.texts, "the reply reaches text-to-speech"
    assert any(isinstance(f, TTSAudioRawFrame) for f in down), "bot audio reaches the output"


def test_the_composed_system_prompt_is_identical_in_every_turn_of_the_call() -> None:
    prompt = compose_prompt(EN, CefrLevel.A2, "Weekend plans")
    call = Call(prompt=prompt)
    one_turn = [*utterance(), *audio(200, loud=False), SleepFrame(0.5)]

    call.run([*one_turn, *one_turn, *one_turn])

    assert len(call.llm.calls) == 3
    assert [request[0] for request in call.llm.calls] == [Message("system", prompt)] * 3
    assert len(call.llm.calls[2]) > len(call.llm.calls[0]), "the history grows, the prompt does not"


TWO_CLAUSES = ("Well, that sounds like fun. ", "Tell me more about it?")


def test_every_clause_is_spoken_at_the_speed_of_the_calls_level() -> None:
    call = Call(
        llm=FakeLanguageModel(chunks=TWO_CLAUSES),
        pacing=CallPacing(pacing_for(CefrLevel.A2)),
    )

    call.run([*utterance(), *audio(200, loud=False), SleepFrame(0.5)])

    assert len(call.tts.texts) == 2, "the reply goes to text-to-speech in two clauses"
    assert call.tts.speeds == [0.90, 0.90]


@dataclass
class SlowingTextToSpeech(FakeTextToSpeech):
    """Slows the call down as soon as it has been asked for its first clause."""

    pacing: CallPacing = field(default_factory=lambda: CallPacing(pacing_for(CefrLevel.B2)))

    async def stream_speech(
        self, text: str, *, language: LanguageCode, voice: str, speed: float = 1.0
    ) -> AsyncIterator[AudioChunk]:
        async for chunk in super().stream_speech(text, language=language, voice=voice, speed=speed):
            yield chunk
        if len(self.speeds) == 1:
            self.pacing.slower()


def test_a_speed_change_applies_from_the_next_clause_only() -> None:
    pacing = CallPacing(pacing_for(CefrLevel.B2))
    tts = SlowingTextToSpeech(pacing=pacing)
    call = Call(tts=tts, llm=FakeLanguageModel(chunks=TWO_CLAUSES), pacing=pacing)

    call.run([*utterance(), *audio(200, loud=False), SleepFrame(0.5)])

    assert tts.speeds == [1.0, 0.9]


def test_the_tutor_opens_the_call_when_the_run_frame_arrives_without_learner_audio() -> None:
    call = Call(llm=FakeLanguageModel(chunks=("Hi! ", "Do you like family dinners?")))

    down = call.run([LLMRunFrame(), SleepFrame(0.5)])

    assert call.stt.calls == [], "no learner audio was sent"
    assert call.llm.calls == [[Message("system", PROMPT)]], "one request, system message only"
    assert any(isinstance(f, TTSAudioRawFrame) for f in down), "the opening is spoken"


def test_the_opening_reply_is_kept_in_the_conversation_context() -> None:
    llm = FakeLanguageModel(chunks=("Hello! What is your name?",))
    call = Call(llm=llm)

    call.run(
        [LLMRunFrame(), SleepFrame(0.5), *utterance(), *audio(200, loud=False), SleepFrame(0.5)]
    )

    second = llm.calls[1]
    assert [m.role for m in second] == ["system", "assistant", "user"]
    assert second[1].content == "Hello! What is your name?"


def test_a_pause_inside_a_sentence_stays_one_turn() -> None:
    call = Call(turn=ScriptedTurn([0, 1]))
    texts = iter(["Yesterday I went", "to the market."])

    async def transcribe(audio: AudioChunk, *, language: LanguageCode) -> Any:
        call.stt.calls.append(audio)
        from parlora_core.audio import Transcript

        return Transcript(next(texts), language, audio.duration_s, 0.01)

    call.stt.transcribe = transcribe  # type: ignore[method-assign]

    call.run(
        [
            *utterance(),
            *audio(400, loud=False),  # the learner pauses to think
            SleepFrame(0.2),
            *utterance(),
            *audio(200, loud=False),
            SleepFrame(0.5),
        ]
    )

    assert len(call.llm.calls) == 1, "one user turn"
    (user,) = [m for m in call.llm.calls[0] if m.role == "user"]
    assert "Yesterday I went" in user.content
    assert "to the market." in user.content


def test_the_turn_ends_after_the_fallback_timeout_when_the_analyser_is_unsure() -> None:
    call = Call(turn=ScriptedTurn([0], fallback_secs=0.3))

    call.run([*utterance(), *audio(400, loud=False), SleepFrame(0.5)])

    assert len(call.llm.calls) == 1, "silence beyond the fallback ends the turn"


@dataclass
class SlowTextToSpeech(FakeTextToSpeech):
    """Speaks each clause as ten chunks, 50 ms apart, so a learner can talk over it."""

    chunks_sent: int = 0

    async def stream_speech(
        self, text: str, *, language: LanguageCode, voice: str, speed: float = 1.0
    ) -> AsyncIterator[AudioChunk]:
        self.texts.append(text)
        for _ in range(10):
            await asyncio.sleep(0.05)
            self.chunks_sent += 1
            yield self.audio


def test_learner_speech_interrupts_the_bot_and_stops_its_audio() -> None:
    tts = SlowTextToSpeech()
    llm = FakeLanguageModel(
        chunks=["Well,", " that", " is", " a", " long", " story.", " Tell", " me", " more."]
    )
    call = Call(llm=llm, tts=tts)

    down = call.run(
        [
            *utterance(),
            *audio(200, loud=False),
            SleepFrame(0.3),  # the bot starts speaking
            VADUserStartedSpeakingFrame(start_secs=0.2),  # the learner talks over it
            SleepFrame(0.8),
        ]
    )

    # The learner's first turn also starts with an interruption; the barge-in is the last.
    interruptions = [i for i, f in enumerate(down) if isinstance(f, InterruptionFrame)]
    assert len(interruptions) >= 2, "an interruption is raised while the bot speaks"
    barge_in = interruptions[-1]
    assert any(isinstance(f, TTSAudioRawFrame) for f in down[:barge_in]), "the bot was speaking"
    assert not any(isinstance(f, TTSAudioRawFrame) for f in down[barge_in + 1 :]), (
        "no bot audio after the interruption"
    )
    assert tts.chunks_sent < 20, "the rest of the reply is not synthesised"


def test_vad_and_turn_settings_reach_the_analysers() -> None:
    settings = VadSettings(confidence=0.5, start_secs=0.1, stop_secs=0.3, min_volume=0.4)

    params = voice.vad_params(settings)

    assert (params.confidence, params.start_secs, params.stop_secs, params.min_volume) == (
        0.5,
        0.1,
        0.3,
        0.4,
    )


def test_a_long_call_trims_the_history_in_a_block_and_keeps_the_prompt() -> None:
    # num_ctx 1024 leaves a 512-token budget: about 1500 characters of conversation.
    texts = iter(f"turn {i:02d} " + "word " * 40 for i in range(12))
    call = Call(llm=FakeLanguageModel(chunks=("reply " * 30,)), num_ctx=1024)

    async def transcribe(audio: AudioChunk, *, language: LanguageCode) -> Any:
        from parlora_core.audio import Transcript

        return Transcript(next(texts), language, audio.duration_s, 0.01)

    call.stt.transcribe = transcribe  # type: ignore[method-assign]
    one_turn = [*utterance(), *audio(200, loud=False), SleepFrame(0.5)]

    call.run([frame for _ in range(12) for frame in one_turn])

    requests = call.llm.calls
    assert len(requests) == 12
    assert {request[0] for request in requests} == {Message("system", PROMPT)}
    firsts = [request[1].content[:7] for request in requests]
    assert firsts[:2] == ["turn 00", "turn 00"], "short calls send everything"
    assert firsts[-1] != "turn 00", "old exchanges were dropped"
    changes = sum(a != b for a, b in pairwise(firsts))
    assert 1 <= changes <= 3, "the start moves in a few blocks, not on every request"
    assert max(len(request) for request in requests) < 12 * 2, "the request stays bounded"


def say(call: Call, *texts: str) -> None:
    """Run one learner turn per text, the speech-to-text fake hearing each in order."""
    heard = iter(texts)

    async def transcribe(audio: AudioChunk, *, language: LanguageCode) -> Any:
        from parlora_core.audio import Transcript

        return Transcript(next(heard), language, audio.duration_s, 0.01)

    call.stt.transcribe = transcribe  # type: ignore[method-assign]
    one_turn = [*utterance(), *audio(200, loud=False), SleepFrame(0.5)]
    call.run([frame for _ in texts for frame in one_turn])


def test_a_slower_command_slows_the_next_clauses_and_still_reaches_the_llm() -> None:
    call = Call(llm=FakeLanguageModel(chunks=TWO_CLAUSES))

    say(call, "I like football.", "Slower, please.")

    assert call.tts.speeds == [1.0, 1.0, 0.9, 0.9], "the reply to the command is already slower"
    assert call.llm.calls[1][-1] == Message("user", "Slower, please.")


def test_five_slower_commands_at_a1_stop_at_the_lowest_speed() -> None:
    pacing = CallPacing(pacing_for(CefrLevel.A1))
    call = Call(pacing=pacing)

    say(call, *["slower"] * 5)

    assert pacing.speed == pytest.approx(0.70)


def test_a_sentence_that_only_mentions_speed_changes_nothing() -> None:
    pacing = CallPacing(pacing_for(CefrLevel.B2))
    call = Call(pacing=pacing)

    say(call, "My new bike is much faster than the old one.")

    assert pacing.speed == 1.0


def test_speed_changes_are_logged_with_the_value_only(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    call = Call()

    say(call, "Slower, please.")

    messages = [r.getMessage() for r in caplog.records if "speed" in r.getMessage()]
    assert messages == ["speech speed 0.9"]
    assert not any("please" in r.getMessage() for r in caplog.records)
