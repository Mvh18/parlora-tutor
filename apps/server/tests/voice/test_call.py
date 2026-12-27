"""The WebRTC call starter against a real aiortc offer, with fake models (no GPU).

The offer comes from an aiortc peer in the same process, with host candidates
only: nothing leaves the machine and no audio is sent.
"""

import asyncio
from typing import Any

import pytest
from aiortc import RTCPeerConnection
from fakes import FakeLanguageModel, FakeSpeechToText, FakeTextToSpeech
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn, SmartTurnParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    LLMRunFrame,
    TextFrame,
    UserStartedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed

from parlora_core.cefr import CefrLevel
from parlora_core.languages import LanguageCode
from parlora_core.learner import LearnerRef
from parlora_core.session import SessionSettings
from parlora_server.config import Settings
from parlora_server.voice.call import (
    ActivityObserver,
    WebRTCCallStarter,
    latency_messages,
    open_call_on_connect,
    pipeline_params,
)
from parlora_server.voice.metrics import TurnLatency
from parlora_server.voice.registry import (
    CallHooks,
    IceCandidate,
    InvalidOfferError,
    SdpDescription,
)
from parlora_server.voice.runtime import VoiceRuntime

pytestmark = pytest.mark.unit

EN = LanguageCode("en")
SESSION = SessionSettings(LearnerRef("ephemeral:test"), EN, EN, CefrLevel.B1, "Weekend plans")


class AlwaysComplete(BaseSmartTurn):
    def __init__(self, fallback_secs: float = 3.0) -> None:
        super().__init__(params=SmartTurnParams(stop_secs=fallback_secs))

    def _predict_endpoint(self, audio_array: Any) -> dict[str, Any]:
        return {"prediction": 1, "probability": 1.0}


def fake_runtime(requested_fallbacks: list[float] | None = None) -> VoiceRuntime:
    def analysers(fallback_secs: float) -> tuple[Any, Any]:
        if requested_fallbacks is not None:
            requested_fallbacks.append(fallback_secs)
        return None, AlwaysComplete(fallback_secs)

    components: dict[str, Any] = {
        "stt": FakeSpeechToText(),
        "llm": FakeLanguageModel(),
        "tts": FakeTextToSpeech(),
        "vad": analysers,
    }

    def loader(name: str) -> Any:
        async def load() -> Any:
            return components[name]

        return load

    runtime = VoiceRuntime(enabled=True, loaders={name: loader(name) for name in components})
    asyncio.run(runtime.load())
    return runtime


async def browser_offer() -> tuple[RTCPeerConnection, SdpDescription]:
    peer = RTCPeerConnection()
    peer.addTransceiver("audio", direction="sendrecv")
    await peer.setLocalDescription(await peer.createOffer())
    local = peer.localDescription
    return peer, SdpDescription(local.sdp, local.type)


def test_the_pipeline_reports_ttfb_and_usage_metrics_at_the_call_rates() -> None:
    params = pipeline_params()

    # Usage metrics carry each clause's length, which the turn observer logs.
    assert (params.enable_metrics, params.enable_usage_metrics) == (True, True)
    assert (params.audio_in_sample_rate, params.audio_out_sample_rate) == (16_000, 24_000)


def test_the_runtime_builds_the_analysers_for_the_requested_fallback() -> None:
    requested: list[float] = []
    runtime = fake_runtime(requested)

    _, turn = runtime.analysers(2.5)

    assert requested == [2.5]
    assert turn.params.stop_secs == 2.5  # type: ignore[attr-defined]


@pytest.mark.slow
@pytest.mark.parametrize(("level", "fallback_secs"), [(CefrLevel.A1, 3.0), (CefrLevel.B2, 2.0)])
def test_each_call_waits_the_turn_fallback_of_its_level(
    level: CefrLevel, fallback_secs: float
) -> None:
    requested: list[float] = []
    starter = WebRTCCallStarter(fake_runtime(requested), Settings(_env_file=None))
    session = SessionSettings(LearnerRef("ephemeral:test"), EN, EN, level, "Weekend plans")
    ended = asyncio.Event()

    async def scenario() -> None:
        peer, offer = await browser_offer()
        try:
            call, _ = await starter(offer, session, CallHooks(lambda: None, ended.set))
            await call.close()
            await asyncio.wait_for(ended.wait(), timeout=10)
        finally:
            await peer.close()

    asyncio.run(scenario())

    assert requested == [fallback_secs]


@pytest.mark.slow
def test_an_offer_is_answered_and_the_call_closes_cleanly() -> None:
    starter = WebRTCCallStarter(fake_runtime(), Settings(_env_file=None))
    ended = asyncio.Event()

    async def scenario() -> SdpDescription:
        peer, offer = await browser_offer()
        hooks = CallHooks(activity=lambda: None, ended=ended.set)
        try:
            call, answer = await starter(offer, SESSION, hooks)
            candidate = "candidate:1 1 udp 2122260223 127.0.0.1 50000 typ host"
            await call.add_ice_candidates(
                [IceCandidate(candidate, "0", 0), IceCandidate("", "0", 0)]
            )
            await call.close()
            await asyncio.wait_for(ended.wait(), timeout=10)
        finally:
            await peer.close()
        return answer

    answer = asyncio.run(scenario())

    assert answer.type == "answer"
    assert "m=audio" in answer.sdp


@pytest.mark.slow
def test_the_call_starts_with_the_prompt_of_the_sessions_level_and_topic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from parlora_server.voice import call as call_module
    from parlora_server.voice.pipeline import build_pipeline as real_build
    from parlora_server.voice.prompts import compose_prompt

    used: list[str] = []

    def build(**kwargs: Any) -> Any:
        used.append(kwargs["system_prompt"])
        return real_build(**kwargs)

    monkeypatch.setattr(call_module, "build_pipeline", build)
    starter = WebRTCCallStarter(fake_runtime(), Settings(_env_file=None))
    ended = asyncio.Event()

    async def scenario() -> None:
        peer, offer = await browser_offer()
        try:
            call, _ = await starter(offer, SESSION, CallHooks(lambda: None, ended.set))
            await call.close()
            await asyncio.wait_for(ended.wait(), timeout=10)
        finally:
            await peer.close()

    asyncio.run(scenario())

    assert used == [compose_prompt(EN, CefrLevel.B1, "Weekend plans")]


def test_an_unusable_offer_is_invalid_without_quoting_it() -> None:
    starter = WebRTCCallStarter(fake_runtime(), Settings(_env_file=None))
    hooks = CallHooks(activity=lambda: None, ended=lambda: None)

    with pytest.raises(InvalidOfferError) as error:
        asyncio.run(starter(SdpDescription("SECRET-SDP-MARKER", "offer"), SESSION, hooks))

    assert "SECRET-SDP-MARKER" not in str(error.value)


def test_the_activity_observer_reports_speech_starts_only() -> None:
    seen: list[str] = []
    observer = ActivityObserver(lambda: seen.append("activity"))

    async def push(frame: Any) -> None:
        await observer.on_push_frame(
            FramePushed(
                source=None,  # type: ignore[arg-type]
                destination=None,  # type: ignore[arg-type]
                frame=frame,
                direction=None,  # type: ignore[arg-type]
                timestamp=0,
            )
        )

    async def scenario() -> None:
        await push(UserStartedSpeakingFrame())
        await push(TextFrame("hello"))
        await push(BotStartedSpeakingFrame())

    asyncio.run(scenario())
    assert seen == ["activity", "activity"]


def test_a_connecting_client_queues_one_llm_run_for_the_opening() -> None:
    queued: list[list[Frame]] = []

    async def queue_frames(frames: list[Frame]) -> None:
        queued.append(frames)

    asyncio.run(open_call_on_connect(queue_frames)(object(), object()))

    assert len(queued) == 1
    assert [type(f) for f in queued[0]] == [LLMRunFrame]


def test_turn_latency_is_sent_to_the_client_as_a_server_message() -> None:
    class Rtvi:
        def __init__(self) -> None:
            self.sent: list[Any] = []

        async def send_server_message(self, data: Any) -> None:
            self.sent.append(data)

    rtvi = Rtvi()
    send = latency_messages(lambda: rtvi)

    asyncio.run(send(TurnLatency(0.9, 0.1, 0.3, 0.2, interrupted=False)))

    assert rtvi.sent == [
        {
            "type": "turn-latency",
            "voice_to_voice_ms": 900,
            "stt_ms": 100,
            "llm_ttft_ms": 300,
            "tts_first_audio_ms": 200,
            "interrupted": False,
        }
    ]


def _free_udp_range(size: int) -> range:
    import socket

    for start in range(46000, 46900, size + 1):
        ports = range(start, start + size)
        held = []
        try:
            for port in ports:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                held.append(s)
                s.bind(("127.0.0.1", port))  # probing on loopback, closed at once
        except OSError:
            continue
        finally:
            for s in held:
                s.close()
        return ports
    pytest.skip("no free UDP port range on this machine")


@pytest.mark.slow
def test_with_an_ice_host_the_answer_advertises_it_inside_the_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aioice.ice

    monkeypatch.setattr(aioice.ice, "asyncio", vars(aioice.ice)["asyncio"])  # restored afterwards
    ports = _free_udp_range(8)
    settings = Settings(
        _env_file=None,
        voice={"ice_host": "192.0.2.10", "ice_port_min": ports[0], "ice_port_max": ports[-1]},
    )
    starter = WebRTCCallStarter(fake_runtime(), settings)
    ended = asyncio.Event()

    async def scenario() -> SdpDescription:
        peer, offer = await browser_offer()
        try:
            call, answer = await starter(
                offer, SESSION, CallHooks(activity=lambda: None, ended=ended.set)
            )
            await call.close()
            await asyncio.wait_for(ended.wait(), timeout=10)
        finally:
            await peer.close()
        return answer

    answer = asyncio.run(scenario())

    hosts = [
        line.split()[4:6]
        for line in answer.sdp.splitlines()
        if line.startswith("a=candidate:") and " typ host" in line and " udp " in line.lower()
    ]
    assert hosts, "the answer carries host candidates"
    assert all(address == "192.0.2.10" and int(port) in ports for address, port in hosts)
