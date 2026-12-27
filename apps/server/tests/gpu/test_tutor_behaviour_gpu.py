"""The tutor's behaviour with the real model on the host's Ollama. Needs the GPU: never in CI."""

import asyncio

import httpx2
import pytest

from parlora_core.cefr import CefrLevel
from parlora_core.languages import LanguageCode
from parlora_core.ports import Message
from parlora_server.adapters.llm.ollama import OllamaLanguageModel
from parlora_server.config import LlmSettings
from parlora_server.voice.prompts import compose_prompt

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

LOCAL_OLLAMA = "http://127.0.0.1:11434"
EN = LanguageCode("en")


def local_model() -> OllamaLanguageModel:
    try:
        httpx2.get(LOCAL_OLLAMA + "/api/version", timeout=2).raise_for_status()
    except httpx2.HTTPError:
        pytest.skip("Ollama is not running on the host")
    return OllamaLanguageModel(LOCAL_OLLAMA, LlmSettings().model)


def reply_to(messages: list[Message]) -> str:
    model = local_model()

    async def run() -> str:
        try:
            return "".join([chunk async for chunk in model.stream_reply(messages)])
        finally:
            await model.aclose()

    return asyncio.run(run()).strip()


def test_the_opening_reply_at_a1_is_a_short_question_on_the_topic() -> None:
    prompt = compose_prompt(EN, CefrLevel.A1, "my family")

    reply = reply_to([Message("system", prompt)])

    assert reply.endswith("?"), reply
    assert len(reply.split()) <= 25, reply
