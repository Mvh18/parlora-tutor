"""The tutor's replies at two levels with the real model. Needs the GPU and Ollama: never in CI."""

import json
import re
from pathlib import Path

import pytest

from parlora_core.cefr import CefrLevel
from parlora_core.ports import Message
from scripts.bench import levels
from scripts.bench.common.schema import validate_result
from scripts.bench.host import OLLAMA, ollama_version
from scripts.bench.llm import Ollama, capabilities

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

# Function words that no English reply to a vocabulary request needs.
SPANISH_WORDS = {"el", "la", "los", "las", "una", "es", "que", "dice", "como", "cómo", "inglés"}


def require_ollama() -> None:
    if ollama_version() is None:
        pytest.skip("Ollama is not running on the host")


def test_b2_replies_are_longer_and_harder_than_a2_in_both_thirds(tmp_path: Path) -> None:
    require_ollama()

    code = levels.main(["--output-dir", str(tmp_path)])

    (path,) = tmp_path.glob("*-levels-*.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    validate_result(result)
    per_level = result["measurements"]["levels"]
    for third in ("first_third", "last_third"):
        for key in ("words_per_sentence", "grade"):
            assert per_level["b2"][third][key] > per_level["a2"][third][key], (third, key)
    assert code == 0


def test_a_vocabulary_request_in_spanish_is_answered_in_english() -> None:
    require_ollama()
    client = Ollama(OLLAMA)
    chat = levels.ollama_chat(
        client,
        levels.DEFAULT_MODEL,
        thinking="thinking" in capabilities(client, levels.DEFAULT_MODEL),
    )
    from parlora_server.voice.prompts import compose_prompt

    prompt = compose_prompt(levels.EN, CefrLevel.A2, levels.TOPIC)
    reply = chat([Message("system", prompt), Message("user", "¿Cómo se dice 'mochila' en inglés?")])

    words = set(re.findall(r"[\w']+", reply.casefold()))
    assert "backpack" in words, reply
    assert not words & SPANISH_WORDS, reply
    assert "¿" not in reply
