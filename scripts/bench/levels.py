"""Level evals: the same learner script at A2 and B2 on the host's Ollama.

The tutor must sound different at different levels. This runs one scripted
conversation (`fixtures/synthetic/levels/learner-script.txt`, written for the evals)
at each level with the real composed prompt and the real history window: the tutor
opens the call from the system prompt alone, then answers every learner line. Each
level's replies are measured, never stored, in words per reply, words per sentence,
syllables per word and the Flesch-Kincaid grade for the first and the last third of
the conversation, so a level that fades towards the model's default register shows.

The result (component `levels`) holds numbers only: no learner line, no reply and no
prompt text. The check `levels_differ` passes when B2 exceeds A2 on words per
sentence and on the grade in both thirds; it only warns otherwise (CI has no GPU).

Usage: python -m scripts.bench.levels [MODEL] [--endpoint URL] [--output-dir DIR]
"""

import argparse
import hashlib
import platform
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from parlora_core.cefr import CefrLevel
from parlora_core.history import HistoryWindow
from parlora_core.languages import LanguageCode
from parlora_core.ports import Message
from parlora_server.voice.prompts import compose_prompt
from scripts.bench.common.budgets import Check
from scripts.bench.common.ollama import model_software
from scripts.bench.common.readability import aggregate, measure, thirds
from scripts.bench.common.results import RESULTS_DIR, write_result
from scripts.bench.common.schema import build_result, slug
from scripts.bench.host import OLLAMA, collect_machine
from scripts.bench.llm import Ollama, OllamaError, capabilities

EN = LanguageCode("en")
TOPIC = "My last holiday"
SCRIPT = Path(__file__).resolve().parents[2] / "fixtures/synthetic/levels/learner-script.txt"
DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
LEVELS = (CefrLevel.A2, CefrLevel.B2)
NUM_CTX = 4096
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 128}
KEEP_ALIVE = "10m"

Chat = Callable[[Sequence[Message]], str]


def learner_lines(path: Path = SCRIPT) -> list[str]:
    """The learner script: one line per turn, blank lines and `#` comments ignored."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def run_conversation(
    chat: Chat, level: CefrLevel, topic: str, lines: Sequence[str], *, num_ctx: int = NUM_CTX
) -> list[str]:
    """Play `lines` at `level`; the replies to them (the opening is not included)."""
    window = HistoryWindow.for_context(num_ctx)
    messages = [Message("system", compose_prompt(EN, level, topic))]
    messages.append(Message("assistant", chat(window.window(messages))))  # the opening
    replies = []
    for line in lines:
        messages.append(Message("user", line))
        reply = chat(window.window(messages))
        messages.append(Message("assistant", reply))
        replies.append(reply)
    return replies


def level_measurements(replies: Sequence[str]) -> dict[str, Any]:
    """Numbers for one level: its reply count and the two thirds."""
    first, last = thirds([measure(reply) for reply in replies])
    return {
        "replies": len(replies),
        "first_third": aggregate(first).to_dict(),
        "last_third": aggregate(last).to_dict(),
    }


def _levels_differ(per_level: dict[str, dict[str, Any]]) -> Check:
    low, high = per_level[LEVELS[0].value.lower()], per_level[LEVELS[-1].value.lower()]
    margins = [
        high[third][key] - low[third][key]
        for third in ("first_third", "last_third")
        for key in ("words_per_sentence", "grade")
    ]
    worst = min(margins)
    return Check(
        name="levels_differ",
        status="pass" if worst > 0 else "warn",
        value=round(worst, 3),
        limit=0.0,
        unit="smallest B2 - A2 margin (words per sentence and grade, both thirds)",
        detail="B2 must exceed A2 in every measure and third",
    )


def prompt_digest() -> str:
    """A hash of the composed prompts of the evaluated levels, so a prompt change shows."""
    text = "\n".join(compose_prompt(EN, level, TOPIC) for level in LEVELS)
    return hashlib.sha256(text.encode()).hexdigest()


def build_levels_result(
    replies: Mapping[str, Sequence[str]],
    *,
    model: str,
    topic_id: str,
    lines: int,
    machine: dict[str, Any],
    software: dict[str, Any],
    created_at: datetime | None = None,
) -> dict[str, Any]:
    per_level = {level: level_measurements(texts) for level, texts in replies.items()}
    return build_result(
        component="levels",
        variant=slug(f"{'-'.join(replies)}-{model}"),
        machine=machine,
        software=software,
        settings={
            "model": model,
            "num_ctx": NUM_CTX,
            "options": OPTIONS,
            "levels": list(replies),
            "learner_lines": lines,
            "topic_id": topic_id,
            "prompts_sha256": prompt_digest(),
            "measures": "Flesch-Kincaid grade, syllables by vowel-group heuristic; "
            "first and last third of the replies, the opening excluded",
        },
        measurements={"levels": per_level},
        checks=[_levels_differ(per_level).to_dict()],
        created_at=created_at,
    )


def ollama_chat(client: Ollama, model: str, *, thinking: bool) -> Chat:
    def chat(messages: Sequence[Message]) -> str:
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "options": {"num_ctx": NUM_CTX, **OPTIONS},
            "keep_alive": KEEP_ALIVE,
        }
        if thinking:
            body["think"] = False
        return str(client.post("/api/chat", body)["message"]["content"]).strip()

    return chat


def evaluate(client: Ollama, model: str, lines: Sequence[str]) -> dict[str, Any]:
    software = {
        "python": platform.python_version(),
        "ollama": str(client.get("/api/version")["version"]),
        **model_software(client.get("/api/tags"), model),
    }
    chat = ollama_chat(client, model, thinking="thinking" in capabilities(client, model))
    replies = {level.value.lower(): run_conversation(chat, level, TOPIC, lines) for level in LEVELS}
    return build_levels_result(
        replies,
        model=model,
        topic_id="synthetic-learner-script",
        lines=len(lines),
        machine=collect_machine(),
        software=software,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    parser.add_argument("--endpoint", default=OLLAMA)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    try:
        result = evaluate(Ollama(args.endpoint), args.model, learner_lines())
    except OllamaError as error:
        print(
            f"{error}\nStart Ollama (the Ollama app or `ollama serve`) and retry.", file=sys.stderr
        )
        return 2
    except LookupError as error:
        print(error, file=sys.stderr)
        return 2
    path = write_result(result, args.output_dir)
    for level, m in result["measurements"]["levels"].items():
        first, last = m["first_third"], m["last_third"]
        print(
            f"levels: {level.upper()} words/sentence {first['words_per_sentence']:.1f} -> "
            f"{last['words_per_sentence']:.1f}, grade {first['grade']:.1f} -> {last['grade']:.1f}"
        )
    check = result["checks"][0]
    print(f"levels: {check['name']} {check['status']} -> {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
