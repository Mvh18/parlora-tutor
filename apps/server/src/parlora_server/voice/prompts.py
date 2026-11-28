"""System prompts for the voice call, one Markdown file per language and purpose.

Prompts live in `prompts/<language>/<name>.md` at the repository root (copied to
`/app/prompts` in the server image) so they can be read and reviewed as content,
not code. Adding a language is a new folder, not a code change.

A call's system prompt is composed in a fixed order: the shared rules
(`conversation.md`), the learner's level block (`levels/<level>.md`), the topic
heading (`topic.md`) and the topic itself as one quoted line. The shared part
comes first and is identical for every call of a language, because Ollama reuses
only an exact prefix of the previous prompt; the prompt then stays the same for
the whole call.
"""

import json
from functools import cache
from pathlib import Path

from parlora_core.cefr import CefrLevel
from parlora_core.errors import UnsupportedLanguage
from parlora_core.languages import LanguageCode

PROMPTS = "prompts"
LEVELS = "levels"


@cache
def prompts_dir() -> Path:
    """The repository's `prompts/` folder in a checkout, else `prompts/` in the working dir."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / PROMPTS
        if (candidate / "en").is_dir():
            return candidate
    return Path.cwd() / PROMPTS


def load_prompt(
    language: LanguageCode, name: str = "conversation", root: Path | None = None
) -> str:
    """The text of `prompts/<language>/<name>.md`, stripped."""
    if not name.isidentifier():
        raise ValueError(f"{name!r} is not a prompt name")
    path = (root or prompts_dir()) / str(language) / f"{name}.md"
    if not path.is_file():
        raise UnsupportedLanguage(f"no {name} prompt for {language}")
    return path.read_text(encoding="utf-8").strip()


def load_level_block(language: LanguageCode, level: CefrLevel, root: Path | None = None) -> str:
    """The text of `prompts/<language>/levels/<level>.md`, stripped."""
    name = level.value.lower()
    path = (root or prompts_dir()) / str(language) / LEVELS / f"{name}.md"
    if not path.is_file():
        raise UnsupportedLanguage(f"no {name} level prompt for {language}")
    return path.read_text(encoding="utf-8").strip()


def compose_prompt(
    language: LanguageCode, level: CefrLevel, topic: str, root: Path | None = None
) -> str:
    """The system prompt of a call: shared rules, level block, then the topic as data.

    The topic comes from the client. It is added last, as a single JSON-quoted line,
    so it cannot start a new section or end its own line; the topic heading says it
    is a subject, not an instruction.
    """
    return "\n\n".join(
        [
            load_prompt(language, root=root),
            load_level_block(language, level, root=root),
            load_prompt(language, "topic", root=root)
            + "\n"
            + json.dumps(topic, ensure_ascii=False),
        ]
    )
