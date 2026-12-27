"""Spoken commands the learner can give the tutor during a call.

Only the speech speed is a command: "slower" and "faster" change how fast the voice
speaks, which the language model cannot do. Everything else a learner asks for
("repeat", "explain that word") is handled by the prompt.

A transcript is a command only when it is short (at most `MAX_COMMAND_WORDS` words)
and nothing in it but the command phrase and polite filler ("can you", "please",
"a bit"), so "my bike is faster than yours" or "the slower the better" are not.
Phrases are listed per target language: English plus the Spanish forms learners
at the target-language level are likely to use.
"""

import re
import unicodedata
from typing import Literal

from parlora_core.languages import LanguageCode

type SpeedCommand = Literal["slower", "faster"]

MAX_COMMAND_WORDS = 6

_PHRASES: dict[str, dict[SpeedCommand, frozenset[str]]] = {
    "en": {
        "slower": frozenset(
            {
                "slower",
                "slow",
                "slowly",
                "more slowly",
                "slow down",
                "mas despacio",
                "despacio",
                "mas lento",
                "mas lentamente",
            }
        ),
        "faster": frozenset(
            {"faster", "quicker", "speed up", "more quickly", "mas rapido", "mas deprisa"}
        ),
    }
}

_FILLER: dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "please",
            "can",
            "could",
            "would",
            "you",
            "will",
            "a",
            "bit",
            "little",
            "just",
            "speak",
            "talk",
            "go",
            "to",
            "me",
            "it",
            "thanks",
            "thank",
            "so",
            "ok",
            "okay",
            "hey",
            "tutor",
            "por",
            "favor",
            "puedes",
            "podrias",
            "podria",
            "hablar",
            "habla",
            "mas",
            "un",
            "poco",
        }
    )
}


def _words(text: str) -> list[str]:
    """Lowercase words without accents or punctuation (apostrophes kept)."""
    plain = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.findall(r"[\w']+", plain)


def speed_command(text: str, language: LanguageCode) -> SpeedCommand | None:
    """`"slower"` or `"faster"` when `text` is essentially that request, else `None`."""
    phrases = _PHRASES.get(str(language))
    words = _words(text)
    if phrases is None or not words or len(words) > MAX_COMMAND_WORDS:
        return None
    filler = _FILLER[str(language)]
    found: set[SpeedCommand] = set()
    rest = words
    for command, options in phrases.items():
        for phrase in sorted(options, key=lambda p: -len(p.split())):
            parts = phrase.split()
            for start in range(len(rest) - len(parts) + 1):
                if rest[start : start + len(parts)] == parts:
                    found.add(command)
                    rest = rest[:start] + rest[start + len(parts) :]
                    break
    if len(found) != 1 or any(word not in filler for word in rest):
        return None
    return next(iter(found))
