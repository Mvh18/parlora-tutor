"""Readability measures of the tutor's replies, for the level evals.

Standard library only. A reply is measured in words, sentences and syllables; a set
of replies is pooled (total words over total sentences, so long replies weigh more)
into words per reply, words per sentence, syllables per word and the Flesch-Kincaid
grade level, `0.39 * words/sentence + 11.8 * syllables/word - 15.59`.

Syllables are counted with the usual heuristic: groups of vowels (`y` included),
minus a silent final `e`. It is wrong for some words and the same for every level,
so it is good enough to compare an A2 conversation with a B2 one.
"""

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass

_APOSTROPHES = "'\N{RIGHT SINGLE QUOTATION MARK}"
_WORD = re.compile(rf"[^\W\d_]+(?:[{_APOSTROPHES}][^\W\d_]+)*", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?…]+(?:\s+|$)")
_VOWELS = re.compile(r"[aeiouy]+")


@dataclass(frozen=True)
class ReplyMeasures:
    words: int
    sentences: int
    syllables: int


@dataclass(frozen=True)
class Aggregate:
    replies: int
    words_per_reply: float
    words_per_sentence: float
    syllables_per_word: float
    grade: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def count_syllables(word: str) -> int:
    """At least one syllable: vowel groups, minus a silent final `e` (but not `-le`)."""
    letters = word.casefold().translate({ord(c): None for c in _APOSTROPHES})
    count = len(_VOWELS.findall(letters))
    if letters.endswith("e") and not letters.endswith(("le", "ee")) and count > 1:
        count -= 1
    return max(count, 1)


def measure(text: str) -> ReplyMeasures:
    """Words, sentences and syllables of one reply."""
    words = _WORD.findall(text)
    if not words:
        return ReplyMeasures(0, 0, 0)
    segments = [s for s in _SENTENCE_END.split(text) if _WORD.search(s)]
    return ReplyMeasures(
        words=len(words),
        sentences=max(len(segments), 1),
        syllables=sum(count_syllables(word) for word in words),
    )


def grade(words: int, sentences: int, syllables: int) -> float:
    """The Flesch-Kincaid grade level of a text with these totals."""
    return 0.39 * (words / sentences) + 11.8 * (syllables / words) - 15.59


def aggregate(replies: Sequence[ReplyMeasures]) -> Aggregate:
    """Pool the measures of several replies."""
    spoken = [r for r in replies if r.words]
    if not spoken:
        raise ValueError("no replies with words to aggregate")
    words = sum(r.words for r in spoken)
    sentences = sum(r.sentences for r in spoken)
    syllables = sum(r.syllables for r in spoken)
    return Aggregate(
        replies=len(spoken),
        words_per_reply=words / len(spoken),
        words_per_sentence=words / sentences,
        syllables_per_word=syllables / words,
        grade=grade(words, sentences, syllables),
    )


def thirds[T](items: Sequence[T]) -> tuple[list[T], list[T]]:
    """The first and the last third of `items` (equal size, the middle is left out)."""
    size = len(items) // 3
    if size < 1:
        raise ValueError("at least three replies are needed to take thirds")
    return list(items[:size]), list(items[len(items) - size :])


__all__ = [
    "Aggregate",
    "ReplyMeasures",
    "aggregate",
    "count_syllables",
    "grade",
    "measure",
    "thirds",
]
