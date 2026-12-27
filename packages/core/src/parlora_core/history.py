"""Which turns of a long call go to the language model (design D6).

The model's context holds the system prompt, the conversation and the reply. A
30-minute call outgrows it, and Ollama then drops the front of the prompt, system
prompt included. `HistoryWindow` keeps the system prompt and the most recent turns
inside a token budget.

Ollama's prefix cache reuses only an exact prefix, so the window start must not move
on every request. It moves only when the estimate passes the budget, and then in one
block: whole exchanges are dropped until the total is at most `TRIM_TARGET` of the
budget, so the next requests share the longest possible prefix until the next trim.
A trimmed window starts with a learner turn, never a tutor turn; the exchange being
answered is never dropped, even when it alone passes the budget.

Sizes are estimated at one token per three characters, rounded up: conservative for
English, and no tokenizer dependency.
"""

import math
from collections.abc import Sequence

from parlora_core.errors import InvalidHistoryBudget
from parlora_core.ports import Message

REPLY_RESERVE = 512
TRIM_TARGET = 0.6
CHARS_PER_TOKEN = 3


def estimate_tokens(text: str) -> int:
    """A conservative token count of `text`."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


class HistoryWindow:
    """The window of one call: keep a stable start, move it in blocks when over budget."""

    def __init__(self, budget: int) -> None:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise InvalidHistoryBudget("the history budget must be a positive whole number")
        self.budget = budget
        self._start = 0  # index of the first kept turn, not counting the system prompt

    @classmethod
    def for_context(cls, num_ctx: int) -> "HistoryWindow":
        """A window for a model context of `num_ctx` tokens, leaving room for the reply."""
        return cls(max(num_ctx - REPLY_RESERVE, 1))

    def window(self, messages: Sequence[Message]) -> list[Message]:
        """`messages` as sent to the model: the system prompt and the kept turns."""
        system = [messages[0]] if messages and messages[0].role == "system" else []
        turns = list(messages[len(system) :])
        start = min(self._start, len(turns))
        sizes = [estimate_tokens(m.content) for m in turns]
        fixed = sum(estimate_tokens(m.content) for m in system)
        total = fixed + sum(sizes[start:])
        if total > self.budget:
            target = self.budget * TRIM_TARGET
            latest = max((i for i, m in enumerate(turns) if m.role == "user"), default=0)
            while total > target and start < latest:
                next_start = next(
                    i for i in range(start + 1, latest + 1) if turns[i].role == "user"
                )
                total -= sum(sizes[start:next_start])
                start = next_start
        self._start = start
        return [*system, *turns[start:]]
