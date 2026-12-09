"""Short-term memory of one session: pinned instructions, a rolling summary and a window of recent turns.

Only the user's messages and the agent's final answers are kept: tool calls and their results never outlive
the turn that made them. When the window grows past WINDOW_CHARS, the oldest turns are folded into the summary
by a `summarizer` call whose input is bounded by construction (at most a window of turns plus the summary).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

MAX_USER_CHARS = 1000  # a user message is kept in the history cut to this length
MAX_ANSWER_CHARS = 600  # an answer is kept cut to this length: a table in it does not stay whole
WINDOW_CHARS = 4000  # recent turns kept word for word; past this, the oldest go into the summary
KEEP_AFTER_FOLD_CHARS = 2000  # after a fold, this much of the newest history stays word for word
MAX_SUMMARY_CHARS = 800

SUMMARY_PROMPT = """You keep a short running summary of a conversation between a user and a data analyst \
assistant. Update the summary with the new turns. Keep what the user asked about, the key numbers in the \
answers and any rule, definition or preference the user stated. At most 100 words. Reply with the summary only."""


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " …[cut]"


@dataclass
class Turn:
    user: str
    answer: str

    @property
    def chars(self) -> int:
        return len(self.user) + len(self.answer)

@dataclass(frozen=True)
class PendingDefinition:
    """A corrected definition offered to save for the team, waiting for the user's yes or no."""

    proposal_id: str
    metric: str
    definition: str

@dataclass
class SessionHistory:
    notes: list[str] = field(default_factory=list)  # instructions for the whole session, pinned in the prompt
    summary: str = ""  # what happened before the window
    turns: list[Turn] = field(default_factory=list)  # the window: recent turns word for word
    pending: PendingDefinition | None = None  # a proposal waiting for the user's yes or no

    def messages(self) -> list[BaseMessage]:
        """The window as chat messages, oldest first."""
        out: list[BaseMessage] = []
        for turn in self.turns:
            out += [HumanMessage(turn.user), AIMessage(turn.answer)]
        return out

    def add(self, user: str, answer: str, summarizer: BaseChatModel) -> None:
        """Keep a finished turn; fold the oldest turns into the summary when the window is too long."""
        self.turns.append(Turn(_cut(user, MAX_USER_CHARS), _cut(answer, MAX_ANSWER_CHARS)))
        if sum(t.chars for t in self.turns) > WINDOW_CHARS:
            self._fold(summarizer)

    def _fold(self, summarizer: BaseChatModel) -> None:
        old: list[Turn] = []
        while self.turns and sum(t.chars for t in self.turns) > KEEP_AFTER_FOLD_CHARS:
            old.append(self.turns.pop(0))
        if not old:
            return
        text = "\n\n".join(f"User: {t.user}\nAssistant: {t.answer}" for t in old)
        reply = summarizer.invoke(
            [
                SystemMessage(SUMMARY_PROMPT),
                HumanMessage(f"Current summary:\n{self.summary or '(empty)'}\n\nNew turns:\n{text}"),
            ]
        )
        self.summary = _cut(reply.text.strip(), MAX_SUMMARY_CHARS)