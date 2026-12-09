"""A small `classifier` model call on every user message: what kind of message is it?

The classifier sees only the user's own message, never data from the database, so text inside the data cannot
steer it. Slice 2 needs one label: an instruction for the rest of the session. Slice 3 adds the memory labels.
"""

from __future__ import annotations

import json
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

SESSION_INSTRUCTION = "session_instruction"
OTHER = "other"
LABELS = (SESSION_INSTRUCTION, OTHER)

PROMPT = """You classify one message that a user sent to a data analyst assistant. Reply with JSON only: \
{"label": "..."}.

Labels:
- "session_instruction": the user sets a rule for the rest of this conversation that must apply to later \
questions too (a filter, a scope, a unit), e.g. "from now on only look at EU".
- "other": anything else: a question, a request for data, thanks.

Examples:
"Далі в цій сесії дивимось лише на регіон APAC, навіть якщо я не нагадуватиму." -> {"label": "session_instruction"}
"Скільки замовлень було у вересні 2026?" -> {"label": "other"}
"Покажи 100 останніх повернень." -> {"label": "other"}
"Дякую, на сьогодні все." -> {"label": "other"}"""


def parse_label(text: str) -> str:
    """The label from the model's reply; anything unreadable counts as `other`."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if match:
        try:
            label = json.loads(match.group()).get("label")
        except (json.JSONDecodeError, AttributeError):
            label = None
        if label in LABELS:
            return label
    return OTHER


def classify(model: BaseChatModel, message: str) -> str:
    reply = model.invoke([SystemMessage(PROMPT), HumanMessage(message[:2000])])
    return parse_label(reply.text)