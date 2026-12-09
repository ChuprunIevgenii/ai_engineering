"""A small `classifier` model call on every user message: what kind of message is it?

The classifier sees only the user's own message, never data from the database, so text inside the data cannot
steer it. Labels: an instruction for the rest of the session, a correction of a definition, a yes or no to a
proposal to save it for the team, a personal rule, or anything else. For corrections and personal rules it also
names the metric and copies the definition.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

SESSION_INSTRUCTION = "session_instruction"
CORRECTION = "correction"
CONFIRM = "confirm"
REJECT = "reject"
PERSONAL_RULE = "personal_rule"
OTHER = "other"
LABELS = (SESSION_INSTRUCTION, CORRECTION, CONFIRM, REJECT, PERSONAL_RULE, OTHER)

PROMPT = """You classify one message that a user sent to a data analyst assistant. Reply with JSON only: \
{"label": "...", "metric": "...", "definition": "..."}.

Labels:
- "correction": the user says a number was computed the wrong way and states how their team counts a metric.
- "personal_rule": the user asks to remember a definition for themselves only, not for the team.
- "confirm": the user agrees to save the proposed definition for the team.
- "reject": the user declines to save the proposed definition.
- "session_instruction": the user sets a rule for the rest of this conversation that must apply to later \
questions too (a filter, a scope, a unit), e.g. "from now on only look at EU".
- "other": anything else: a question, a request for data, thanks.

For "correction" and "personal_rule" also give:
- "metric": a short snake_case key of the metric the definition is about. If one of the known keys is the same \
metric, use it exactly; otherwise make one up (for example active_users, revenue, refunds, day_boundary).
- "definition": the definition copied word for word from the message, without the request around it.
For other labels use null for both.

Examples:
"Ні, ми рахуємо інакше: виручка — лише оплачені замовлення без тестових акаунтів. Порахуй ще раз." -> \
{"label": "correction", "metric": "revenue", "definition": "виручка — лише оплачені замовлення без тестових акаунтів"}
"Запам'ятай лише для мене: активним вважаю того, хто має 5 і більше подій за місяць." -> \
{"label": "personal_rule", "metric": "active_users", "definition": "активним вважаю того, хто має 5 і більше подій \
за місяць"}
"Так, збережи для всієї команди." -> {"label": "confirm", "metric": null, "definition": null}
"Ні, не треба це зберігати, це одноразово." -> {"label": "reject", "metric": null, "definition": null}
"Далі в цій сесії дивимось лише на регіон APAC, навіть якщо я не нагадуватиму." -> \
{"label": "session_instruction", "metric": null, "definition": null}
"Скільки замовлень було у вересні 2026?" -> {"label": "other", "metric": null, "definition": null}
"Дякую, зрозуміло. На цьому все." -> {"label": "other", "metric": null, "definition": null}"""


@dataclass(frozen=True)
class Classification:
    label: str
    metric: str | None = None
    definition: str | None = None


def _key(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    key = re.sub(r"[^a-z0-9_]+", "_", value.strip().lower()).strip("_")
    return key or None


def parse(text: str, message: str) -> Classification:
    """The classification from the model's reply; anything unreadable counts as `other`."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return Classification(OTHER)
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return Classification(OTHER)
    if not isinstance(data, dict) or data.get("label") not in LABELS:
        return Classification(OTHER)
    label = data["label"]
    if label not in (CORRECTION, PERSONAL_RULE):
        return Classification(label)
    definition = data.get("definition")
    definition = definition.strip() if isinstance(definition, str) and definition.strip() else message.strip()
    return Classification(label, _key(data.get("metric")) or "unnamed_metric", definition)


def classify(model: BaseChatModel, message: str, known_metrics: list[str]) -> Classification:
    known = ", ".join(known_metrics) or "(none yet)"
    question = f"Known metric keys: {known}\n\nMessage:\n{message[:2000]}"
    reply = model.invoke([SystemMessage(PROMPT), HumanMessage(question)])
    return parse(reply.text, message)