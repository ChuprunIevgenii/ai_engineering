"""Model factory (ready — read, don't edit).

Every model your agent uses must come from `get_model(role)`. The factory attaches a counter that records
the input tokens of every call: that is how eval checks the context budget, and how the CLI shows what
happens. Give each model a role that says what it does (`agent`, `summarizer`, `classifier`, ...);
the CLI shows calls with the `summarizer` role as compaction.

A model built any other way is invisible to the counter: a turn with an answer but no counted call fails
the compaction checks.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.outputs import LLMResult

from analyst import config


@dataclass(frozen=True)
class ModelCall:
    role: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None          # as reported by OpenRouter
    approximate: bool               # True when the provider gave no usage and tokens were counted locally
    tool_calls: list[dict] = field(default_factory=list)


# Observers of finished model calls (eval and the CLI subscribe here).
CALL_LISTENERS: list[Callable[[ModelCall], None]] = []

_override: Callable[[str], BaseChatModel] | None = None


def set_override(factory: Callable[[str], BaseChatModel] | None) -> None:
    """Make `get_model` build models with `factory(role)` instead of OpenRouter (eval uses fake models)."""
    global _override
    _override = factory


def get_model(role: str = "agent", **kwargs: Any) -> BaseChatModel:
    """A chat model for `role`, with the token counter attached. Extra kwargs go to `ChatOpenAI`."""
    if _override is not None:
        model = _override(role)
    else:
        from langchain_openai import ChatOpenAI

        key = os.environ.get(config.API_KEY_ENV, "").strip()
        if not key:
            raise RuntimeError(f"{config.API_KEY_ENV} is not set")
        params: dict[str, Any] = {
            "model": config.MODEL,
            "base_url": config.OPENROUTER_BASE_URL,
            "api_key": key,
            "temperature": 0,
            "max_tokens": config.MAX_OUTPUT_TOKENS,
            "timeout": config.REQUEST_TIMEOUT_S,
            "max_retries": 2,
        }
        params.update(kwargs)
        model = ChatOpenAI(**params)
    model.callbacks = [*(model.callbacks or []), _Counter(role)]
    return model


class _Counter(BaseCallbackHandler):
    def __init__(self, role: str) -> None:
        self.role = role
        self._approx: dict[UUID, int] = {}

    def on_chat_model_start(self, serialized: dict, messages: list[list], *, run_id: UUID, **kw: Any) -> None:
        self._approx[run_id] = count_tokens_approximately(messages[0]) if messages else 0

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kw: Any) -> None:
        self._approx.pop(run_id, None)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kw: Any) -> None:
        approx = self._approx.pop(run_id, 0)
        message = getattr(response.generations[0][0], "message", None) if response.generations else None
        usage = getattr(message, "usage_metadata", None) or {}
        meta = getattr(message, "response_metadata", None) or {}
        token_usage = meta.get("token_usage") or (response.llm_output or {}).get("token_usage") or {}
        cost = token_usage.get("cost")
        call = ModelCall(
            role=self.role,
            model=str(meta.get("model_name") or config.MODEL),
            input_tokens=int(usage.get("input_tokens") or approx),
            output_tokens=int(usage.get("output_tokens") or 0),
            cost_usd=float(cost) if cost is not None else None,
            approximate=not usage.get("input_tokens"),
            tool_calls=[{"name": tc["name"], "args": tc["args"]} for tc in getattr(message, "tool_calls", [])],
        )
        for listener in CALL_LISTENERS:
            listener(call)
