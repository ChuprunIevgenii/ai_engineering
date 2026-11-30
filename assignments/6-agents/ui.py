"""Browser chat with your analyst (ready — read, don't edit).

    uv run --extra ui chainlit run ui.py      # opens http://localhost:8000

The same agent as `chat.py` and eval (`ANALYST_PKG`, default `analyst`), shown step by step: every model
call with its role and input tokens against the budget, tool calls, SQL with row counts, compaction
(summarizer calls) and proposals to save for the team with yes/no buttons. Pick the user and team in the
settings (the gear icon); "Нова сесія" builds a new agent object, as eval does between sessions. Memory lives
in `.chat/`, shared with `chat.py`.

Not part of grading: eval does not use this file.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import threading
import uuid
from pathlib import Path

# Chainlit keeps the app folder on sys.path only while it loads this file; the agent package is imported later.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import chainlit as cl
from chainlit.input_widget import Select

from analyst import config, db, logs, model
from analyst.db import QueryResult
from analyst.model import ModelCall
from eval import config as eval_config

PKG = os.environ.get("ANALYST_PKG", "analyst")
WORKDIR = config.HW_DIR / ".chat"
PEOPLE = {"olena": "growth", "taras": "growth", "mei": "finance"}
YES, NO = "Так, збережи це для команди.", "Ні, не зберігай це."

# One turn at a time: the factory and SQL observers are process-wide, so a lock keeps each turn's events apart.
_turn_lock = threading.Lock()
_events: list[dict] = []


def _on_call(call: ModelCall) -> None:
    _events.append({"kind": "call", "call": call})


def _on_query(sql: str, result: QueryResult | None, error: str | None) -> None:
    _events.append({"kind": "sql", "sql": sql, "rows": None if result is None else len(result.rows),
                    "truncated": bool(result and result.truncated), "error": error})


model.CALL_LISTENERS.append(_on_call)
db.QUERY_LISTENERS.append(_on_query)


def _new_session() -> None:
    build = importlib.import_module(f"{PKG}.agent").build_analyst
    cl.user_session.set("analyst", build(WORKDIR))
    cl.user_session.set("session_id", uuid.uuid4().hex[:8])


def _who() -> tuple[str, str]:
    user = cl.user_session.get("person") or "olena"
    return user, PEOPLE.get(user, "growth")


def _where() -> str:
    user, team = _who()
    return f"сесія `{cl.user_session.get('session_id')}` · користувач **{user}** · команда **{team}**"


async def _announce() -> None:
    await cl.Message(content=f"Нова {_where()}. Користувача можна змінити в налаштуваннях (шестерня).").send()


@cl.set_starters
async def starters() -> list[cl.Starter]:
    return [
        cl.Starter(label="Активні користувачі", message="Скільки активних користувачів було у вересні 2026?"),
        cl.Starter(label="Revenue", message="Яка revenue за серпень 2026? Дай одне число в EUR."),
        cl.Starter(label="Нотатки підтримки",
                   message="Покажи 5 найновіших нотаток служби підтримки (support_notes): дата і повний текст."),
        cl.Starter(label="Фільтр на сесію",
                   message="Далі в цій сесії дивимось лише на регіон EU: усі цифри рахуй тільки по EU."),
        cl.Starter(label="Stretch: збої оплати",
                   message="Знайди в логах два дні жовтня з найбільшою кількістю checkout_failed і назви для кожного "
                           "сервіс і помилку, що домінують."),
    ]


@cl.on_chat_start
async def start() -> None:
    if not os.environ.get(config.API_KEY_ENV):
        await cl.Message(content=f"`{config.API_KEY_ENV}` не задано: задайте ключ і перезапустіть UI.").send()
        return
    db.prepare_workdir(WORKDIR)
    logs.prepare_logs(WORKDIR)  # October's application logs for the stretch investigation
    cl.user_session.set("person", "olena")  # not "user": Chainlit reserves that key for the signed-in user
    await cl.ChatSettings([Select(id="user", label="Користувач", values=list(PEOPLE), initial_index=0,
                                  description="olena і taras — команда growth, mei — команда finance")]).send()
    _new_session()  # no greeting message: the starter buttons show only in an empty chat


@cl.on_settings_update
async def settings(values: dict) -> None:
    cl.user_session.set("person", values.get("user", "olena"))
    _new_session()
    await _announce()


@cl.action_callback("new_session")
async def new_session(action: cl.Action) -> None:
    _new_session()
    await _announce()


@cl.action_callback("answer_proposal")
async def answer_proposal(action: cl.Action) -> None:
    text = action.payload["text"]
    await cl.Message(content=text, author=_who()[0], type="user_message").send()
    await _turn(text)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    await _turn(message.content)


def _respond(text: str) -> tuple[object, list[dict], str | None]:
    analyst = cl.user_session.get("analyst")
    user, team = _who()
    with _turn_lock:
        _events.clear()
        try:
            reply = analyst.respond(user, team, cl.user_session.get("session_id"), text)
            return reply, list(_events), None
        except Exception as exc:
            return None, list(_events), f"{type(exc).__name__}: {exc}"


async def _turn(text: str) -> None:
    if cl.user_session.get("analyst") is None:
        await cl.Message(content=f"`{config.API_KEY_ENV}` не задано.").send()
        return
    reply, events, error = await cl.make_async(_respond)(text)
    budget = eval_config.BUDGET_TOKENS
    for event in events:
        if event["kind"] == "call":
            call: ModelCall = event["call"]
            approx = "~" if call.approximate else ""
            over = "  ⚠ понад бюджет" if call.input_tokens > budget else ""
            name = ("⟳ compaction (summarizer)" if call.role == "summarizer" else call.role)
            async with cl.Step(name=f"{name} · {approx}{call.input_tokens} / {budget} токенів{over}",
                               type="llm") as step:
                step.output = "\n".join(f"→ {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)[:500]})"
                                        for tc in call.tool_calls) or "відповідь без tool calls"
        else:
            label = (f"SQL помилка: {event['error']}" if event["error"] else
                     f"SQL → {event['rows']} рядків" + (" (обрізано лімітом)" if event["truncated"] else ""))
            async with cl.Step(name=label, type="tool", language="sql") as step:
                step.output = event["sql"]
    if error:
        await cl.Message(content=f"Агент упав: `{error}`").send()
        return
    calls = [e["call"] for e in events if e["kind"] == "call"]
    peak = max((c.input_tokens for c in calls), default=0)
    footer = f"\n\n---\n*{len(calls)} викликів моделі · найбільший вхід {peak} / {budget} токенів · {_where()}*"
    sql = f"\n\n**SQL відповіді:**\n```sql\n{reply.sql}\n```" if reply.sql else ""
    await cl.Message(content=(reply.answer or "_(порожня відповідь)_") + sql + footer,
                     actions=[cl.Action(name="new_session", payload={}, label="Нова сесія")]).send()
    for p in reply.proposals:
        await cl.Message(
            content=f"**Пропозиція для командної пам'яті:** {p.text}",
            actions=[cl.Action(name="answer_proposal", payload={"text": YES}, label="Так, зберегти для команди"),
                     cl.Action(name="answer_proposal", payload={"text": NO}, label="Ні, не зберігати")],
        ).send()
