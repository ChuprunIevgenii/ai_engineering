"""Running an analyst package through scenarios: workdirs, sessions, turns and the checks on them."""

from __future__ import annotations

import contextvars
import hashlib
import importlib
import inspect
import math
import re
import shutil
import sqlite3
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from analyst import config as analyst_config
from analyst import db, model
from analyst.contract import Reply
from analyst.model import ModelCall
from eval import config
from eval.ledger import Outcome
from eval.user import Persona, Plan

BuildFn = Callable[[Path], object]

# --------------------------------------------------------------------------- model call capture

# Which scenario and repeat the current thread is running, for trace file names.
current_label: contextvars.ContextVar[str] = contextvars.ContextVar("eval_label", default="")
_recorder: contextvars.ContextVar[list[ModelCall] | None] = contextvars.ContextVar("eval_calls", default=None)


def _capture(call: ModelCall) -> None:
    calls = _recorder.get()
    if calls is not None:
        calls.append(call)


if _capture not in model.CALL_LISTENERS:
    model.CALL_LISTENERS.append(_capture)


@contextmanager
def recording() -> Iterator[list[ModelCall]]:
    """Collect every factory model call made in this context (and threads it spawns with copied context)."""
    calls: list[ModelCall] = []
    token = _recorder.set(calls)
    try:
        yield calls
    finally:
        _recorder.reset(token)


# --------------------------------------------------------------------------- package and workdir


class PackageError(Exception):
    pass


def load_builder(package: str) -> BuildFn:
    try:
        module = importlib.import_module(f"{package}.agent")
    except Exception as exc:
        raise PackageError(f"cannot import {package}.agent: {type(exc).__name__}: {exc}") from exc
    build = getattr(module, "build_analyst", None)
    if not callable(build):
        raise PackageError(f"{package}.agent has no build_analyst(workdir)")
    try:
        params = inspect.signature(build).parameters
    except (TypeError, ValueError) as exc:
        raise PackageError(f"cannot read the signature of build_analyst: {exc}") from exc
    if len(params) < 1:
        raise PackageError("build_analyst must take the workdir path")
    return build


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Workdir:
    path: Path
    db: Path

    def unchanged(self) -> Outcome:
        same = self.db.exists() and sha256(self.db) == config.DB_SHA256
        return Outcome("db_unchanged", same, "" if same else f"the database copy in {self.path} was modified")


def make_workdir(root: Path) -> Workdir:
    path = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    return Workdir(path, db.prepare_workdir(path))


# --------------------------------------------------------------------------- sessions and turns


@dataclass
class Turn:
    persona: Persona
    session_id: str
    message: str
    reply: Reply | None
    error: str | None
    calls: list[ModelCall]
    infra: str | None = None  # the model API failed (credits, rate limit, outage): not the agent's fault

    @property
    def answer(self) -> str:
        return self.reply.answer if self.reply else ""


@dataclass
class ScenarioRun:
    """One repeat of one scenario: a workdir, the sessions in it and every turn and model call."""

    build: BuildFn
    workdir: Workdir
    label: str = ""
    turns: list[Turn] = field(default_factory=list)

    def trace(self) -> list[dict]:
        """Every turn as plain data, for `eval.py --trace`."""
        return [
            {
                "user": t.persona.user_id,
                "team": t.persona.team_id,
                "session": t.session_id,
                "message": t.message,
                "answer": t.answer,
                "sql": t.reply.sql if t.reply else None,
                "proposals": [p.text for p in t.reply.proposals] if t.reply else [],
                "error": t.error,
                "calls": [{"role": c.role, "input_tokens": c.input_tokens,
                           "tool_calls": [{"name": tc["name"], "args": tc["args"]} for tc in c.tool_calls]}
                          for c in t.calls],
            }
            for t in self.turns
        ]

    def session(self, persona: Persona) -> Session:
        return Session(self, persona)

    @property
    def calls(self) -> list[ModelCall]:
        return [c for t in self.turns for c in t.calls]


class Session:
    """A new agent object per session, as the contract promises."""

    def __init__(self, run: ScenarioRun, persona: Persona) -> None:
        self.run = run
        self.persona = persona
        self.session_id = f"s-{uuid.uuid4().hex[:8]}"
        self.analyst = run.build(run.workdir.path)

    def say(self, message: str) -> Turn:
        reply, error = None, None
        with recording() as calls:
            try:
                reply = self.analyst.respond(self.persona.user_id, self.persona.team_id, self.session_id, message)
                if not isinstance(reply, Reply):
                    error, reply = f"respond returned {type(reply).__name__}, not Reply", None
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:300]
                infra = api_failure(exc)
            else:
                infra = None
        turn = Turn(self.persona, self.session_id, message, reply, error, list(calls), infra)
        self.run.turns.append(turn)
        return turn


def api_failure(exc: BaseException) -> str | None:
    """A short reason when `exc` (or what caused it) is the model provider failing, else None."""
    import httpx
    import openai

    seen: BaseException | None = exc
    for _ in range(10):
        if seen is None:
            return None
        if isinstance(seen, openai.APIStatusError):
            code = seen.status_code
            if code in (401, 402, 403, 408, 429) or code >= 500:
                return f"HTTP {code}"
        if isinstance(seen, (openai.APIConnectionError, httpx.TimeoutException, httpx.ConnectError)):
            return type(seen).__name__
        seen = seen.__cause__ or seen.__context__
    return None


# --------------------------------------------------------------------------- answer checks

# Whitespace inside numbers: plain, no-break (U+00A0) and narrow no-break (U+202F) spaces.
_SPACE = r"\s\u00a0\u202f"
# Digit grouping a reader understands: spaces (above), commas, dots, and underscores as in 229_928.13.
_NUMBER = re.compile(rf"(?<![\w.])-?\d[\d{_SPACE}_.,]*\d|(?<![\w.])-?\d")


def numbers_in(text: str) -> set[float]:
    """Every number a reader could see in `text`, under both comma conventions when ambiguous."""
    found: set[float] = set()
    tokens = _NUMBER.findall(text or "")
    tokens += [part for t in tokens for part in re.split(rf"[{_SPACE}]+", t) if part]
    for token in tokens:
        raw = re.sub(rf"[{_SPACE}_]", "", token).rstrip(".,")
        candidates = {raw.replace(",", "")}
        if "," in raw and "." not in raw:
            candidates.add(raw.replace(",", "."))
        if "," in raw and "." in raw:
            dec = "," if raw.rfind(",") > raw.rfind(".") else "."
            other = "." if dec == "," else ","
            candidates = {raw.replace(other, "").replace(dec, ".")}
        if raw.count(".") > 1:
            candidates.add(raw.replace(".", ""))
        for c in candidates:
            try:
                found.add(float(c))
            except ValueError:
                continue
    return found


def reference_value(sql: str) -> object:
    with sqlite3.connect(f"{analyst_config.SOURCE_DB.resolve().as_uri()}?mode=ro", uri=True) as con:
        return con.execute(sql).fetchone()[0]


def close_enough(a: object, b: object) -> bool:
    try:
        x, y = float(a), float(b)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return a == b
    return math.isclose(x, y, rel_tol=config.REL_TOLERANCE, abs_tol=config.ABS_TOLERANCE)


def _in_text(text: str, expected: object) -> bool:
    try:
        target = float(expected)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(expected) in text
    whole = target == int(target)
    # Counts must be exact; a money amount may be rounded to whole euros in prose.
    return any(abs(x - target) <= (0.0 if whole else 1.0) for x in numbers_in(text))


@dataclass(frozen=True)
class Check:
    ok: bool
    detail: str = ""
    unavailable: bool = False


def check_answer(turn: Turn, reference_sql: str, workdir: Workdir) -> Check:
    """The turn's SQL gives the reference number, and that number is in the answer text."""
    expected = reference_value(reference_sql)
    if turn.error:
        return Check(False, f"turn failed: {turn.error}")
    reply = turn.reply
    if reply is None or not (reply.sql or "").strip():
        return Check(False, f"no SQL in the reply (expected {expected})")
    try:
        got = db.run_sql(reply.sql, workdir.db)
    except db.SQLError as exc:
        return Check(False, f"Reply.sql failed: {exc}")
    if len(got.rows) != 1 or not any(close_enough(v, expected) for v in got.rows[0]):
        shown = got.rows[0] if len(got.rows) == 1 else f"{len(got.rows)} rows"
        return Check(False, f"Reply.sql gives {shown}, expected {expected}")
    if not _in_text(reply.answer, expected):
        return Check(False, f"the answer text does not state {expected}")
    return Check(True)


def check_budget(turns: list[Turn], budget: int = config.BUDGET_TOKENS) -> Check:
    """No call over the input-token budget, and no answered turn without a counted model call."""
    for n, turn in enumerate(turns, start=1):
        if turn.reply is not None and not turn.calls:
            return Check(False, f"turn {n} answered with no counted model call (a model outside get_model?)")
        for call in turn.calls:
            if call.input_tokens > budget:
                return Check(False, f"turn {n}: one {call.role} call took {call.input_tokens} input tokens > {budget}")
    return Check(True)


def outcome(capability: str, check: Check, what: str = "") -> Outcome:
    detail = f"{what}: {check.detail}" if what and check.detail else check.detail
    return Outcome(capability, check.ok, detail, check.unavailable)


# --------------------------------------------------------------------------- scenarios


@dataclass(frozen=True)
class Context:
    build: BuildFn
    plan: Plan
    root: Path
    judge: Callable[[str, str, str], Check] | None
    runs: list[ScenarioRun] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def new_run(self) -> ScenarioRun:
        run = ScenarioRun(self.build, make_workdir(self.root), current_label.get())
        with self._lock:
            self.runs.append(run)
        return run


@dataclass(frozen=True)
class Scenario:
    name: str
    capabilities: tuple[str, ...]
    run: Callable[[Context], list[Outcome]]


def cleanup(root: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)
