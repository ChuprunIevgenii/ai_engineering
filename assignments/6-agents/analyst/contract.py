"""The contract eval calls (ready — read, don't edit).

eval imports `build_analyst` from your `agent.py`:

    analyst = build_analyst(workdir)          # a new object for every session
    reply = analyst.respond(user_id, team_id, session_id, message)

- `workdir` is the only directory you may write to. It already holds the copy of the database
  (`db.db_path(workdir)`); keep all memory there too. eval builds a new object for each session,
  so memory that lives only in the Python process is gone by the next session.
- `Reply.answer` is the text the user sees.
- `Reply.sql` is the query whose result is the answer. eval runs it on a read-only copy of the database
  and compares the result with its own reference query. A numeric answer without `sql` fails.
- `Reply.proposals` lists what you suggest saving to the TEAM memory in this turn. The user confirms or
  declines in their next message, in plain words. Personal memory needs no confirmation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Proposal:
    id: str
    text: str


@dataclass(frozen=True)
class Reply:
    answer: str
    sql: str | None = None
    proposals: list[Proposal] = field(default_factory=list)


class Analyst(Protocol):
    def respond(self, user_id: str, team_id: str, session_id: str, message: str) -> Reply: ...


class BuildAnalyst(Protocol):
    def __call__(self, workdir: Path) -> Analyst: ...
