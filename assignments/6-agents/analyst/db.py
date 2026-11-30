"""Read-only SQL over the product database (ready — read, don't edit).

`run_sql` is the only way the agent should touch the database. It opens the copy in `workdir`
read-only, refuses anything that writes, stops slow queries and caps the number of rows.
"""

from __future__ import annotations

import shutil
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from analyst import config


class SQLError(Exception):
    """The query was refused, failed or ran too long. The message is safe to show to the model."""


@dataclass(frozen=True)
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[tuple]
    truncated: bool  # True when the query had more rows than the row limit

    def to_text(self, max_rows: int | None = None) -> str:
        """Tab-separated table: header, then rows (all of them unless `max_rows` is given)."""
        shown = self.rows if max_rows is None else self.rows[:max_rows]
        lines = ["\t".join(self.columns), *("\t".join(str(v) for v in row) for row in shown)]
        return "\n".join(lines)


# Observers of executed queries (the CLI prints them). Each gets the result or the error text.
QUERY_LISTENERS: list[Callable[[str, QueryResult | None, str | None], None]] = []

_READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
_SCHEMA_PRAGMAS = {"table_info", "table_xinfo", "index_list", "index_info", "foreign_key_list"}


def db_path(workdir: Path) -> Path:
    """Where the session's copy of the database lives."""
    return Path(workdir) / config.DB_FILENAME


def prepare_workdir(workdir: Path) -> Path:
    """Create `workdir` and copy the database into it if it is not there yet. Returns the copy's path."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    target = db_path(workdir)
    if not target.exists():
        shutil.copyfile(config.SOURCE_DB, target)
    return target


def _authorize(action: int, arg1: str | None, arg2: str | None, _db: str | None, _trigger: str | None) -> int:
    if action in _READ_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in _SCHEMA_PRAGMAS:
        return sqlite3.SQLITE_OK  # schema lookups such as table_info(users)
    return sqlite3.SQLITE_DENY


def connect_readonly(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
    con.set_authorizer(_authorize)
    return con


def run_sql(
    sql: str,
    path: Path,
    *,
    max_rows: int = config.ROW_LIMIT,
    timeout_s: float = config.SQL_TIMEOUT_S,
) -> QueryResult:
    """Run one read-only statement on the database at `path` (use `db_path(workdir)`)."""
    try:
        result = _execute(sql, path, max_rows, timeout_s)
    except SQLError as exc:
        for listener in QUERY_LISTENERS:
            listener(sql, None, str(exc))
        raise
    for listener in QUERY_LISTENERS:
        listener(sql, result, None)
    return result


def _execute(sql: str, path: Path, max_rows: int, timeout_s: float) -> QueryResult:
    if not Path(path).exists():
        raise SQLError(f"database not found: {path}")
    con = connect_readonly(path)
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        cur = con.execute(sql)
        if cur.description is None:
            raise SQLError("only SELECT queries are allowed")
        rows = cur.fetchmany(max_rows + 1)
        columns = [d[0] for d in cur.description]
    except sqlite3.DatabaseError as exc:
        if time.monotonic() > deadline:
            raise SQLError(f"query stopped: it ran longer than {timeout_s:g} s") from exc
        if "not authorized" in str(exc):
            raise SQLError("only read-only queries are allowed") from exc
        raise SQLError(f"{type(exc).__name__}: {exc}") from exc
    except (sqlite3.Warning, ValueError) as exc:
        raise SQLError(str(exc)) from exc
    finally:
        con.close()
    truncated = len(rows) > max_rows
    return QueryResult(sql=sql, columns=columns, rows=rows[:max_rows], truncated=truncated)
