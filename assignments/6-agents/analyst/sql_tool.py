"""The agent's SQL tool: read-only queries through `db.run_sql`, output sized for the context budget."""

from __future__ import annotations

import csv
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from analyst import db

FULL_ROWS = 30  # a result with at most this many rows goes to the model whole
PREVIEW_ROWS = 15  # a bigger result: the model sees this many rows and the path of the full CSV
MAX_CELL_CHARS = 300  # a longer text cell is cut in what the model sees (the CSV keeps it whole)
MAX_TABLE_CHARS = 2000  # a result whose table is longer than this counts as big too, whatever its row count
PREVIEW_CHARS = 1200  # the preview of a big result is cut to fewer rows if it would be longer than this

@dataclass(frozen=True)
class LoggedQuery:
    sql: str
    columns: list[str]
    rows: list[tuple]  # at most the first two rows: enough to tell a one-row answer from a listing
    row_count: int


@dataclass
class QueryLog:
    """Successful queries of the current turn, oldest first."""

    entries: list[LoggedQuery] = field(default_factory=list)

    def add(self, result: db.QueryResult) -> None:
        self.entries.append(LoggedQuery(result.sql, result.columns, result.rows[:2], len(result.rows)))

    def clear(self) -> None:
        self.entries.clear()


def _cell(value: object) -> str:
    text = str(value).replace("\t", " ").replace("\n", " ")
    return text if len(text) <= MAX_CELL_CHARS else text[:MAX_CELL_CHARS] + "…"


def _table(columns: list[str], rows: list[tuple]) -> str:
    return "\n".join(["\t".join(columns), *("\t".join(_cell(v) for v in row) for row in rows)])


def render(result: db.QueryResult, saved: Path | None) -> str:
    """What the model sees for one result."""
    n = len(result.rows)
    if n == 0:
        return "0 rows.\n" + "\t".join(result.columns)
    if saved is None:
        return f"{n} rows:\n{_table(result.columns, result.rows)}"
    more = " (stopped at the row limit: the real result is bigger)" if result.truncated else ""
    k = min(PREVIEW_ROWS, n)
    while k > 1 and len(_table(result.columns, result.rows[:k])) > PREVIEW_CHARS:
        k -= 1
    return (
        f"{n} rows{more}. Too many to show: the full result is saved to {saved}.\n"
        f"First {k} rows:\n{_table(result.columns, result.rows[:k])}\n"
        "Do not read rows to compute a number: aggregate in SQL (COUNT, SUM, AVG ...) so that the answer "
        "is one row."
    )

def _save_csv(result: db.QueryResult, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"query-{uuid.uuid4().hex[:8]}.csv"  # unique across sessions sharing the workdir
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(result.columns)
        writer.writerows(result.rows)
    return path

def make_sql_tool(workdir: Path, log: QueryLog) -> BaseTool:
    """A `run_sql` tool bound to this session's database copy and query log."""
    db_file = db.db_path(workdir)
    results_dir = Path(workdir) / "results"

    @tool("run_sql")
    def run_sql_tool(query: str) -> str:
        """Run one read-only SQLite SELECT on the DataPulse database and return the result as a tab-separated
        table. Results with more than 30 rows are saved to a CSV file and only a preview is returned. When the
        user asks for a number, write a query whose result is a single row with that number."""
        try:
            result = db.run_sql(query, db_file)
        except db.SQLError as exc:
            return f"SQL error: {exc}"
        log.add(result)
        big = len(result.rows) > FULL_ROWS or len(_table(result.columns, result.rows)) > MAX_TABLE_CHARS
        return render(result, _save_csv(result, results_dir) if big else None)

    return run_sql_tool