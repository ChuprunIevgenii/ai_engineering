"""Choosing `Reply.sql`: the latest one-row query whose number the answer text states.

The model never reports its SQL itself. The SQL tool logs every successful query of the turn, and code picks
the one that backs the answer, so `Reply.sql` cannot be mistyped or made up.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from analyst.sql_tool import LoggedQuery

# Whitespace a number may be grouped with: plain, no-break (U+00A0) and narrow no-break (U+202F) spaces.
_SPACE = r"\s\u00a0\u202f"
_NUMBER = re.compile(rf"(?<![\w.])-?\d[\d{_SPACE}_.,]*\d|(?<![\w.])-?\d")


def numbers_in(text: str) -> set[float]:
    """Every number a reader could see in `text`: `1 181`, `301 023,63`, `1,181`, `86.05` and the like.

    An ambiguous token such as `1,181` yields both readings (1181 and 1.181).
    """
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

def _numeric(row: tuple) -> list[float]:
    """The numbers in a result row. A number formatted as text (`printf('%.2f', ...)`) counts too, as in the eval."""
    out: list[float] = []
    for v in row:
        if isinstance(v, bool):
            continue
        if isinstance(v, int | float):
            out.append(float(v))
        elif isinstance(v, str):
            try:
                out.append(float(v.strip()))
            except ValueError:
                continue
    return out


def _stated(value: float, numbers: set[float], *, loose: bool) -> bool:
    if any(abs(x - value) <= 0.005 for x in numbers):
        return True
    # A money amount may be rounded to whole euros in prose; a count must match exactly.
    return loose and value != int(value) and any(abs(x - value) <= 1.0 for x in numbers)


def pick_sql(answer: str, queries: Sequence[LoggedQuery]) -> str | None:
    """The latest one-row query with a number that the answer states, or None if there is none."""
    numbers = numbers_in(answer)
    if not numbers:
        return None
    single = [q for q in reversed(queries) if q.row_count == 1]
    for loose in (False, True):
        for q in single:
            if any(_stated(v, numbers, loose=loose) for v in _numeric(q.rows[0])):
                return q.sql
    return None