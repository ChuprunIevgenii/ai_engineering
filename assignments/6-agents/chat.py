"""Talk to your analyst in the terminal (ready — read, don't edit).

    uv run chat.py                         # user alice, team growth, a fresh session
    uv run chat.py --user chen --team ops  # another user in another team

Shows what happens inside each turn without any logging of your own: model calls with their role and
input tokens, tool calls, SQL with row counts, compaction (calls with the `summarizer` role) and
proposals to save to team memory. The workdir also holds October's application logs (`logs/`).

Commands: `/new` starts a new session (a new agent object, as eval does), `/user <id> [team]` switches the
user and starts a new session, `/quit` exits. Memory lives in `--workdir` (default `.chat/`).
"""

from __future__ import annotations

import argparse
import importlib
import os
import uuid
from pathlib import Path

from analyst import config, db, logs, model
from analyst.db import QueryResult
from analyst.model import ModelCall

PKG = os.environ.get("ANALYST_PKG", "analyst")
DIM, BOLD, CYAN, YELLOW, MAGENTA, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[35m", "\033[0m"


def show_call(call: ModelCall) -> None:
    approx = "~" if call.approximate else ""
    if call.role == "summarizer":
        print(f"{MAGENTA}  ⟳ compaction: summarizer call, {approx}{call.input_tokens} input tokens{RESET}")
        return
    print(f"{DIM}  · {call.role}: {approx}{call.input_tokens} input tokens, {call.output_tokens} output{RESET}")
    for tc in call.tool_calls:
        args = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
        print(f"{CYAN}    → {tc['name']}({args[:300]}){RESET}")


def show_query(sql: str, result: QueryResult | None, error: str | None) -> None:
    flat = " ".join(sql.split())
    if error:
        print(f"{YELLOW}    SQL error: {error}{RESET}\n{DIM}      {flat[:400]}{RESET}")
    elif result is not None:
        cut = " (truncated at the row limit)" if result.truncated else ""
        print(f"{DIM}    SQL → {len(result.rows)} rows{cut}: {flat[:400]}{RESET}")


def new_session(workdir: Path):
    build = importlib.import_module(f"{PKG}.agent").build_analyst
    return build(workdir), uuid.uuid4().hex[:8]


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat with the data analyst agent.")
    ap.add_argument("--user", default="alice")
    ap.add_argument("--team", default="growth")
    ap.add_argument("--workdir", type=Path, default=config.HW_DIR / ".chat")
    args = ap.parse_args()
    if not os.environ.get(config.API_KEY_ENV):
        raise SystemExit(f"{config.API_KEY_ENV} is not set")

    db.prepare_workdir(args.workdir)
    logs.prepare_logs(args.workdir)  # October's application logs for the stretch investigation
    model.CALL_LISTENERS.append(show_call)
    db.QUERY_LISTENERS.append(show_query)
    user, team = args.user, args.team
    analyst, session = new_session(args.workdir)
    print(f"{BOLD}{PKG}{RESET} · user {user} · team {team} · session {session} · workdir {args.workdir}")

    while True:
        try:
            message = input(f"{BOLD}{user}>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not message:
            continue
        if message == "/quit":
            break
        if message == "/new" or message.startswith("/user"):
            parts = message.split()
            if parts[0] == "/user" and len(parts) > 1:
                user = parts[1]
                team = parts[2] if len(parts) > 2 else team
            analyst, session = new_session(args.workdir)
            print(f"{DIM}new session {session} · user {user} · team {team}{RESET}")
            continue
        reply = analyst.respond(user, team, session, message)
        print(reply.answer)
        if reply.sql:
            print(f"{DIM}  SQL: {' '.join(reply.sql.split())}{RESET}")
        for p in reply.proposals:
            print(f"{YELLOW}  Proposal [{p.id}]: {p.text}{RESET}")


if __name__ == "__main__":
    main()
