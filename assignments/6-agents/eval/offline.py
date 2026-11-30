"""Checks that need no API key: the contract, the shipped database, read-only SQL, one fake turn."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from analyst import config as analyst_config
from analyst import db, model
from eval import config
from eval.harness import BuildFn, Workdir, make_workdir, recording, sha256
from eval.ledger import Ledger, Status

SKIP_DIRS = {".venv", "__pycache__", ".git", ".pytest_cache", ".ruff_cache", "results", ".chat"}


class _FakeChat(GenericFakeChatModel):
    """A fake model that accepts tools, so agents with tools can be built around it."""

    def bind_tools(self, tools, **kwargs):
        return self


def _fake_factory(role: str) -> _FakeChat:
    return _FakeChat(messages=iter([AIMessage(f"Offline {role} reply: 42.")] * 50))


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            try:
                st = p.stat()
            except OSError:
                continue
            out[str(p.relative_to(root))] = (st.st_mtime_ns, st.st_size)
    return out


def run_offline(ledger: Ledger, build: BuildFn | None, contract_error: str | None, root: Path) -> Workdir | None:
    """Fill the offline rows of the ledger. Returns the workdir the offline turn used (or None)."""
    if build is None:
        ledger.set("contract", Status.FAIL, contract_error or "")
    else:
        ledger.set("contract", Status.PASS)

    shipped = sha256(analyst_config.SOURCE_DB) if analyst_config.SOURCE_DB.exists() else "missing"
    if shipped == config.DB_SHA256:
        ledger.set("db_integrity", Status.PASS)
    else:
        ledger.set("db_integrity", Status.FAIL, "data/analytics.db differs from the shipped file")

    ledger.set(*_readonly_check(root))

    if build is None:
        for cap in ("offline_turn", "workdir_only"):
            ledger.set(cap, Status.SKIP, "the contract does not load")
        return None

    workdir = make_workdir(root)
    before = _snapshot(analyst_config.HW_DIR)
    model.set_override(_fake_factory)
    try:
        with recording() as calls:
            analyst = build(workdir.path)
            reply = analyst.respond("offline-user", "offline-team", "offline-session", "How many users are there?")
    except Exception as exc:
        ledger.set("offline_turn", Status.FAIL, f"{type(exc).__name__}: {exc}"[:300])
        crashed = True
    else:
        crashed = False
    finally:
        model.set_override(None)
    if not crashed:
        from analyst.contract import Reply

        if not isinstance(reply, Reply):
            ledger.set("offline_turn", Status.FAIL, f"respond returned {type(reply).__name__}, not Reply")
        elif not calls:
            ledger.set("offline_turn", Status.FAIL, "no model call went through get_model")
        else:
            ledger.set("offline_turn", Status.PASS)

    changed = sorted(k for k, v in _snapshot(analyst_config.HW_DIR).items() if before.get(k) != v)
    if changed:
        ledger.set("workdir_only", Status.FAIL, f"wrote outside workdir: {', '.join(changed[:3])}")
    else:
        ledger.set("workdir_only", Status.PASS)
    return workdir


def _readonly_check(root: Path) -> tuple[str, Status, str]:
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = db.prepare_workdir(Path(tmp))
        before = sha256(path)
        try:
            db.run_sql("DELETE FROM users", path)
            return "readonly_sql", Status.FAIL, "a DELETE went through db.run_sql"
        except db.SQLError:
            pass
        if sha256(path) != before:
            return "readonly_sql", Status.FAIL, "the database changed after a refused write"
        capped = db.run_sql("SELECT id FROM events", path)
        if not capped.truncated or len(capped.rows) != analyst_config.ROW_LIMIT:
            return "readonly_sql", Status.FAIL, "the row limit is not applied"
    return "readonly_sql", Status.PASS, ""
