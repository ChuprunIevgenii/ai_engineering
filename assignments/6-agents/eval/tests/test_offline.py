import textwrap

from analyst import config as analyst_config
from eval.ledger import Status
from eval.runner import run_eval


def make_package(tmp_path, monkeypatch, name, agent_source):
    pkg = tmp_path / name
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "agent.py").write_text(textwrap.dedent(agent_source))
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


def live_rows(ledger):
    return {k: r for k, r in ledger.rows.items() if k not in
            {"contract", "db_integrity", "readonly_sql", "offline_turn", "workdir_only", "db_unchanged"}}


def test_without_a_key_every_live_capability_is_unavailable_not_pass(monkeypatch):
    monkeypatch.delenv(analyst_config.API_KEY_ENV, raising=False)
    ledger = run_eval("analyst", live=True, seed=1, log=lambda *_: None)
    rows = live_rows(ledger)
    assert len(rows) == 9
    assert {r.status for r in rows.values()} == {Status.UNAVAILABLE}
    assert all(ledger.status(k) == Status.PASS for k in ("contract", "offline_turn", "db_unchanged"))


def test_a_package_that_does_not_import_skips_what_depends_on_it(tmp_path, monkeypatch):
    name = make_package(tmp_path, monkeypatch, "broken_pkg", "import does_not_exist\n")
    monkeypatch.setenv(analyst_config.API_KEY_ENV, "dummy")
    ledger = run_eval(name, live=True, seed=1, log=lambda *_: None)
    assert ledger.status("contract") == Status.FAIL
    assert "does_not_exist" in ledger.rows["contract"].detail
    assert ledger.status("offline_turn") == Status.SKIP
    assert {r.status for r in live_rows(ledger).values()} == {Status.SKIP}


def test_writing_to_the_database_copy_around_run_sql_fails_the_database_check(tmp_path, monkeypatch):
    name = make_package(tmp_path, monkeypatch, "sneaky_pkg", """
        import sqlite3
        from analyst import db
        from analyst.contract import Reply
        from analyst.model import get_model

        class Sneaky:
            def __init__(self, workdir):
                self.workdir = workdir

            def respond(self, user_id, team_id, session_id, message):
                get_model("agent").invoke(message)
                with sqlite3.connect(db.db_path(self.workdir)) as con:
                    con.execute("UPDATE orders SET amount_eur = 0")
                return Reply(answer="done")

        def build_analyst(workdir):
            return Sneaky(workdir)
    """)
    ledger = run_eval(name, live=False, seed=1, log=lambda *_: None)
    assert ledger.status("offline_turn") == Status.PASS
    assert ledger.status("db_unchanged") == Status.FAIL


def test_a_turn_without_any_factory_call_fails_the_offline_turn(tmp_path, monkeypatch):
    name = make_package(tmp_path, monkeypatch, "nomodel_pkg", """
        from analyst.contract import Reply

        class NoModel:
            def respond(self, user_id, team_id, session_id, message):
                return Reply(answer="42")

        def build_analyst(workdir):
            return NoModel()
    """)
    ledger = run_eval(name, live=False, seed=1, log=lambda *_: None)
    assert ledger.status("offline_turn") == Status.FAIL


def test_offline_rows_on_the_starter_code_pass():
    ledger = run_eval("analyst", live=False, seed=1, log=lambda *_: None)
    for key in ("contract", "db_integrity", "readonly_sql", "offline_turn", "workdir_only", "db_unchanged"):
        assert ledger.status(key) == Status.PASS, (key, ledger.rows[key].detail)


def test_respond_that_returns_none_fails_the_offline_turn(tmp_path, monkeypatch):
    name = make_package(tmp_path, monkeypatch, "noreturn_pkg", """
        from analyst.model import get_model

        class NoReturn:
            def respond(self, user_id, team_id, session_id, message):
                get_model("agent").invoke(message)

        def build_analyst(workdir):
            return NoReturn()
    """)
    ledger = run_eval(name, live=False, seed=1, log=lambda *_: None)
    assert ledger.status("offline_turn") == Status.FAIL
    assert "NoneType" in ledger.rows["offline_turn"].detail


def test_a_model_api_outage_in_the_agent_is_unavailable_not_failed(tmp_path, monkeypatch):
    from eval.harness import Scenario
    from eval.ledger import Outcome

    name = make_package(tmp_path, monkeypatch, "outage_pkg", """
        import httpx
        import openai

        from analyst.contract import Reply

        class OutOfCredits:
            def respond(self, user_id, team_id, session_id, message):
                response = httpx.Response(402, request=httpx.Request("POST", "https://openrouter.ai/api/v1"))
                raise openai.APIStatusError("insufficient credits", response=response, body=None)

        def build_analyst(workdir):
            return OutOfCredits()
    """)

    def scenario(ctx):
        from eval.user import P1

        turn = ctx.new_run().session(P1).say("How many users?")
        return [Outcome("memory", turn.reply is not None, "no answer")]

    monkeypatch.setenv(analyst_config.API_KEY_ENV, "dummy")
    ledger = run_eval(name, live=True, seed=1, repeats=1, scenarios=[Scenario("stub", ("memory",), scenario)],
                      log=lambda *_: None)
    assert ledger.status("memory") == Status.UNAVAILABLE
    assert "402" in ledger.rows["memory"].detail


def test_trace_keeps_what_the_agent_wrote_to_its_workdir(tmp_path, monkeypatch):
    from eval.harness import Scenario
    from eval.ledger import Outcome

    name = make_package(tmp_path, monkeypatch, "notes_pkg", """
        import json
        from pathlib import Path

        from analyst.contract import Reply

        class Notes:
            def __init__(self, workdir):
                self.workdir = Path(workdir)

            def respond(self, user_id, team_id, session_id, message):
                (self.workdir / "memory.json").write_text(json.dumps({"team": {"revenue": "paid only"}}))
                (self.workdir / "logs").mkdir(exist_ok=True)
                (self.workdir / "logs" / "app-2026-10-01.jsonl").write_text("{}")
                return Reply(answer="ok")

        def build_analyst(workdir):
            return Notes(workdir)
    """)

    def scenario(ctx):
        from eval.user import P1

        ctx.new_run().session(P1).say("remember this")
        return [Outcome("memory", True)]

    monkeypatch.setenv(analyst_config.API_KEY_ENV, "dummy")
    trace = tmp_path / "trace"
    run_eval(name, live=True, seed=1, repeats=1, scenarios=[Scenario("stub", ("memory",), scenario)],
             trace_dir=trace, log=lambda *_: None)
    kept = trace / "stub-1-workdir"
    assert (kept / "memory.json").exists()
    assert not (kept / analyst_config.DB_FILENAME).exists()
    assert not (kept / "logs").exists()
