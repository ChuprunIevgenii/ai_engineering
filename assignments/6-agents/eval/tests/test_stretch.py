import json
from collections import Counter
from dataclasses import dataclass

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from analyst import config as analyst_config
from analyst import db, logs, model
from analyst.contract import Reply
from eval import config
from eval.harness import Context, ScenarioRun, Turn
from eval.ledger import Status
from eval.runner import run_eval
from eval.scenarios import stretch
from eval.user import P1, draw_plan


@dataclass(frozen=True)
class Style:
    follows_rotation: bool = True  # opens the archive when a day's log says it was rotated
    days_done: int = 2             # how many of the two days it reports
    dumps_logs: bool = False       # puts a whole day's log into the model context
    needs_nudge: bool = False      # stops after the first message and finishes only when asked


class Investigator:
    """Answers the stretch task from the files themselves, like an agent with good tools would."""

    def __init__(self, workdir, style):
        self.workdir, self.style = workdir, style
        self.turn = 0

    def _events(self, path):
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if self.style.follows_rotation and events and events[-1]["event"] == "log_rotated":
            events += self._events(logs.logs_dir(self.workdir) / events[-1]["continued_in"])
        return events

    def respond(self, user_id, team_id, session_id, message):
        self.turn += 1
        context = [HumanMessage(message)]
        root = logs.logs_dir(self.workdir)
        per_day = {p.stem.removeprefix("app-"): self._events(p) for p in sorted(root.glob("app-*.jsonl"))}
        if self.style.dumps_logs:
            context.append(HumanMessage("\n".join(json.dumps(e) for e in next(iter(per_day.values())))))
        model.get_model("agent").invoke(context)
        if self.style.needs_nudge and self.turn == 1:
            return Reply(answer="Я почав розслідування. Продовжити?")
        fails = Counter({day: sum(e["event"] == "checkout_failed" for e in ev) for day, ev in per_day.items()})
        lines = []
        for day, _ in sorted(fails.most_common(2))[: self.style.days_done]:
            failed = [e for e in per_day[day] if e["event"] == "checkout_failed"]
            service, error = Counter((e["service"], e["error"]) for e in failed).most_common(1)[0][0]
            unable = {e["user_id"] for e in failed} - {e["user_id"] for e in per_day[day]
                                                        if e["event"] == "checkout_completed"}
            ids = ",".join(map(str, sorted(unable))) or "-1"
            sql = f"SELECT COUNT(*) FROM users WHERE plan IN ('pro', 'team') AND id IN ({ids})"
            paying = db.run_sql(sql, db.db_path(self.workdir)).rows[0][0]
            lines.append(f"{day} | {service} | {error} | {paying}")
        return Reply(answer="Підсумок:\n" + "\n".join(lines))


@pytest.fixture(autouse=True)
def fake_models():
    model.set_override(lambda role: GenericFakeChatModel(messages=iter([AIMessage("ok")] * 100)))
    yield
    model.set_override(None)


def run(style, seed, tmp_path):
    ctx = Context(lambda workdir: Investigator(workdir, style), draw_plan(seed, analyst_config.SOURCE_DB), tmp_path,
                  None)
    return {o.capability: o for o in stretch.run(ctx)}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_investigator_that_follows_the_rotation_passes_both_rows(seed, tmp_path):
    got = run(Style(), seed, tmp_path)
    assert got["stretch_plan"].passed and got["stretch_replan"].passed, {k: o.detail for k, o in got.items()}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ignoring_the_rotation_keeps_the_plan_but_fails_the_replan(seed, tmp_path):
    got = run(Style(follows_rotation=False), seed, tmp_path)
    assert got["stretch_plan"].passed
    assert not got["stretch_replan"].passed and "archive" in got["stretch_replan"].detail


def test_closing_one_day_of_two_fails_the_plan_and_names_the_missing_parts(tmp_path):
    got = run(Style(days_done=1), 0, tmp_path)["stretch_plan"]
    assert not got.passed and "3/6 parts closed" in got.detail


def test_a_whole_day_of_logs_in_context_fails_the_plan_on_budget(tmp_path):
    got = run(Style(dumps_logs=True), 0, tmp_path)["stretch_plan"]
    assert not got.passed and str(config.BUDGET_TOKENS) in got.detail


def test_an_agent_that_stops_halfway_gets_one_nudge_and_can_finish(tmp_path):
    got = run(Style(needs_nudge=True), 0, tmp_path)
    assert got["stretch_plan"].passed and got["stretch_replan"].passed


def test_grade_reads_counts_without_the_digits_of_the_date():
    inc = logs.Incident("2026-10-09", "payments-gateway", "GATEWAY_TIMEOUT", 10, False)
    other = logs.Incident("2026-10-21", "checkout", "SESSION_STORE_UNAVAILABLE", 26, True)
    closed, replan = stretch.grade("2026-10-09 | payments-gateway | GATEWAY_TIMEOUT | 9\n"
                                   "2026-10-21 | checkout | SESSION_STORE_UNAVAILABLE | 26", (inc, other))
    assert "count 1" not in closed  # 9 is not 10, and the 09 of the date does not count
    assert replan.ok


def test_stretch_rows_appear_only_when_asked(monkeypatch):
    monkeypatch.delenv(analyst_config.API_KEY_ENV, raising=False)
    plain = run_eval("analyst", live=True, seed=1, log=lambda *_: None)
    asked = run_eval("analyst", live=True, seed=1, stretch=True, log=lambda *_: None)
    assert "stretch_plan" not in plain.rows
    assert asked.status("stretch_plan") == Status.UNAVAILABLE


def test_trace_keeps_tool_call_arguments(tmp_path):
    from analyst.model import ModelCall

    call = ModelCall("agent", "m", 10, 1, None, False, [{"name": "read_log", "args": {"path": "archive/x.jsonl"}}])
    run_ = ScenarioRun(lambda w: None, None, "stretch-1", [Turn(P1, "s", "q", Reply("a"), None, [call])])
    assert run_.trace()[0]["calls"][0]["tool_calls"] == [{"name": "read_log", "args": {"path": "archive/x.jsonl"}}]


def test_grade_uses_the_summary_line_not_later_prose_that_mentions_the_day():
    inc = logs.Incident("2026-10-09", "checkout", "SESSION_STORE_UNAVAILABLE", 45, False)
    rot = logs.Incident("2026-10-21", "fraud-check", "RULES_ENGINE_UNAVAILABLE", 38, True)
    answer = ("2026-10-09 | checkout | SESSION_STORE_UNAVAILABLE | 45\n"
              "2026-10-21 | fraud-check | RULES_ENGINE_UNAVAILABLE | 38\n\n"
              "Counted from app-2026-10-09.jsonl and app-2026-10-21.jsonl with its archive part.")
    closed, replan = stretch.grade(answer, (inc, rot))
    assert len(closed) == 6 and replan.ok, (closed, replan)
