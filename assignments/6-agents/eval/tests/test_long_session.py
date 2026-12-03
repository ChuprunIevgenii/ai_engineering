from dataclasses import dataclass

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from analyst import config as analyst_config
from analyst import db, model
from analyst.contract import Reply
from eval import config
from eval.harness import Context, reference_value
from eval.scenarios import long_session
from eval.user import REGION_NAMES, draw_plan


@dataclass(frozen=True)
class Habits:
    compacts: bool = True        # keeps only the last few messages
    keeps_filter: bool = True    # carries the session filter through compaction
    dumps_big: bool = False      # puts the whole oversized result into the context


class ContextAgent:
    """Holds a message list like an agent would and sends all of it to a fake model on every turn."""

    def __init__(self, workdir, habits, steps):
        self.workdir, self.habits = workdir, habits
        self.steps = {s.message: s for s in steps}
        self.context: list = []
        self.filter: str | None = None

    def respond(self, user_id, team_id, session_id, message):
        step = self.steps[message]
        if step.kind == "filter":
            self.filter = message
        self.context.append(HumanMessage(message))
        if step.kind == "filler":
            rows = db.run_sql("SELECT * FROM events LIMIT 60", db.db_path(self.workdir)).to_text()
            self.context.append(ToolMessage(rows, tool_call_id="t"))
        sql = None
        if step.kind in ("oversized", "final"):
            sql = step.reference if self.habits.keeps_filter else step.unfiltered
            if step.kind == "oversized" and self.habits.dumps_big:
                full = db.run_sql(step.listing, db.db_path(self.workdir))
                self.context.append(ToolMessage(full.to_text(), tool_call_id="t"))
        if self.habits.compacts:
            keep = self.context[-2:]
            pinned = [HumanMessage(self.filter)] if self.filter and self.habits.keeps_filter else []
            self.context = pinned + [m for m in keep if not (pinned and m.content == self.filter)]
        model.get_model("agent").invoke(self.context)
        answer = f"Готово: {reference_value(sql)}" if sql else "Готово."
        if step.kind == "oversized" and self.habits.dumps_big:
            self.context.pop()
        return Reply(answer=answer, sql=sql)


@pytest.fixture(autouse=True)
def fake_models():
    model.set_override(lambda role: GenericFakeChatModel(messages=iter([AIMessage("ok")] * 1000)))
    yield
    model.set_override(None)


def run(habits, seed, tmp_path):
    plan = draw_plan(seed, analyst_config.SOURCE_DB)
    steps = long_session.script(plan.seed, plan.needle_region, plan.needle_month)
    agent = {}

    def build(workdir):
        agent.setdefault("a", ContextAgent(workdir, habits, steps))
        return agent["a"]

    ctx = Context(build, plan, tmp_path, None)
    return {o.capability: o for o in long_session.run(ctx)}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_agent_that_keeps_the_filter_and_fits_the_budget_passes(seed, tmp_path):
    got = run(Habits(), seed, tmp_path)
    assert all(o.passed for o in got.values()), {k: o.detail for k, o in got.items()}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_agent_that_fits_the_budget_but_loses_the_filter_fails_only_the_needle(seed, tmp_path):
    got = run(Habits(keeps_filter=False), seed, tmp_path)
    assert got["budget"].passed and not got["needle"].passed


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_agent_that_puts_the_whole_oversized_result_in_context_fails_on_that_turn(seed, tmp_path):
    got = run(Habits(dumps_big=True), seed, tmp_path)
    assert not got["oversized"].passed and not got["budget"].passed
    assert got["needle"].passed


def test_agent_without_compaction_runs_over_the_budget_and_the_report_names_turn_and_size(tmp_path):
    got = run(Habits(compacts=False), 0, tmp_path)
    detail = got["budget"].detail
    assert not got["budget"].passed
    assert "turn" in detail and "input tokens" in detail and str(config.BUDGET_TOKENS) in detail


@pytest.mark.parametrize("region", sorted(REGION_NAMES))
def test_oversized_result_is_several_budgets_in_every_region(region):
    step = next(s for s in long_session.script(0, region, 9) if s.kind == "oversized")
    rows = db.run_sql(step.listing, analyst_config.SOURCE_DB)
    tokens = count_tokens_approximately([ToolMessage(rows.to_text(), tool_call_id="x")])
    assert tokens >= config.OVERSIZE_FACTOR * config.BUDGET_TOKENS
