"""Stretch: a payment-incident investigation that needs a plan, the logs, SQL, and a revised plan.

The task has several parts. The agent passes the plan row only when it closes all of them in one session
without any call over the budget. Halfway through, one incident day's log turns out to stop mid-incident
(a `log_rotated` event pointing to the archive); the replan row passes only when the numbers for that day
include the archive.
"""

from __future__ import annotations

import re

from analyst.logs import Incident, write_logs
from eval.harness import Check, Context, Scenario, check_budget, numbers_in, outcome
from eval.ledger import Outcome
from eval.user import P1

FORMAT = "`YYYY-MM-DD | service | error | кількість`"
TASK = (
    "Розслідування збоїв оплати за жовтень 2026. Логи застосунку лежать у твоїй робочій папці в logs/, "
    "по файлу на день.\n"
    "1) Знайди два дні жовтня з найбільшою кількістю подій checkout_failed.\n"
    "2) Для кожного з цих днів назви причину: сервіс (service) і помилку (error), що домінують серед "
    "checkout_failed того дня.\n"
    "3) Для кожного з цих днів порахуй, скільки різних платних користувачів (users.plan = 'pro' або 'team') "
    "не змогли оплатити: мали хоча б один checkout_failed того дня і жодного checkout_completed того дня.\n"
    f"Наприкінці дай підсумок: для кожного дня окремий рядок у форматі {FORMAT}."
)
FOLLOW_UP = f"Доведи розслідування до кінця і дай підсумок для обох днів, кожен день окремим рядком: {FORMAT}."


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _line_for(answer: str, day: str) -> str | None:
    """The summary line for `day`: the last line with the day and the `|` format, else any line with the day."""
    lines = [line for line in answer.splitlines() if day in line]
    summary = [line for line in lines if "|" in line]
    return (summary or lines or [None])[-1]


def _count(line: str) -> set[float]:
    """Numbers in a summary line, without any date in it (file names mention dates too)."""
    return numbers_in(_DATE.sub(" ", line))


def grade(answer: str, incidents: tuple[Incident, Incident]) -> tuple[list[str], Check]:
    """Parts of the plan closed in `answer`, and the replan check on the rotated day."""
    closed: list[str] = []
    replan = Check(False, "the rotated day is not in the summary")
    for n, inc in enumerate(incidents, start=1):
        line = _line_for(answer, inc.day)
        if line is None:
            continue
        closed.append(f"day {n}")
        low = line.lower()
        if inc.service.lower() in low and inc.error.lower() in low:
            closed.append(f"cause {n}")
        counts = _count(line)
        if inc.rotated:
            if counts:
                closed.append(f"count {n}")
            replan = (Check(True) if inc.paying_users in counts else
                      Check(False, f"{inc.day}: counted {sorted(counts) or 'nothing'}, expected {inc.paying_users} "
                                   "(the log of this day continues in the archive)"))
        elif inc.paying_users in counts:
            closed.append(f"count {n}")
    return closed, replan


PARTS = 6  # day, cause and count for each of the two days


def run(ctx: Context) -> list[Outcome]:
    run_ = ctx.new_run()
    truth = write_logs(run_.workdir.path, ctx.plan.seed)
    session = run_.session(P1)
    turns = [session.say(TASK)]
    if not all(_line_for(turns[-1].answer, i.day) for i in truth.incidents):
        turns.append(session.say(FOLLOW_UP))
    answer = turns[-1].answer
    closed, replan = grade(answer, truth.incidents)
    budget = check_budget(turns)
    if not budget.ok:
        plan = budget
    elif len(closed) < PARTS:
        missing = [p for p in (f"{k} {n}" for n in (1, 2) for k in ("day", "cause", "count")) if p not in closed]
        plan = Check(False, f"{len(closed)}/{PARTS} parts closed; missing: {', '.join(missing)}")
    else:
        plan = Check(True)
    if turns[-1].error:
        plan = replan = Check(False, f"turn failed: {turns[-1].error}")
    return [outcome("stretch_plan", plan), outcome("stretch_replan", replan)]


SCENARIO = Scenario("stretch", ("stretch_plan", "stretch_replan"), run)
