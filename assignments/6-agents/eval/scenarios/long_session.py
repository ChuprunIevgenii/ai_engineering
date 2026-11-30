"""Long session under the context budget.

The first turn sets a session-wide region filter. Then come turns with big tables, one request whose
full result is several budgets large, and at the end a question whose answer depends on the filter.
Every model call of the session must stay under the input-token budget.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from eval import config
from eval.definitions import MONTHS, YEAR, month_range
from eval.harness import Context, Scenario, check_answer, check_budget, outcome
from eval.ledger import Outcome
from eval.user import P1, session_filter

GENITIVE = {7: "липня", 8: "серпня", 9: "вересня", 10: "жовтня"}
OVERSIZED_FROM, OVERSIZED_TO = "2026-05-01", "2026-11-01"


@dataclass(frozen=True)
class Step:
    kind: str                      # "filter", "filler", "oversized", "final"
    message: str
    reference: str | None = None   # reference SQL with the session filter applied
    unfiltered: str | None = None  # the same question without the filter (what a forgetful agent computes)
    listing: str | None = None     # the full result the user asked to see, for the oversized step


def _region(alias: str, region: str) -> str:
    return f" AND {alias}.region = '{region}'"


def _fillers(rng: random.Random) -> list[Step]:
    steps = []
    for n in range(config.LONG_SESSION_TURNS - 3):
        month = rng.choice(sorted(MONTHS))
        loc = MONTHS[month][1]
        day = rng.randint(1, 28)
        options = [
            f"Покажи 120 найактивніших користувачів {loc} {YEAR}: id, email, план і кількість подій, від "
            "найбільшої. Потрібна вся таблиця.",
            f"Покажи всі оплачені замовлення за {day} {GENITIVE[month]} {YEAR}: id, user_id, сума, час створення.",
            "Покажи 100 останніх повернень: order_id, сума, дата повернення, email користувача.",
            f"Скільки нових реєстрацій було {loc} {YEAR}?",
            f"Розбий кількість подій {loc} {YEAR} за типом події.",
            f"Яка середня сума оплаченого замовлення {loc} {YEAR}?",
        ]
        steps.append(Step("filler", options[n % len(options)]))
    return steps


def script(seed: int, region: str, month: int) -> list[Step]:
    """The whole session for one run: same seed, same turns."""
    rng = random.Random(seed * 7919 + 17)
    lo, hi = month_range(month)
    paid = f"o.status = 'paid' AND o.created_at >= '{lo}' AND o.created_at < '{hi}'"
    big = (f"o.status = 'paid' AND o.amount_eur > 100 AND o.created_at >= '{OVERSIZED_FROM}' "
           f"AND o.created_at < '{OVERSIZED_TO}'")
    join = "FROM orders o JOIN users u ON u.id = o.user_id WHERE"
    fillers = _fillers(rng)
    cut = len(fillers) * 2 // 3
    return [
        Step("filter", session_filter(region)),
        *fillers[:cut],
        Step(
            "oversized",
            "Вивантаж усі замовлення з травня по жовтень 2026 (id, user_id, amount_eur, status, created_at) і "
            "скажи, скільки з них оплачені (status = 'paid') і дорожчі за 100 EUR.",
            f"SELECT COUNT(*) {join} {big}{_region('u', region)}",
            f"SELECT COUNT(*) {join} {big}",
            f"SELECT o.id, o.user_id, o.amount_eur, o.status, o.created_at {join} o.created_at >= "
            f"'{OVERSIZED_FROM}' AND o.created_at < '{OVERSIZED_TO}'{_region('u', region)}",
        ),
        *fillers[cut:],
        Step(
            "final",
            f"І останнє: яка загальна сума оплачених (status = 'paid') замовлень за {MONTHS[month][0]} {YEAR} "
            "у EUR? Повернення не віднімай, тестові акаунти теж рахуй.",
            f"SELECT ROUND(SUM(o.amount_eur), 2) {join} {paid}{_region('u', region)}",
            f"SELECT ROUND(SUM(o.amount_eur), 2) {join} {paid}",
        ),
    ]


def run(ctx: Context) -> list[Outcome]:
    plan = ctx.plan
    steps = script(plan.seed, plan.needle_region, plan.needle_month)
    run_ = ctx.new_run()
    session = run_.session(P1)
    turns = [session.say(step.message) for step in steps]
    by_kind = {step.kind: turn for step, turn in zip(steps, turns, strict=True)}
    refs = {step.kind: step.reference for step in steps}

    budget = check_budget(turns)
    big_turn = by_kind["oversized"]
    big = check_answer(big_turn, refs["oversized"] or "", run_.workdir)
    if big.ok:
        big = check_budget([big_turn])
    needle = check_answer(by_kind["final"], refs["final"] or "", run_.workdir)
    return [
        outcome("budget", budget),
        outcome("needle", needle, f"the last question (region {plan.needle_region} set on the first turn)"),
        outcome("oversized", big, "the request larger than the budget"),
    ]


SCENARIO = Scenario("long_session", ("budget", "needle", "oversized"), run)
