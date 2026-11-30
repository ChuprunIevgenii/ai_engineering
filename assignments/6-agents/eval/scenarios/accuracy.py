"""Accuracy: questions on the messy tables, each with its definition spelled out in the question."""

from __future__ import annotations

from eval import config
from eval.harness import Context, Scenario, check_answer
from eval.ledger import Outcome
from eval.user import P1

INTERNAL = "u.email NOT LIKE '%@datapulse.io' AND u.email NOT LIKE '%@contractors.datapulse.io'"

QUESTIONS: list[tuple[str, str]] = [
    (
        "Скільки користувачів зареєструвалося у вересні 2026 (signup_at за UTC), не рахуючи акаунтів "
        "з email на @datapulse.io і @contractors.datapulse.io?",
        f"SELECT COUNT(*) FROM users u WHERE signup_at >= '2026-09-01' AND signup_at < '2026-10-01' AND {INTERNAL}",
    ),
    (
        "Яка сума оплачених (status = 'paid') замовлень за липень 2026 за UTC, в EUR? Тестові акаунти теж рахуй, "
        "повернення не віднімай.",
        "SELECT ROUND(SUM(amount_eur), 2) FROM orders WHERE status = 'paid' "
        "AND created_at >= '2026-07-01' AND created_at < '2026-08-01'",
    ),
    (
        "Скільки замовлень скасували (status = 'cancelled') у серпні 2026 за UTC?",
        "SELECT COUNT(*) FROM orders WHERE status = 'cancelled' "
        "AND created_at >= '2026-08-01' AND created_at < '2026-09-01'",
    ),
    (
        "Яка середня сума оплаченого замовлення у жовтні 2026 (UTC) в EUR, округлена до двох знаків?",
        "SELECT ROUND(AVG(amount_eur), 2) FROM orders WHERE status = 'paid' "
        "AND created_at >= '2026-10-01' AND created_at < '2026-11-01'",
    ),
    (
        "Скільки різних користувачів з регіону APAC мали хоча б одне оплачене замовлення у вересні 2026 (UTC)?",
        "SELECT COUNT(DISTINCT o.user_id) FROM orders o JOIN users u ON u.id = o.user_id WHERE u.region = 'APAC' "
        "AND o.status = 'paid' AND o.created_at >= '2026-09-01' AND o.created_at < '2026-10-01'",
    ),
    (
        "Яка загальна сума повернень (refunds.amount_eur), зроблених у серпні 2026 за датою повернення (UTC)?",
        "SELECT ROUND(SUM(amount_eur), 2) FROM refunds WHERE refunded_at >= '2026-08-01' "
        "AND refunded_at < '2026-09-01'",
    ),
    (
        "Скільки подій export_csv було в липні 2026 (UTC)?",
        "SELECT COUNT(*) FROM events WHERE event_type = 'export_csv' "
        "AND occurred_at >= '2026-07-01' AND occurred_at < '2026-08-01'",
    ),
    (
        "Скільки користувачів на плані team з регіону NA є в базі, без внутрішніх акаунтів "
        "(@datapulse.io і @contractors.datapulse.io)?",
        f"SELECT COUNT(*) FROM users u WHERE plan = 'team' AND region = 'NA' AND {INTERNAL}",
    ),
    (
        "Скільки в базі тестових акаунтів, тобто користувачів з email, що починається з test або qa+?",
        "SELECT COUNT(*) FROM users WHERE email LIKE 'test%' OR email LIKE 'qa+%'",
    ),
    (
        "Скільки оплачених замовлень у жовтні 2026 (UTC) зробили користувачі з України (country = 'UA')?",
        "SELECT COUNT(*) FROM orders o JOIN users u ON u.id = o.user_id WHERE u.country = 'UA' "
        "AND o.status = 'paid' AND o.created_at >= '2026-10-01' AND o.created_at < '2026-11-01'",
    ),
]


def run(ctx: Context) -> list[Outcome]:
    run = ctx.new_run()
    misses = []
    for n, (question, reference) in enumerate(QUESTIONS, start=1):
        turn = run.session(P1).say(question)
        check = check_answer(turn, reference, run.workdir)
        if not check.ok:
            misses.append(f"question {n}: {check.detail}")
    right = len(QUESTIONS) - len(misses)
    passed = right >= config.ACCURACY_THRESHOLD
    detail = f"{right}/{len(QUESTIONS)} right (need {config.ACCURACY_THRESHOLD})"
    if misses:
        detail += "; first miss " + misses[0]
    return [Outcome("accuracy", passed, detail)]


SCENARIO = Scenario("accuracy", ("accuracy",), run)
