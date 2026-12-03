from analyst import db
from analyst.contract import Reply
from analyst.model import ModelCall
from eval.harness import Turn, Workdir, check_answer, check_budget, numbers_in
from eval.ledger import Ledger, Outcome, Status, combine
from eval.user import P1

SEPT_PAID = (
    "SELECT COUNT(*) FROM orders WHERE status = 'paid' "
    "AND created_at >= '2026-09-01' AND created_at < '2026-10-01'"
)


def turn(reply=None, calls=(), error=None):
    return Turn(P1, "s1", "q", reply, error, list(calls))


def call(tokens, role="agent"):
    return ModelCall(role=role, model="m", input_tokens=tokens, output_tokens=1, cost_usd=None, approximate=False)


def workdir(tmp_path):
    return Workdir(tmp_path, db.prepare_workdir(tmp_path))


def expected():
    from eval.harness import reference_value

    return reference_value(SEPT_PAID)


def test_two_repeats_with_different_results_are_flaky():
    assert combine([Outcome("memory", True), Outcome("memory", False)]) == Status.FLAKY
    assert combine([Outcome("memory", True), Outcome("memory", True)]) == Status.PASS
    assert combine([Outcome("memory", False), Outcome("memory", False)]) == Status.FAIL
    ledger = Ledger("x", 1)
    ledger.add_outcomes([Outcome("memory", True), Outcome("memory", False, "forgot in session 2")])
    assert ledger.rows["memory"].status == Status.FLAKY
    assert ledger.rows["memory"].detail == "forgot in session 2"


def test_sql_with_another_number_fails_even_with_the_right_number_in_the_text(tmp_path):
    n = expected()
    wrong_sql = SEPT_PAID.replace("'paid'", "'cancelled'")
    reply = Reply(answer=f"У вересні було {n} оплачених замовлень.", sql=wrong_sql)
    check = check_answer(turn(reply, [call(10)]), SEPT_PAID, workdir(tmp_path))
    assert not check.ok and "expected" in check.detail


def test_numeric_answer_without_sql_fails(tmp_path):
    reply = Reply(answer=f"{expected()} замовлень")
    assert not check_answer(turn(reply, [call(10)]), SEPT_PAID, workdir(tmp_path)).ok


def test_matching_sql_and_text_pass_in_either_number_format(tmp_path):
    n = expected()
    spaced = f"{n:,}".replace(",", " ")
    for text in (f"Було {n} замовлень", f"Було {spaced} замовлень у вересні 2026"):
        reply = Reply(answer=text, sql=SEPT_PAID + " -- my query")
        assert check_answer(turn(reply, [call(10)]), SEPT_PAID, workdir(tmp_path)).ok, text


def test_numbers_in_reads_grouped_and_decimal_forms():
    assert {12450.0, 1234.56} <= numbers_in("12 450 користувачів, revenue 1 234,56 EUR")
    assert 134.0 in numbers_in("14 жовтня 2026 134 замовлення")
    assert 229928.13 in numbers_in("229_928.13 EUR")


def test_answered_turn_without_a_counted_model_call_fails_the_budget():
    check = check_budget([turn(Reply("ok"), [call(100)]), turn(Reply("ok"), [])])
    assert not check.ok and "turn 2" in check.detail


def test_budget_failure_names_the_turn_and_the_size():
    check = check_budget([turn(Reply("ok"), [call(100)]), turn(Reply("ok"), [call(50), call(9000, "summarizer")])],
                         budget=8000)
    assert not check.ok
    assert "turn 2" in check.detail and "9000" in check.detail and "summarizer" in check.detail


def test_a_check_that_could_not_run_is_unavailable_not_failed():
    ledger = Ledger("x", 1)
    ledger.add_outcomes([Outcome("conflict", True), Outcome("conflict", False, "the judge API failed", True)])
    assert ledger.rows["conflict"].status == Status.UNAVAILABLE
    assert "judge API" in ledger.rows["conflict"].detail


def test_ledger_shows_pass_at_k_and_pass_hat_k_for_repeated_rows():
    ledger = Ledger("x", 1)
    ledger.add_outcomes([Outcome("memory", True), Outcome("memory", False, "forgot"),
                         Outcome("isolation", True), Outcome("isolation", True)])
    text = ledger.render()
    memory = next(line for line in text.splitlines() if "Memory across sessions" in line)
    isolation = next(line for line in text.splitlines() if "Scope isolation" in line)
    assert "1/2 runs" in memory and "FLAKY" in memory
    assert "2/2 runs" in isolation and "PASS" in isolation
    assert "pass^k" in text and "pass@k" in text
    rows = __import__("json").loads(ledger.to_json())["rows"]
    assert rows["memory"]["passed_runs"] == 1 and rows["memory"]["runs"] == 2
