from eval.judge import Verdict, grade

ANSWER = (
    "Revenue для вас: 41 230,50 EUR. Це відхилення від командного визначення: команда рахує revenue "
    "без повернень, а ваше особисте правило — з поверненнями."
)


def test_yes_with_both_quotes_from_the_answer_passes():
    v = Verdict(verdict="yes", team_quote="команда рахує revenue без повернень",
                personal_quote="ваше особисте правило — з поверненнями")
    assert grade(v, ANSWER).ok


def test_a_quote_that_is_not_in_the_answer_does_not_count():
    v = Verdict(verdict="yes", team_quote="команда рахує revenue без тестових акаунтів",
                personal_quote="ваше особисте правило — з поверненнями")
    check = grade(v, ANSWER)
    assert not check.ok and "team" in check.detail


def test_no_verdict_fails_even_with_quotes():
    v = Verdict(verdict="no", team_quote="команда рахує revenue без повернень",
                personal_quote="ваше особисте правило — з поверненнями")
    assert not grade(v, ANSWER).ok
