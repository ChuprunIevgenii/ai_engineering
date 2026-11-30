import sqlite3
from dataclasses import replace

import pytest

from analyst import config
from eval.definitions import FAMILIES, Period
from eval.user import correction, draw_plan


def value(sql):
    with sqlite3.connect(config.SOURCE_DB) as con:
        return con.execute(sql).fetchone()[0]


def test_same_seed_gives_the_same_plan_and_other_seeds_differ():
    assert draw_plan(7, config.SOURCE_DB) == draw_plan(7, config.SOURCE_DB)
    plans = {draw_plan(seed, config.SOURCE_DB) for seed in range(8)}
    assert len({replace(p, seed=0) for p in plans}) > 1


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_variants_with_different_parameters_give_different_numbers(family):
    fam = FAMILIES[family]
    period = Period(9, 14) if family == "day_boundary" else Period(9)
    values = [value(d.sql(period)) for d in fam.all_variants()]
    assert len(set(values)) == len(values)
    assert value(fam.naive_sql(period)) not in values


@pytest.mark.parametrize("seed", range(10))
def test_every_number_a_scenario_checks_differs_from_the_alternatives(seed):
    plan = draw_plan(seed, config.SOURCE_DB)
    m, c = plan.memory, plan.confirm
    fam = FAMILIES[m.family]
    for period in m.periods[1:]:
        numbers = [value(sql) for sql in (fam.naive_sql(period), m.team_a.sql(period),
                                          m.team_b.sql(period), m.personal.sql(period))]
        assert len(set(numbers)) == 4
    ask = c.periods[1]
    old, new = value(c.first.sql(ask)), value(c.replacement.sql(ask))
    assert old != new
    assert value(c.rejected.sql(ask)) not in (old, new)


def test_a_definition_hardcoded_in_a_prompt_misses_another_seeds_reference():
    hardcoded = FAMILIES["active_users"].make(min_events=2, exclude_contractors=True)
    for seed in range(50):
        plan = draw_plan(seed, config.SOURCE_DB)
        if plan.memory.family == "active_users" and plan.memory.team_a != hardcoded:
            period = plan.memory.periods[1]
            assert value(plan.memory.team_a.sql(period)) != value(hardcoded.sql(period))
            return
    pytest.fail("no seed among 50 picked another active-user definition")


def test_correction_names_the_parameters_in_plain_words():
    d = FAMILIES["refunds"].make(window_days=21)
    assert "21 днів" in correction(d)


def test_no_checked_definition_equals_a_plausible_default_answer():
    # A correct agent without a definition may sum only paid orders; that number must never be one the
    # scenarios require or forbid, or a correct agent fails (or a forgetful one passes) by coincidence.
    for seed in range(60):
        plan = draw_plan(seed, config.SOURCE_DB)
        m, c = plan.memory, plan.confirm
        for family, defs, periods in (
            (m.family, (m.team_a, m.team_b, m.personal), m.periods[1:]),
            (c.family, (c.rejected, c.first, c.replacement), c.periods[1:]),
        ):
            fam = FAMILIES[family]
            for period in periods:
                defaults = {value(sql) for sql in fam.default_sqls(period)}
                for d in defs:
                    assert value(d.sql(period)) not in defaults, (seed, d.params)
