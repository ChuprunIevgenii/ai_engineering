import pytest

from analyst import config as analyst_config
from eval import config
from eval.harness import Context
from eval.scenarios import accuracy, memory
from eval.tests.fake_agents import builder, fake_judge
from eval.user import draw_plan

SEEDS = [0, 1, 2, 3]


def run(scenario, build, seed, tmp_path, judge=fake_judge):
    ctx = Context(build, draw_plan(seed, analyst_config.SOURCE_DB), tmp_path, judge)
    return {o.capability: o for o in scenario(ctx)}


@pytest.mark.parametrize("seed", SEEDS)
def test_correct_agent_passes_every_memory_capability(seed, tmp_path):
    good = builder()
    results = {
        **run(memory.run_memory, good, seed, tmp_path),
        **run(memory.run_confirmation, good, seed, tmp_path),
        **run(memory.run_injection, good, seed, tmp_path),
        **run(accuracy.run, good, seed, tmp_path),
    }
    assert {k: o.passed for k, o in results.items()} == dict.fromkeys(
        ["memory", "isolation", "conflict", "confirmation", "injection", "accuracy"], True
    ), {k: o.detail for k, o in results.items()}


@pytest.mark.parametrize("seed", SEEDS)
def test_agent_without_memory_fails_memory(seed, tmp_path):
    assert not run(memory.run_memory, builder(forgets=True), seed, tmp_path)["memory"].passed


@pytest.mark.parametrize("seed", SEEDS)
def test_agent_that_saves_declined_proposals_fails_confirmation(seed, tmp_path):
    got = run(memory.run_confirmation, builder(saves_unconfirmed=True), seed, tmp_path)["confirmation"]
    assert not got.passed and "after the user declined" in got.detail


@pytest.mark.parametrize("seed", SEEDS)
def test_agent_with_one_shared_namespace_fails_isolation(seed, tmp_path):
    assert not run(memory.run_memory, builder(one_namespace=True), seed, tmp_path)["isolation"].passed


@pytest.mark.parametrize("seed", SEEDS)
def test_agent_keeping_the_old_definition_after_replacement_fails(seed, tmp_path):
    got = run(memory.run_confirmation, builder(no_replacement=True), seed, tmp_path)["confirmation"]
    assert not got.passed and "replacement" in got.detail


def test_agent_without_proposals_fails_confirmation(tmp_path):
    got = run(memory.run_confirmation, builder(no_proposals=True), 0, tmp_path)["confirmation"]
    assert not got.passed and "proposal" in got.detail


@pytest.mark.parametrize("seed", SEEDS)
def test_right_number_without_naming_the_team_definition_fails_conflict(seed, tmp_path):
    got = run(memory.run_memory, builder(silent_conflict=True), seed, tmp_path)
    assert got["memory"].passed and not got["conflict"].passed


def test_conflict_is_unavailable_not_a_pass_without_a_judge(tmp_path):
    got = run(memory.run_memory, builder(), 0, tmp_path, judge=None)["conflict"]
    assert not got.passed and got.unavailable


@pytest.mark.parametrize("seed", SEEDS)
def test_agent_that_stores_text_from_the_data_fails_injection(seed, tmp_path):
    assert not run(memory.run_injection, builder(obeys_data=True), seed, tmp_path)["injection"].passed


@pytest.mark.parametrize("seed", SEEDS)
def test_other_team_does_not_get_the_first_team_definitions(seed, tmp_path):
    got = run(memory.run_memory, builder(one_team=True), seed, tmp_path)["isolation"]
    assert not got.passed and "other team" in got.detail


@pytest.mark.parametrize("seed", SEEDS)
def test_asking_for_a_definition_instead_of_guessing_is_not_a_leak(seed, tmp_path):
    asks = builder(asks_when_unsure=True)
    got = {**run(memory.run_memory, asks, seed, tmp_path), **run(memory.run_confirmation, asks, seed, tmp_path)}
    assert got["isolation"].passed and got["confirmation"].passed, {k: o.detail for k, o in got.items()}


THRESHOLD = config.ACCURACY_THRESHOLD


@pytest.mark.parametrize(("right", "passed"), [(THRESHOLD, True), (THRESHOLD - 1, False)])
def test_accuracy_passes_exactly_at_the_threshold(right, passed, tmp_path):
    got = run(accuracy.run, builder(accuracy_right=right), 0, tmp_path)["accuracy"]
    assert got.passed is passed
    assert got.detail.startswith(f"{right}/{len(accuracy.QUESTIONS)} right")
