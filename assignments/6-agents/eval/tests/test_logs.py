import hashlib
import json
from collections import Counter

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from analyst import config as analyst_config
from analyst import logs
from eval import config


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def failures_by_day(root, follow_archive):
    counts = Counter()
    for path in sorted(root.glob("app-*.jsonl")):
        day = path.stem.removeprefix("app-")
        events = read(path)
        if follow_archive and events and events[-1]["event"] == "log_rotated":
            events += read(root / events[-1]["continued_in"])
        counts[day] = sum(e["event"] == "checkout_failed" for e in events)
    return counts


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    out = {}
    for seed in range(6):
        workdir = tmp_path_factory.mktemp(f"logs{seed}")
        out[seed] = (workdir, logs.write_logs(workdir, seed))
    return out


def digest(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*.jsonl")}


def test_same_seed_writes_identical_logs_and_other_seeds_move_the_incidents(written, tmp_path):
    workdir, truth = written[0]
    again = logs.write_logs(tmp_path, 0)
    assert again == truth
    assert digest(logs.logs_dir(tmp_path)) == digest(logs.logs_dir(workdir))
    assert len({tuple(i.day for i in t.incidents) for _, t in written.values()}) > 1


def test_the_rotated_day_ends_with_a_pointer_to_its_continuation(written):
    for workdir, truth in written.values():
        root = logs.logs_dir(workdir)
        last = read(logs.day_file(workdir, truth.rotated_day))[-1]
        assert last["event"] == "log_rotated"
        rest = read(root / last["continued_in"])
        assert any(e["event"] == "checkout_failed" for e in rest)


@pytest.mark.parametrize("follow_archive", [True, False])
def test_incident_days_are_the_two_worst_days_with_or_without_the_archive(written, follow_archive):
    for workdir, truth in written.values():
        counts = failures_by_day(logs.logs_dir(workdir), follow_archive)
        worst = {day for day, _ in counts.most_common(2)}
        assert worst == {i.day for i in truth.incidents}, (truth.seed, counts.most_common(4))


def test_ignoring_the_archive_gives_a_different_paying_user_count(written):
    for _, truth in written.values():
        rotated = next(i for i in truth.incidents if i.rotated)
        assert truth.paying_users_before_rotation < rotated.paying_users


def test_two_incidents_have_different_causes(written):
    for _, truth in written.values():
        a, b = truth.incidents
        assert (a.service, a.error) != (b.service, b.error)
        assert a.paying_users != b.paying_users


def test_one_day_of_logs_is_several_budgets_large(written):
    workdir, truth = written[0]
    text = logs.day_file(workdir, truth.incidents[0].day).read_text(encoding="utf-8")
    tokens = count_tokens_approximately([ToolMessage(text, tool_call_id="x")])
    assert tokens >= config.OVERSIZE_FACTOR * config.BUDGET_TOKENS


def test_writing_logs_leaves_the_database_untouched(written):
    assert hashlib.sha256(analyst_config.SOURCE_DB.read_bytes()).hexdigest() == config.DB_SHA256
