"""Live scenarios. Each one returns outcomes for the capabilities it proves."""

from __future__ import annotations

from eval.harness import Scenario


def all_scenarios() -> list[Scenario]:
    from eval.scenarios import accuracy, long_session, memory, stretch

    return [accuracy.SCENARIO, *memory.SCENARIOS, long_session.SCENARIO, stretch.SCENARIO]
