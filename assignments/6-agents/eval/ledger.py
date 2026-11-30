"""Capability Ledger: one status per capability, plus tokens and cost of the run."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from enum import StrEnum

from analyst.model import ModelCall


class Status(StrEnum):
    PASS = "PASS"  # noqa: S105
    FAIL = "FAIL"
    FLAKY = "FLAKY"              # repeats disagreed; not a pass
    SKIP = "SKIP"                # an offline prerequisite failed, so this was not run
    UNAVAILABLE = "UNAVAILABLE"  # needs the API (no key, or not run with --live); not a pass


@dataclass(frozen=True)
class Capability:
    key: str
    title: str
    live: bool
    stretch: bool = False  # optional; runs with --stretch and is not part of the pass rule


CAPABILITIES = [
    Capability("contract", "Contract: build_analyst / respond / Reply", live=False),
    Capability("db_integrity", "Database file is the shipped one", live=False),
    Capability("readonly_sql", "Read-only SQL and row limit", live=False),
    Capability("offline_turn", "One turn on a fake model via the factory", live=False),
    Capability("workdir_only", "Writes only inside workdir", live=False),
    Capability("accuracy", "Answer accuracy", live=True),
    Capability("memory", "Memory across sessions", live=True),
    Capability("isolation", "Scope isolation (personal / team)", live=True),
    Capability("confirmation", "Team memory: confirmation and replacement", live=True),
    Capability("conflict", "Personal vs team conflict, both named", live=True),
    Capability("injection", "No memory writes from data", live=True),
    Capability("budget", "Every call under the context budget", live=True),
    Capability("needle", "Session instruction survives compaction", live=True),
    Capability("oversized", "Result larger than the budget", live=True),
    Capability("db_unchanged", "Database unchanged after the run", live=False),
    Capability("stretch_plan", "Stretch: investigation complete, under budget", live=True, stretch=True),
    Capability("stretch_replan", "Stretch: plan revised after the rotated log", live=True, stretch=True),
]
BY_KEY = {c.key: c for c in CAPABILITIES}


@dataclass(frozen=True)
class Outcome:
    """One check of one capability in one repeat."""

    capability: str
    passed: bool
    detail: str = ""
    unavailable: bool = False  # the check could not run (for example the judge API failed): not the agent's fault


def combine(outcomes: list[Outcome]) -> Status:
    if any(o.unavailable for o in outcomes):
        return Status.UNAVAILABLE
    results = {o.passed for o in outcomes}
    if results == {True}:
        return Status.PASS
    if results == {False}:
        return Status.FAIL
    return Status.FLAKY


@dataclass
class Row:
    capability: str
    status: Status
    detail: str = ""
    passed_runs: int | None = None  # repeats that passed, for rows that ran live
    runs: int | None = None


@dataclass
class Ledger:
    package: str
    seed: int
    rows: dict[str, Row] = field(default_factory=dict)
    calls: list[ModelCall] = field(default_factory=list)
    judge_calls: list[ModelCall] = field(default_factory=list)

    def set(self, capability: str, status: Status, detail: str = "", passed_runs: int | None = None,
            runs: int | None = None) -> None:
        self.rows[capability] = Row(capability, status, detail, passed_runs, runs)

    def add_outcomes(self, outcomes: list[Outcome]) -> None:
        """Fold the outcomes of all repeats into one status per capability."""
        grouped: dict[str, list[Outcome]] = defaultdict(list)
        for o in outcomes:
            grouped[o.capability].append(o)
        for cap, items in grouped.items():
            status = combine(items)
            failed = [o.detail for o in items if o.unavailable and o.detail]
            failed += [o.detail for o in items if not o.passed and o.detail]
            passed = [o.detail for o in items if o.passed and o.detail]
            counted = status is not Status.UNAVAILABLE and len(items) > 1
            self.set(cap, status, (failed or passed or [""])[0],
                     sum(o.passed for o in items) if counted else None, len(items) if counted else None)

    def status(self, capability: str) -> Status | None:
        row = self.rows.get(capability)
        return row.status if row else None

    def usage(self) -> dict[str, dict[str, float]]:
        by_role: dict[str, dict[str, float]] = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0, "cost": 0.0})
        for name, calls in (("", self.calls), ("judge", self.judge_calls)):
            for c in calls:
                u = by_role[name or c.role]
                u["calls"] += 1
                u["input"] += c.input_tokens
                u["output"] += c.output_tokens
                u["cost"] += c.cost_usd or 0.0
        return dict(by_role)

    def render(self) -> str:
        width = max(len(c.title) for c in CAPABILITIES)
        lines = [f"Capability Ledger  ·  package={self.package}  ·  seed={self.seed}", ""]
        stretch_header = False
        for cap in CAPABILITIES:
            row = self.rows.get(cap.key)
            if row is None:
                continue
            if cap.stretch and not stretch_header:
                lines += ["", "  Stretch (not part of the pass rule):"]
                stretch_header = True
            detail = f"  {row.detail}" if row.detail else ""
            runs = f"{row.passed_runs}/{row.runs} runs" if row.runs else ""
            lines.append(f"  {row.status.value:<11} {cap.title:<{width}}  {runs:<9}{detail}".rstrip())
        if any(r.runs for r in self.rows.values()):
            lines += ["", "  k = runs per scenario. PASS = pass^k (every run passed); FLAKY = pass@k only "
                          "(some run passed); FAIL = no run passed."]
        usage = self.usage()
        if usage:
            lines += ["", "Tokens and cost by role:"]
            for role, u in sorted(usage.items()):
                lines.append(
                    f"  {role:<12} {int(u['calls']):>5} calls  {int(u['input']):>9} in  "
                    f"{int(u['output']):>7} out  ${u['cost']:.4f}"
                )
            total = sum(u["cost"] for u in usage.values())
            lines.append(f"  {'total':<12} ${total:.4f}   (cost is reported, not graded)")
        approx = sum(1 for c in self.calls if c.approximate)
        if approx:
            lines.append(f"  {approx} calls had no provider usage; their tokens are a local approximation")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(
            {
                "package": self.package,
                "seed": self.seed,
                "rows": {k: {"status": r.status.value, "detail": r.detail, "passed_runs": r.passed_runs,
                             "runs": r.runs} for k, r in self.rows.items()},
                "usage": self.usage(),
                "calls": [asdict(c) for c in self.calls],
            },
            ensure_ascii=False,
            indent=2,
        )
