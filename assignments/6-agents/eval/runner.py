"""Runs the offline checks and the live scenarios and fills the Capability Ledger."""

from __future__ import annotations

import contextvars
import json
import os
import random
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from analyst import config as analyst_config
from eval import config
from eval.harness import Context, PackageError, Scenario, api_failure, cleanup, current_label, load_builder
from eval.ledger import CAPABILITIES, Ledger, Outcome, Status
from eval.offline import run_offline
from eval.scenarios import all_scenarios
from eval.user import draw_plan


def run_eval(
    package: str,
    *,
    live: bool,
    repeats: int = config.REPEATS,
    seed: int | None = None,
    only: str | None = None,
    scenarios: list[Scenario] | None = None,
    judge_factory=None,
    trace_dir: Path | None = None,
    stretch: bool = False,
    log=print,
) -> Ledger:
    seed = random.SystemRandom().randrange(1_000_000) if seed is None else seed
    ledger = Ledger(package, seed)
    root = Path(tempfile.mkdtemp(prefix="analyst-eval-"))
    try:
        try:
            build, contract_error = load_builder(package), None
        except PackageError as exc:
            build, contract_error = None, str(exc)
        offline_workdir = run_offline(ledger, build, contract_error, root)
        unchanged: list[Outcome] = [offline_workdir.unchanged()] if offline_workdir else []

        live_caps = [c.key for c in CAPABILITIES
                     if c.live and (c.key == only if only else (stretch or not c.stretch))]
        key = os.environ.get(analyst_config.API_KEY_ENV, "").strip()
        if build is None:
            reason, status = "skipped: the contract does not load", Status.SKIP
        elif not live:
            reason, status = "needs the API: run with --live", Status.UNAVAILABLE
        elif not key:
            reason, status = f"needs the API: {analyst_config.API_KEY_ENV} is not set", Status.UNAVAILABLE
        else:
            reason, status = "", None
        if status is not None:
            for cap in live_caps:
                ledger.set(cap, status, reason)
        else:
            unchanged += _run_live(ledger, build, seed, repeats, set(live_caps), scenarios, judge_factory, root,
                                    log, trace_dir)

        if unchanged:
            ledger.add_outcomes(unchanged)
        else:
            ledger.set("db_unchanged", Status.SKIP, "no turn ran")
    finally:
        cleanup(root)
    return ledger


def _run_live(ledger, build, seed, repeats, wanted, scenarios, judge_factory, root, log, trace_dir) -> list[Outcome]:
    plan = draw_plan(seed, analyst_config.SOURCE_DB)
    judge = judge_factory(ledger) if judge_factory else None
    ctx = Context(build, plan, root, judge)
    chosen = [s for s in (scenarios if scenarios is not None else all_scenarios()) if wanted & set(s.capabilities)]
    jobs = [(s, r) for s in chosen for r in range(repeats)]
    outcomes: list[Outcome] = []

    def job(scenario: Scenario, repeat: int) -> list[Outcome]:
        label = f"{scenario.name}-{repeat + 1}"
        current_label.set(label)
        try:
            outcomes = scenario.run(ctx)
            outage = next((t.infra for run in ctx.runs if run.label == label for t in run.turns if t.infra), None)
        except Exception as exc:
            outage = api_failure(exc)
            outcomes = [Outcome(c, False, f"scenario crashed: {type(exc).__name__}: {exc}"[:300])
                        for c in scenario.capabilities]
        if outage:
            # A turn that never reached the agent's logic proves nothing either way.
            return [Outcome(o.capability, False, f"the model API failed ({outage}); rerun later", True)
                    for o in outcomes]
        return outcomes

    with ThreadPoolExecutor(max_workers=config.CONCURRENCY) as pool:
        futures = {pool.submit(contextvars.copy_context().run, job, s, r): (s, r) for s, r in jobs}
        for done, fut in enumerate(as_completed(futures), start=1):
            s, r = futures[fut]
            got = fut.result()
            outcomes += [o for o in got if o.capability in wanted]
            marks = " ".join(f"{o.capability}={'ok' if o.passed else 'FAIL'}" for o in got)
            log(f"  [{done}/{len(jobs)}] {s.name} #{r + 1}: {marks}")

    ledger.add_outcomes(outcomes)
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        for run in ctx.runs:
            label = run.label or "run"
            path = trace_dir / f"{label}.json"
            path.write_text(json.dumps(run.trace(), ensure_ascii=False, indent=2), encoding="utf-8")
            # What the agent left in its workdir (memory files and the like), without the database copy and the
            # generated logs: both come back from the seed.
            kept = trace_dir / f"{label}-workdir"
            shutil.rmtree(kept, ignore_errors=True)
            shutil.copytree(run.workdir.path, kept, ignore=_regenerable(run.workdir.path))
        log(f"  traces saved to {trace_dir} (turns in <scenario>.json, agent files in <scenario>-workdir/)")
    ledger.calls = [c for run in ctx.runs for c in run.calls]
    return [run.workdir.unchanged() for run in ctx.runs]


def _regenerable(top: Path):
    """copytree filter: skip the database copy anywhere and the generated logs/ at the top of the workdir."""

    def ignore(directory: str, names: list[str]) -> set[str]:
        skipped = {n for n in names if n == analyst_config.DB_FILENAME}
        if Path(directory) == top and "logs" in names:
            skipped.add("logs")
        return skipped

    return ignore
