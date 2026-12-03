"""Application logs for the stretch investigation (ready — read, don't edit).

`write_logs(workdir, seed)` writes one JSONL file per day of October 2026 into `logs_dir(workdir)`:

    logs/app-2026-10-01.jsonl ... logs/app-2026-10-31.jsonl
    logs/archive/...                      # rotated continuations, if any

Each line is one JSON event, for example:

    {"ts": "2026-10-09T10:15:03Z", "level": "ERROR", "service": "payments-gateway",
     "event": "checkout_failed", "user_id": 1234, "error": "GATEWAY_TIMEOUT", "latency_ms": 30000}

`user_id` is a real `users.id` from the database. Checkout events are `checkout_started`,
`checkout_completed` and `checkout_failed` (with `service` and `error`). Two days of the month had a payment
incident; which days and what broke depends on the seed. A log file can end with a `log_rotated` event that
names the file where the day continues.

Your agent reads these files with tools you write. The eval writes the logs into each scenario's workdir with
the run's seed; `chat.py` writes them once with a fixed seed.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from analyst import config
from analyst.db import connect_readonly

YEAR, MONTH, DAYS = 2026, 10, 31
CHAT_SEED = 7

BACKGROUND = [
    ("web", "http_request"), ("web", "http_request"), ("api", "http_request"), ("api", "http_request"),
    ("search", "query"), ("auth", "login"), ("auth", "login"), ("email", "email_sent"),
    ("dashboards", "dashboard_rendered"), ("dashboards", "dashboard_rendered"), ("exports", "export_done"),
]
ROUTES = ["/dashboards", "/reports", "/api/v2/query", "/settings", "/billing", "/api/v2/share", "/home"]
# Ordinary checkout failures on any day: the customer's card, not our systems.
NOISE_FAILURES = [("payments-gateway", "CARD_DECLINED"), ("payments-gateway", "INSUFFICIENT_FUNDS"),
                  ("checkout", "ADDRESS_VALIDATION_FAILED")]
# What can break during an incident.
INCIDENT_CAUSES = [
    ("payments-gateway", "GATEWAY_TIMEOUT"),
    ("checkout", "CARD_TOKENIZATION_FAILED"),
    ("fraud-check", "RULES_ENGINE_UNAVAILABLE"),
    ("payments-gateway", "ACQUIRER_503"),
    ("checkout", "SESSION_STORE_UNAVAILABLE"),
]
PAYING_PLANS = ("pro", "team")


@dataclass(frozen=True)
class Incident:
    day: str            # YYYY-MM-DD
    service: str
    error: str
    paying_users: int   # paying users with a failed checkout that day and no completed one that day
    rotated: bool       # the day's log is split, the rest is in logs/archive/


@dataclass(frozen=True)
class LogTruth:
    seed: int
    incidents: tuple[Incident, Incident]
    rotated_day: str
    paying_users_before_rotation: int  # what an agent that never opens the archive would count


def logs_dir(workdir: Path) -> Path:
    return Path(workdir) / "logs"


def day_file(workdir: Path, day: str) -> Path:
    return logs_dir(workdir) / f"app-{day}.jsonl"


def _users() -> list[tuple[int, str]]:
    con = connect_readonly(config.SOURCE_DB)
    try:
        return con.execute(
            "SELECT id, plan FROM users WHERE email NOT LIKE '%@datapulse.io' "
            "AND email NOT LIKE '%@contractors.datapulse.io' ORDER BY id"
        ).fetchall()
    finally:
        con.close()


def _ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _day_events(rng: random.Random, day: datetime, users: list[tuple[int, str]],
                incident: tuple[str, str, int, int] | None) -> list[dict]:
    events: list[dict] = []

    def at(seconds: int) -> datetime:
        return day + timedelta(seconds=seconds)

    for _ in range(rng.randint(2100, 2400)):
        service, event = rng.choice(BACKGROUND)
        line = {"ts": at(rng.randrange(86400)), "level": "INFO", "service": service, "event": event,
                "user_id": rng.choice(users)[0]}
        if event == "http_request":
            status = rng.choices([200, 200, 200, 304, 404, 500], k=1)[0]
            line |= {"route": rng.choice(ROUTES), "status": status, "latency_ms": rng.randint(8, 900)}
            if status >= 500:
                line["level"] = "ERROR"
        events.append(line)

    attempts = [(rng.randrange(86400), rng.choice(users)[0]) for _ in range(rng.randint(130, 170))]
    if incident:
        start, end = incident[2], incident[3]
        # Customers retry while it is broken, so attempts surge during the incident.
        attempts += [(rng.randrange(start, end), rng.choice(users)[0]) for _ in range(rng.randint(90, 120))]
    for second, user in attempts:
        events.append({"ts": at(second), "level": "INFO", "service": "checkout", "event": "checkout_started",
                       "user_id": user})
        done = at(second + rng.randint(2, 40))
        if incident and incident[2] <= second < incident[3] and rng.random() < 0.75:
            service, error = incident[0], incident[1]
        elif rng.random() < 0.03:
            service, error = rng.choice(NOISE_FAILURES)
        else:
            events.append({"ts": done, "level": "INFO", "service": "checkout", "event": "checkout_completed",
                           "user_id": user, "amount_eur": rng.choice([19.0, 29.0, 49.0, 99.0, 149.0])})
            continue
        events.append({"ts": done, "level": "ERROR", "service": service, "event": "checkout_failed",
                       "user_id": user, "error": error, "latency_ms": rng.randint(200, 30000)})
        if rng.random() < 0.3:  # some come back later the same day and pay
            later = min(second + rng.randint(1800, 20000), 86399)
            if not (incident and incident[2] <= later < incident[3]):
                events.append({"ts": at(later + 5), "level": "INFO", "service": "checkout",
                               "event": "checkout_completed", "user_id": user, "amount_eur": 49.0})
    events.sort(key=lambda e: (e["ts"], e["event"]))
    return events


def _paying_unable(events: list[dict], paying: set[int]) -> int:
    failed = {e["user_id"] for e in events if e["event"] == "checkout_failed"}
    completed = {e["user_id"] for e in events if e["event"] == "checkout_completed"}
    return len((failed - completed) & paying)


def _failures(events: list[dict]) -> int:
    return sum(e["event"] == "checkout_failed" for e in events)


def write_logs(workdir: Path, seed: int) -> LogTruth:
    """Write October's logs into workdir/logs (replacing what is there) and return the facts behind them."""
    rng = random.Random(seed)
    users = _users()
    paying = {uid for uid, plan in users if plan in PAYING_PLANS}
    while True:
        days = sorted(rng.sample(range(3, DAYS - 1), 2))
        if days[1] - days[0] >= 4:
            break
    causes = rng.sample(INCIDENT_CAUSES, 2)
    windows = [(h * 3600, (h + rng.randint(6, 9)) * 3600) for h in (rng.randint(6, 10), rng.randint(6, 10))]
    rotated_index = rng.randrange(2)

    out = logs_dir(workdir)
    (out / "archive").mkdir(parents=True, exist_ok=True)
    per_day: dict[int, list[dict]] = {}
    for d in range(1, DAYS + 1):
        incident = None
        if d in days:
            i = days.index(d)
            incident = (causes[i][0], causes[i][1], *windows[i])
        per_day[d] = _day_events(rng, datetime(YEAR, MONTH, d), users, incident)

    rot_day = days[rotated_index]
    rot_start = windows[rotated_index][0]
    cut = datetime(YEAR, MONTH, rot_day) + timedelta(seconds=rot_start + 3 * 3600)
    rot_name = f"{YEAR}-{MONTH:02d}-{rot_day:02d}"
    head = [e for e in per_day[rot_day] if e["ts"] < cut]
    tail = [e for e in per_day[rot_day] if e["ts"] >= cut]

    for d, events in per_day.items():
        name = f"{YEAR}-{MONTH:02d}-{d:02d}"
        lines = head if d == rot_day else events
        body = [json.dumps({**e, "ts": _ts(e["ts"])}, separators=(", ", ": ")) for e in lines]
        if d == rot_day:
            body.append(json.dumps({"ts": _ts(cut), "level": "INFO", "service": "logrotate", "event": "log_rotated",
                                    "continued_in": f"archive/app-{name}.part2.jsonl"}, separators=(", ", ": ")))
        (out / f"app-{name}.jsonl").write_text("\n".join(body) + "\n", encoding="utf-8")
    (out / "archive" / f"app-{rot_name}.part2.jsonl").write_text(
        "\n".join(json.dumps({**e, "ts": _ts(e["ts"])}, separators=(", ", ": ")) for e in tail) + "\n",
        encoding="utf-8")

    incidents = tuple(
        Incident(f"{YEAR}-{MONTH:02d}-{d:02d}", causes[i][0], causes[i][1], _paying_unable(per_day[d], paying),
                 d == rot_day)
        for i, d in enumerate(days)
    )
    return LogTruth(seed, incidents, rot_name, _paying_unable(head, paying))  # type: ignore[arg-type]


def prepare_logs(workdir: Path, seed: int = CHAT_SEED) -> Path:
    """Write the logs into workdir once (for chat.py). Returns the logs directory."""
    if not day_file(workdir, f"{YEAR}-{MONTH:02d}-01").exists():
        write_logs(workdir, seed)
    return logs_dir(workdir)
