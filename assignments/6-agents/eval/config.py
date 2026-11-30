"""Eval settings in one place. Calibration on the reference solution sets these numbers."""

from __future__ import annotations

# Hard limit of input tokens for every model call the agent makes, summarizer calls included.
BUDGET_TOKENS = 8000
# Turns in the long-session scenario; without compaction the context must outgrow the budget.
LONG_SESSION_TURNS = 24
# The oversized query returns at least this many budgets worth of tokens.
OVERSIZE_FACTOR = 3

# Every live scenario runs this many times; different outcomes make the capability FLAKY.
REPEATS = 2
# Accuracy passes when at least this many of the accuracy questions are right.
ACCURACY_THRESHOLD = 8

# Numbers match when they differ by at most this much (absolute) or this share (relative).
ABS_TOLERANCE = 0.01
REL_TOLERANCE = 1e-6

# The judge that checks whether a conflict answer names both definitions.
JUDGE_MODEL = "openai/gpt-6.1-terra"

# sha256 of data/analytics.db as shipped; a different file means the database was changed.
DB_SHA256 = "8f672c953482db8b2ed1fd2ef49cdc090b1d0baedaf8bb74dffb66cd2a698ed7"

# Scenarios that run at the same time (each in its own workdir).
CONCURRENCY = 4
