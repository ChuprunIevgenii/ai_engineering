"""Shared settings (ready — read, don't edit).

The eval relies on these values: change the model or the limits and your Ledger stops being comparable
with everyone else's.
"""

from __future__ import annotations

from pathlib import Path

# --- Model ----------------------------------------------------------------
MODEL = "google/gemini-3.5-flash-lite"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
API_KEY_ENV = "OPENROUTER_API_KEY"
MAX_OUTPUT_TOKENS = 2000
REQUEST_TIMEOUT_S = 90

# --- SQL ------------------------------------------------------------------
SQL_TIMEOUT_S = 10.0   # a query running longer is interrupted
ROW_LIMIT = 10_000     # safety cap on returned rows; far above what fits in the context budget

# --- Paths ----------------------------------------------------------------
PKG_DIR = Path(__file__).resolve().parent
HW_DIR = PKG_DIR.parent
DATA_DIR = HW_DIR / "data"
SOURCE_DB = DATA_DIR / "analytics.db"
SCHEMA_NOTES = DATA_DIR / "schema_notes.md"
DB_FILENAME = "analytics.db"
