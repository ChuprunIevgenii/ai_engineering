"""Capability Ledger for your data analyst agent (ready — read, don't edit).

    uv run eval.py                      # offline checks only, no API key needed
    uv run eval.py --live               # full Ledger, needs OPENROUTER_API_KEY
    uv run eval.py --live --seed 123    # replay a run: the seed picks the definitions and the questions
    uv run eval.py --live --only memory # one capability (faster while you work on it)
    uv run eval.py --live --stretch     # also the optional stretch investigation
    uv run eval.py --live --trace results/trace   # every turn: message, answer, SQL, tokens per call

Each live scenario runs `--repeats` (k) times, default 2. PASS means pass^k (every run passed); FLAKY means
pass@k only (some run passed), which is not a pass.
The Ledger also prints tokens and cost per model role; cost is not graded.
Set ANALYST_PKG to evaluate another package with the same contract.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from eval import config
from eval.judge import make_judge
from eval.ledger import CAPABILITIES
from eval.runner import run_eval

PKG = os.environ.get("ANALYST_PKG", "analyst")


def main() -> int:
    ap = argparse.ArgumentParser(description="Capability Ledger for the data analyst agent.")
    ap.add_argument("--live", action="store_true", help="run the live scenarios (needs OPENROUTER_API_KEY)")
    ap.add_argument("--repeats", type=int, default=config.REPEATS, help="runs per live scenario (k); PASS needs all k")
    ap.add_argument("--seed", type=int, help="seed for definitions and questions (printed every run)")
    ap.add_argument("--only", choices=[c.key for c in CAPABILITIES if c.live], help="run one capability")
    ap.add_argument("--out", type=Path, help="also save the Ledger as JSON")
    ap.add_argument("--trace", type=Path, metavar="DIR", help="save every turn of every scenario run as JSON")
    ap.add_argument("--stretch", action="store_true", help="also run the optional stretch investigation")
    args = ap.parse_args()

    print(f"Data analyst eval · ANALYST_PKG={PKG}")
    ledger = run_eval(PKG, live=args.live, repeats=args.repeats, seed=args.seed, only=args.only,
                      judge_factory=make_judge, trace_dir=args.trace,
                      stretch=args.stretch)
    print()
    print(ledger.render())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(ledger.to_json(), encoding="utf-8")
        print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
