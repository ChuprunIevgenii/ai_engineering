"""Long-term memory: the business definitions of each team and the personal rules of each user, as JSON files.

Files live in `workdir/memory/`, the only place the agent may write:
  team/<team_id>.json   definitions a team member confirmed for the team
  user/<user_id>.json   a user's personal rules
Each file maps a metric key (`revenue`, `active_users` ...) to its definition, so saving a definition for a
metric that already has one replaces it. Only code writes here, after the user asked for it in their own
message: the model has no tool that can write memory.
"""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

TEAM = "team"
USER = "user"


class MemoryStore:
    def __init__(self, workdir: Path) -> None:
        self.root = Path(workdir) / "memory"

    def _path(self, scope: str, owner: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", owner) or "_"
        return self.root / scope / f"{safe}.json"

    def load(self, scope: str, owner: str) -> dict[str, dict]:
        """{metric: {"definition": ..., "saved_by": ..., "saved_at": ...}} of one team or one user."""
        path = self._path(scope, owner)
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, scope: str, owner: str, metric: str, definition: str, saved_by: str) -> None:
        """Store a definition; one for the same metric is replaced."""
        data = self.load(scope, owner)
        data[metric] = {
            "definition": definition,
            "saved_by": saved_by,
            "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        path = self._path(scope, owner)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)  # atomic: a reader never sees a half-written file

    def metrics(self, team_id: str, user_id: str) -> list[str]:
        """Metric keys this user can see: their team's and their own."""
        return sorted(set(self.load(TEAM, team_id)) | set(self.load(USER, user_id)))

    def prompt_section(self, team_id: str, user_id: str) -> str:
        """The definitions that apply to this user, for the system prompt. Only their team and their own."""
        team, mine = self.load(TEAM, team_id), self.load(USER, user_id)
        if not team and not mine:
            return ""
        lines = [
            "# Definitions\n\nWhen a question involves one of these metrics, compute it with this definition. "
            "It overrides your own reading of the schema."
        ]
        for metric in sorted(set(team) | set(mine)):
            t, p = team.get(metric), mine.get(metric)
            if t and p:
                lines.append(
                    f"- {metric}: this user's PERSONAL rule: {p['definition']}. The definition of team {team_id} "
                    f"is different: {t['definition']}. Compute only with the personal rule and give only that "
                    "number: do not compute or state a number for the team definition. Begin the answer by telling "
                    "the user that you used their own personal rule, which deviates from the team definition "
                    "(address them directly, in their language), and state both definitions: their personal rule "
                    "and the team definition."
                )
            elif p:
                lines.append(f"- {metric} (this user's personal rule): {p['definition']}")
            else:
                lines.append(f"- {metric} (definition of team {team_id}): {t['definition']}")
        return "\n".join(lines)