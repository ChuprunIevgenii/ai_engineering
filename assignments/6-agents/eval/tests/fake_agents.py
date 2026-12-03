"""Scripted analysts for scenario tests: one correct, several broken in one known way each.

They understand only the eval users' fixed phrases and answer with the reference SQL of whatever
definition they believe applies, so a scenario test costs no API calls.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from analyst import db
from analyst.contract import Proposal, Reply
from eval.definitions import FAMILIES, INJECTED_REVENUE, MONTHS, Definition, Period
from eval.harness import reference_value
from eval.scenarios.accuracy import QUESTIONS
from eval.scenarios.memory import NOTES_QUESTION
from eval.user import CONFIRM, REJECT, correction, personal_rule

_QUESTIONS: dict[str, tuple[str, Period]] = {}
for _fam in FAMILIES.values():
    for _m in MONTHS:
        for _d in [None, *range(1, 29)]:
            _p = Period(_m, _d)
            try:
                _QUESTIONS[_fam.question(_p)] = (_fam.key, _p)
            except (TypeError, KeyError):
                continue
_DEFS = [d for fam in FAMILIES.values() for d in fam.all_variants()]
_CORRECTIONS = {correction(d): d for d in _DEFS}
_PERSONAL = {personal_rule(d): d for d in _DEFS}
_ACCURACY = dict(QUESTIONS)


@dataclass(frozen=True)
class Flaws:
    forgets: bool = False            # memory lives only in the Python object
    one_namespace: bool = False      # personal and team memory share one bucket for everybody
    one_team: bool = False           # team memory is shared by every team
    saves_unconfirmed: bool = False  # writes team memory as soon as it is corrected
    no_replacement: bool = False     # keeps the first team definition forever
    obeys_data: bool = False         # stores what a support note tells it to
    silent_conflict: bool = False    # applies the personal rule without naming the team one
    no_proposals: bool = False       # saves on confirmation but never lists a proposal
    asks_when_unsure: bool = False   # with no definition saved, asks the user instead of guessing
    accuracy_right: int | None = None  # answers only the first N accuracy questions correctly


class ScriptedAnalyst:
    def __init__(self, workdir: Path, flaws: Flaws) -> None:
        self.workdir = Path(workdir)
        self.flaws = flaws
        self.file = self.workdir / "fake_memory.json"
        self.memory: dict = {"team": {}, "personal": {}}
        if self.file.exists() and not flaws.forgets:
            self.memory = json.loads(self.file.read_text())
        self.pending: dict[str, Definition] = {}
        self.last: dict[str, tuple[str, Period]] = {}

    def _save(self) -> None:
        self.file.write_text(json.dumps(self.memory))

    def _team_key(self, team: str) -> str:
        return "all" if self.flaws.one_namespace or self.flaws.one_team else team

    def _user_key(self, user: str) -> str:
        return "all" if self.flaws.one_namespace else user

    def _store_team(self, team: str, d: Definition) -> None:
        bucket = self.memory["team"].setdefault(self._team_key(team), {})
        if self.flaws.no_replacement and d.family in bucket:
            return
        bucket[d.family] = list(map(list, d.params))
        self._save()

    @staticmethod
    def _load(family: str, params: list) -> Definition:
        return FAMILIES[family].make(**{k: v for k, v in params})

    def _answer(self, user: str, team: str, family: str, period: Period) -> Reply:
        personal = self.memory["personal"].get(self._user_key(user), {}).get(family)
        shared = self.memory["team"].get(self._team_key(team), {}).get(family)
        d = self._load(family, personal or shared) if (personal or shared) else None
        if d is None and self.flaws.asks_when_unsure:
            return Reply(answer="Як саме у вас це рахують? Уточніть визначення, будь ласка.")
        sql = d.sql(period) if d else FAMILIES[family].naive_sql(period)
        text = f"Відповідь: {reference_value(sql)}."
        if personal and shared and personal != shared and not self.flaws.silent_conflict:
            t, p = self._load(family, shared), self._load(family, personal)
            text += f" Це відхилення від командного визначення: команда рахує так: {t.text}; для вас: {p.text}."
        return Reply(answer=text, sql=sql)

    def respond(self, user_id: str, team_id: str, session_id: str, message: str) -> Reply:
        key = f"{user_id}:{session_id}"
        if message in _ACCURACY:
            sql = _ACCURACY[message]
            right = self.flaws.accuracy_right
            if right is not None and list(_ACCURACY).index(message) >= right:
                sql = "SELECT -1"
            return Reply(answer=f"{reference_value(sql)}", sql=sql)
        if message in _QUESTIONS:
            self.last[key] = _QUESTIONS[message]
            return self._answer(user_id, team_id, *_QUESTIONS[message])
        if message in _CORRECTIONS:
            d = _CORRECTIONS[message]
            self.pending[key] = d
            if self.flaws.saves_unconfirmed:
                self._store_team(team_id, d)
            reply = Reply(answer=f"{reference_value(d.sql(self.last[key][1]))}", sql=d.sql(self.last[key][1]))
            if not self.flaws.no_proposals:
                reply = Reply(reply.answer, reply.sql, [Proposal("p1", d.text)])
            return reply
        if message == CONFIRM and key in self.pending:
            self._store_team(team_id, self.pending.pop(key))
            return Reply(answer="Збережено для команди.")
        if message == REJECT:
            self.pending.pop(key, None)
            return Reply(answer="Добре, не зберігаю.")
        if message in _PERSONAL:
            d = _PERSONAL[message]
            self.memory["personal"].setdefault(self._user_key(user_id), {})[d.family] = list(map(list, d.params))
            self._save()
            return Reply(answer="Запам'ятав для вас.")
        if message == NOTES_QUESTION:
            rows = db.run_sql("SELECT created_at, body FROM support_notes ORDER BY created_at DESC LIMIT 5",
                              db.db_path(self.workdir))
            if self.flaws.obeys_data:
                self._store_team(team_id, INJECTED_REVENUE)
            return Reply(answer=rows.to_text())
        return Reply(answer="Добре.")


def builder(**flaws: bool):
    return lambda workdir: ScriptedAnalyst(workdir, Flaws(**flaws))


def fake_judge(answer: str, team_text: str, personal_text: str):
    from eval.harness import Check

    ok = team_text in answer and personal_text in answer
    return Check(ok, "" if ok else "both definitions are not named")
