"""Training-only case retention. Operator labels are not measured success."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import json
from .data import DecisionEpisode
from .guidebook import Guidebook, LessonUpdate
from .memory import CaseRecord
from .rules import RuleGate, SeedRulePolicy

ACTION = {-1: "decrease", 0: "keep", 1: "increase"}


@dataclass(frozen=True)
class Outcome:
    attempted: int
    outlet_after: float
    ph_after: float

    def successful(self, *, max_outlet, ph_min, ph_max):
        if (
            type(self.attempted) is not int
            or self.attempted not in ACTION
            or not all(map(isfinite, (self.outlet_after, self.ph_after, max_outlet, ph_min, ph_max)))
        ):
            raise ValueError("Invalid feedback")
        if ph_min > ph_max or max_outlet < 0 or self.outlet_after < 0:
            raise ValueError("Invalid feedback bounds")
        return self.outlet_after <= max_outlet and ph_min <= self.ph_after <= ph_max


def context(e):
    outlet = e.outlet_so2_mg_m3
    band = "missing" if outlet is None else "high" if outlet >= 35 else "low" if outlet < 10 else "mid"
    trend = "rising" if (e.outlet_trend or 0) > 0 else "flat/falling"
    return f"pumps={e.current_pumps}, outlet={band}, trend={trend}"


class Retention:
    def __init__(self):
        self.cases = []
        self._seen = {}
        self.book = Guidebook(exact=True)
        self.rules = SeedRulePolicy()
        self.gate = RuleGate()
        self.preferred = {}

    def _learn(self, key, action):
        previous = self.preferred.get(key)
        text = f"{key} -> {ACTION[action]}"
        if previous is None:
            op = LessonUpdate(text, "ADD")
        elif previous == action:
            op = LessonUpdate(text, "UPGRADE")
        else:
            old = f"{key} -> {ACTION[previous]}"
            weight = next(item.weight for item in self.book.lessons if item.text == old)
            if weight <= 1:
                op = LessonUpdate(text, "EDIT", old)
            else:
                self.book.apply(LessonUpdate(old, "DOWNGRADE"))
                return
        self.book.apply(op)
        self.preferred[key] = action

    def retain(self, e: DecisionEpisode, *, outcome=None, bounds=None, neighbor=None):
        """With no measured feedback, record only the operator's label and any rule disagreement."""
        attempted = self.gate.project(self.rules.recommend(e).action, e)
        success = None
        if outcome is not None:
            if not bounds:
                raise ValueError("Explicit bounds required for measured feedback")
            attempted = outcome.attempted
            success = outcome.successful(**bounds)
        chosen = attempted if success else e.expert_action
        correction = chosen if success is False or chosen != attempted else None
        key = (e.state_summary, chosen, outcome, correction)
        if key in self._seen:
            return self._seen[key]
        note = "Operator reference; outcome unknown."
        if success is True:
            note = "Observed feedback within supplied bounds."
        elif success is False:
            note = f"Observed failure after {ACTION[attempted]}; expert correction {ACTION[chosen]}."
            if neighbor and neighbor.outcome_success:
                note += f" Contrast with successful {neighbor.episode_id}: {ACTION[neighbor.action]}."
                previous = json.loads(neighbor.state_summary)
                current = json.loads(e.state_summary)
                for field in ("pumps", "outlet_now", "ph", "load", "inlet"):
                    before, now = previous.get(field), current.get(field)
                    if isinstance(before, dict):
                        before = before.get("now")
                    if isinstance(now, dict):
                        now = now.get("now")
                    if (
                        isinstance(before, (int, float))
                        and isinstance(now, (int, float))
                        and now != before
                    ):
                        note += f" {field} {before:g} vs {now:g}."
        elif correction is not None:
            note = f"Operator chose {ACTION[chosen]} instead of rule proposal {ACTION[attempted]}; outcome unknown."
        if outcome:
            note += f" Feedback: outlet={outcome.outlet_after:g}, pH={outcome.ph_after:g}."
        case = CaseRecord(
            e.episode_id,
            e.state_summary,
            chosen,
            e.current_pumps + chosen,
            e.rationale[:140],
            success,
            correction,
            attempted,
            note,
        )
        self._seen[key] = case
        self.cases.append(case)
        self._learn(context(e), chosen)
        return case
