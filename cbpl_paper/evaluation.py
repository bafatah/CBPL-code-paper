"""Compute fresh metrics from emitted actions. No published scores are inputs."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from math import isfinite
from statistics import fmean
from .rules import RuleGate


@dataclass(frozen=True)
class Prediction:
    episode_id: str
    method: str
    proposed: int
    final: int
    reference: int
    compliant_before: bool
    compliant_after: bool
    target: int
    explanation: str
    cases: tuple[str, ...]
    similarities: tuple[float, ...]

    def as_dict(self):
        return asdict(self)


def record(e, method, proposal, explanation, *, hits=(), apply_gate=False):
    if type(proposal) is not int or proposal not in {-1, 0, 1}:
        raise ValueError("Unrecognized action")
    gate = RuleGate()
    legal = gate.admissible_actions(e)
    final = gate.project(proposal, e) if apply_gate else proposal
    if final != proposal:
        explanation += f" | Rule gate changed {proposal:+d} to {final:+d}. Allowed: {sorted(legal)}."
    return Prediction(
        e.episode_id,
        method,
        proposal,
        final,
        e.expert_action,
        proposal in legal,
        final in legal,
        e.current_pumps + final,
        explanation,
        tuple(h.case.episode_id for h in hits),
        tuple(round(h.score, 7) for h in hits),
    )


def metrics(predictions, power_curve=None):
    """One ordered sequence. No extrapolation beyond supplied power measurements."""
    if not predictions:
        raise ValueError("Empty evaluation")
    if (
        len({p.episode_id for p in predictions}) != len(predictions)
        or len({p.method for p in predictions}) != 1
    ):
        raise ValueError("Expected one prediction per test episode for one model")
    n = len(predictions)
    flips = sum(a.final * b.final == -1 for a, b in zip(predictions, predictions[1:]))
    power = None
    if power_curve is not None:
        if any(not isfinite(x) or x < 0 for x in power_curve.values()):
            raise ValueError("Invalid measured power")
        if all(p.target in power_curve for p in predictions):
            power = fmean(power_curve[p.target] for p in predictions)

    def rate(count):
        return 100 * count / n

    return {
        "method": predictions[0].method,
        "n": n,
        "expert_agreement_pct": rate(sum(p.final == p.reference for p in predictions)),
        "proposal_compliance_pct": rate(sum(p.compliant_before for p in predictions)),
        "rule_compliance_pct": rate(sum(p.compliant_after for p in predictions)),
        "overrides": sum(p.proposed != p.final for p in predictions),
        "avg_power_kw": power,
        "switch_pct": rate(sum(p.final != 0 for p in predictions)),
        "chatter_pct": 100 * flips / (n - 1) if n > 1 else None,
    }
