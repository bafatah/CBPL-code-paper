"""Offline paper protocol. Fit once on train, then freeze before evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
from .engine import CBPLSystem
from .evaluation import record
from .guidebook import Guidebook
from .prompting import PromptComposer
from .qwen import QwenCBPLDecider
from .retention import Retention, ACTION, context
from .retrieval import CosineIndex
from .rules import RuleGate, SeedRulePolicy
from PID.pid import pid_action

PAPER_METHODS = ("Rule-Based", "PID", "DeepSeek-R1", "Qwen3-8B SFT", "RAG-Case", "CBPL")
ABLATIONS = ("No Revision", "No Lesson Guidebook", "No Retrieval")
SFT_INSTRUCTION = (
    "Given only the summarized operating state, classify the historical pump adjustment. "
    "Return JSON with proposed_action (-1, 0, or 1) and a brief explanation in reasoning."
)


@dataclass
class Models:
    qwen: object
    deepseek: object
    sft: object


def train_memory(train, encoder, *, dense, feedback=None, bounds=None):
    """The optionally supplied measurements are only read for training rows."""
    feedback = feedback or {}
    if set(feedback) - {e.episode_id for e in train}:
        raise ValueError("Feedback outside training split")
    memory = Retention()
    index = CosineIndex(encoder, use_faiss=dense, dimension=1024 if dense else None)
    # Similarity uses strictly the measured state, never an expert label.
    vectors = index.encode([e.state_summary for e in train])
    retained = []
    successful = {}
    for i, e in enumerate(train):
        outcome = feedback.get(e.episode_id)
        neighbor = None
        if outcome and successful and bounds and not outcome.successful(**bounds):
            past = [j for j in successful if train[j].end < e.start]
            if past:
                sims = vectors[past] @ vectors[i]
                neighbor = successful[past[int(sims.argmax())]]
        case = memory.retain(e, outcome=outcome, bounds=bounds, neighbor=neighbor)
        if case.episode_id == e.episode_id:
            retained.append(i)
            if case.outcome_success is True:
                successful[i] = case
    index.fit(memory.cases, vectors=vectors[retained])
    return memory, index


def fixed_policy(e, policy, gate, previous_change):
    result = policy.recommend(e)
    action = gate.project(result.action, e)
    note = result.explanation
    if action != result.action:
        note = "Change blocked by the action constraints."
    if action and previous_change is not None and e.end - previous_change < timedelta(minutes=5):
        action = 0
        note = "Five-minute cooldown."
    return action, note


def evaluate(
    split,
    encoder,
    *,
    models=None,
    feedback=None,
    bounds=None,
    use_faiss=False,
    top_k=5,
    on_prediction=None,
):
    """Models=None exercises the CPU reference path, with distinct method names."""
    if top_k < 1 or top_k > len(split.train):
        raise ValueError("Invalid top-k for this training set")
    if models is not None and (not use_faiss or top_k != 5):
        raise ValueError("Model replay uses 1,024-dimensional FAISS search with k=5")
    memory, index = train_memory(split.train, encoder, dense=use_faiss, feedback=feedback, bounds=bounds)
    if len(memory.cases) < top_k:
        raise ValueError("Too few distinct training cases for top-k")
    neighbors = index.search([e.state_summary for e in split.test], top_k)
    gate = RuleGate()
    policy = SeedRulePolicy()
    system = CBPLSystem(
        retriever=index,
        guidebook=memory.book,
        rule_gate=gate,
        decider=QwenCBPLDecider(client=models.qwen) if models else None,
    )
    batches = defaultdict(list)
    integral = 0.0
    previous_error = last_change = None

    def emit(pred):
        batches[pred.method].append(pred)
        if on_prediction:
            on_prediction(pred)

    for e, hits in zip(split.test, neighbors, strict=True):
        # Baselines run in chronological order; no method reads the current label.
        action, note = fixed_policy(e, policy, gate, last_change)
        if action:
            last_change = e.end
        emit(record(e, "Rule-Based", action, note))
        proposal, integral, previous_error = pid_action(
            outlet_so2=e.outlet_so2_mg_m3, error_integral=integral, previous_error=previous_error
        )
        emit(record(e, "PID", proposal, "Discrete PID baseline (unprojected)."))
        if models:
            zero = PromptComposer().compose(
                current_state=e.state_summary, retrieved_cases=[], guidebook=Guidebook()
            )
            for name, client, prompt, instruction in [
                ("DeepSeek-R1", models.deepseek, zero, None),
                ("Qwen3-8B SFT", models.sft, e.state_summary, SFT_INSTRUCTION),
            ]:
                result = client.complete(prompt, system_prompt=instruction)
                emit(record(e, name, result.proposed_action, result.reasoning))
            for name, selected, book, raw in [
                ("RAG-Case", hits, False, True),
                ("CBPL", hits, True, False),
                ("No Lesson Guidebook", hits, False, False),
                ("No Retrieval", [], True, False),
            ]:
                result = system.from_hits(e, selected, use_book=book, raw=raw)
                emit(
                    record(
                        e,
                        name,
                        result.proposed_action,
                        result.proposal_note,
                        hits=selected,
                        apply_gate=True,
                    )
                )
            # The manuscript explicitly equates no revision with fixed rules.
            emit(record(e, "No Revision", action, note))
        else:
            # Deterministic demo without model calls; never reported as an LLM.
            votes = [h.case.action for h in hits]
            preferred = memory.preferred.get(context(e))
            if preferred is not None:
                votes.append(preferred)
            proposal = max((0, -1, 1), key=votes.count)
            note = f"Neighbor votes: {', '.join(ACTION[h.case.action] for h in hits)}."
            if preferred is not None:
                note += f" Guidebook vote: {ACTION[preferred]}."
            emit(record(e, "Offline vote", proposal, note, hits=hits, apply_gate=True))
    return dict(batches), memory
