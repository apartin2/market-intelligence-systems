from __future__ import annotations

from typing import Protocol

from .contracts import DocumentHit, MLDecision
from .guardrails import verify_numeric_grounding


class Narrator(Protocol):
    def narrate(self, query: str, decision: MLDecision | None, docs: list[DocumentHit]) -> str: ...


def deterministic_narrative(decision: MLDecision | None, docs: list[DocumentHit]) -> str:
    """Zero-LLM synthesis using only verified model outputs and retrieved citations."""
    parts: list[str] = []
    if decision is not None:
        reasons = ", ".join(decision.reason_codes) if decision.reason_codes else "none"
        parts.append(
            f"Segment '{decision.segment_id}' (population {decision.population:,}, "
            f"mean propensity {decision.mean_propensity:.1%}, top-decile {decision.top_decile_propensity:.1%}) "
            f"is {decision.priority} priority ({decision.recommendation}); "
            f"drivers: {reasons} [model {decision.model_version}, as_of {decision.as_of}]."
        )
    if docs:
        cites = "; ".join(
            f"[{d.document_id}] {d.title}" + (f" p.{d.page}" if d.page else "") for d in docs
        )
        parts.append(f"Supporting evidence: {cites}.")
    return " ".join(parts) if parts else "Insufficient model and document evidence to issue a recommendation."


def grounded_narrative(
    query: str, decision: MLDecision | None, docs: list[DocumentHit], narrator: Narrator | None = None
) -> tuple[str, bool, list[str]]:
    """Use optional LLM narrator, but reject and fall back if any ungrounded number is detected."""
    if narrator is None:
        text = deterministic_narrative(decision, docs)
        ok, bad = verify_numeric_grounding(text, decision, docs)
        return text, ok, bad

    candidate = narrator.narrate(query, decision, docs)
    ok, bad = verify_numeric_grounding(candidate, decision, docs)
    if ok:
        return candidate, True, []
    fallback = deterministic_narrative(decision, docs)
    fb_ok, _ = verify_numeric_grounding(fallback, decision, docs)
    return fallback, fb_ok, bad
