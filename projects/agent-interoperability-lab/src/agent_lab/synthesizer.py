from __future__ import annotations

from typing import Protocol

from .contracts import DocumentHit, MLDecision
from .guardrails import verify_citation_coverage, verify_numeric_grounding


class Narrator(Protocol):
    def narrate(self, query: str, decision: MLDecision | None, docs: list[DocumentHit]) -> str: ...


def _fmt_pct(p: float) -> str:
    """Keep 2 decimals on rare-event probabilities (<5%) so 0.35% does not round to 0.4%."""
    return f"{p:.2%}" if abs(p) < 0.05 else f"{p:.1%}"


def deterministic_narrative(decision: MLDecision | None, docs: list[DocumentHit]) -> str:
    """Zero-LLM synthesis using only verified model outputs and retrieved citations."""
    parts: list[str] = []
    if decision is not None:
        reasons = ", ".join(decision.reason_codes) if decision.reason_codes else "none"
        parts.append(
            f"Segment '{decision.segment_id}' (population {decision.population:,}, "
            f"mean propensity {_fmt_pct(decision.mean_propensity)}, top-decile {_fmt_pct(decision.top_decile_propensity)}) "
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
) -> tuple[str, bool, list[str], list[str]]:
    """Use optional LLM narrator, falling back if any ungrounded number or invalid citation is found."""
    if narrator is None:
        text = deterministic_narrative(decision, docs)
        num_ok, bad_nums = verify_numeric_grounding(text, decision, docs)
        cite_ok, bad_cites = verify_citation_coverage(text, docs)
        return text, (num_ok and cite_ok), bad_nums, bad_cites

    candidate = narrator.narrate(query, decision, docs)
    num_ok, bad_nums = verify_numeric_grounding(candidate, decision, docs)
    cite_ok, bad_cites = verify_citation_coverage(candidate, docs)
    if num_ok and cite_ok:
        return candidate, True, [], []

    fallback = deterministic_narrative(decision, docs)
    fb_num, _ = verify_numeric_grounding(fallback, decision, docs)
    fb_cite, _ = verify_citation_coverage(fallback, docs)
    return fallback, (fb_num and fb_cite), bad_nums, bad_cites
