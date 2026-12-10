from __future__ import annotations

import re
from datetime import UTC, datetime

from .contracts import DocumentHit, MLDecision

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.-])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(%?)")
_CITE_RE = re.compile(r"\[([A-Za-z0-9_.:/-]+)\]")


def check_freshness(as_of: str, now: datetime | None = None, max_age_days: int = 30) -> tuple[bool, int]:
    """Return (is_fresh, age_days) for an ISO-8601 model `as_of` timestamp."""
    ref = now or datetime.now(UTC)
    ts = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    age_days = max(0, (ref - ts).days)
    return age_days <= max_age_days, age_days


def _allowed_numbers(decision: MLDecision | None, docs: list[DocumentHit]) -> set[float]:
    allowed: set[float] = set()
    if decision is not None:
        for val in (decision.population, decision.mean_propensity, decision.top_decile_propensity):
            allowed.add(round(float(val), 4))
            allowed.add(round(float(val) * 100.0, 2))
            allowed.add(round(float(val) * 100.0, 1))
        for text in (decision.model_version, decision.as_of, *decision.reason_codes):
            for raw, _ in _NUM_RE.findall(text):
                allowed.add(round(float(raw.replace(",", "")), 4))
    for d in docs:
        if d.page is not None:
            allowed.add(float(d.page))
        allowed.add(round(d.score, 4))
        for raw, _ in _NUM_RE.findall(f"{d.title} {d.excerpt}"):
            allowed.add(round(float(raw.replace(",", "")), 4))
    return allowed


def verify_numeric_grounding(
    narrative: str, decision: MLDecision | None, docs: list[DocumentHit]
) -> tuple[bool, list[str]]:
    """Ensure every number in `narrative` appears in the structured ML or RAG evidence."""
    allowed = _allowed_numbers(decision, docs)
    ungrounded: list[str] = []
    for raw, pct in _NUM_RE.findall(narrative):
        num = round(float(raw.replace(",", "")), 4)
        if num not in allowed and round(num, 2) not in allowed and round(num, 1) not in allowed:
            ungrounded.append(f"{raw}{pct}")
    return len(ungrounded) == 0, ungrounded


def verify_citation_coverage(narrative: str, docs: list[DocumentHit]) -> tuple[bool, list[str]]:
    """Ensure every `[doc_id]` cited in `narrative` matches a retrieved DocumentHit."""
    valid_ids = {d.document_id for d in docs}
    invalid = [cid for cid in _CITE_RE.findall(narrative) if cid not in valid_ids]
    return len(invalid) == 0, invalid
