"""Deterministic inline guardrails applied to every response before leaving the service.

These checks act as hard barriers between stochastic/external components and the user:
1. `check_freshness`: flags stale model artifacts using the `as_of` contract timestamp.
2. `verify_numeric_grounding`: rejects any number in generated prose that does not appear
   in the structured `MLDecision` or retrieved `DocumentHit` evidence.
3. `verify_citation_coverage`: rejects any `[doc_id]` citation absent from `document_evidence`.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from typing import Any

from .contracts import DocumentHit, MLDecision

# Match integers, comma-grouped numbers, decimals, and percentages (not embedded in hex/alnum IDs).
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.-])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(%?)(?![A-Za-z_])")
# Match bracketed citation IDs such as [doc-1] or [chunk_abc-0] (ignores multi-word metadata notes).
_CITE_RE = re.compile(r"\[([A-Za-z0-9_.:/-]+)\]")


def check_freshness(as_of: str, now: datetime | None = None, max_age_days: int = 30) -> tuple[bool, int]:
    """Return `(is_fresh, age_days)` for an ISO-8601 model `as_of` timestamp."""
    ref = now or datetime.now(UTC)
    ts = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    age_days = max(0, (ref - ts).days)
    return age_days <= max_age_days, age_days


def _allowed_numbers(
    decision: MLDecision | None,
    docs: list[DocumentHit],
    comparison: MLDecision | None = None,
    signals: dict[str, Any] | None = None,
) -> set[float]:
    """Collect the exact numeric values (plus percentage equivalents) present in verified evidence."""
    allowed: set[float] = set()
    for dec in (decision, comparison):
        if dec is None:
            continue
        for val in (dec.population, dec.mean_propensity, dec.top_decile_propensity):
            allowed.add(round(float(val), 4))
            # Propensities (e.g. 0.73) are commonly formatted as percentages (73.0%, 73%, or 0.35%).
            allowed.add(round(float(val) * 100.0, 2))
            allowed.add(round(float(val) * 100.0, 1))
        for text in (dec.model_version, dec.as_of, *dec.reason_codes):
            for raw, _ in _NUM_RE.findall(text):
                allowed.add(round(float(raw.replace(",", "")), 4))
    if signals:
        for val in signals.values():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                allowed.add(round(abs(float(val)), 4))
                allowed.add(round(abs(float(val)) * 100.0, 2))
                allowed.add(round(abs(float(val)) * 100.0, 1))
    for d in docs:
        if d.page is not None:
            allowed.add(float(d.page))
        allowed.add(round(d.score, 4))
        for raw, _ in _NUM_RE.findall(f"{d.title} {d.excerpt}"):
            allowed.add(round(float(raw.replace(",", "")), 4))
    return allowed


def verify_numeric_grounding(
    narrative: str,
    decision: MLDecision | None,
    docs: list[DocumentHit],
    comparison: MLDecision | None = None,
    signals: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Verify every numeric token in `narrative` traces back to `MLDecision`, `signals`, or `DocumentHit`."""
    # Strip [doc_id] citations first; citation IDs are validated by `verify_citation_coverage`.
    prose = _CITE_RE.sub("", narrative)
    allowed = _allowed_numbers(decision, docs, comparison=comparison, signals=signals)
    ungrounded: list[str] = []
    for raw, pct in _NUM_RE.findall(prose):
        num = round(float(raw.replace(",", "")), 4)
        if num not in allowed and round(num, 2) not in allowed and round(num, 1) not in allowed:
            ungrounded.append(f"{raw}{pct}")
    return len(ungrounded) == 0, ungrounded


def verify_citation_coverage(narrative: str, docs: list[DocumentHit]) -> tuple[bool, list[str]]:
    """Verify every `[doc_id]` citation in `narrative` exists in the retrieved `docs`."""
    valid_ids = {d.document_id for d in docs}
    invalid = [cid for cid in _CITE_RE.findall(narrative) if cid not in valid_ids]
    return len(invalid) == 0, invalid
