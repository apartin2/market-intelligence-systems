"""Query routing across the ML decision service and the hybrid RAG knowledge service.

Why not a regex?
------------------
Regex keyword matching breaks on paraphrases ("how likely are tier-1 accounts to convert?") and
cannot express uncertainty. Instead, this module provides:

1. `IntentRouter`: a lightweight, CPU-fast TF-IDF (1-2 gram) + LogisticRegression classifier
   with an explicit confidence/margin gate. When uncertain (low top probability or narrow margin
   between top two classes), it safely defaults to `combined` rather than skipping a needed tool.
2. `StructuredLLMRouter`: a Pydantic-validated adapter for LangChain/Bedrock/Gemini structured
   routing that falls back to `IntentRouter` if the LLM output fails schema validation.
"""

from __future__ import annotations

import re
from typing import Callable, Protocol

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from .contracts import RouteDecision, RouteKind

# Seed training utterances representing the three operational routing intents.
# Held-out paraphrase evaluation lives in `agent_lab/eval.py` (never trained on those strings).
_SEED_INTENTS: list[tuple[str, RouteKind]] = [
    # --- ml_only: quantitative model scores, propensity, churn, segments, reason codes ---
    ("What is the propensity score for high_value?", "ml_only"),
    ("Show mean propensity and top decile lift for developing accounts.", "ml_only"),
    ("Which reason codes drive the score for growth_accounts?", "ml_only"),
    ("What is the current outreach priority and population size for this segment?", "ml_only"),
    ("How likely are customers in high_value to convert in the next 30 days?", "ml_only"),
    ("Give me the churn risk score and model version for at_risk.", "ml_only"),
    ("What is the expected value and conversion rate for developing?", "ml_only"),
    ("Check the latest model as_of date and segment priority.", "ml_only"),
    ("Rank our customer segments by predicted purchase probability.", "ml_only"),
    ("Are top-decile buyers concentrated in high_value right now?", "ml_only"),
    # --- rag_only: policy, architecture, playbooks, compliance, technical docs ---
    ("What does the NIST AI RMF playbook say about governance?", "rag_only"),
    ("Summarize the rollout guidelines in our documentation.", "rag_only"),
    ("How does scaled dot-product attention work in the Transformer paper?", "rag_only"),
    ("What are the four core functions in NIST AI 100-1?", "rag_only"),
    ("How does our OCR tiering pipeline decide when to call a vision model?", "rag_only"),
    ("Explain our outreach policy for handling customer fairness tradeoffs.", "rag_only"),
    ("Find documentation on Reciprocal Rank Fusion and BM25 parameters.", "rag_only"),
    ("What compliance guardrails apply before sending marketing emails?", "rag_only"),
    ("Look up the architecture decision record for local vector storage.", "rag_only"),
    ("What does the playbook recommend for explainability and interpretability?", "rag_only"),
    # --- combined: requires BOTH quantitative ML decision + qualitative doc/playbook evidence ---
    ("Why prioritize high_value and what playbook backs it up?", "combined"),
    ("Should we target high_value this quarter, and what policy constraints apply?", "combined"),
    ("Explain the high_value propensity drivers alongside our outreach guidelines.", "combined"),
    ("Combine the segment score with documented rollout risks for developing.", "combined"),
    ("Does our NIST governance policy support acting on the current growth_accounts score?", "combined"),
    ("Give a full recommendation for high_value with model metrics and supporting docs.", "combined"),
    ("Are we cleared by compliance to launch the prioritized campaign for at_risk?", "combined"),
    ("Compare the model priority for developing against our documented intervention rules.", "combined"),
    ("Should we expand outreach to high_value based on scores and historical playbooks?", "combined"),
    ("Synthesize model evidence and policy documentation for this segment.", "combined"),
]

_KNOWN_SEGMENTS: dict[str, re.Pattern[str]] = {
    "high_value": re.compile(r"\bhigh[_\s-]value\b", re.I),
    "developing": re.compile(r"\bdeveloping\b", re.I),
    "growth_accounts": re.compile(r"\bgrowth[_\s-]accounts\b", re.I),
    "at_risk": re.compile(r"\bat[_\s-]risk\b", re.I),
}


def extract_segment_id(query: str, default_segment_id: str) -> str:
    """Resolve explicit segment mentions in natural language, falling back to request default."""
    for canonical, pattern in _KNOWN_SEGMENTS.items():
        if pattern.search(query):
            return canonical
    return default_segment_id


class Router(Protocol):
    """Contract implemented by all routers (local classifier, LLM structured, or hybrid)."""

    def route(self, query: str, default_segment_id: str = "high_value") -> RouteDecision: ...


class IntentRouter:
    """TF-IDF + LogisticRegression router with uncertainty fallback to `combined`."""

    def __init__(
        self,
        min_confidence: float = 0.45,
        min_margin: float = 0.08,
    ) -> None:
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        texts = [t for t, _ in _SEED_INTENTS]
        labels = [lbl for _, lbl in _SEED_INTENTS]
        self._pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)),
                ("clf", ComplementNB(alpha=0.5)),
            ]
        )
        self._pipeline.fit(texts, labels)
        self._classes: list[RouteKind] = list(self._pipeline.classes_)  # type: ignore[arg-type]

    def route(self, query: str, default_segment_id: str = "high_value") -> RouteDecision:
        probs = self._pipeline.predict_proba([query])[0]
        ranked = sorted(zip(self._classes, probs, strict=True), key=lambda x: -x[1])
        top_route, top_prob = ranked[0]
        _, second_prob = ranked[1]
        margin = float(top_prob - second_prob)
        segment_id = extract_segment_id(query, default_segment_id)

        # Conservative gate: when the classifier is uncertain or two intents are close,
        # route to `combined` so neither ML nor RAG evidence is accidentally omitted.
        if top_prob < self.min_confidence or margin < self.min_margin:
            return RouteDecision(
                route="combined",
                segment_id=segment_id,
                confidence=round(float(top_prob), 4),
                method="fallback",
                rationale=(
                    f"Low routing margin (top={top_route}:{top_prob:.2f}, margin={margin:.2f}); "
                    "defaulted to combined."
                ),
            )

        return RouteDecision(
            route=top_route,
            segment_id=segment_id,
            confidence=round(float(top_prob), 4),
            method="tfidf_nb",
            rationale=f"Classified as {top_route} (p={top_prob:.2f}, margin={margin:.2f}).",
        )


class StructuredLLMRouter:
    """Pydantic-constrained LLM router (compatible with LangChain/Bedrock/Gemini).

    `llm_call` receives a routing prompt and must return raw JSON matching `RouteDecision`.
    If the LLM fails or emits invalid JSON/schema, we fall back deterministically to `IntentRouter`.
    """

    def __init__(self, llm_call: Callable[[str], str], fallback: Router | None = None) -> None:
        self._llm_call = llm_call
        self._fallback = fallback or IntentRouter()

    def route(self, query: str, default_segment_id: str = "high_value") -> RouteDecision:
        prompt = (
            "Classify the query into route ('ml_only' | 'rag_only' | 'combined'), "
            f"extract segment_id (default '{default_segment_id}'), confidence (0-1), "
            "method='llm_structured', and a one-line rationale. Respond with JSON only.\n"
            f"Query: {query}"
        )
        try:
            raw = self._llm_call(prompt)
            decision = RouteDecision.model_validate_json(raw)
            return decision.model_copy(update={"method": "llm_structured"})
        except Exception:  # noqa: BLE001 - never let malformed LLM JSON break routing
            fb = self._fallback.route(query, default_segment_id=default_segment_id)
            return fb.model_copy(update={"rationale": f"LLM parse failed; fallback: {fb.rationale}"})
