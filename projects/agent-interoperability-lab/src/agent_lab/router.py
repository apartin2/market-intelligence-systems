from __future__ import annotations

import re
from typing import Protocol

from .contracts import RouteKind

_ML_TERMS = re.compile(r"\b(propensity|segment|churn|priority|reason\s*code|high_value|developing|score|decile)\b", re.I)
_RAG_TERMS = re.compile(r"\b(policy|playbook|doc|document|nist|rmf|paper|table|figure|ocr|guideline|evidence|why)\b", re.I)


class Router(Protocol):
    def route(self, query: str) -> RouteKind: ...


class DeterministicRouter:
    """Zero-LLM keyword router; swap for a Pydantic-constrained LLM/LangChain router behind Router."""

    def route(self, query: str) -> RouteKind:
        has_ml = bool(_ML_TERMS.search(query))
        has_rag = bool(_RAG_TERMS.search(query))
        if has_ml and not has_rag:
            return "ml_only"
        if has_rag and not has_ml:
            return "rag_only"
        return "combined"
