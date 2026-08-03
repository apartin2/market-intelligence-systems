from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from .decisions import segment_decision
from .model import load


def create_app(artifact_dir: Path | None = None) -> FastAPI:
    directory = artifact_dir or Path(os.getenv("ML_ARTIFACT_DIR", "artifacts"))
    app = FastAPI(title="ML Intelligence Platform", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_ready": (directory / "model.joblib").exists()}

    @app.get("/v1/segments/{segment_id}/decision")
    def decision(segment_id: str) -> dict:
        model_path, scores_path = directory / "model.joblib", directory / "scores.csv"
        if not model_path.exists() or not scores_path.exists():
            raise HTTPException(status_code=503, detail="Model artifacts are not available. Run training first.")
        model = load(model_path)
        scores = pd.read_csv(scores_path)
        segment_scores = scores.loc[scores["segment_id"] == segment_id]
        if segment_scores.empty:
            raise HTTPException(status_code=404, detail=f"Unknown or empty segment: {segment_id}")
        return segment_decision(segment_scores, segment_id, model.model_version, model.as_of)

    return app


app = create_app()
