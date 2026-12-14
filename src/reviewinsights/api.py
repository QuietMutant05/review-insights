"""FastAPI service: POST a batch of reviews, get the aspects customers mention and what they complain about."""
from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS = Path(os.environ.get("REVIEW_INSIGHTS_ARTIFACTS", "artifacts"))
app = FastAPI(title="Review Insights", version="0.1.0")


class AnalyzeRequest(BaseModel):
    reviews: list[str] = Field(min_length=1, max_length=5000)
    domain: Literal["laptops", "restaurants"] = "laptops"
    min_mentions: int = Field(default=1, ge=1)


@lru_cache(maxsize=4)
def get_model(domain: str):
    p = ARTIFACTS / f"review_insights_{domain}.pkl"
    if not p.exists():
        raise HTTPException(503, f"No model for {domain}. Run `make train` first.")
    with open(p, "rb") as f:
        return pickle.load(f)


@app.get("/health")
def health():
    return {"status": "ok", "models": sorted(p.stem for p in ARTIFACTS.glob("review_insights_*.pkl"))}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    return get_model(req.domain).analyze(req.reviews, min_mentions=req.min_mentions)
