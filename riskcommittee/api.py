"""FastAPI service: POST /review with weights and an optional price table."""
from __future__ import annotations
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .data import synthetic_prices
from .graph import run_committee

app = FastAPI(title="Portfolio Risk Committee")


class ReviewRequest(BaseModel):
    weights: dict[str, float]
    prices: dict[str, list[float]] | None = None   # ticker -> daily closes
    limits: dict[str, float] | None = None


@app.post("/review")
def review(req: ReviewRequest):
    if req.prices:
        prices = pd.DataFrame(req.prices)
    else:
        prices = synthetic_prices(list(req.weights))
    try:
        res = run_committee(prices, req.weights, req.limits)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"report": res["report"], "findings": res["findings"],
            "metrics": {k: v for k, v in res["metrics"].items() if k != "correlated_pairs"},
            "trace": res["trace"]}
