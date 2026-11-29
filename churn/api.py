"""Scoring service.

    uvicorn churn.api:app --port 8000
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from .config import ARTIFACT_DIR, FEATURES
from .explain import top_drivers
from .metrics import offer_value

log = logging.getLogger("churn.api")
MODEL_PATH = Path(os.getenv("MODEL_PATH", ARTIFACT_DIR / "model.joblib"))


class Customer(BaseModel):
    customer_id: str | None = None
    tenure_months: int = Field(ge=0, le=600)
    monthly_fee: float = Field(gt=0, le=500)
    sessions_last_month: int = Field(ge=0)
    sessions_3m_avg: float | None = Field(default=None, ge=0, description="null for customers < 1 month old")
    minutes_last_month: float = Field(ge=0)
    minutes_3m_avg: float | None = Field(default=None, ge=0)
    active_days_last_month: int = Field(ge=0, le=31)
    days_since_last_active: int = Field(ge=0, le=31)
    tickets_90d: int = Field(ge=0)
    payment_failures_90d: int = Field(ge=0)
    had_price_increase: Literal[0, 1] = 0
    on_discount: Literal[0, 1] = 0
    devices: int = Field(ge=1, le=10)
    plan: Literal["basic", "standard", "premium"]
    billing_cycle: Literal["monthly", "annual"]
    payment_method: Literal["card", "upi", "paypal", "gift_card"]
    region: Literal["north_america", "europe", "india", "apac", "latam"]
    channel: Literal["organic", "paid_social", "referral", "partner_bundle"]

    @model_validator(mode="after")
    def _activity_consistent(self):
        if self.sessions_last_month == 0 and self.active_days_last_month > 0:
            raise ValueError("active_days_last_month must be 0 when sessions_last_month is 0")
        return self

    def to_frame(self) -> pd.DataFrame:
        d = self.model_dump()
        prev = d["sessions_3m_avg"]
        d["usage_trend"] = None if prev is None else (d["sessions_last_month"] + 1) / (prev + 1)
        d["renewal_due"] = int(d["billing_cycle"] == "annual" and d["tenure_months"] % 12 == 11)
        return pd.DataFrame([d])


class Driver(BaseModel):
    feature: str
    reason: str
    value: float | int | str | None
    impact: float


class Prediction(BaseModel):
    customer_id: str | None
    churn_probability: float
    risk_band: Literal["low", "medium", "high"]
    offer_expected_value: float
    recommend_offer: bool
    top_drivers: list[Driver] | None = None


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=5000)
    explain: bool = False


@lru_cache(maxsize=1)
def get_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"no model at {MODEL_PATH} - run `python -m churn.train` first")
    return joblib.load(MODEL_PATH)


def _band(p: float) -> str:
    return "high" if p >= 0.15 else "medium" if p >= 0.05 else "low"


def score(frame: pd.DataFrame, ids: list, explain: bool) -> list[Prediction]:
    b = get_bundle()
    probs = b["model"].predict_proba(frame[FEATURES])[:, 1]
    ev = offer_value(probs, frame["monthly_fee"].to_numpy())
    out = []
    for i, (cid, p, v) in enumerate(zip(ids, probs, ev)):
        drivers = top_drivers(b["base_model"], frame.iloc[[i]], b["reference"]) if explain else None
        out.append(Prediction(customer_id=cid, churn_probability=round(float(p), 4), risk_band=_band(p),
                              offer_expected_value=round(float(v), 2), recommend_offer=bool(v > 0),
                              top_drivers=drivers))
    return out


app = FastAPI(title="Churn scoring API", version="1.1.0",
              description="Scores subscribers for next-month churn risk and recommends who to send a retention offer.")


@app.get("/health")
def health():
    try:
        b = get_bundle()
        return {"status": "ok", "model_version": b["version"]}
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.get("/model")
def model_info():
    b = get_bundle()
    return {"version": b["version"], "selected": b["metrics"]["selected"], "features": b["features"],
            "test_metrics": b["metrics"]["test"]}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer, explain: bool = True):
    return score(customer.to_frame(), [customer.customer_id], explain)[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest):
    frame = pd.concat([c.to_frame() for c in req.customers], ignore_index=True)
    return score(frame, [c.customer_id for c in req.customers], req.explain)
