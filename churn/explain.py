"""Local 'reason codes' for a single prediction.

For each feature we swap the customer's value for a typical value (training median / mode)
and see how much the churn probability moves. It's model-agnostic and cheap enough to run
per request; the top positive deltas are what we show to the retention team.
"""
from __future__ import annotations

import pandas as pd

from .config import CATEGORICAL, FEATURES, NUMERIC

READABLE = {
    "usage_trend": "usage dropped vs. previous 3 months",
    "sessions_last_month": "low activity last month",
    "sessions_3m_avg": "low activity over 3 months",
    "minutes_last_month": "little watch time last month",
    "minutes_3m_avg": "little watch time over 3 months",
    "active_days_last_month": "few active days",
    "days_since_last_active": "inactive recently",
    "tickets_90d": "recent support tickets",
    "payment_failures_90d": "failed payments",
    "had_price_increase": "recent price increase",
    "tenure_months": "new customer",
    "billing_cycle": "monthly billing",
    "plan": "plan tier",
    "monthly_fee": "price paid",
    "on_discount": "discount status",
    "payment_method": "payment method",
    "channel": "acquisition channel",
    "region": "region",
    "devices": "number of devices",
    "renewal_due": "annual plan up for renewal",
}


def reference_values(train: pd.DataFrame) -> dict:
    ref = {c: float(train[c].median()) for c in NUMERIC}
    ref.update({c: str(train[c].mode().iloc[0]) for c in CATEGORICAL})
    return ref


def top_drivers(model, row: pd.DataFrame, reference: dict, k: int = 3) -> list[dict]:
    base = float(model.predict_proba(row[FEATURES])[0, 1])
    perturbed = pd.concat([row[FEATURES]] * len(FEATURES), ignore_index=True)
    for i, c in enumerate(FEATURES):
        perturbed.loc[i, c] = reference[c]
    probs = model.predict_proba(perturbed)[:, 1]
    deltas = [(c, base - p) for c, p in zip(FEATURES, probs)]
    deltas = [d for d in sorted(deltas, key=lambda x: -x[1]) if d[1] > 0.002][:k]
    return [{"feature": c, "reason": READABLE.get(c, c), "value": _py(row.iloc[0][c]),
             "impact": round(float(d), 4)} for c, d in deltas]


def _py(v):
    return v.item() if hasattr(v, "item") else v
