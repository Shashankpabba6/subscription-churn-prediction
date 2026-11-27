"""Point-in-time feature engineering.

One training row = one customer at the end of one month they were subscribed (a "snapshot").
Features only use data up to and including that month; the label is whether the customer
cancels during the *next* month. Doing it this way (instead of one row per customer with
their whole history) is what keeps future information out of the features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CATEGORICAL, FEATURES, TARGET


def build_snapshots(customers: pd.DataFrame, activity: pd.DataFrame, churn: pd.DataFrame) -> pd.DataFrame:
    a = activity.copy()
    a["month_p"] = pd.PeriodIndex(a["month"], freq="M")
    a = a.sort_values(["customer_id", "month_p"]).reset_index(drop=True)
    g = a.groupby("customer_id", sort=False)

    def prior_mean(col, k=3):
        # mean of the k months *before* the snapshot month
        lags = pd.concat([g[col].shift(i) for i in range(1, k + 1)], axis=1)
        return lags.mean(axis=1)

    def window_sum(col, k=3):
        # snapshot month + the k-1 months before it (~90 days)
        lags = pd.concat([a[col]] + [g[col].shift(i) for i in range(1, k)], axis=1)
        return lags.sum(axis=1, min_count=1)

    f = pd.DataFrame({
        "customer_id": a.customer_id,
        "snapshot_month": a.month,
        "sessions_last_month": a.sessions,
        "sessions_3m_avg": prior_mean("sessions"),
        "minutes_last_month": a.minutes,
        "minutes_3m_avg": prior_mean("minutes"),
        "active_days_last_month": a.active_days,
        "days_since_last_active": np.where(a.sessions > 0, 30 - a.last_active_day, 31),
        "tickets_90d": window_sum("tickets"),
        "payment_failures_90d": window_sum("payment_failures"),
        "had_price_increase": window_sum("price_increase").clip(upper=1),
        "on_discount": a.on_discount,
        "monthly_fee": a.monthly_fee,
    })
    f["usage_trend"] = (f.sessions_last_month + 1) / (f.sessions_3m_avg + 1)

    f = f.merge(customers, on="customer_id", how="left")
    snap = pd.PeriodIndex(f.snapshot_month, freq="M")
    signup = pd.PeriodIndex(f.signup_month, freq="M")
    f["tenure_months"] = (snap.year - signup.year) * 12 + (snap.month - signup.month)
    # annual plans can only be cancelled when they come up for renewal
    f["renewal_due"] = ((f.billing_cycle == "annual") & (f.tenure_months % 12 == 11)).astype(int)

    nxt = (snap + 1).astype(str)
    churn_key = set(zip(churn.customer_id, churn.churn_month))
    f[TARGET] = [int((c, m) in churn_key) for c, m in zip(f.customer_id, nxt)]

    # the last observed month has no label yet
    last = activity["month"].max()
    f = f[f.snapshot_month < last].reset_index(drop=True)

    for c in CATEGORICAL:
        f[c] = f[c].astype(str)
    return f[["customer_id", "snapshot_month", *FEATURES, TARGET]]


def time_split(df: pd.DataFrame, train_end: str, valid_end: str):
    m = pd.PeriodIndex(df.snapshot_month, freq="M").to_timestamp(how="end")
    train = df[m <= pd.Timestamp(train_end) + pd.Timedelta(days=1)]
    valid = df[(m > pd.Timestamp(train_end) + pd.Timedelta(days=1)) & (m <= pd.Timestamp(valid_end) + pd.Timedelta(days=1))]
    test = df[m > pd.Timestamp(valid_end) + pd.Timedelta(days=1)]
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)
