"""Simulated subscription business (a video/music style streaming app).

Three source tables, shaped like what you'd pull from a product DB + billing system:

    customers.csv   one row per customer, static attributes
    activity.csv    one row per customer per active month (usage, tickets, billing events)
    churn.csv       customer_id, churn_month (first month the customer is no longer subscribed)

Churn is driven by a latent hazard so that the signal is realistic rather than trivially
separable: disengagement shows up in usage a month or two before cancelling, failed payments
and support tickets matter, annual plans can only cancel at renewal, and a price increase in
Oct 2025 creates a temporary spike (distribution shift between train and test).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_DIR, SEED

START = pd.Period("2024-07", "M")
END = pd.Period("2026-06", "M")
PRICE_INCREASE = pd.Period("2025-10", "M")

PLANS = {"basic": 7.99, "standard": 12.99, "premium": 18.99}
PLAN_P = [0.40, 0.42, 0.18]


def _new_customers(rng, n, month, start_id):
    plan = rng.choice(list(PLANS), size=n, p=PLAN_P)
    billing = np.where(rng.random(n) < 0.22, "annual", "monthly")
    return pd.DataFrame({
        "customer_id": [f"U{i:07d}" for i in range(start_id, start_id + n)],
        "signup_month": [str(month)] * n,
        "plan": plan,
        "billing_cycle": billing,
        "payment_method": rng.choice(["card", "upi", "paypal", "gift_card"], size=n, p=[0.55, 0.25, 0.15, 0.05]),
        "region": rng.choice(["north_america", "europe", "india", "apac", "latam"], size=n,
                             p=[0.3, 0.22, 0.25, 0.13, 0.10]),
        "channel": rng.choice(["organic", "paid_social", "referral", "partner_bundle"], size=n,
                              p=[0.4, 0.3, 0.15, 0.15]),
        "devices": rng.choice([1, 2, 3, 4], size=n, p=[0.35, 0.35, 0.2, 0.1]),
    })


def simulate(n_initial: int = 6000, monthly_signups: int = 450, seed: int = SEED):
    rng = np.random.default_rng(seed)
    # initial base signed up over the 18 months before START
    cust = _new_customers(rng, n_initial, START, 1)
    cust["signup_month"] = [str(START - int(k)) for k in rng.integers(1, 19, n_initial)]
    next_id = n_initial + 1

    # latent per-customer state
    state = pd.DataFrame({
        "customer_id": cust.customer_id,
        "engagement": rng.normal(0, 1, n_initial),
        # steady state: part of the existing base is already drifting away
        "disengaging": rng.random(n_initial) < 0.12,
        "decay": rng.uniform(0.3, 1.0, n_initial),
        "active": np.ones(n_initial, dtype=bool),
    })

    activity_rows, churn_rows = [], []
    month = START
    while month <= END:
        if month > START:
            new = _new_customers(rng, int(rng.poisson(monthly_signups)), month, next_id)
            next_id += len(new)
            cust = pd.concat([cust, new], ignore_index=True)
            state = pd.concat([state, pd.DataFrame({
                "customer_id": new.customer_id, "engagement": rng.normal(0, 1, len(new)),
                "disengaging": False, "decay": 1.0, "active": True,
            })], ignore_index=True)

        act = state[state.active].merge(cust, on="customer_id")
        n = len(act)
        tenure = np.array([(month - pd.Period(s, "M")).n for s in act.signup_month])
        fee = act.plan.map(PLANS).to_numpy().copy()
        price_up = (month >= PRICE_INCREASE) & (act.plan == "standard").to_numpy()
        fee[price_up] = 14.99
        fee = np.where(act.billing_cycle == "annual", fee * 0.83, fee).round(2)

        # some customers start drifting away; drift compounds
        start_drift = (~act.disengaging.to_numpy()) & (rng.random(n) < 0.045)
        disengaging = act.disengaging.to_numpy() | start_drift
        decay = np.where(disengaging, act.decay.to_numpy() * rng.uniform(0.55, 0.85, n), 1.0)

        base = np.exp(2.6 + 0.45 * act.engagement.to_numpy() + 0.12 * (act.devices.to_numpy() - 2))
        sessions = rng.poisson(base * decay)
        minutes = np.round(sessions * rng.gamma(4, 9, n), 1)
        active_days = np.minimum(30, np.round(sessions * rng.uniform(0.35, 0.8, n))).astype(int)
        last_active = np.where(sessions > 0, 30 - rng.integers(0, np.maximum(1, 31 - active_days)), 0)
        tickets = rng.poisson(0.12 + 0.35 * disengaging + 0.25 * price_up)
        pay_fail = rng.binomial(1, np.where(act.payment_method == "gift_card", 0.12,
                                            np.where(act.payment_method == "upi", 0.05, 0.03)))
        on_discount = (act.channel == "partner_bundle").to_numpy() & (tenure < 6)

        activity_rows.append(pd.DataFrame({
            "customer_id": act.customer_id, "month": str(month), "sessions": sessions, "minutes": minutes,
            "active_days": active_days, "last_active_day": last_active, "tickets": tickets,
            "payment_failures": pay_fail, "on_discount": on_discount.astype(int), "monthly_fee": fee,
            "price_increase": price_up.astype(int),
        }))

        # churn decision for next month, based on what happened this month (+ noise we can't see)
        months_since_inc = (month - PRICE_INCREASE).n if month >= PRICE_INCREASE else 99
        logit = (
            -3.25
            + 1.9 * disengaging
            - 0.9 * np.log1p(sessions) / np.log(20) * 2
            + 0.45 * tickets
            + 1.1 * pay_fail
            + 0.35 * (act.billing_cycle == "monthly").to_numpy()
            - 0.035 * np.minimum(tenure, 24)
            + 0.45 * (act.plan == "basic").to_numpy()
            - 0.25 * (act.plan == "premium").to_numpy()
            + 0.9 * (price_up & (months_since_inc <= 2))
            - 0.6 * on_discount
            + 0.35 * (on_discount == 0) * ((act.channel == "partner_bundle").to_numpy() & (tenure == 6))
            - 0.12 * act.devices.to_numpy()
            + rng.normal(0, 0.6, n)
        )
        p = 1 / (1 + np.exp(-logit))
        annual = (act.billing_cycle == "annual").to_numpy()
        renewal = (tenure % 12 == 11)
        p = np.where(annual & ~renewal, 0.002, np.where(annual & renewal, np.minimum(0.95, p * 4), p))
        churn = rng.random(n) < p

        nxt = month + 1
        churn_rows.append(pd.DataFrame({"customer_id": act.customer_id[churn], "churn_month": str(nxt)}))

        upd = pd.DataFrame({"customer_id": act.customer_id, "disengaging": disengaging, "decay": decay,
                            "active": ~churn})
        state = state.set_index("customer_id")
        state.update(upd.set_index("customer_id"))
        state = state.reset_index()
        state["active"] = state["active"].astype(bool)
        state["disengaging"] = state["disengaging"].astype(bool)
        month = nxt

    activity = pd.concat(activity_rows, ignore_index=True)
    churn = pd.concat(churn_rows, ignore_index=True)
    # churn decided in the last simulated month lands outside the observation window
    churn = churn[churn.churn_month <= str(END)]
    customers = cust.drop(columns=[]).reset_index(drop=True)
    return customers, activity, churn


def write(out_dir=DATA_DIR, **kw):
    out_dir.mkdir(parents=True, exist_ok=True)
    customers, activity, churn = simulate(**kw)
    customers.to_csv(out_dir / "customers.csv", index=False)
    activity.to_csv(out_dir / "activity.csv", index=False)
    churn.to_csv(out_dir / "churn.csv", index=False)
    return customers, activity, churn


def load(data_dir=DATA_DIR):
    if not (data_dir / "activity.csv").exists():
        return write(data_dir)
    return (pd.read_csv(data_dir / "customers.csv"), pd.read_csv(data_dir / "activity.csv"),
            pd.read_csv(data_dir / "churn.csv"))


if __name__ == "__main__":
    c, a, ch = write()
    print(f"customers={len(c):,} activity_rows={len(a):,} churn_events={len(ch):,}")
    print((ch.groupby("churn_month").size() / a.groupby("month").size().shift(1)).dropna().round(3).to_string())
