import numpy as np
import pandas as pd

from churn.config import FEATURES, TARGET
from churn.features import build_snapshots, time_split


def test_one_row_per_customer_month(snapshots):
    assert not snapshots.duplicated(["customer_id", "snapshot_month"]).any()
    assert set(FEATURES) <= set(snapshots.columns)


def test_no_rows_after_churn(small_data):
    customers, activity, churn = small_data
    merged = activity.merge(churn, on="customer_id")
    # a churned customer never has activity in or after their churn month
    assert (merged.month < merged.churn_month).all()


def test_label_matches_churn_table(small_data, snapshots):
    _, _, churn = small_data
    positives = snapshots[snapshots[TARGET] == 1]
    nxt = (pd.PeriodIndex(positives.snapshot_month, freq="M") + 1).astype(str)
    keys = set(zip(churn.customer_id, churn.churn_month))
    assert all((c, m) in keys for c, m in zip(positives.customer_id, nxt))
    # each churn event is labelled exactly once (except the very last month, which has no snapshot)
    assert positives.customer_id.is_unique


def test_features_do_not_peek_into_the_future():
    """Changing next month's activity must not change this month's features."""
    customers = pd.DataFrame({"customer_id": ["A"], "signup_month": ["2025-01"], "plan": ["basic"],
                              "billing_cycle": ["monthly"], "payment_method": ["card"], "region": ["europe"],
                              "channel": ["organic"], "devices": [1]})
    base = pd.DataFrame({"customer_id": "A", "month": ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05"],
                         "sessions": [10, 12, 8, 3, 0], "minutes": [300.0, 320, 200, 50, 0],
                         "active_days": [5, 6, 4, 2, 0], "last_active_day": [28, 29, 25, 10, 0],
                         "tickets": [0, 0, 1, 1, 0], "payment_failures": [0, 0, 0, 1, 0], "on_discount": 0,
                         "monthly_fee": 7.99, "price_increase": 0})
    churn = pd.DataFrame({"customer_id": [], "churn_month": []})
    a = build_snapshots(customers, base, churn)
    altered = base.copy()
    altered.loc[altered.month == "2025-04", ["sessions", "tickets", "payment_failures"]] = [99, 5, 3]
    b = build_snapshots(customers, altered, churn)
    cols = [c for c in FEATURES]
    pd.testing.assert_frame_equal(a[a.snapshot_month <= "2025-03"][cols], b[b.snapshot_month <= "2025-03"][cols])


def test_rolling_windows(snapshots):
    row = snapshots.dropna(subset=["sessions_3m_avg"]).iloc[0]
    assert row.usage_trend == (row.sessions_last_month + 1) / (row.sessions_3m_avg + 1)
    assert snapshots.had_price_increase.isin([0, 1]).all()


def test_time_split_is_disjoint_and_ordered(snapshots):
    tr, va, te = time_split(snapshots, "2025-12-31", "2026-03-31")
    assert tr.snapshot_month.max() < va.snapshot_month.min() <= va.snapshot_month.max() < te.snapshot_month.min()
    assert len(tr) + len(va) + len(te) == len(snapshots)


def test_renewal_flag_only_for_annual(snapshots):
    assert (snapshots.loc[snapshots.renewal_due == 1, "billing_cycle"] == "annual").all()
    assert np.all(snapshots.loc[snapshots.renewal_due == 1, "tenure_months"] % 12 == 11)
