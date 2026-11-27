from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

SEED = 2024

# time-based split on the snapshot month (no shuffling across time -> no leakage)
TRAIN_END = "2025-12-31"
VALID_END = "2026-03-31"   # valid = Jan..Mar 2026, used for model selection + calibration + threshold
# test = everything after VALID_END

# retention campaign economics used to pick the decision threshold
OFFER_COST = 4.0           # e.g. 30% off one month + outreach cost, per targeted customer
SAVE_RATE = 0.35           # share of true churners the offer actually keeps
MONTHS_RETAINED = 8        # how long a saved customer sticks around on average

CATEGORICAL = ["plan", "billing_cycle", "payment_method", "region", "channel"]
NUMERIC = [
    "tenure_months", "monthly_fee", "sessions_last_month", "sessions_3m_avg", "usage_trend",
    "minutes_last_month", "minutes_3m_avg", "active_days_last_month", "days_since_last_active",
    "tickets_90d", "payment_failures_90d", "had_price_increase", "on_discount", "devices", "renewal_due",
]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned_next_month"
