from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .config import MONTHS_RETAINED, OFFER_COST, SAVE_RATE


def lift_at(y, p, frac=0.1):
    """Churn rate in the top `frac` by score divided by the overall churn rate."""
    y = np.asarray(y)
    k = max(1, int(len(y) * frac))
    top = np.argsort(-p)[:k]
    return y[top].mean() / y.mean()


def recall_at(y, p, frac=0.1):
    y = np.asarray(y)
    k = max(1, int(len(y) * frac))
    top = np.argsort(-p)[:k]
    return y[top].sum() / y.sum()


def offer_value(p, fee):
    """Expected value of sending a retention offer to a customer with churn prob p."""
    return p * SAVE_RATE * fee * MONTHS_RETAINED - OFFER_COST


def realised_profit(y, target_mask, fee):
    """What a campaign targeting `target_mask` actually earns given true outcomes."""
    y = np.asarray(y).astype(bool)
    t = np.asarray(target_mask).astype(bool)
    fee = np.asarray(fee)
    saved_value = (y & t) * SAVE_RATE * fee * MONTHS_RETAINED
    return float(saved_value.sum() - t.sum() * OFFER_COST)


def summary(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, p)), 4),
        "lift_top10": round(float(lift_at(y, p, 0.1)), 2),
        "recall_top10": round(float(recall_at(y, p, 0.1)), 3),
    }
