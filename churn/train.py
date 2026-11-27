"""Train, compare, calibrate and evaluate churn models.

    python -m churn.train
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

from . import __version__, data, report
from .config import (ARTIFACT_DIR, CATEGORICAL, FEATURES, FIG_DIR, REPORT_DIR, SEED, TARGET, TRAIN_END,
                     VALID_END)
from .explain import reference_values
from .features import build_snapshots, time_split
from .metrics import offer_value, realised_profit, summary
from .models import HGB_GRID, UsageHeuristic, gradient_boosting, logistic

log = logging.getLogger("churn.train")


def select_model(train, valid):
    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_va, y_va = valid[FEATURES], valid[TARGET]
    candidates = {"heuristic": UsageHeuristic(), "logistic": logistic()}
    for i, params in enumerate(HGB_GRID):
        candidates[f"hgb_{i}"] = gradient_boosting(**params)

    results, fitted = {}, {}
    for name, model in candidates.items():
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_va)[:, 1]
        results[name] = summary(y_va, p)
        fitted[name] = model
        log.info("%-10s valid pr_auc=%.4f roc_auc=%.4f", name, results[name]["pr_auc"], results[name]["roc_auc"])

    best = max((n for n in results if n != "heuristic"), key=lambda n: results[n]["pr_auc"])
    return best, fitted, results


def campaign_table(y, p_cal, fee):
    ev = offer_value(p_cal, fee)
    n = len(y)
    top10 = np.zeros(n, bool)
    top10[np.argsort(-p_cal)[: n // 10]] = True
    policies = [
        ("no campaign", np.zeros(n, bool)),
        ("contact everyone", np.ones(n, bool)),
        ("usage-drop rule (sessions down >50%)", None),
        ("top 10% by model risk", top10),
        ("model: expected value > 0", ev > 0),
    ]
    return policies


def run(data_dir=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for d in (ARTIFACT_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    customers, activity, churn = data.load(data_dir) if data_dir else data.load()
    snaps = build_snapshots(customers, activity, churn)
    train, valid, test = time_split(snaps, TRAIN_END, VALID_END)
    log.info("rows train=%d valid=%d test=%d", len(train), len(valid), len(test))

    best, fitted, val_results = select_model(train, valid)
    log.info("selected %s", best)

    # refit the winner on train+valid? No - valid is needed for calibration. Keep train-only fit,
    # calibrate on valid, and only touch test once at the end.
    base = fitted[best]
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="isotonic")
    calibrated.fit(valid[FEATURES], valid[TARGET])

    X_te, y_te = test[FEATURES], test[TARGET].to_numpy()
    p_raw = base.predict_proba(X_te)[:, 1]
    p_cal = calibrated.predict_proba(X_te)[:, 1]
    test_metrics = summary(y_te, p_cal)
    test_metrics["brier_uncalibrated"] = summary(y_te, p_raw)["brier"]

    # campaign economics
    fee = test["monthly_fee"].to_numpy()
    usage_drop = (test["usage_trend"].fillna(1) < 0.5).to_numpy()
    campaign = []
    for name, mask in campaign_table(y_te, p_cal, fee):
        mask = usage_drop if mask is None else mask
        campaign.append({"policy": name, "targeted": int(mask.sum()), "profit": realised_profit(y_te, mask, fee)})

    order = np.argsort(-p_cal)
    depth = []
    for frac in np.linspace(0.005, 0.6, 120):
        mask = np.zeros(len(y_te), bool)
        mask[order[: int(len(y_te) * frac)]] = True
        depth.append({"share_targeted": frac, "profit": realised_profit(y_te, mask, fee)})

    by_month = [
        {"month": m, "roc_auc": round(float(roc_auc_score(g[TARGET], calibrated.predict_proba(g[FEATURES])[:, 1])), 4),
         "churn_rate": float(g[TARGET].mean())}
        for m, g in pd.concat([valid, test]).groupby("snapshot_month")
    ]

    # permutation importance on a sample of test (it's slow-ish on the full set)
    sample = test.sample(n=min(8000, len(test)), random_state=SEED)
    pi = permutation_importance(base, sample[FEATURES], sample[TARGET], scoring="average_precision",
                                n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": FEATURES, "mean": pi.importances_mean, "std": pi.importances_std})
    imp = imp.sort_values("mean", ascending=False)

    # figures
    scores = {"heuristic": fitted["heuristic"].predict_proba(X_te)[:, 1],
              "logistic": fitted["logistic"].predict_proba(X_te)[:, 1], "hgb": p_raw}
    if not best.startswith("hgb"):
        scores[best] = p_raw
    report.roc_pr(y_te, scores, FIG_DIR / "roc_pr.png")
    report.calibration(y_te, p_raw, p_cal, FIG_DIR / "calibration.png")
    report.gains(y_te, p_cal, FIG_DIR / "cumulative_gains.png")
    report.profit_curve(pd.DataFrame(depth), FIG_DIR / "profit_curve.png")
    report.importance(imp.head(12), FIG_DIR / "permutation_importance.png")
    report.churn_over_time(snaps, TARGET, FIG_DIR / "churn_rate_over_time.png")

    version = f"{__version__}+{datetime.now(timezone.utc):%Y%m%d%H%M}"
    metrics = {
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected": best,
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "split": {"train_end": TRAIN_END, "valid_end": VALID_END},
        "test_base_rate": float(y_te.mean()),
        "validation": val_results,
        "test": test_metrics,
        "campaign": campaign,
        "by_month": by_month,
        "permutation_importance": imp.round(5).to_dict(orient="records"),
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report.model_card(metrics, REPORT_DIR / "model_card.md")

    bundle = {
        "model": calibrated,
        "base_model": base,
        "features": FEATURES,
        "categories": {c: sorted(train[c].unique().tolist()) for c in CATEGORICAL},
        "reference": reference_values(train),
        "version": version,
        "metrics": {"test": test_metrics, "selected": best},
    }
    joblib.dump(bundle, ARTIFACT_DIR / "model.joblib")
    log.info("test: %s", test_metrics)
    for c in campaign:
        log.info("campaign %-40s targeted=%6d profit=%10.0f", c["policy"], c["targeted"], c["profit"])
    return metrics


if __name__ == "__main__":
    run()
