"""Trains a small model end to end, then exercises the API against it."""
import joblib
import pytest
from fastapi.testclient import TestClient

from churn import api
from churn.config import CATEGORICAL, FEATURES, TARGET
from churn.explain import reference_values, top_drivers
from churn.features import time_split
from churn.metrics import summary
from churn.models import gradient_boosting, logistic


@pytest.fixture(scope="module")
def trained(snapshots, tmp_path_factory):
    tr, va, te = time_split(snapshots, "2025-12-31", "2026-03-31")
    model = gradient_boosting(max_iter=150).fit(tr[FEATURES], tr[TARGET])
    path = tmp_path_factory.mktemp("art") / "model.joblib"
    joblib.dump({"model": model, "base_model": model, "features": FEATURES,
                 "categories": {c: sorted(tr[c].unique()) for c in CATEGORICAL},
                 "reference": reference_values(tr), "version": "test",
                 "metrics": {"test": {}, "selected": "hgb"}}, path)
    return model, tr, te, path


def test_models_beat_random(trained):
    model, tr, te, _ = trained
    m = summary(te[TARGET], model.predict_proba(te[FEATURES])[:, 1])
    assert m["roc_auc"] > 0.7
    lr = logistic().fit(tr[FEATURES], tr[TARGET])
    assert summary(te[TARGET], lr.predict_proba(te[FEATURES])[:, 1])["roc_auc"] > 0.7


def test_drivers_are_sorted_and_positive(trained):
    model, tr, te, _ = trained
    row = te.sort_values("sessions_last_month").iloc[[0]]
    d = top_drivers(model, row, reference_values(tr))
    assert all(x["impact"] > 0 for x in d)
    assert [x["impact"] for x in d] == sorted((x["impact"] for x in d), reverse=True)


PAYLOAD = {
    "customer_id": "U0000042", "tenure_months": 3, "monthly_fee": 7.99, "sessions_last_month": 1,
    "sessions_3m_avg": 14.0, "minutes_last_month": 20.0, "minutes_3m_avg": 450.0,
    "active_days_last_month": 1, "days_since_last_active": 27, "tickets_90d": 2, "payment_failures_90d": 1,
    "had_price_increase": 0, "on_discount": 0, "devices": 1, "plan": "basic", "billing_cycle": "monthly",
    "payment_method": "gift_card", "region": "india", "channel": "paid_social",
}


@pytest.fixture
def client(trained, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", trained[3])
    api.get_bundle.cache_clear()
    yield TestClient(api.app)
    api.get_bundle.cache_clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "test"}


def test_predict_high_risk_customer(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_band"] in {"medium", "high"}
    assert body["top_drivers"]


def test_risky_scores_above_healthy(client):
    healthy = {**PAYLOAD, "tenure_months": 30, "sessions_last_month": 25, "sessions_3m_avg": 24,
               "minutes_last_month": 900, "active_days_last_month": 15, "days_since_last_active": 1,
               "tickets_90d": 0, "payment_failures_90d": 0, "payment_method": "card", "plan": "premium",
               "monthly_fee": 18.99, "devices": 3}
    r = client.post("/predict/batch", json={"customers": [PAYLOAD, healthy]}).json()
    assert r[0]["churn_probability"] > r[1]["churn_probability"]
    assert r[0]["top_drivers"] is None


@pytest.mark.parametrize("patch", [
    {"plan": "platinum"},
    {"tenure_months": -1},
    {"sessions_last_month": 0, "active_days_last_month": 3},
])
def test_validation_errors(client, patch):
    assert client.post("/predict", json={**PAYLOAD, **patch}).status_code == 422


def test_missing_model_returns_503(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "nope.joblib")
    api.get_bundle.cache_clear()
    assert TestClient(api.app).get("/health").status_code == 503
    api.get_bundle.cache_clear()
