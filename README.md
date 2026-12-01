# Subscription Churn Prediction

Predicts which subscribers of a streaming app will cancel **next month**, and turns that into a
decision: *who is worth sending a retention offer to?* The project covers leakage-safe feature
engineering, model comparison, probability calibration, a campaign profit simulation, per-customer
explanations, and a Dockerised FastAPI scoring service.

**Results on held-out months (Apr–May 2026):**

| | |
|---|---|
| ROC-AUC | **0.854** |
| PR-AUC | **0.238** (base rate 3.5%, so ~6.8x random) |
| Top-10% lift | **5.4x**, catching 54% of next month's churners by contacting 10% of the base |
| Campaign profit vs. the old "usage dropped" rule | **+$4.6k vs. −$1.1k** on one month's cohort |

![ROC and PR curves](reports/figures/roc_pr.png)

## The problem setup (and why it matters)

A common mistake with churn models is building one row per customer with all of their history
and a churned yes/no flag. That leaks the future: a customer who churned in March has no April
activity, so "low activity" quietly encodes the label.

Here every row is a **customer-month snapshot**:

```
customer U0001234 at end of 2026-01 -> features from <= Jan 2026 -> label: cancels in Feb 2026?
customer U0001234 at end of 2026-02 -> features from <= Feb 2026 -> label: cancels in Mar 2026?
```

and the split is by time, not random:

| split | snapshot months | used for |
|---|---|---|
| train | Jul 2024 – Dec 2025 | fitting |
| validation | Jan – Mar 2026 | model selection, calibration, decision rule |
| test | Apr – May 2026 | touched once, at the end |

`tests/test_features.py::test_features_do_not_peek_into_the_future` changes a customer's future
activity and checks that past features don't move.

## Data

`churn/data.py` simulates ~16k subscribers over two years (customers, monthly activity, churn events).
Churn comes from a latent hazard rather than a formula the model can reverse-engineer:

- customers start *drifting* (usage decays over a couple of months) before they cancel
- failed payments (more often on gift cards / UPI) and support tickets raise risk
- **annual plans can only cancel at renewal**
- a **price increase on the standard plan in Oct 2025** causes a temporary spike, which gives a real
  distribution shift between train and test

![churn over time](reports/figures/churn_rate_over_time.png)

## Features

| group | features |
|---|---|
| engagement | sessions / minutes last month, 3-month prior average, `usage_trend` (last month vs. prior avg), active days, days since last active |
| friction | support tickets (90d), failed payments (90d), recent price increase |
| account | tenure, plan, fee, billing cycle, **renewal_due**, discount, devices, payment method, region, acquisition channel |

`renewal_due` was the biggest single improvement. Before it was added, the model could only
infer renewal timing from `tenure_months` × `billing_cycle`. Logistic regression can't express that
interaction, and its PR-AUC jumped from **0.15 → 0.26** once the feature existed, almost level with gradient boosting.

## Models

| model | valid PR-AUC | valid ROC-AUC |
|---|---|---|
| heuristic (usage drop + tickets + failed payments) | 0.093 | 0.715 |
| logistic regression (log-transformed, scaled, one-hot) | 0.260 | 0.854 |
| **HistGradientBoosting** (native categoricals, early stopping) | **0.261** | **0.854** |

The winner is wrapped in **isotonic calibration** fitted on the validation window. Calibration matters here
because the decision rule uses the probability itself, not just the ranking:

```
expected value of an offer = P(churn) × save_rate × monthly_fee × months_retained − offer_cost
send the offer if expected value > 0
```

<p float="left">
  <img src="reports/figures/calibration.png" width="48%" />
  <img src="reports/figures/cumulative_gains.png" width="48%" />
</p>

## Does it make money? (test months)

Assumptions (in `churn/config.py`): offer costs $4, keeps 35% of would-be churners, and a saved
customer stays ~8 more months.

| policy | customers contacted | profit |
|---|---|---|
| contact everyone | 19,356 | −$54,950 |
| old rule: usage down >50% | 1,820 | −$1,129 |
| top 10% by model risk | 1,935 | +$4,443 |
| **model: expected value > 0** | **1,883** | **+$4,597** |

![profit curve](reports/figures/profit_curve.png)

## What drives churn

![permutation importance](reports/figures/permutation_importance.png)

Each API prediction also returns **reason codes**: for each feature, swap the customer's value for a
typical one and measure how much the risk drops. The retention team sees *why*, not just a score.

## API

```bash
make up              # builds the image, runs training in a container, then serves the API on :8000
make sample-request
```

```json
POST /predict
{
  "customer_id": "U0000042",
  "churn_probability": 0.2,
  "risk_band": "high",
  "offer_expected_value": 0.47,
  "recommend_offer": true,
  "top_drivers": [
    {"feature": "sessions_last_month", "reason": "low activity last month", "value": 1, "impact": 0.2687},
    {"feature": "plan", "reason": "plan tier", "value": "basic", "impact": 0.0728},
    {"feature": "tenure_months", "reason": "new customer", "value": 3, "impact": 0.0565}
  ]
}
```

| endpoint | |
|---|---|
| `GET /health` | liveness + model version (503 if no model is loaded) |
| `GET /model` | selected model, features, test metrics |
| `POST /predict?explain=true` | one customer, with reason codes |
| `POST /predict/batch` | up to 5,000 customers |

Input is validated with Pydantic: unknown plans/regions, negative counts, or inconsistent activity
(`sessions_last_month = 0` but `active_days_last_month > 0`) return a 422. Interactive docs are at `localhost:8000/docs`.

## Running

```bash
# Docker (recommended)
make train      # -> artifacts/model.joblib, artifacts/metrics.json, reports/
make up         # API on :8000
make test       # pytest in the container
make down

# local
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m churn.train
uvicorn churn.api:app --reload
pytest -q
```

The full metric set, per-month stability and caveats are in the generated
[model card](reports/model_card.md).

## Layout

```
churn/
  data.py       simulation of customers / activity / churn
  features.py   point-in-time snapshots + time split
  models.py     candidate pipelines + baseline heuristic
  train.py      selection, calibration, evaluation, artifacts
  metrics.py    lift, recall@k, campaign economics
  explain.py    per-prediction reason codes
  report.py     figures + model card
  api.py        FastAPI service
tests/          leakage, labels, metrics, model + API tests
```

## What I'd do next

- Monitor calibration drift monthly (the price-increase spike shows how quickly it moves) and recalibrate
  on a rolling window.
- Uplift modelling: the real question is who changes behaviour *because of* the offer, not who churns.
  That needs a holdout group in the first campaign.
- Survival model (time-to-churn) for annual plans, where "next month" is the wrong horizon.
