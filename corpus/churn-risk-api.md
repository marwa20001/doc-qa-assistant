# Churn Risk API

A complete, deployable churn-prediction service: data cleaning, model comparison, probability calibration, a **cost-based retention decision**, per-customer reasons, a REST API with input validation, tests, Docker and CI.

The goal is not only to predict who will leave, but to answer the operational question: *should we send this customer a retention offer, given what the offer costs?*

## Data

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) sample dataset: 7,043 customers, 19 features (contract, tenure, services, billing), 26.5% churn. The training script downloads it on first run. It is not committed here.

## Approach

1. **Cleaning.** `TotalCharges` is text with 11 blanks; all belong to customers with `tenure = 0`, so they are set to 0 rather than dropped.
2. **Split.** 60% train, 20% validation (for the decision threshold), 20% test (reported only once). Stratified, fixed seed.
3. **Models.** Logistic regression and histogram gradient boosting, each with and without isotonic calibration (5-fold).
4. **Decision.** An offer costs 10, keeps a would-be churner with probability 0.3, and a kept customer is worth 200 (all configurable). The threshold that maximises expected campaign value is chosen on the validation set, then applied unchanged to the test set.
5. **Reasons.** For each prediction the API returns the three features that moved the log-odds most, from the logistic model's coefficients (contribution = coefficient × standardised or one-hot value, summed per original feature).

## Results (held-out test set, n = 1,409)

| Model | ROC AUC | PR AUC | Brier | ECE |
|---|---|---|---|---|
| Logistic regression | 0.843 | 0.634 | 0.1377 | 0.026 |
| Logistic + isotonic calibration (served) | 0.843 | 0.629 | 0.1386 | 0.025 |
| Gradient boosting | 0.838 | 0.645 | 0.1385 | 0.026 |
| Gradient boosting + isotonic calibration | 0.840 | 0.649 | 0.1376 | 0.017 |

The four models are within about 0.01 of each other. Gradient boosting with calibration has the best calibration error, but the calibrated logistic model is served because its scores can be explained per customer with little extra machinery and its accuracy is equivalent.

Retention decision on the test set (threshold 0.16, chosen on validation):

| Policy | Customers contacted | Expected value |
|---|---|---|
| Contact everyone | 100% | 8,350 |
| **Contact if churn probability ≥ 0.16** | 52% | **12,650** |

These money figures come from the assumed costs above, not from a real campaign. Change them with `--offer-cost`, `--saved-value` and `--success-rate`.

All numbers: [`results/metrics.json`](results/metrics.json).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m churnapi.train            # downloads data, trains, writes models/ and results/
uvicorn churnapi.api:app --reload   # http://127.0.0.1:8000/docs
pytest -q                           # 11 tests, run on synthetic data in the same schema
```

Or with Docker:

```bash
docker build -t churn-risk-api .
docker run -p 8000:8000 churn-risk-api
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/model-info` | Threshold, test metrics, assumed economics |
| POST | `/predict` | One customer |
| POST | `/predict/batch` | Up to 1,000 customers |

Example response for a two-month, month-to-month fibre customer paying by electronic check:

```json
{
  "churn_probability": 0.8627,
  "risk_band": "high",
  "send_retention_offer": true,
  "reasons": [
    {"feature": "tenure", "value": 2, "effect": 1.5243},
    {"feature": "Contract", "value": "Month-to-month", "effect": 0.5817},
    {"feature": "InternetService", "value": "Fiber optic", "effect": 0.5623}
  ]
}
```

`effect` is the contribution to the log-odds of churn relative to an average customer (numeric features) or to the reference category (one-hot features). Positive values push towards churn. Invalid inputs (for example `"Contract": "Weekly"`) are rejected with HTTP 422.

## Project layout

```
churnapi/
  data.py    download, schema check, cleaning
  model.py   pipelines, calibration, metrics (incl. ECE), threshold search, explanations
  train.py   CLI: train, evaluate, save bundle and report
  api.py     FastAPI app with Pydantic validation
tests/       model and API tests on synthetic Telco-format data
```

## Limitations

* The dataset is a single snapshot with no time dimension, so the test split is random rather than "train on the past, test on the future".
* Explanations come from one of the five calibration folds' logistic models; they describe the model, not the causes of churn.
* The economic assumptions are placeholders. A real deployment should estimate offer success from a randomised retention test.

## License

MIT
