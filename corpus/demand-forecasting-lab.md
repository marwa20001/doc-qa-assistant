# Demand Forecasting Lab

A small, tested forecasting framework that compares **simple baselines, exponential smoothing and machine-learning models** with a **rolling-origin backtest**, the evaluation method used in forecasting research, rather than a single train/test split.

The main lesson from the results: a model that wins on one series can lose to the seasonal naive forecast on another, so every forecast should be benchmarked against simple baselines before it is trusted.

## Models

| Model | Idea |
|---|---|
| Naive | next value = last value |
| Seasonal naive | next value = same month last year |
| Drift | straight line from the first to the last observation |
| Holt-Winters (additive / multiplicative season) | exponential smoothing with damped trend (statsmodels) |
| Lag regression (ridge / gradient boosting) | predicts the one-month log change from the last 13 log values and month dummies; forecasts recursively |

All models share `fit(y)` and `predict(h)`, so new ones plug in with a few lines.

## Evaluation

* **Rolling origin**: 24 cut-off points one month apart; at each, refit on data before the cut-off and forecast the next 12 months.
* **Metrics**: MASE (scaled by in-sample seasonal naive error; below 1 is better than that baseline), MAPE, MAE, RMSE.
* **Prediction intervals**: empirical 80% intervals from the first 12 origins' errors, checked on the last 12 origins.

## Data

Two public monthly series (downloaded on first run from Jason Brownlee's datasets repository):

* **airline**: international airline passengers, 1949 to 1960 (144 months), strong trend and growing seasonality.
* **car_sales**: monthly car sales in Quebec, 1960 to 1968 (108 months), noisier seasonality.

## Results

**Airline passengers**

| Model | MASE | MAPE % | RMSE |
|---|---|---|---|
| **Lag regression (ridge)** | **0.591** | 4.39 | 21.9 |
| Lag regression (gradient boosting) | 0.624 | 4.61 | 21.4 |
| Holt-Winters (multiplicative) | 0.634 | 4.31 | 21.6 |
| Holt-Winters (additive) | 0.685 | 4.63 | 23.3 |
| Seasonal naive | 1.355 | 8.99 | 43.1 |
| Drift | 2.498 | 16.86 | 90.8 |
| Naive | 2.559 | 16.98 | 93.1 |

**Car sales (Quebec)**

| Model | MASE | MAPE % | RMSE |
|---|---|---|---|
| **Holt-Winters (additive)** | **0.901** | 9.21 | 1782.8 |
| Seasonal naive | 0.945 | 8.68 | 1757.6 |
| Holt-Winters (multiplicative) | 1.047 | 10.13 | 2041.3 |
| Lag regression (ridge) | 1.076 | 10.89 | 2051.9 |
| Lag regression (gradient boosting) | 1.096 | 10.79 | 2097.4 |
| Naive | 2.731 | 25.54 | 5232.6 |
| Drift | 2.821 | 26.98 | 5361.2 |

What this shows:

* On the airline series, every seasonal model roughly halves the seasonal naive error, and the simple ridge model is as good as gradient boosting.
* On car sales, only additive Holt-Winters beats seasonal naive on MASE, and seasonal naive has the lowest MAPE and RMSE. The machine-learning models are worse than the baseline here.
* The 80% intervals covered only 65% (airline) and 69% (car sales) of later outcomes: intervals built from past errors were too narrow, a common finding when the series changes over time.

Full tables and plots: [`results/backtest.md`](results/backtest.md).

![airline forecast](results/airline_forecast.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m fclab.run --horizon 12 --origins 24   # about 15 seconds
pytest -q                                       # 9 tests
```

## Layout

```
fclab/data.py      dataset registry and loader
fclab/models.py    baselines, Holt-Winters, lag regression
fclab/backtest.py  metrics, rolling-origin evaluation, interval coverage
fclab/run.py       benchmark runner, Markdown/JSON report and plots
```

## Limitations

* Consecutive origins overlap, so the 24 evaluations are not independent; differences of a few hundredths of MASE should not be over-read.
* Two short series cannot settle which model is better in general. The framework is the point: add your own series to `fclab/data.py` and rerun.

## License

MIT
