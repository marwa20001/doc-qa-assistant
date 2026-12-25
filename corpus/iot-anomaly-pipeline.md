# IoT Anomaly Pipeline

An end-to-end pipeline for sensor data: **ingest and clean readings, store them in SQLite, run online anomaly detectors that see one value at a time (as on a live stream), save alerts, and evaluate them against labelled incidents** from the Numenta Anomaly Benchmark (NAB).

The hard part of monitoring sensors is not drawing charts but deciding which spikes deserve an alert, so that is what the pipeline measures.

## Pipeline

```
CSV / stream ──► clean() ──► SQLite readings ──► detectors (online) ──► SQLite alerts ──► evaluation + report
                 │ bad timestamps, NaN/inf,                  rolling z-score
                 │ out-of-range values,                      EWMA control chart
                 │ duplicate or out-of-order times           isolation forest on window features
```

* **Ingestion** (`iotpipe/ingest.py`): validates each row, counts every rejection by reason, enforces forward-only time per sensor, and batch-inserts into SQLite (`readings`, `alerts` tables with keys and an index).
* **Detectors** (`iotpipe/detectors.py`), all streaming:
  * **Rolling z-score** over the last day of readings.
  * **EWMA control chart** with exponentially weighted mean and variance.
  * **Isolation forest** on five features of a 12-reading window (level, step change, deviation from window mean, window spread, range), trained only on the first 15% of the series; alert threshold = 99.5th percentile of training scores.
  * A **cooldown** of half a day stops one incident from producing dozens of alerts.
* **Evaluation** (`iotpipe/evaluate.py`): NAB-style windows. An alert inside a labelled window is a hit; outside, a false positive. Alerts in the first 15% (probationary period) are ignored, following NAB.

## Data

Four real series with known causes from [NAB](https://github.com/numenta/NAB) (downloaded on first run):

| Series | Readings | Interval | Labelled incidents |
|---|---|---|---|
| Machine temperature (industrial) | 22,683 | 5 min | 4 failures |
| Office ambient temperature | 7,267 | 1 h | 2 system failures |
| Cloud CPU utilisation | 18,050 | 5 min | 1 auto-scaling misconfiguration |
| NYC taxi demand | 10,320 | 30 min | 5 (holidays, a blizzard) |

The ingest step found and dropped 12 duplicate timestamps in the machine temperature file.

## Results

Averaged over the four series:

| Detector | Precision | Recall (incidents found) | F1 |
|---|---|---|---|
| Rolling z-score | 0.06 | 0.38 | 0.10 |
| EWMA chart | 0.07 | 0.12 | 0.09 |
| **Isolation forest (window features)** | **0.15** | **0.65** | **0.23** |

Per series (isolation forest): machine temperature 2 of 4 incidents, ambient temperature 1 of 2, CPU 1 of 1 (first alert 2.8 hours into the window), NYC taxi 3 of 5.

Honest reading of these numbers:

* No detector is good enough to page an engineer on its own: most alerts fall outside the labelled windows. NAB is hard by design, and these are simple, unsupervised baselines.
* Z-score and EWMA miss gradual or seasonal anomalies entirely (0 alerts on NYC taxi, whose weekly cycle they treat as normal variation), but raise few alerts on smooth series.
* The window-feature isolation forest finds the most incidents because it looks at shape (step changes, spread), not only level, at the cost of more false alarms.

Full tables and plots for each series: [`results/nab_report.md`](results/nab_report.md).

![machine temperature](results/machine_temperature.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m iotpipe.run            # ~5 seconds; writes results/ and results/pipeline.sqlite
pytest -q                        # 8 tests
```

Query the stored alerts:

```bash
sqlite3 results/pipeline.sqlite "SELECT sensor, detector, COUNT(*) FROM alerts GROUP BY 1, 2;"
```

Use it on your own sensor CSV:

```python
from iotpipe.ingest import IngestStats, Store, clean, read_csv
from iotpipe.detectors import WindowIsolationForest, run_detector

store, stats = Store("my.sqlite"), IngestStats()
store.add_readings(clean(read_csv("boiler.csv", "boiler"), stats))
values = [r.value for r in store.readings("boiler")]
alerts = run_detector(WindowIsolationForest(window=12, train_size=1000), values, cooldown=144)
```

## Engineering notes

* The isolation forest is frozen after training, so its post-training scores are computed in one batch; a test checks that batch scores equal value-by-value streaming scores exactly. This cut the full run from about 9 minutes to 5 seconds.
* Tests cover cleaning rules and counters, SQLite storage, each detector on a synthetic daily-cycle signal with an injected fault, the cooldown, and the evaluation logic.

## Next steps

* Seasonal baselines (compare each reading with the same time last week) for demand-like series.
* NAB's official scoring, which rewards early detection within a window.
* An MQTT consumer to feed the same detectors from live devices.

## License

MIT
