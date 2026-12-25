# Network Intrusion Detection (NSL-KDD)

A machine-learning intrusion detection system for network connection records, with an evaluation that shows the gap many IDS papers hide: **models that score 99.9% in cross-validation drop to about 80% on the official test set**, mainly because the test set contains attack types the model never saw.

## Data

[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) (Tavallaee et al., 2009), the de-duplicated successor of KDD Cup 99. Each record is one connection with 41 features (protocol, service, TCP flag, byte counts, error rates, host-based traffic statistics). The scripts download the files from a public GitHub mirror on first run.

| Split | Records | Normal | DoS | Probe | R2L | U2R |
|---|---|---|---|---|---|---|
| KDDTrain+ | 125,973 | 67,343 | 45,927 | 11,656 | 995 | 52 |
| KDDTest+ | 22,544 | 9,711 | 7,460 | 2,421 | 2,752 | 200 |

KDDTest+ includes **17 attack types (3,750 records) absent from training**, such as `mscan`, `apache2`, `processtable`, `snmpguess` and `sqlattack`.

## Approach

* **Features.** Log transform plus scaling for heavy-tailed counts (bytes, duration, connection counts), scaling for rates, one-hot encoding for protocol, service and flag (unseen categories are ignored rather than crashing).
* **Models.** Logistic regression, random forest, histogram gradient boosting, all with class weighting for the imbalance.
* **Tasks.** Binary detection (attack vs normal) and five-class categorisation.
* **Evaluation.** 3-fold cross-validation on the training set, then a single evaluation on the official KDDTest+ split. Detection rate is also reported separately for known and novel attack types.

## Results

Binary detection on KDDTest+:

| Model | CV F1 (train) | Test F1 | Detection rate | False positive rate | ROC AUC | Detection of novel attacks |
|---|---|---|---|---|---|---|
| Logistic regression | 0.983 | 0.733 | 61.2% | 7.7% | 0.796 | 26.3% |
| Random forest | 0.998 | 0.750 | 61.3% | 2.7% | 0.968 | 23.2% |
| **Gradient boosting** | **0.999** | **0.793** | **67.1%** | 2.8% | 0.963 | **41.2%** |

Known attack types are detected at 76 to 78% by all three models; the difference between models is mostly in how they handle new attacks.

Five-class recall on KDDTest+:

| Model | Normal | DoS | Probe | R2L | U2R | Macro F1 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.904 | 0.796 | 0.780 | 0.226 | 0.175 | 0.576 |
| Random forest | 0.973 | 0.768 | 0.625 | 0.057 | 0.025 | 0.501 |
| Gradient boosting | 0.972 | 0.785 | 0.745 | 0.262 | 0.085 | 0.605 |

### What the numbers say

* Cross-validation on KDDTrain+ is not a useful estimate of real performance: train and validation folds share the same attack types.
* R2L and U2R attacks (password guessing, privilege escalation) are poorly detected. They are rare in training (1,047 records together) and look like normal sessions at the connection level; payload or host logs would be needed.
* Random forest has the highest ROC AUC but the lowest detection of new attacks at the default threshold, so threshold choice matters as much as model choice.

Full output, including confusion matrices: [`results/report.json`](results/report.json).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m nids.train                 # ~2 minutes; writes results/ and models/
python -m nids.detect my_connections.csv --model models/nids_binary.joblib
pytest -q                            # 10 tests on synthetic records
```

`nids.detect` expects a CSV with the 41 NSL-KDD feature columns and prints one alert line per suspicious connection.

## Layout

```
nids/data.py    column schema, attack taxonomy (5 classes), download and load
nids/model.py   feature pipeline, models, binary/multiclass metrics, novel-attack analysis
nids/train.py   training and evaluation on the official split
nids/detect.py  command-line scoring of new records
```

## Limitations

* NSL-KDD traffic dates from 1998 and does not represent modern networks; it is used here because it is a standard, public benchmark with a fixed test split.
* Connection-level features cannot see payloads, so content-based attacks remain hard.
* A production IDS would need streaming feature extraction from live traffic (see my `flowscope` project for flow extraction from packet captures).

## Reference

Tavallaee, Bagheri, Lu and Ghorbani (2009). A detailed analysis of the KDD CUP 99 data set. *IEEE Symposium on Computational Intelligence for Security and Defense Applications*.

## License

MIT
