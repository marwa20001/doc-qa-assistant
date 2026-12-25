# Decision-Aware Uplift

Uplift models are usually compared by how well they **rank** customers (Qini, AUUC). A marketing team, though, has to decide **whom to contact at a given cost**. This project builds uplift learners and a *decision audit* that asks three questions a ranking metric cannot answer:

1. **Net benefit across prices.** Which model earns the most once each contact has a cost, and does the winner change with the cost-to-margin ratio?
2. **Regret of Qini-based model selection.** How much profit is lost by choosing the model with the best Qini coefficient instead of the most profitable one?
3. **Explanation stability near break-even.** For customers close to the targeting threshold, do feature importances stay the same when the model is refit on bootstrap samples?

The project is a compact, tested implementation of a decision audit for customer targeting.

## What is inside

| Module | Contents |
|---|---|
| `dauplift/learners.py` | S-learner, T-learner, X-learner and class-variable transformation, all with any scikit-learn classifier |
| `dauplift/metrics.py` | Qini curve and coefficient, uplift@k, estimated and exact policy profit, net-benefit curve |
| `dauplift/audit.py` | Break-even policy, decision audit over cost/margin ratios, bootstrap explanation stability |
| `dauplift/simulate.py` | Randomised campaign simulator with a **known** individual effect, including customers the campaign hurts |
| `dauplift/data.py` | Loader for the public Hillstrom MineThatData e-mail campaign |
| `experiments/run_simulation.py` | Full audit, written to `results/simulation_report.md` |

## Why a simulation?

On real campaign data, nobody observes what a single customer would have done with and without the e-mail, so the profit of a targeting policy can only be *estimated*. The simulator gives each customer a true treatment effect, so the audit can compute exact profit and exact regret. The same code runs on real randomised data (Hillstrom) using observed outcomes.

## Results (simulation, seed 7, n = 40,000, 50/50 train/test)

Ranking quality on the test half:

| Model | Qini coefficient | Uplift@30% |
|---|---|---|
| S-learner (logistic) | 0.00671 | 0.0999 |
| T-learner (logistic) | 0.00671 | 0.1001 |
| T-learner (gradient boosting) | 0.00537 | 0.0854 |
| **X-learner (gradient boosting)** | **0.00707** | 0.0895 |
| Class transformation (gradient boosting) | 0.00474 | 0.0813 |

Exact profit of the break-even policy (contact a customer when predicted uplift × margin > cost), margin = 1:

| Cost / margin | Oracle | Best model | Its profit | X-learner (Qini winner) | Regret of choosing by Qini |
|---|---|---|---|---|---|
| 0.01 | 663.7 | T-learner (logistic) | 635.8 | 629.9 | 6.0 |
| 0.02 | 557.4 | T-learner (logistic) | 523.3 | 517.7 | 5.6 |
| 0.04 | 391.6 | T-learner (logistic) | 350.6 | 344.3 | 6.3 |
| 0.06 | 271.4 | X-learner (GB) | 230.4 | 230.4 | 0.0 |
| 0.08 | 184.9 | X-learner (GB) | 150.6 | 150.6 | 0.0 |

What this shows: the model with the best Qini coefficient is not the most profitable at low contact costs, and the most profitable model changes with the price point. The regret here is small (about 1 to 2 percent of profit) because the simulated effect is smooth; the audit exists to measure that gap rather than assume it.

Explanation stability (T-learner with gradient boosting, cost/margin = 0.04, 8 bootstrap refits, 4,000 near-break-even customers): mean pairwise Spearman correlation of importance ranks **0.864**; 88% of refits agree on the top feature (`x2`, which drives the true effect). Noise features `x4` to `x7` rank last, as expected.

Full output: [`results/simulation_report.md`](results/simulation_report.md). Runtime is about 1.5 minutes on a laptop CPU.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
pytest -q                                  # 15 tests
python experiments/run_simulation.py --n 40000 --seed 7
```

### On the Hillstrom campaign

Download the CSV from the MineThatData blog (Kevin Hillstrom, 2008), then:

```python
from dauplift import TLearner, qini_coefficient
from dauplift.data import load_hillstrom

X, t, y = load_hillstrom("Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
                         arm="Womens E-Mail", outcome="visit")
model = TLearner().fit(X.values, t, y)
print(qini_coefficient(model.predict_uplift(X.values), t, y))
```

Use a held-out split for any reported number; scoring on training data overstates performance.

## Limitations

* Exact profit and regret are only available in simulation. On real data, profit is estimated from treated and control conversion rates inside the targeted group.
* The simulator is deliberately simple (logistic outcome, one "sleeping dogs" segment). Conclusions about which learner wins are specific to this design.
* Permutation importance measures how much predictions move when a feature is shuffled; it is not a causal explanation of the effect.

## References

* Künzel, Sekhon, Bickel and Yu (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*.
* Jaskowski and Jaroszewicz (2012). Uplift modeling for clinical trial data. *ICML Workshop on Clinical Data Analysis*.
* Radcliffe (2007). Using control groups to target on predicted lift. *Direct Marketing Analytics Journal*.

## License

MIT
