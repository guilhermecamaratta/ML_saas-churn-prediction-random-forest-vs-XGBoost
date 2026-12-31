# SaaS Churn Lab · Random Forest and XGBoost

Can 90 days of product activity reveal which SaaS accounts will cancel in the next 30 days? This Python project follows **120,000 synthetic subscriptions** through one year. Two tree ensembles see the same accounts, features and dates. The experiment selects a model on validation data, evaluates it on later dates and produces a ranked list of **70,384 active accounts** on December 31, 2025.

**Find the prediction.** Open [score_accounts.py](score_accounts.py) and look for `predict_proba`. Open the [prediction CSV sample](showcase/current_predictions_sample.csv) and look for `churn_risk_30d`. For account **A085523**, Random Forest estimated **20.16%**, XGBoost estimated **34.61%**, and the selected model was **XGBoost**. Each probability refers to the next 30 days from its reference date.

[Step-by-step learning guide](LEARNING_GUIDE.md) · [Data dictionary](DATA_DICTIONARY.md) · [Full current scores, compressed CSV](showcase/current_predictions.csv.gz) · [Full test predictions and outcomes, compressed CSV](showcase/test_predictions.csv.gz)

## Follow one account through the trees

### Random Forest averages 120 estimates

Each tree routes the account through questions about its activity and subscription. At a leaf, the tree estimates risk from the share of churn among its training observations. The forest averages those estimates. In the animation, the left panel draws the top levels of each fitted tree and lights the account's path. The right panel adds one dot per tree, brighter for a higher leaf churn rate, and plots the running average.

![A fitted Random Forest scoring account A085523. The lit path changes from tree to tree while 120 leaf churn rates settle into an average of 20.4%.](showcase/visuals/random_forest.gif)

[Static Random Forest frame](showcase/visuals/random_forest.png) · [Implementation with scikit-learn](models.py)

### XGBoost adds 160 adjustments

XGBoost begins with a common starting risk. Each tree adds a signed adjustment to the accumulated log-odds. Red bars raise the risk and blue bars lower it. The curve shows the sum converted to a probability after each tree. Both animations finish with the raw ensemble output and the calibrated risk that appears in the CSV.

![A fitted XGBoost model scoring the same account. Its probability climbs from about 5% to 36.4% as 160 trees adjust the log-odds.](showcase/visuals/xgboost.gif)

[Static XGBoost frame](showcase/visuals/xgboost.png) · [Numerical trace of both ensembles](showcase/visuals/account_trace.json)

## What the comparison found

The models were tested on the same **149,429 account snapshots**. Each snapshot is one account on one date. In **5,599** of them (3.75%), the subscription ended within the next 30 days. An alert means the model's risk estimate reached its cutoff.

| Test metric or setting | Random Forest | XGBoost | How to read it |
| --- | ---: | ---: | --- |
| Precision | 11.03% | 11.87% | Of the accounts we flagged, how many cancelled within 30 days? Higher means fewer false alarms per alert. |
| Recall | 30.72% | 25.52% | Of the accounts that actually cancelled, how many did we flag? Higher means fewer missed cancellations. |
| F1 score | 0.1623 | 0.1621 | Combines precision and recall into one score from 0 to 1. A low value for either pulls the score down. Higher is better. |
| Specificity | 90.35% | 92.63% | Of the accounts that stayed, how many did we correctly leave off the alert list? Higher is better. |
| Accuracy | 88.12% | 90.11% | How often was the alert or no-alert decision correct, counting renewals as well as cancellations? Higher is better. |
| Average precision (AP) | 0.0942 | 0.0952 | As we move down the risk list and find more cancellations, how precise are the alerts along the way? Higher means better prioritization across cutoffs. |
| ROC AUC | 0.7198 | 0.7246 | Pick one account that cancelled and one that stayed. How often did the model rank the cancellation higher? A tie counts as half. A random ranking scores 0.5. |
| Brier score | 0.03509 | 0.03507 | How close were the predicted probabilities to the actual outcomes, coded as 1 for churn and 0 for staying? It averages the squared errors. Lower is better. |
| Log loss | 0.14846 | 0.14797 | How much probability did the model give the outcome that actually happened? Confident mistakes cost the most. Lower is better. |
| Alert cutoff | 8.58% | 9.65% | The minimum predicted risk that triggers an alert. Each model's cutoff was chosen on validation data to maximize F1. |

**Which alerts would a retention team get?** Random Forest caught **1,720** cancellations and raised **13,880** false alarms. XGBoost caught **1,429** and raised **10,607** false alarms. At these cutoffs, Random Forest found 291 more cancellations at the cost of 3,273 additional false alarms. Accuracy alone hides that trade-off: simply predicting renewal every time would score **96.25% accuracy** and miss all 5,599 cancellations.

**The two models are practically tied.** Validation average precision selected XGBoost (0.1092) over Random Forest (0.1074). On the later test dates its lead was only **0.0009**, with a 95% bootstrap interval from **−0.0009 to +0.0026**. That interval includes zero, so this test does not show that either model ranks accounts better. The bootstrap resamples whole accounts because the same account can appear on both test dates.

If the team had reviewed only XGBoost's highest-ranked 100 accounts on each test date, **17 and 21** of those accounts would subsequently have cancelled, about five times the average rate. The same review with Random Forest would have found 19 and 25. This comparison measures ranking on one simulated population. The effect of contacting customers would require a separate intervention study.

![Test precision-recall curves for Random Forest and XGBoost with the observed churn rate as a dashed baseline. The curves almost overlap.](showcase/visuals/precision_recall.png)

### Can the probabilities be trusted?

Each point below groups one tenth of the test rows by predicted risk. Most groups sit close to the diagonal. The highest-risk tenth is overestimated: XGBoost predicted **12.7%** on average and **11.2%** cancelled. Cancellation in this simulation is largely random even when the risk is known, so individual outcomes remain hard to predict. XGBoost's Brier score was **0.0351**, only slightly better than the **0.0361** from always predicting the test churn rate.

![Average predicted risk against observed cancellation rate in ten groups of test rows. Both models follow the diagonal and overestimate the highest-risk group.](showcase/visuals/calibration.png)

[Metrics, bootstrap interval, calibration groups and precision at 100](showcase/metrics.json) · [Test rows with observed outcomes](showcase/test_predictions_sample.csv)

## Run it

The reference run used Python 3.12 on a CPU. From the repository directory, use these commands on Windows. The environment stays inside the project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

On macOS or Linux, use `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python run.py`. With uv, `uv venv --python 3.12` and `uv pip install -r requirements.txt` also work.

For a smaller learning run, use `python run.py --accounts 3000 --jobs 2 --run-dir runs/quick` from the activated environment. Changing the population or seed changes the results. The number of CPU workers does not. A run writes to the chosen folder, replacing its generated files.

Open **`runs/reference/results/dashboard.html`** in your browser. The dashboard compares the models and lets you search the 300 highest-ranked accounts. The full list is in **`runs/reference/results/current_predictions.csv`**. You can also clone or download this repository and open [showcase/dashboard.html](showcase/dashboard.html) locally to explore the published run immediately.

## Read the code in experiment order

| File | What to look for |
| --- | --- |
| [run.py](run.py) and [settings.py](settings.py) | Follow the entry point and the calendar. |
| [simulate.py](simulate.py) | See how activity, renewals and stochastic cancellations are generated. |
| [features.py](features.py) | See exactly what is visible on each date and how future outcomes become labels. |
| [models.py](models.py) | Compare `sklearn.ensemble.RandomForestClassifier` and `xgboost.XGBClassifier` side by side. |
| [train.py](train.py) and [evaluation.py](evaluation.py) | Follow fitting, calibration, validation selection, held-out evaluation and the bootstrap comparison. |
| [score_accounts.py](score_accounts.py) | Find the actual inference call and the exported risk column. |
| [tree_traces.py](tree_traces.py) and [visuals.py](visuals.py) | Reconstruct the fitted leaves and watch their contributions accumulate. |
| [report.py](report.py) and [dashboard.template.html](dashboard.template.html) | Follow the transformation from saved predictions to the dashboard. |
| [publish_examples.py](publish_examples.py) | Rebuild the public samples and compressed full predictions from a completed run. |

After training, run `python score_accounts.py` to score again or `python report.py` to rebuild the visuals. Each command accepts `--run-dir`. Run `python -m unittest discover -s tests -v` for the boundary, billing-cycle, leakage, bootstrap, saved-model and tree-trace checks.
