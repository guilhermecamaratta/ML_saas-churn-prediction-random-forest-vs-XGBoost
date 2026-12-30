# SaaS Churn Lab · Random Forest and XGBoost

Can 90 days of product activity reveal which SaaS accounts will cancel in the next 30 days? This Python project follows **120,000 synthetic subscriptions** through one year. Two tree ensembles see the same accounts, features and dates. The experiment selects a model on validation data, evaluates it on later dates and produces a ranked list of **70,496 active accounts** on December 31, 2025.

**Find the prediction.** Open [score_accounts.py](score_accounts.py) and look for `predict_proba`. Open the [prediction CSV sample](showcase/current_predictions_sample.csv) and look for `churn_risk_30d`. For account **A066138**, Random Forest estimated **22.24%**, XGBoost estimated **37.23%**, and the selected model was **XGBoost**. Each probability refers to the next 30 days from its reference date.

[Step-by-step learning guide](LEARNING_GUIDE.md) · [Data dictionary](DATA_DICTIONARY.md) · [Full current scores, compressed CSV](showcase/current_predictions.csv.gz) · [Full test predictions and outcomes, compressed CSV](showcase/test_predictions.csv.gz)

## Follow one account through the trees

### Random Forest averages 120 estimates

Each tree routes the account through questions about its activity and subscription. At a leaf, the tree estimates risk from the share of churn among its training observations. The forest averages those estimates. In the animation, the left panel shows the first decisions in the current tree and the right panel plots the running average across every tree so far.

![A fitted Random Forest scoring account A066138. The decision path changes as 120 trees contribute to its mean churn probability.](showcase/visuals/random_forest.gif)

[Static Random Forest frame](showcase/visuals/random_forest.png) · [Implementation with scikit-learn](models.py)

### XGBoost adds 160 adjustments

XGBoost begins with a common starting risk. Each tree adds a signed adjustment to the accumulated log-odds. The curve shows that sum converted to a probability after each tree. Both animations finish with the raw ensemble output and the calibrated risk that appears in the CSV.

![A fitted XGBoost model scoring the same account. The running probability changes as 160 trees adjust its log-odds.](showcase/visuals/xgboost.gif)

[Static XGBoost frame](showcase/visuals/xgboost.png) · [Numerical trace of both ensembles](showcase/visuals/account_trace.json)

## What the comparison found

| Model | Validation average precision | Test average precision | Test ROC AUC | Test precision at alert threshold | Test recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.1039 | 0.0958 | 0.7204 | 12.47% | 23.03% |
| XGBoost | **0.1062** | **0.0986** | **0.7238** | 12.69% | 24.17% |

The validation ranking favored XGBoost by a small margin. In the later test period, 5,648 of 149,719 account snapshots ended in cancellation within 30 days, a **3.77%** event rate. At its validation-selected threshold, XGBoost flagged 1,365 of those cancellations and raised 9,390 alerts on accounts that stayed. If the team had reviewed only the highest-ranked 100 accounts on each test date, **22 and 23** of those accounts would subsequently have cancelled. This comparison measures ranking on one simulated population. The effect of contacting customers would require a separate intervention study.

![Test precision-recall curves for Random Forest and XGBoost with the observed churn rate as a dashed baseline.](showcase/visuals/precision_recall.png)

[Metrics, confusion matrices and precision at 100](showcase/metrics.json) · [Test rows with observed outcomes](showcase/test_predictions_sample.csv)

## Run it

The reference run used Python 3.12 on a CPU. From the repository directory, use these commands on Windows. The environment stays inside the project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

On macOS or Linux, use `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python run.py`. With uv, `uv venv --python 3.12` and `uv pip install -r requirements.txt` also work.

For a smaller learning run, use `python run.py --accounts 3000 --jobs 2 --run-dir runs/quick` from the activated environment. Changing the population or seed changes the results. A run writes to the chosen folder, replacing its generated files.

Open **`runs/reference/results/dashboard.html`** in your browser. The dashboard compares the models and lets you search the 300 highest-ranked accounts. The full list is in **`runs/reference/results/current_predictions.csv`**. You can also clone or download this repository and open [showcase/dashboard.html](showcase/dashboard.html) locally to explore the published run immediately.

## Read the code in experiment order

| File | What to look for |
| --- | --- |
| [run.py](run.py) and [settings.py](settings.py) | Follow the entry point and the calendar. |
| [simulate.py](simulate.py) | See how activity, renewals and stochastic cancellations are generated. |
| [features.py](features.py) | See exactly what is visible on each date and how future outcomes become labels. |
| [models.py](models.py) | Compare `sklearn.ensemble.RandomForestClassifier` and `xgboost.XGBClassifier` side by side. |
| [train.py](train.py) and [evaluation.py](evaluation.py) | Follow fitting, calibration, validation selection and held-out evaluation. |
| [score_accounts.py](score_accounts.py) | Find the actual inference call and the exported risk column. |
| [tree_traces.py](tree_traces.py) and [visuals.py](visuals.py) | Reconstruct the fitted leaves and watch their contributions accumulate. |
| [report.py](report.py) and [dashboard.template.html](dashboard.template.html) | Follow the transformation from saved predictions to the dashboard. |
| [publish_examples.py](publish_examples.py) | Rebuild the public samples and compressed full predictions from a completed run. |

After training, run `python score_accounts.py` to score again or `python report.py` to rebuild the visuals. Each command accepts `--run-dir`. Run `python -m unittest discover -s tests -v` for the boundary, leakage, saved-model and tree-trace checks.
