# From a subscription to a churn score

## 1. Start with a question you can verify

Imagine you manage retention at a subscription software company. On June 29 you can see usage through June 29. You want to know which paying accounts will cancel between June 30 and July 29. A model can learn this pattern from past dates because the subsequent cancellation events are already recorded.

One training row is **one active account on one reference date**. Its target is 1 if the account cancels in the following 30 days, otherwise 0. An account that cancels on the reference date is already inactive and is excluded. The scoring date at year end has no future label. [Target and eligibility rules](features.py)

## 2. Make a feature using only information available that day

Suppose an account logged 18 sessions in the previous week and 7 in the most recent week. Its `sessions_weekly_change` is **7 − 18 = −11**. The sign matters. The same current total could mean growth for a customer that had only 2 sessions the week before.

Both candidates see 24 numeric inputs. Subscription information supplies seats, price, tenure and three plan indicators. For each of four activity signals, the code computes totals over 7, 30 and 90 days and the difference between the most recent two weeks. It also counts active days in the past month and measures days since the last visit, capped at 90. [Feature builder](features.py) · [Example training rows](showcase/training_sample.csv)

## 3. Learn two ways to combine trees

A **decision tree** repeatedly asks a question such as whether the account had fewer than two support tickets. Following the answer takes the account to the next question. The final node is called a **leaf**. Training chooses split rules from examples with known outcomes.

**Random Forest** trains trees on different bootstrap samples (sampling training rows with replacement) and considers a random subset of features at each split. For A085523, the first two trees produced leaf churn rates of 17.12% and 10.37%. After two trees, the estimate was **(17.12% + 10.37%) / 2 ≈ 13.74%**. The mean after all 120 trees was 20.36%.

**XGBoost** grows trees sequentially. Each tree learns how to adjust the current scores to reduce the training loss. For the same account, the initial log-odds were −3.0084. The first tree added +0.1119. The sigmoid function converts the updated log-odds into risk, giving **1 / (1 + exp(2.8964)) ≈ 5.23%**. Subsequent adjustments can be positive or negative. After 160 trees, the raw probability was 36.38%. [Model definitions](models.py) · [Exact tree outputs and paths](showcase/visuals/account_trace.json)

## 4. Use the calendar to keep the evaluation honest

| Block | Reference dates in 2025 | What it decides |
| --- | --- | --- |
| Training | Mar 31, Apr 30, May 30, Jun 29 | Splits and leaves in the fitted trees |
| Calibration | Jul 30 | A slope and intercept to map raw scores to estimated probabilities |
| Validation | Aug 30, Sep 29 | One alert threshold per candidate and the selected model |
| Test | Oct 30, Nov 29 | How the frozen models perform on later outcomes |
| Current scoring | Dec 31 | Which still-active accounts rank highest at year end |

Each historical block's 30-day outcomes are observable before the next block starts. Accounts can appear on more than one date, as they would when a retention team rescores an existing customer base. The 149,429 test rows represent account-date observations. [Calendar](settings.py) · [Recorded split sizes](showcase/metrics.json)

## 5. Understand calibration, ranking and alerts

**Calibration** fits a logistic curve to the model's raw log-odds using observed outcomes from July. It adjusts how a score translates into a probability. In the worked example, calibration maps the forest's raw 20.36% to **20.16%** and XGBoost's raw 36.38% to **34.61%**. The [calibration plot](showcase/visuals/calibration.png) checks the result on later dates by comparing average predicted risk with the observed cancellation rate in ten groups.

**Average precision (AP)** summarizes how precision changes as more actual cancellations are recovered down the ranked list. High AP rewards putting eventual cancellations near the top. The experiment selects the model with the highest validation AP. The observed churn rate gives a reference level for an uninformative ranking.

**A small lead can be luck.** XGBoost's test AP was 0.0009 higher. To see how much that gap depends on which accounts happened to be in the test, the code draws accounts with replacement 1,000 times and recomputes the difference. The middle 95% of those differences runs from −0.0009 to +0.0026. Because it includes zero, the test does not separate the models. This interval does not cover refitting on other training data.

**An alert threshold** turns a continuous probability into a yes/no action. The code chooses each model's threshold by maximizing F1 on validation. For XGBoost the threshold was about **9.65%**. A085523 therefore received an alert. The threshold reflects the experiment's decision rule. A real retention team could select a cutoff based on outreach capacity and the costs of missed customers and unnecessary contacts. [Calculation and decision rules](evaluation.py)

## 6. Read a prediction and check a historical outcome

1. Open the [current prediction sample](showcase/current_predictions_sample.csv). Each row contains the two calibrated estimates, the selected model, its final `churn_risk_30d` and the alert flag.
2. Find A085523. Its **34.61%** is a probability estimate. We have only observations through December 31, so its January outcome is unknown.
3. Open the [historical test sample](showcase/test_predictions_sample.csv). Here `churn_30d` is observed, so you can compare each forecast with what happened. Probability quality is assessed across many forecasts.
4. In the [scoring script](score_accounts.py), follow `predict_proba(... )[:, 1]` to `calibrate(...)`, then `churn_risk_30d`. That is the path from a row of measurements to the number in the CSV.

## Explore the raw observations

After a local run, read `runs/reference/data/daily_activity_sample.csv` for a spreadsheet-friendly view of eight accounts. The full activity file holds four arrays. This example reads the first account's first seven daily session counts. Account order comes from `accounts.csv`.

```python
from pathlib import Path

import numpy as np
import pandas as pd

data = Path("runs/reference/data")
accounts = pd.read_csv(data / "accounts.csv")
with np.load(data / "daily_activity.npz") as daily:
    first_week = daily["sessions"][:7, 0]
print(accounts.loc[0, "account_id"], first_week.tolist())
```

The simulator assigns a hidden product fit and time-varying engagement and friction. These influence both usage and cancellation. Cancellation can only happen on a renewal day, every 30 days counted from signup, so each active account has exactly one renewal inside a 30-day forecast. The features contain observable activity and subscription attributes. This design supports teaching and evaluation on simulated data. Performance on a real SaaS population would need its own historical validation.
