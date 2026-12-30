# Data dictionary

All identifiers, activity, subscription events and dollar amounts in this project are synthetic. Dates refer to the simulated year 2025. Generated local paths below are relative to the run directory.

| File | Grain and contents |
| --- | --- |
| `data/accounts.csv` | One row per subscription account with a stable ID, plan, licensed seats, monthly subscription price in USD and tenure in days on January 1. Renewals fall on multiples of 30 days of tenure. |
| `data/cancellations.csv` | One row per observed cancellation, with account ID and cancellation date. An account absent from this file was still active at year end. |
| `data/daily_activity.npz` | Four nonnegative integer matrices indexed by zero-based calendar day and account position, in the order of the account roster. Days after cancellation use zero padding. Eligibility is checked from the cancellation record. |
| `data/daily_activity_sample.csv` | Daily records for the first eight accounts, ending at cancellation or year end. Includes calendar dates and days with zero activity. |
| `data/training_sample.csv` | First 100 historical training rows with numeric inputs and observed `churn_30d`. |
| `data/current_features.csv` | Complete year-end feature table for active accounts. Each row is ready to score. |
| `models/fitted.joblib` | The two fitted estimators, their feature order, probability calibrators and thresholds, plus the selected model key. |
| `results/test_predictions.csv` | One row per test account-date. Contains the observed binary target and both calibrated probabilities. |
| `results/current_predictions.csv` | One row per active account on December 31, sorted from highest to lowest selected risk. |
| `results/metrics.json` | Split dates and sizes, feature list, selected model, fitting time, validation and test metrics, confusion matrices, per-date top-100 results, calibration by risk decile, the Brier score of a constant forecast and the bootstrap interval for the test AP difference. |
| `results/visuals/account_trace.json` | One account's branch decisions, leaf outputs, running probabilities and final raw and calibrated scores. |

## Inputs to the trees

| Input or suffix | Meaning |
| --- | --- |
| `seats`, `monthly_price_usd`, `tenure_days` | Licensed seats, subscription price and subscription age on the reference date. |
| `plan_starter`, `plan_team`, `plan_scale` | Three binary indicators. Exactly one equals 1 for an account. |
| `sessions`, `core_actions`, `support_tickets`, `failed_payments` | Daily counts of sessions, core product actions, support requests and failed renewal payments. |
| `_7d`, `_30d`, `_90d` | Sum of the named daily activity over that many days, including the reference date. |
| `_weekly_change` | Most recent seven-day total minus the preceding seven-day total. |
| `active_days_30d` | Number of days with at least one session in the last 30 days. |
| `days_since_use_capped_90` | Zero for a session on the reference date, 1–89 for a previous session, 90 if the entire observation window was quiet. |

## Outcomes and predictions

| Column | Meaning |
| --- | --- |
| `account_id`, `reference_date` | Identify the subscription and the final day of information available for a snapshot. Kept separate from model inputs. |
| `churn_30d` | Observed outcome on historical rows. The cancellation date must be later than the reference date and at most 30 days later. |
| `random_forest_risk`, `xgboost_risk` | Calibrated probabilities of cancellation, ranging from 0 to 1. |
| `selected_model`, `churn_risk_30d` | Name of the model chosen on validation and its calibrated probability. Multiply the numeric risk by 100 to display a percentage. |
| `flagged` | True when the selected probability reaches or exceeds that model's validation threshold. |

The [showcase](showcase/) includes CSV samples for inspection, gzip-compressed copies of the full current and test prediction tables, the interactive dashboard and its graphics.
