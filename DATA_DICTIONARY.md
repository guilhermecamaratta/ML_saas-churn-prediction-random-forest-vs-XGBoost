# Data dictionary

Source: [Iranian Churn, UCI](https://doi.org/10.24432/C5JW3Z), CC BY 4.0. One row is one telecom customer. Inputs summarize months 1–9; the outcome is the state at the end of month 12.

## Inputs and target

| Column | Meaning |
| --- | --- |
| `Call Failure` | Number of failed calls. |
| `Complains` | 1 if the customer complained, 0 if not. |
| `Subscription Length` | Total months of subscription. |
| `Charge Amount` | Ordinal level from 0 (lowest charge) up. It is not a currency value. |
| `Seconds of Use` | Total seconds of calls. |
| `Frequency of use` | Total number of calls. |
| `Frequency of SMS` | Total number of text messages. |
| `Distinct Called Numbers` | How many different numbers the customer called. |
| `Tariff Plan` | 1 for pay as you go, 2 for contractual. |
| `Churn` | Target: 1 if the customer had left, 0 if not. |

## Columns added by this project

| Column | Meaning |
| --- | --- |
| `customer_id` | Row position in the source file, from C0001. The source has no customer ID. |
| `profile_id` | Shared by customers whose nine inputs are identical. |
| `split` | `train`, `validation` or `test`. |
| `random_forest_risk`, `xgboost_risk`, `mlp_risk` | Predicted probability of churn, from 0 to 1. |
| `selected_model`, `flagged` | Model chosen on validation, and whether its risk reached its cutoff. |

## Files in a run

| File | Contents |
| --- | --- |
| `data/Customer Churn.csv` | The unmodified UCI file. |
| `models/fitted.joblib` | The three models, input order, cutoffs and selected model. |
| `results/splits.csv` | Partition of all 3,150 rows. |
| `results/test_predictions.csv` | Inputs, outcome and three risks for each test customer. |
| `results/metrics.json` | Seed, settings tried, validation and test metrics, and bootstrap intervals. |
| `results/stability.csv`, `stability.json` | Results over repeated splits. |
| `results/visuals/customer_trace.json` | Every tree's path and output for one test customer. |
