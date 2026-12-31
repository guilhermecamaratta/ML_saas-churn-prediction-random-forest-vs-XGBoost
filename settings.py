"""Shared experiment design for the Iranian Churn telecom dataset."""
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "runs" / "iranian_churn"

SOURCE_URL = "https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip"
SOURCE_FILE = "Customer Churn.csv"
SOURCE_SHA256 = "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"  # Of the CSV inside the ZIP.

# Totals over months 1-9. The target is the customer's state at the end of month 12.
FEATURES = ["Call Failure", "Complains", "Subscription Length", "Charge Amount", "Seconds of Use",
            "Frequency of use", "Frequency of SMS", "Distinct Called Numbers", "Tariff Plan"]
TARGET = "Churn"
FOLDS = 5  # One fold for test, one for validation and three for training: about 60/20/20.

MODEL_NAMES = {"random_forest": "Random Forest", "xgboost": "XGBoost", "mlp": "Neural network (MLP)"}
