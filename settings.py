"""Shared experiment design. Days are zero-based offsets from January 1."""
from datetime import date, timedelta
from pathlib import Path

START_DATE = date(2025, 1, 1)
DAYS = 365
LOOKBACK = 90
HORIZON = 30
DEFAULT_ACCOUNTS = 120_000
SEED = 42
ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "runs" / "reference"
# The final label of each block is known before the next block starts.
CUTOFFS = {
    "train": (89, 119, 149, 179),
    "calibration": (210,),
    "validation": (241, 271),
    "test": (302, 332),
}
MODEL_NAMES = {"random_forest": "Random Forest", "xgboost": "XGBoost"}


def calendar_date(day):
    return (START_DATE + timedelta(days=int(day))).isoformat()
