"""Turn the activity visible on a reference date into one numeric row per active account."""
import numpy as np
import pandas as pd

from settings import CUTOFFS, DAYS, HORIZON, LOOKBACK, calendar_date

# These columns identify or label a row. Every other column built below is an input.
METADATA = ("account_id", "reference_date", "churn_30d")


def churn_labels(end_days, cutoff):
    """The starting boundary is open and the final boundary is inclusive."""
    return ((end_days > cutoff) & (end_days <= cutoff + HORIZON)).astype("uint8")


def snapshot(accounts, daily, end_days, cutoff, *, labeled):
    if cutoff < LOOKBACK - 1 or cutoff >= DAYS or (labeled and cutoff + HORIZON >= DAYS):
        raise ValueError("The observation window or outcome window is incomplete.")
    active = end_days > cutoff
    window = slice(cutoff - LOOKBACK + 1, cutoff + 1)
    # Work with one window at a time. Rows after the cutoff never enter a feature.
    columns = {"account_id": accounts.account_id, "reference_date": calendar_date(cutoff),
               "seats": accounts.seats, "monthly_price_usd": accounts.monthly_price_usd,
               "tenure_days": accounts.tenure_at_start_days + cutoff}
    for plan in ("Starter", "Team", "Scale"):
        columns[f"plan_{plan.lower()}"] = (accounts.plan == plan).astype("uint8")
    for name, matrix in daily.items():
        observed = matrix[window]
        for days in (7, 30, 90):
            columns[f"{name}_{days}d"] = observed[-days:].sum(axis=0, dtype="int32")
        # Convert before subtracting so a decline stays negative.
        previous_week = observed[-14:-7].sum(axis=0, dtype="int32")
        columns[f"{name}_weekly_change"] = columns[f"{name}_7d"] - previous_week

    used = daily["sessions"][window] > 0
    columns["active_days_30d"] = used[-30:].sum(axis=0)
    # Reversing the day axis makes the first True the most recent visit.
    # The value 90 means no visit within the window, including accounts that never visited.
    columns["days_since_use_capped_90"] = np.where(used.any(axis=0), used[::-1].argmax(axis=0), LOOKBACK)
    if labeled:
        columns["churn_30d"] = churn_labels(end_days, cutoff)
    return pd.DataFrame(columns).loc[active].reset_index(drop=True)


def make_splits(accounts, daily, end_days):
    splits = {}
    for split, cutoffs in CUTOFFS.items():
        frames = [snapshot(accounts, daily, end_days, day, labeled=True) for day in cutoffs]
        splits[split] = pd.concat(frames, ignore_index=True)
    splits["current"] = snapshot(accounts, daily, end_days, DAYS - 1, labeled=False)
    return splits
