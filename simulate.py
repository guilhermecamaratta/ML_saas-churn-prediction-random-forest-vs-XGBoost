"""Generate one year of subscriptions and product activity for a fictional SaaS."""
import numpy as np
import pandas as pd

from settings import DAYS, START_DATE, calendar_date


def simulate(folder, count, seed):
    """Write observable data and return it for the feature-building lesson."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    plan = rng.choice(["Starter", "Team", "Scale"], count, p=[0.45, 0.40, 0.15])
    seats = rng.integers(3, 81, count)
    tenure = rng.integers(1, 721, count)
    accounts = pd.DataFrame({
        "account_id": [f"A{i:06d}" for i in range(1, count + 1)],
        "plan": plan,
        "seats": seats,
        "monthly_price_usd": seats * np.select([plan == "Team", plan == "Scale"], [39, 69], 19),
        "tenure_at_start_days": tenure,
    })

    # Hidden variables drive the simulation. The models only receive their observable effects.
    fit = rng.beta(2.5, 2.0, count)
    weekly = rng.random(count) < 0.22
    # Billing repeats every 30 days from signup, so subscription age fixes the renewal day.
    renewal_day = -tenure % 30
    engagement = fit.copy()
    friction = np.zeros(count)
    days_idle = np.zeros(count, dtype=int)
    # DAYS is a sentinel meaning "no cancellation observed by year end".
    end_day = np.full(count, DAYS)
    # Row = calendar day, column = account position in accounts.csv.
    daily = {name: np.zeros((DAYS, count), dtype=np.uint16)
             for name in ("sessions", "core_actions", "support_tickets", "failed_payments")}

    for day in range(DAYS):
        alive = end_day == DAYS
        # Friction sometimes spikes. Engagement follows fit but can decline or recover.
        friction = np.clip(0.965 * friction + 0.45 * (rng.random(count) < 0.013), 0, 1)
        engagement = np.clip(engagement + 0.035 * (fit - engagement)
                             - 0.022 * friction + rng.normal(0, 0.030, count), 0.01, 1)
        weekend = (START_DATE.weekday() + day) % 7 >= 5
        visit_rate = np.where(weekly, 0.34, 0.94) * (0.18 + 0.82 * engagement)
        visited = alive & (rng.random(count) < visit_rate * (0.55 if weekend else 1.0))
        sessions = visited * (1 + rng.poisson(0.6 + seats * engagement * 0.18))
        actions = rng.poisson(sessions * (0.4 + 2.6 * engagement))
        tickets = alive * rng.poisson(0.015 + 0.22 * friction)
        due = alive & (day % 30 == renewal_day)
        failed = due & (rng.random(count) < 0.025 + 0.16 * friction)
        for name, values in zip(daily, (sessions, actions, tickets, failed)):
            daily[name][day] = values
        days_idle = np.where(visited, 0, days_idle + 1)

        # A monthly renewal is an opportunity to cancel. A random draw means that
        # even two accounts with the same hidden risk can experience different outcomes.
        excess_idle = np.minimum(days_idle / np.where(weekly, 7, 2), 10)
        log_odds = (-4.15 + 4.1 * (0.45 - engagement) + 2.3 * friction
                    + 0.15 * excess_idle + 1.30 * failed + 0.75 * (fit < 0.27))
        cancelled = due & (rng.random(count) < 1 / (1 + np.exp(-log_odds)))
        end_day[cancelled] = day

    accounts.to_csv(folder / "accounts.csv", index=False)
    ended = end_day < DAYS
    events = pd.DataFrame({"account_id": accounts.loc[ended, "account_id"].to_numpy(),
                           "cancellation_date": [calendar_date(d) for d in end_day[ended]]})
    events.to_csv(folder / "cancellations.csv", index=False)
    np.savez_compressed(folder / "daily_activity.npz", **daily)

    # A small, human-readable view of the matrix layout, including quiet days.
    records = []
    for account in range(min(count, 8)):
        for day in range(min(DAYS, end_day[account] + 1)):
            records.append({"account_id": accounts.account_id.iloc[account], "date": calendar_date(day),
                            **{k: int(v[day, account]) for k, v in daily.items()}})
    pd.DataFrame(records).to_csv(folder / "daily_activity_sample.csv", index=False)
    return accounts, daily, end_day
