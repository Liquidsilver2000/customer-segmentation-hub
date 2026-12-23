"""Generate skewed fictional RFM and digital-engagement features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ["new_low", "loyal_high", "digital_browser", "at_risk", "steady"]


def generate_customers(seed: int = 42, n_customers: int = 3_000) -> pd.DataFrame:
    """Create skewed customer activity with zero-activity edge cases."""
    if not 1 <= seed <= 999_999:
        raise ValueError("seed must be between 1 and 999,999")
    if not 200 <= n_customers <= 100_000:
        raise ValueError("n_customers must be between 200 and 100,000")
    rng = np.random.default_rng(seed)
    group = rng.choice(GROUPS, size=n_customers, p=[0.24, 0.19, 0.24, 0.15, 0.18])
    customers = pd.DataFrame(
        {
            "customer_id": [f"CUST-{index:05d}" for index in range(1, n_customers + 1)],
            "simulator_group": group,
        }
    )
    parameters = {
        "new_low": (120, 1.0, 3.5, 5, 0.25),
        "loyal_high": (12, 14.0, 6.2, 25, 0.75),
        "digital_browser": (45, 2.0, 4.2, 35, 0.85),
        "at_risk": (150, 9.0, 5.8, 3, 0.15),
        "steady": (55, 5.0, 4.8, 12, 0.45),
    }
    recency = np.zeros(n_customers)
    frequency = np.zeros(n_customers)
    spend = np.zeros(n_customers)
    sessions = np.zeros(n_customers)
    engagement = np.zeros(n_customers)
    returns = np.zeros(n_customers)
    for name, (recency_mu, frequency_mu, spend_mu, session_mu, engagement_mu) in parameters.items():
        mask = group == name
        count = int(mask.sum())
        recency[mask] = np.clip(rng.normal(recency_mu, recency_mu * 0.28, count), 1, 720)
        frequency[mask] = np.clip(rng.poisson(frequency_mu, count), 0, 80)
        spend[mask] = rng.lognormal(spend_mu, 0.60, count)
        sessions[mask] = np.clip(rng.normal(session_mu, session_mu * 0.30 + 1, count), 0, 120)
        engagement[mask] = np.clip(rng.normal(engagement_mu, 0.08, count), 0, 1)
        returns[mask] = np.clip(rng.beta(1.5, 12, count), 0, 0.65)

    zero_mask = rng.random(n_customers) < 0.08
    recency[zero_mask] = rng.uniform(365, 720, zero_mask.sum())
    frequency[zero_mask] = 0
    spend[zero_mask] = 0
    sessions[zero_mask] = 0
    engagement[zero_mask] = 0
    returns[zero_mask] = 0
    customers["simulator_group"] = np.where(zero_mask, "zero_activity", group)

    customers["recency_days"] = recency.round(0).astype(int)
    customers["frequency_12m"] = frequency.astype(int)
    customers["spend_12m_usd"] = spend.round(2)
    customers["digital_sessions_30d"] = sessions.round(0).astype(int)
    customers["digital_engagement_rate"] = engagement.round(6)
    customers["return_rate"] = returns.round(6)
    customers["zero_activity"] = zero_mask
    return customers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--customers", type=int, default=3_000)
    parser.add_argument("--output", type=Path, default=Path("data/customer_features.csv"))
    args = parser.parse_args()
    customers = generate_customers(args.seed, args.customers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    customers.to_csv(args.output, index=False)
    print(f"Wrote {len(customers):,} fictional customers to {args.output}")


if __name__ == "__main__":
    main()
