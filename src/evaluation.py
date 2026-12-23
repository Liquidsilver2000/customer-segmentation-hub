"""Scenario, stability, and simple-baseline evaluation."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.model import fit_segmentation, hidden_group_alignment, rule_based_quadrants
from src.preprocessing import FeaturePreparation


def k_metrics(run, k: int) -> dict[str, float | int | str]:
    sizes = run.scored_customers["cluster"].value_counts().sort_index()
    return {
        "method": f"K-means · {k} clusters",
        "k": k,
        "silhouette": run.silhouette,
        "stability_mean_ari": run.stability["ari_to_reference"].mean(),
        "stability_min_ari": run.stability["ari_to_reference"].min(),
        "smallest_share": sizes.min() / len(run.scored_customers),
        "largest_share": sizes.max() / len(run.scored_customers),
        "cluster_sizes": ", ".join(str(int(value)) for value in sizes),
        "hidden_group_ari": hidden_group_alignment(run),
    }


def scenario_table(
    customers: pd.DataFrame, preparation: FeaturePreparation, ks: list[int], seed: int = 42
) -> pd.DataFrame:
    rows = []
    for k in sorted(set(ks)):
        rows.append(k_metrics(fit_segmentation(customers, preparation, k, seed), k))
    baseline_labels, baseline_score, sizes = rule_based_quadrants(preparation)
    rows.append(
        {
            "method": "Recency–spend quadrants",
            "k": len(sizes),
            "silhouette": baseline_score,
            "stability_mean_ari": float("nan"),
            "stability_min_ari": float("nan"),
            "smallest_share": sizes["customers"].min() / len(customers),
            "largest_share": sizes["customers"].max() / len(customers),
            "cluster_sizes": ", ".join(str(int(value)) for value in sizes["customers"]),
            "hidden_group_ari": float(adjusted_rand_score(customers["simulator_group"], baseline_labels)),
        }
    )
    return pd.DataFrame(rows)
