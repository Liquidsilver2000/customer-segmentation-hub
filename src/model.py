"""K-means clustering, stability, PCA display, and representative records."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.preprocessing import FEATURE_COLUMNS, FeaturePreparation

STABILITY_SEEDS = [42, 7, 91, 2026]


@dataclass
class SegmentationRun:
    kmeans: KMeans
    pca: PCA
    labels: np.ndarray
    projection: np.ndarray
    silhouette: float
    stability: pd.DataFrame
    profile: pd.DataFrame
    representatives: pd.DataFrame
    scored_customers: pd.DataFrame


def fit_kmeans(scaled: np.ndarray, k: int, seed: int) -> tuple[KMeans, np.ndarray, float]:
    distinct = np.unique(scaled, axis=0).shape[0]
    if distinct < k:
        raise ValueError(
            f"Only {distinct} distinct customer profiles are available; "
            f"choose K ≤ {distinct} or provide more varied data."
        )
    model = KMeans(n_clusters=k, n_init=12, random_state=seed)
    labels = model.fit_predict(scaled)
    score = silhouette_score(scaled, labels) if len(set(labels)) > 1 else float("nan")
    return model, labels, float(score)


def fit_segmentation(
    customers: pd.DataFrame,
    preparation: FeaturePreparation,
    k: int,
    seed: int = 42,
) -> SegmentationRun:
    """Fit K-means on standardized features and PCA only for display."""
    model, labels, silhouette = fit_kmeans(preparation.scaled, k, seed)
    pca = PCA(n_components=2, random_state=seed)
    projection = pca.fit_transform(preparation.scaled)

    stability_rows = []
    stability_seeds = list(dict.fromkeys([seed, *STABILITY_SEEDS]))
    for stability_seed in stability_seeds:
        _, other_labels, other_silhouette = fit_kmeans(preparation.scaled, k, stability_seed)
        stability_rows.append(
            {
                "seed": stability_seed,
                "ari_to_reference": adjusted_rand_score(labels, other_labels),
                "silhouette": other_silhouette,
            }
        )
    stability = pd.DataFrame(stability_rows)

    scored = customers.copy()
    scored["cluster"] = labels
    scored["distance_to_centroid"] = np.linalg.norm(
        preparation.scaled - model.cluster_centers_[labels], axis=1
    )
    scored["is_representative"] = False
    representative_indices = []
    for cluster in range(k):
        indices = scored.index[scored["cluster"] == cluster].to_numpy()
        closest = scored.loc[indices].nsmallest(3, "distance_to_centroid").index
        representative_indices.extend(closest)
        scored.loc[closest, "is_representative"] = True
    representatives = (
        scored.loc[representative_indices].sort_values(["cluster", "distance_to_centroid"]).copy()
    )

    profile = scored.groupby("cluster").size().rename("customers").reset_index()
    profile["population_share"] = profile["customers"] / len(scored)
    profile["smallest_distance"] = scored.groupby("cluster")["distance_to_centroid"].min().to_numpy()
    return SegmentationRun(
        kmeans=model,
        pca=pca,
        labels=labels,
        projection=projection,
        silhouette=silhouette,
        stability=stability,
        profile=profile,
        representatives=representatives,
        scored_customers=scored,
    )


def standardized_profile(run: SegmentationRun, preparation: FeaturePreparation) -> pd.DataFrame:
    """Compute standardized feature means on model features, not PCA axes."""
    frame = pd.DataFrame(preparation.scaled, columns=FEATURE_COLUMNS, index=run.scored_customers.index)
    frame["cluster"] = run.labels
    return frame.groupby("cluster")[FEATURE_COLUMNS].mean()


def rule_based_quadrants(preparation: FeaturePreparation) -> tuple[np.ndarray, float, pd.DataFrame]:
    """Median-split recency and spend as a deterministic simple baseline."""
    recency = preparation.model_frame["recency_log"]
    spend = preparation.model_frame["spend_log"]
    labels = ((recency > recency.median()).astype(int) * 2 + (spend > spend.median()).astype(int)).to_numpy()
    score = silhouette_score(preparation.scaled, labels) if len(set(labels)) > 1 else float("nan")
    sizes = pd.Series(labels).value_counts().sort_index().rename("customers").reset_index()
    sizes.columns = ["cluster", "customers"]
    return labels, float(score), sizes


def hidden_group_alignment(run: SegmentationRun) -> float:
    """Evaluate hidden simulator groups only; they are never model inputs."""
    return float(adjusted_rand_score(run.scored_customers["simulator_group"], run.labels))
