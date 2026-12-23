"""Independent model, baseline, and metric correctness checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.evaluation import k_metrics, scenario_table
from src.model import (
    fit_kmeans,
    fit_segmentation,
    hidden_group_alignment,
    rule_based_quadrants,
    standardized_profile,
)
from src.preprocessing import FEATURE_COLUMNS


def test_segment_totals_equal_population(customers, run3):
    assert run3.profile["customers"].sum() == len(customers)
    assert run3.scored_customers["cluster"].value_counts().sum() == len(customers)
    assert set(run3.labels) == {0, 1, 2}
    np.testing.assert_allclose(run3.profile["population_share"].sum(), 1)


def test_fit_is_reproducible(customers, preparation, run3):
    repeated = fit_segmentation(customers, preparation, k=3, seed=42)
    np.testing.assert_array_equal(run3.labels, repeated.labels)
    np.testing.assert_allclose(run3.projection, repeated.projection)
    pd.testing.assert_frame_equal(run3.stability, repeated.stability)


def test_stability_uses_reference_and_ari_bounds(run3):
    assert run3.stability["seed"].tolist() == [42, 7, 91, 2026]
    reference = run3.stability.loc[run3.stability["seed"] == 42, "ari_to_reference"].iloc[0]
    assert reference == 1
    assert run3.stability["ari_to_reference"].between(0, 1).all()


def test_stability_tolerates_permuted_labels(run3):
    permutation = {0: 2, 1: 0, 2: 1}
    relabeled = np.array([permutation[label] for label in run3.labels])
    assert adjusted_rand_score(run3.labels, relabeled) == 1
    assert not np.array_equal(run3.labels, relabeled)


def test_changed_reference_seed_is_explicit(customers, preparation):
    run = fit_segmentation(customers, preparation, k=3, seed=43)
    assert run.stability["seed"].tolist() == [43, 42, 7, 91, 2026]
    assert run.stability.loc[0, "ari_to_reference"] == 1


def test_too_few_distinct_profiles_has_useful_message():
    scaled = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError) as error:
        fit_kmeans(scaled, k=3, seed=42)
    message = str(error.value)
    assert "Only 2 distinct customer profiles" in message
    assert "choose K ≤ 2" in message
    assert "more varied data" in message


def test_baseline_labels_match_independent_median_calculation(customers, preparation):
    labels, score, sizes = rule_based_quadrants(preparation)
    recency_median = customers["recency_days"].apply(np.log1p).median()
    spend_median = customers["spend_12m_usd"].apply(np.log1p).median()
    expected = (
        (customers["recency_days"].apply(np.log1p) > recency_median).astype(int) * 2
        + (customers["spend_12m_usd"].apply(np.log1p) > spend_median).astype(int)
    ).to_numpy()
    np.testing.assert_array_equal(labels, expected)
    assert sizes["customers"].sum() == len(customers)
    assert score == silhouette_score(preparation.scaled, expected)


def test_standardized_profile_matches_scaled_group_means(run3, preparation):
    actual = standardized_profile(run3, preparation)
    assert actual.columns.tolist() == FEATURE_COLUMNS
    for cluster in run3.profile["cluster"]:
        expected = preparation.scaled[run3.labels == cluster].mean(axis=0)
        np.testing.assert_allclose(actual.loc[cluster].to_numpy(), expected)


def test_hidden_group_alignment_is_evaluation_only(run3, preparation):
    expected = adjusted_rand_score(run3.scored_customers["simulator_group"], run3.labels)
    assert hidden_group_alignment(run3) == expected
    assert "simulator_group" not in preparation.model_frame.columns


def test_k_metrics_match_independent_calculations(run3, preparation):
    metrics = k_metrics(run3, 3)
    sizes = np.bincount(run3.labels)
    assert metrics["silhouette"] == silhouette_score(preparation.scaled, run3.labels)
    assert metrics["cluster_sizes"] == ", ".join(str(value) for value in sizes)
    assert metrics["smallest_share"] == sizes.min() / len(run3.labels)
    assert metrics["largest_share"] == sizes.max() / len(run3.labels)
    assert metrics["stability_mean_ari"] == run3.stability["ari_to_reference"].mean()


def test_scenario_table_compares_three_five_and_baseline(customers, preparation, run3, run5):
    scenarios = scenario_table(customers, preparation, [5, 3, 3], seed=42)
    assert scenarios["method"].tolist() == [
        "K-means · 3 clusters",
        "K-means · 5 clusters",
        "Recency–spend quadrants",
    ]
    assert scenarios.iloc[0]["silhouette"] == run3.silhouette
    assert scenarios.iloc[1]["silhouette"] == run5.silhouette
    assert scenarios.iloc[2]["k"] == 4
    assert np.isfinite(scenarios.iloc[2]["hidden_group_ari"])
    assert np.isnan(scenarios.iloc[2]["stability_mean_ari"])


def test_pca_is_display_only_and_silhouette_uses_scaled_features(run3, preparation):
    assert run3.projection.shape == (3_000, 2)
    assert 0 < run3.pca.explained_variance_ratio_.sum() <= 1
    independent = silhouette_score(preparation.scaled, run3.labels)
    assert run3.silhouette == independent
    projected = silhouette_score(run3.projection, run3.labels)
    assert run3.silhouette != projected


def test_representatives_are_three_closest_per_segment(run3):
    assert len(run3.representatives) == 9
    for cluster in range(3):
        members = run3.scored_customers.loc[run3.scored_customers["cluster"] == cluster]
        expected = set(members.nsmallest(3, "distance_to_centroid")["customer_id"])
        actual = set(run3.representatives.loc[run3.representatives["cluster"] == cluster, "customer_id"])
        assert actual == expected
        assert run3.scored_customers.loc[
            run3.scored_customers["customer_id"].isin(actual), "is_representative"
        ].all()
