"""Deterministic controls, filters, and export checks."""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from src.workflow import (
    DEFAULT_SETTINGS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)


def test_default_reset_returns_independent_copy():
    first = reset_settings()
    first["seed"] = 99
    assert reset_settings() == DEFAULT_SETTINGS
    assert DEFAULT_SETTINGS["seed"] == 42


def test_settings_changes_describe_every_experiment_change():
    changed = {"seed": 7, "n_customers": 5_000, "k": 5}
    assert settings_changes(changed) == [
        "random seed: 42 → 7",
        "customer count: 3,000 customers → 5,000 customers",
        "cluster count: 3 → 5",
    ]


def test_unchanged_settings_have_no_change_message():
    assert settings_changes(reset_settings()) == []


def test_all_customer_filter_preserves_rows_without_aliasing(run3):
    frame = run3.scored_customers
    filtered = filter_results(frame, "All customers")
    assert len(filtered) == len(frame)
    assert filtered is not frame


def test_selected_segment_filter_uses_shared_selection(run3):
    frame = run3.scored_customers.copy()
    frame.attrs["selected_segment"] = 2
    filtered = filter_results(frame, "Selected segment")
    assert len(filtered) == (run3.labels == 2).sum()
    assert (filtered["cluster"] == 2).all()


def test_zero_activity_filter(run3):
    filtered = filter_results(run3.scored_customers, "Zero-activity customers")
    assert filtered["zero_activity"].all()
    assert len(filtered) == run3.scored_customers["zero_activity"].sum()


def test_representative_filter(run3):
    filtered = filter_results(run3.scored_customers, "Representative customers")
    assert filtered["is_representative"].all()
    assert len(filtered) == 9


def test_unknown_filter_is_rejected(run3):
    with pytest.raises(ValueError, match="Unknown result filter"):
        filter_results(run3.scored_customers, "Not a filter")


def test_csv_export_round_trip_has_expected_rows_and_columns(run3):
    filtered = filter_results(run3.scored_customers, "Representative customers")
    exported = pd.read_csv(io.BytesIO(results_to_csv(filtered)))
    assert len(exported) == 9
    assert exported.columns.tolist() == [
        "customer_id",
        "cluster",
        "distance_to_centroid",
        "is_representative",
        "recency_days",
        "frequency_12m",
        "spend_12m_usd",
        "digital_sessions_30d",
        "digital_engagement_rate",
        "return_rate",
        "zero_activity",
        "simulator_group",
    ]
    assert exported["customer_id"].tolist() == filtered["customer_id"].tolist()


def test_empty_csv_keeps_header(run3):
    empty = run3.scored_customers.iloc[0:0]
    exported = pd.read_csv(io.BytesIO(results_to_csv(empty)))
    assert exported.empty
    assert "customer_id" in exported


def test_csv_missing_required_column_is_rejected(run3):
    with pytest.raises(ValueError, match="missing columns"):
        results_to_csv(run3.scored_customers.drop(columns="cluster"))


def test_json_export_round_trip_is_reproducible():
    settings = {"seed": 42, "n_customers": 3_000, "k": 3, "selected_segment": 0}
    payload = json.loads(settings_to_json(settings))
    assert payload["project"] == "Customer Segmentation Hub"
    assert payload["settings"] == settings
    assert payload["pca"].startswith("two components for display only")
    assert "log1p" in payload["transforms"]
    assert "hidden from model inputs" in payload["simulator_groups"]
