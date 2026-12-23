"""Settings, segment filters, and reproducible export helpers."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

DEFAULT_SETTINGS: dict[str, Any] = {
    "seed": 42,
    "n_customers": 3_000,
    "k": 3,
    "workflow": "1 · Inputs",
    "result_filter": "All customers",
    "selected_segment": 0,
    "selected_customer": None,
}


def reset_settings() -> dict[str, Any]:
    return DEFAULT_SETTINGS.copy()


def settings_changes(current: dict[str, Any], reference: dict[str, Any] | None = None) -> list[str]:
    base = reset_settings() if reference is None else reference
    labels = {"seed": "random seed", "n_customers": "customer count", "k": "cluster count"}
    changes = []
    for key, label in labels.items():
        if current.get(key) != base.get(key):
            before = base.get(key)
            after = current.get(key)
            if key == "n_customers":
                before = f"{before:,} customers"
                after = f"{after:,} customers"
            changes.append(f"{label}: {before} → {after}")
    return changes


def filter_results(results: pd.DataFrame, filter_name: str) -> pd.DataFrame:
    if filter_name == "All customers":
        return results.copy()
    if filter_name == "Selected segment":
        return results.loc[results["cluster"] == results.attrs["selected_segment"]].copy()
    if filter_name == "Zero-activity customers":
        return results.loc[results["zero_activity"]].copy()
    if filter_name == "Representative customers":
        return results.loc[results["is_representative"]].copy()
    raise ValueError(f"Unknown result filter: {filter_name}")


def results_to_csv(results: pd.DataFrame) -> bytes:
    ordered = [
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
    missing = set(ordered).difference(results.columns)
    if missing:
        raise ValueError(f"Cannot export; missing columns: {sorted(missing)}")
    return results[ordered].to_csv(index=False, float_format="%.8f").encode("utf-8")


def settings_to_json(settings: dict[str, Any]) -> bytes:
    payload = {
        "project": "Customer Segmentation Hub",
        "data_kind": "fictional RFM and digital-engagement features",
        "settings": settings,
        "transforms": "log1p for recency, frequency, spend, and sessions; then standardization",
        "pca": "two components for display only, never clustering or silhouette inputs",
        "simulator_groups": "hidden from model inputs and used only for evaluation",
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
