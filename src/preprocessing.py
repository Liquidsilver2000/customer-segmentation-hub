"""Log transformation and standardization for customer segmentation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

RAW_FEATURE_COLUMNS = [
    "recency_days",
    "frequency_12m",
    "spend_12m_usd",
    "digital_sessions_30d",
    "digital_engagement_rate",
    "return_rate",
]
FEATURE_COLUMNS = [
    "recency_log",
    "frequency_log",
    "spend_log",
    "digital_sessions_log",
    "digital_engagement_rate",
    "return_rate",
]


@dataclass
class FeaturePreparation:
    model_frame: pd.DataFrame
    scaler: StandardScaler
    scaled: np.ndarray


def prepare_features(customers: pd.DataFrame) -> FeaturePreparation:
    """Apply log1p to skewed nonnegative activity, then standardize."""
    missing = set(RAW_FEATURE_COLUMNS).difference(customers.columns)
    if missing:
        raise ValueError(f"Missing raw features: {sorted(missing)}")
    if customers[RAW_FEATURE_COLUMNS].isna().any().any():
        raise ValueError("raw features contain missing values")
    if (customers[RAW_FEATURE_COLUMNS[:4]] < 0).any().any():
        raise ValueError("activity features must be nonnegative")
    model_frame = pd.DataFrame(index=customers.index)
    model_frame["recency_log"] = np.log1p(customers["recency_days"])
    model_frame["frequency_log"] = np.log1p(customers["frequency_12m"])
    model_frame["spend_log"] = np.log1p(customers["spend_12m_usd"])
    model_frame["digital_sessions_log"] = np.log1p(customers["digital_sessions_30d"])
    model_frame["digital_engagement_rate"] = customers["digital_engagement_rate"]
    model_frame["return_rate"] = customers["return_rate"]
    model_frame = model_frame[FEATURE_COLUMNS]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(model_frame)
    return FeaturePreparation(model_frame, scaler, scaled)
