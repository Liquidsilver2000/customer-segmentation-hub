"""Generation, schema, and preprocessing correctness checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate_customers
from src.preprocessing import FEATURE_COLUMNS, RAW_FEATURE_COLUMNS, prepare_features


def test_generation_is_reproducible(customers):
    repeated = generate_customers(seed=42, n_customers=3_000)
    pd.testing.assert_frame_equal(customers, repeated)


def test_seed_changes_features_but_not_ids(customers):
    changed = generate_customers(seed=43, n_customers=3_000)
    assert customers["customer_id"].equals(changed["customer_id"])
    assert not customers[RAW_FEATURE_COLUMNS].equals(changed[RAW_FEATURE_COLUMNS])


def test_schema_identifiers_and_missingness(customers):
    expected = {
        "customer_id",
        "simulator_group",
        *RAW_FEATURE_COLUMNS,
        "zero_activity",
    }
    assert set(customers.columns) == expected
    assert len(customers) == 3_000
    assert customers["customer_id"].is_unique
    assert customers["customer_id"].str.fullmatch(r"CUST-\d{5}").all()
    assert not customers.isna().any().any()


def test_feature_bounds_and_skewed_spend(customers):
    assert (customers[["recency_days", "frequency_12m", "spend_12m_usd"]] >= 0).all().all()
    assert customers["digital_engagement_rate"].between(0, 1).all()
    assert customers["return_rate"].between(0, 0.65).all()
    assert customers["spend_12m_usd"].skew() > 1
    assert customers["zero_activity"].sum() > 0


@pytest.mark.parametrize("seed", [0, 1_000_000])
def test_invalid_seed_is_rejected(seed):
    with pytest.raises(ValueError, match="seed must be between"):
        generate_customers(seed=seed)


@pytest.mark.parametrize("size", [199, 100_001])
def test_invalid_dataset_size_is_rejected(size):
    with pytest.raises(ValueError, match="n_customers must be between"):
        generate_customers(n_customers=size)


def test_log_transforms_and_untransformed_rates(customers, preparation):
    expected = {
        "recency_log": "recency_days",
        "frequency_log": "frequency_12m",
        "spend_log": "spend_12m_usd",
        "digital_sessions_log": "digital_sessions_30d",
    }
    assert preparation.model_frame.columns.tolist() == FEATURE_COLUMNS
    for transformed, raw in expected.items():
        np.testing.assert_allclose(preparation.model_frame[transformed], np.log1p(customers[raw]))
    for column in ("digital_engagement_rate", "return_rate"):
        np.testing.assert_allclose(preparation.model_frame[column], customers[column])


def test_standardization_uses_all_six_model_features(preparation):
    assert preparation.scaled.shape == (3_000, 6)
    np.testing.assert_allclose(preparation.scaled.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(preparation.scaled.std(axis=0), 1, atol=1e-12)
    assert "simulator_group" not in preparation.model_frame
    assert "zero_activity" not in preparation.model_frame


def test_zero_activity_rows_remain_finite_and_unscaled_zeroes(customers, preparation):
    zero = customers["zero_activity"]
    raw_zero_columns = [
        "frequency_12m",
        "spend_12m_usd",
        "digital_sessions_30d",
        "digital_engagement_rate",
        "return_rate",
    ]
    assert (customers.loc[zero, raw_zero_columns] == 0).all().all()
    assert (customers.loc[zero, "recency_days"] >= 365).all()
    assert np.isfinite(preparation.scaled).all()
    assert (preparation.model_frame.loc[zero, "spend_log"] == 0).all()


def test_missing_raw_feature_is_rejected(customers):
    with pytest.raises(ValueError, match="Missing raw features"):
        prepare_features(customers.drop(columns="spend_12m_usd"))


def test_missing_value_is_rejected(customers):
    changed = customers.copy()
    changed.loc[0, "recency_days"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        prepare_features(changed)


def test_negative_activity_is_rejected(customers):
    changed = customers.copy()
    changed.loc[0, "frequency_12m"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        prepare_features(changed)
