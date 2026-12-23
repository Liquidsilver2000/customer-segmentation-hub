"""Shared deterministic fixtures for the segmentation test suite."""

from __future__ import annotations

import pytest

from data.generate_data import generate_customers
from src.model import fit_segmentation
from src.preprocessing import prepare_features


@pytest.fixture(scope="session")
def customers():
    return generate_customers(seed=42, n_customers=3_000)


@pytest.fixture(scope="session")
def preparation(customers):
    return prepare_features(customers)


@pytest.fixture(scope="session")
def run3(customers, preparation):
    return fit_segmentation(customers, preparation, k=3, seed=42)


@pytest.fixture(scope="session")
def run5(customers, preparation):
    return fit_segmentation(customers, preparation, k=5, seed=42)
