"""Load California Housing and make the fixed 80/20 split."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import FEATURES, N_EXPLAIN, SEED, TARGET, TEST_SIZE


def _from_raw_csv(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Rebuild scikit-learn's frame from the raw 1990 census CSV (same districts, same order).

    Only used when fetch_california_housing() cannot download (offline machine).
    Set X2_HOUSING_CSV to a copy of housing.csv from the Hands-On ML repository.
    That copy has 207 missing total_bedrooms, imputed here from the median bedrooms/rooms ratio,
    so AveBedrms differs from scikit-learn's on those 207 rows.
    """
    raw = pd.read_csv(path)
    ratio = (raw["total_bedrooms"] / raw["total_rooms"]).median()
    bedrooms = raw["total_bedrooms"].fillna(raw["total_rooms"] * ratio)
    X = pd.DataFrame({
        "MedInc": raw["median_income"],
        "HouseAge": raw["housing_median_age"],
        "AveRooms": raw["total_rooms"] / raw["households"],
        "AveBedrms": bedrooms / raw["households"],
        "Population": raw["population"],
        "AveOccup": raw["population"] / raw["households"],
        "Latitude": raw["latitude"],
        "Longitude": raw["longitude"],
    })
    y = (raw["median_house_value"] / 100_000).rename(TARGET)
    return X[FEATURES], y


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    csv = os.getenv("X2_HOUSING_CSV")
    if csv:
        return _from_raw_csv(csv)
    from sklearn.datasets import fetch_california_housing

    ds = fetch_california_housing(as_frame=True)
    return ds.data[FEATURES], ds.target.rename(TARGET)


def split(X: pd.DataFrame, y: pd.Series):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


def pick_explained(X_test: pd.DataFrame, n: int = N_EXPLAIN) -> pd.DataFrame:
    """The fixed sample of test districts that both methods explain."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_test), size=n, replace=False)
    return X_test.iloc[np.sort(idx)]
