#!/usr/bin/env python3
"""The five datasets of the paper's active-learning experiments, processed as in our runs.

    from paper_datasets import DATASETS, pool_test_split

    X, y = DATASETS["kin8nm"]()                                  # the whole processed table
    X_pool, y_pool, X_test, y_test = pool_test_split(X, y)       # 5000 pool / 3000 test points

The split is the same for every seed and every method. Run this file to download
the data and compare it with the check values of our runs:

    python examples/paper_datasets.py                 # all five: 265 MB of downloads, 207 MB of it YearPredictionMSD
    python examples/paper_datasets.py california kin8nm

Every table is downloaded once and then read from the scikit-learn data directory
(~/scikit_learn_data, or --data-home). The loaders need scikit-learn and
pandas; the taxi table also needs pyarrow.
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np

TAXI_FILE = "yellow_tripdata_2023-01.parquet"
TAXI_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/" + TAXI_FILE
TAXI_FEATURES = [
    "trip_distance",
    "passenger_count",
    "PULocationID",
    "DOLocationID",
    "pickup_hour",
    "pickup_dayofweek",
    "fare_amount",
]


def california(data_home=None):
    """California Housing from scikit-learn: 20,640 rows, 8 features; target = median house value."""
    from sklearn.datasets import fetch_california_housing

    data = fetch_california_housing(data_home=data_home)
    return data.data, data.target


def kin8nm(data_home=None):
    """Kin8nm, OpenML data id 189 (version 1): 8,192 rows, 8 features."""
    from sklearn.datasets import fetch_openml

    data = fetch_openml(data_id=189, as_frame=False, parser="auto", data_home=data_home)
    return data.data, data.target


def nyc_taxi(data_home=None):
    """NYC yellow-taxi trips of January 2023 (TLC trip records, a 48 MB file): 50,000 rows, 7 features.

    Target: trip duration in minutes. Trips are kept if they last 1 to 120 minutes,
    cover more than 0 and at most 100 miles, and have a positive fare and passenger
    count; 50,000 of them are sampled with ``random_state=42``. The file as served in
    December 2026 (47,673,370 bytes, SHA-256 32df6f67...89e9a572) gives the table of our
    runs exactly.
    """
    import pandas as pd
    from sklearn.datasets import get_data_home

    path = Path(get_data_home(data_home)) / TAXI_FILE
    if not path.exists():
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(TAXI_URL, partial)
        partial.replace(path)
    trips = pd.read_parquet(path)
    trips["duration_min"] = (trips["tpep_dropoff_datetime"] - trips["tpep_pickup_datetime"]).dt.total_seconds() / 60.0
    trips = trips[
        (trips["duration_min"] >= 1)
        & (trips["duration_min"] <= 120)
        & (trips["trip_distance"] > 0)
        & (trips["trip_distance"] <= 100)
        & (trips["fare_amount"] > 0)
        & (trips["passenger_count"] > 0)
    ].copy()
    trips["pickup_hour"] = trips["tpep_pickup_datetime"].dt.hour
    trips["pickup_dayofweek"] = trips["tpep_pickup_datetime"].dt.dayofweek
    trips = trips.dropna(subset=TAXI_FEATURES + ["duration_min"])
    trips = trips.sample(n=50000, random_state=42)
    return trips[TAXI_FEATURES].values.astype(np.float32), trips["duration_min"].values.astype(np.float32)


def airlines(data_home=None):
    """Airlines departure delay, OpenML data id 45047 ("Airlines_DepDelay_1M", version 6).

    1,000,000 rows, 5 numerical features (Month, DayofMonth, CRSDepTime, CRSArrTime,
    Distance); target = DepDelay as stored on OpenML (a transformed scale, about -7 to 8).
    The three clean-up steps below are those of our code. In this version of the table
    they change nothing: it has no categorical column, no missing value and no target
    outside [-60, 180].
    """
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import LabelEncoder

    data = fetch_openml(data_id=45047, as_frame=True, parser="auto", data_home=data_home)
    X = data.data.copy()
    y = data.target.astype(np.float32).values
    for column in X.select_dtypes(include=["category", "object"]).columns:
        X[column] = LabelEncoder().fit_transform(X[column].astype(str))
    X = X.astype(np.float32).values
    keep = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X, y = X[keep], y[keep]
    keep = (y >= -60) & (y <= 180)
    return X[keep], y[keep]


def year(data_home=None):
    """YearPredictionMSD, OpenML data id 44027 ("year", version 1): 515,345 rows, 90 features; target = release year."""
    from sklearn.datasets import fetch_openml

    data = fetch_openml(data_id=44027, as_frame=False, parser="auto", data_home=data_home)
    return data.data, data.target


def pool_test_split(X, y, pool_size=5000, test_size=3000, seed=42):
    """Pool and test set of the paper: consecutive slices of one permutation of the rows, as float32."""
    order = np.random.default_rng(seed).permutation(len(y))
    n_pool = min(pool_size, len(y) - test_size)
    n_test = min(test_size, len(y) - n_pool)
    pool, test = order[:n_pool], order[n_pool : n_pool + n_test]
    return X[pool].astype(np.float32), y[pool].astype(np.float32), X[test].astype(np.float32), y[test].astype(np.float32)


DATASETS = {"california": california, "kin8nm": kin8nm, "taxi": nyc_taxi, "airlines": airlines, "year": year}

#: (rows, features) of the processed table, and mean and standard deviation of the 5000 pool targets in our runs.
CHECK_VALUES = {
    "california": ((20640, 8), 2.0575, 1.1387),
    "kin8nm": ((8192, 8), 0.7129, 0.2625),
    "taxi": ((50000, 7), 14.6825, 10.9839),
    "airlines": ((1000000, 5), 0.3692, 1.9647),
    "year": ((515345, 90), 1998.3976, 10.9553),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="dataset", help=f"any of: {' '.join(DATASETS)} (default: all five)")
    parser.add_argument("--data-home", default=None, help="where the datasets are kept (default: ~/scikit_learn_data)")
    args = parser.parse_args()
    for name in args.names:  # checked here: argparse's `choices` rejects an empty list on Python 3.10
        if name not in DATASETS:
            parser.error(f"unknown dataset {name!r} (choose from {', '.join(DATASETS)})")

    print(f"{'dataset':12s}{'table':>16s}{'pool':>12s}{'test':>12s}{'pool y mean':>13s}{'pool y std':>12s}   as in our runs")
    for name in args.names or DATASETS:
        X, y = DATASETS[name](data_home=args.data_home)
        X_pool, y_pool, X_test, _ = pool_test_split(X, y)
        shape, mean, std = CHECK_VALUES[name]
        same = X.shape == shape and abs(y_pool.mean() - mean) < 1e-4 * max(1.0, abs(mean)) and abs(y_pool.std() - std) < 1e-3
        print(
            f"{name:12s}{str(X.shape):>16s}{str(X_pool.shape):>12s}{str(X_test.shape):>12s}"
            f"{y_pool.mean():13.4f}{y_pool.std():12.4f}   {'yes' if same else 'NO'}"
        )


if __name__ == "__main__":
    main()
