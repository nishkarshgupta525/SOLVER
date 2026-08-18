"""Looks up a real order's feature row from Part 1's generated orders_dataset.csv,
so return-risk questions in Part 3 can be answered with realistic, real order features
rather than made-up numbers.
"""
import pathlib

import pandas as pd

from part1.preprocessing import FEATURE_COLUMNS

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ORDERS_CSV_PATH = REPO_ROOT / "orders_dataset.csv"

_orders_df = None


def _load_orders() -> pd.DataFrame:
    global _orders_df
    if _orders_df is None:
        _orders_df = pd.read_csv(ORDERS_CSV_PATH)
    return _orders_df


def get_order_features(order_id: int) -> dict | None:
    df = _load_orders()
    matches = df[df["order_id"] == order_id]
    if matches.empty:
        return None
    row = matches.iloc[0]
    return {col: (None if pd.isna(row[col]) else row[col]) for col in FEATURE_COLUMNS}
