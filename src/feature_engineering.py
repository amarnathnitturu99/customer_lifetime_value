"""Customer-level features and time-based targets.

LEAKAGE RULE: features use only rows with InvoiceDate < cutoff; the target uses
only rows in [cutoff, cutoff + horizon). A "snapshot" is one (cutoff) view of all
customers who had purchased before that cutoff.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (FEATURES, HORIZON_DAYS, MIN_HISTORY_DAYS, SNAPSHOT_STRIDE_DAYS, TARGET)


def build_features(df: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Compute customer features from transactions strictly before `cutoff`."""
    cutoff = pd.Timestamp(cutoff)
    hist = df[df["InvoiceDate"] < cutoff]
    if hist.empty:
        return pd.DataFrame(columns=FEATURES)

    # One row per order (an invoice contains many item rows)
    orders = (hist.groupby(["CustomerID", "InvoiceNo"])
                  .agg(order_date=("InvoiceDate", "min"), order_revenue=("Revenue", "sum"))
                  .reset_index())

    g = orders.groupby("CustomerID")
    feats = pd.DataFrame({
        "first_purchase": g["order_date"].min(),
        "last_purchase": g["order_date"].max(),
        "frequency": g["InvoiceNo"].nunique(),
        "monetary": g["order_revenue"].sum(),
    })
    feats["recency"] = (cutoff - feats["last_purchase"]).dt.days
    feats["tenure"] = (cutoff - feats["first_purchase"]).dt.days
    feats["avg_order_value"] = feats["monetary"] / feats["frequency"]

    span = (feats["last_purchase"] - feats["first_purchase"]).dt.days
    feats["avg_days_between_orders"] = np.where(
        feats["frequency"] > 1, span / (feats["frequency"] - 1).clip(lower=1), feats["tenure"])

    recent = orders[orders["order_date"] >= cutoff - pd.Timedelta(days=90)]
    rg = recent.groupby("CustomerID")
    feats["orders_last_90d"] = rg["InvoiceNo"].nunique().reindex(feats.index).fillna(0)
    feats["revenue_last_90d"] = rg["order_revenue"].sum().reindex(feats.index).fillna(0.0)
    feats["n_unique_products"] = hist.groupby("CustomerID")["StockCode"].nunique()

    return feats[FEATURES].astype(float)


def build_target(df: pd.DataFrame, cutoff, horizon_days: int = HORIZON_DAYS) -> pd.Series:
    """Revenue per customer in [cutoff, cutoff + horizon)."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=horizon_days)
    window = df[(df["InvoiceDate"] >= cutoff) & (df["InvoiceDate"] < end)]
    return window.groupby("CustomerID")["Revenue"].sum().rename(TARGET)


def build_snapshot(df, cutoff, horizon_days: int = HORIZON_DAYS, with_target: bool = True):
    """Features (+ target) for all customers seen before `cutoff`."""
    X = build_features(df, cutoff)
    X["cutoff"] = pd.Timestamp(cutoff)
    if with_target:
        y = build_target(df, cutoff, horizon_days)
        X[TARGET] = y.reindex(X.index).fillna(0.0)  # no purchase in window -> 0 revenue
    return X


def make_cutoffs(df, horizon_days=HORIZON_DAYS, stride_days=SNAPSHOT_STRIDE_DAYS,
                 min_history_days=MIN_HISTORY_DAYS):
    """Time-ordered cutoffs: train (several) < validation < test.

    The test window is the LAST `horizon_days` of data, validation the window before
    it. Every training target window ends on or before the validation cutoff, so
    nothing from validation/test periods is seen during training.
    """
    data_start = df["InvoiceDate"].min().normalize()
    data_end = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)  # exclusive end
    h = pd.Timedelta(days=horizon_days)
    test_cutoff = data_end - h
    val_cutoff = test_cutoff - h

    train_cutoffs, c = [], val_cutoff - h
    while (c - data_start).days >= min_history_days:
        train_cutoffs.append(c)
        c -= pd.Timedelta(days=stride_days)
    if not train_cutoffs:
        raise ValueError(
            "Not enough history for a train/validation/test split with a "
            f"{horizon_days}-day horizon. Need more data or a shorter horizon.")
    return {"train": sorted(train_cutoffs), "val": val_cutoff, "test": test_cutoff,
            "latest": data_end}
