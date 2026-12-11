"""Prediction helpers, segmentation, input validation and a CLI for fresh predictions.

Usage:
    python -m src.predict --data data/raw/online_retail.csv
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from .config import FEATURES, HORIZON_DAYS, MODEL_DIR
from .feature_engineering import build_snapshot, make_cutoffs
from .preprocessing import clean_transactions, load_raw


def load_artifacts(model_dir=MODEL_DIR):
    model = joblib.load(model_dir / "best_model.joblib")
    meta = json.loads((model_dir / "metadata.json").read_text())
    return model, meta


def predict_revenue(model, X: pd.DataFrame) -> np.ndarray:
    """Predict future revenue; revenue cannot be negative so predictions are clipped at 0."""
    return np.clip(model.predict(X[FEATURES]), 0, None)


def assign_segments(pred: pd.Series) -> pd.Series:
    """Value tiers by predicted-revenue rank (top 10% / next 20% / next 30% / rest)."""
    rank = pred.rank(pct=True, method="first")
    return pd.cut(rank, bins=[0, 0.5, 0.8, 0.9, 1.0],
                  labels=["Bronze (bottom 50%)", "Silver (50-80%)", "Gold (80-90%)", "Platinum (top 10%)"],
                  include_lowest=True)


def validate_inputs(v: dict) -> list[str]:
    """Return a list of problems with a manually entered customer profile (empty = valid)."""
    errs = []
    for k in FEATURES:
        if k == "avg_order_value":
            continue  # derived from monetary / frequency
        x = v.get(k)
        if x is None or not np.isfinite(x):
            errs.append(f"{k} is missing or not a number")
        elif x < 0:
            errs.append(f"{k} cannot be negative")
    if errs:
        return errs
    if v["frequency"] < 1:
        errs.append("frequency must be at least 1 order")
    if v["recency"] > v["tenure"]:
        errs.append("recency cannot exceed tenure (last purchase cannot be before first purchase)")
    if v["orders_last_90d"] > v["frequency"]:
        errs.append("orders_last_90d cannot exceed total frequency")
    if v["revenue_last_90d"] > v["monetary"] + 1e-6:
        errs.append("revenue_last_90d cannot exceed total monetary value")
    if v["monetary"] <= 0:
        errs.append("monetary must be greater than 0")
    return errs


def predict_single(model, v: dict) -> float:
    row = dict(v)
    row["avg_order_value"] = v["monetary"] / v["frequency"]
    return float(predict_revenue(model, pd.DataFrame([row]))[0])


def predict_latest(data_path, model_dir=MODEL_DIR) -> pd.DataFrame:
    """Score every customer using all data up to the end of the dataset."""
    model, meta = load_artifacts(model_dir)
    df, _ = clean_transactions(load_raw(data_path))
    latest = make_cutoffs(df, meta.get("horizon_days", HORIZON_DAYS))["latest"]
    snap = build_snapshot(df, latest, with_target=False)
    out = snap[FEATURES].copy()
    out["predicted_revenue"] = predict_revenue(model, snap)
    out["segment"] = assign_segments(out["predicted_revenue"])
    return out.sort_values("predicted_revenue", ascending=False).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(MODEL_DIR / "latest_predictions.csv"))
    a = ap.parse_args()
    res = predict_latest(a.data)
    res.to_csv(a.out, index=False)
    print(f"Saved {len(res):,} customer predictions to {a.out}")
