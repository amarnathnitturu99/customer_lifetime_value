"""Train, compare and evaluate CLV models with a time-aware split.

Usage:
    python -m src.train_model --data data/raw/online_retail.csv
    python -m src.train_model --sample        # synthetic data, pipeline check only
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import (FEATURES, HORIZON_DAYS, MODEL_DIR, RANDOM_STATE, SAMPLE_PATH, TARGET,
                     find_dataset)
from .feature_engineering import build_snapshot, make_cutoffs
from .predict import assign_segments, predict_revenue
from .preprocessing import clean_transactions, load_raw


def get_models():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(
            n_estimators=1000, learning_rate=0.03, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, early_stopping_rounds=50,
            random_state=RANDOM_STATE, n_jobs=-1),
    }


def metrics(y_true, y_pred) -> dict:
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred))}


def top_decile_capture(y_true, y_pred) -> float:
    """Share of actual revenue earned by the customers predicted to be the top 10%."""
    k = max(1, int(len(y_pred) * 0.10))
    top = np.argsort(-np.asarray(y_pred))[:k]
    total = float(np.sum(y_true))
    return float(np.sum(np.asarray(y_true)[top]) / total) if total > 0 else float("nan")


def run_baselines(train, split, horizon):
    """Simple baselines every model must beat."""
    mean_const = train[TARGET].mean()
    out = {"Baseline: train mean": lambda d: np.full(len(d), mean_const),
           # historical run-rate: past revenue per day, scaled to the horizon
           "Baseline: historical run-rate": lambda d: (
               d["monetary"] / np.maximum(d["tenure"], horizon) * horizon).to_numpy()}
    return {name: fn(split) for name, fn in out.items()}


def main(args):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = SAMPLE_PATH if args.sample else (args.data or find_dataset())
    if args.sample and not SAMPLE_PATH.exists():
        from .sample_data import generate
        SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(SAMPLE_PATH, index=False)
    if path is None:
        raise SystemExit("No dataset found. Put the UCI Online Retail file in data/raw/ "
                         "(see data/README.md) or run with --sample.")
    print(f"Loading {path} ...")
    df, clean_report = clean_transactions(load_raw(path))
    print("Cleaning report:", json.dumps(clean_report, indent=2))

    h = args.horizon_days
    cuts = make_cutoffs(df, h)
    train = pd.concat([build_snapshot(df, c, h) for c in cuts["train"]])
    val = build_snapshot(df, cuts["val"], h)
    test = build_snapshot(df, cuts["test"], h)
    print(f"Rows  train={len(train):,} (snapshots={len(cuts['train'])})  "
          f"val={len(val):,}  test={len(test):,}")

    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_va, y_va = val[FEATURES], val[TARGET]
    X_te, y_te = test[FEATURES], test[TARGET]

    results, fitted = {}, {}
    for name, pred in run_baselines(train, test, h).items():
        results[name] = {"test": metrics(y_te, pred), "top_decile_capture": top_decile_capture(y_te, pred)}
    for name, pred in run_baselines(train, val, h).items():
        results[name]["val"] = metrics(y_va, pred)

    for name, model in get_models().items():
        print(f"Training {name} ...")
        if name == "XGBoost":
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            model.fit(X_tr, y_tr)
        fitted[name] = model
        results[name] = {
            "val": metrics(y_va, predict_revenue(model, val)),
            "test": metrics(y_te, predict_revenue(model, test)),
            "top_decile_capture": top_decile_capture(y_te, predict_revenue(model, test)),
        }

    # Model selection uses the VALIDATION set only; the test set is reported, never tuned on.
    best_name = min(fitted, key=lambda n: results[n]["val"]["RMSE"])
    best = fitted[best_name]
    print(f"Best model by validation RMSE: {best_name}")

    # Model-agnostic importance: increase in validation MAE when a feature is shuffled
    pi = permutation_importance(best, X_va, y_va, scoring="neg_mean_absolute_error",
                                n_repeats=10, random_state=RANDOM_STATE)
    imp = (pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean})
             .sort_values("importance", ascending=False))

    # Artifacts
    test_pred = test[FEATURES].copy()
    test_pred["actual_revenue"] = y_te
    test_pred["predicted_revenue"] = predict_revenue(best, test)
    test_pred["segment"] = assign_segments(test_pred["predicted_revenue"])
    test_pred.reset_index().to_csv(MODEL_DIR / "test_predictions.csv", index=False)

    latest = build_snapshot(df, cuts["latest"], h, with_target=False)
    lp = latest[FEATURES].copy()
    lp["predicted_revenue"] = predict_revenue(best, latest)
    lp["segment"] = assign_segments(lp["predicted_revenue"])
    lp.sort_values("predicted_revenue", ascending=False).reset_index().to_csv(
        MODEL_DIR / "latest_predictions.csv", index=False)

    imp.to_csv(MODEL_DIR / "feature_importance.csv", index=False)
    joblib.dump(best, MODEL_DIR / "best_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    meta = {
        "best_model": best_name, "features": FEATURES, "horizon_days": h,
        "data_source": str(path), "synthetic_data": bool(args.sample),
        "train_cutoffs": [str(c.date()) for c in cuts["train"]],
        "val_cutoff": str(cuts["val"].date()), "test_cutoff": str(cuts["test"].date()),
        "latest_cutoff": str(cuts["latest"].date()),
        "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
        "cleaning_report": clean_report,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))

    table = pd.DataFrame({k: {"Test MAE": v["test"]["MAE"], "Test RMSE": v["test"]["RMSE"],
                              "Test R2": v["test"]["R2"], "Top-10% capture": v["top_decile_capture"]}
                          for k, v in results.items()}).T.round(3)
    print("\n=== Held-out TEST period results ===\n", table.to_string())
    print(f"\nArtifacts saved in {MODEL_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", help="Path to transaction CSV/XLSX")
    ap.add_argument("--sample", action="store_true", help="Use synthetic sample data")
    ap.add_argument("--horizon-days", type=int, default=HORIZON_DAYS)
    main(ap.parse_args())
