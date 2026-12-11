import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import build_features, build_snapshot, build_target, make_cutoffs
from src.predict import assign_segments, validate_inputs
from src.preprocessing import clean_transactions
from src.sample_data import generate


@pytest.fixture(scope="module")
def clean():
    df, report = clean_transactions(generate(n_customers=400))
    return df, report


def test_cleaning_removes_bad_rows(clean):
    df, report = clean
    assert df["CustomerID"].notna().all()
    assert (df["Quantity"] > 0).all() and (df["UnitPrice"] > 0).all()
    assert not df["InvoiceNo"].str.startswith("C").any()
    assert not df["StockCode"].isin({"POST", "M", "BANK CHARGES"}).any()
    assert report["rows_raw"] - report["rows_clean"] == sum(
        v for k, v in report.items() if k.startswith("dropped_"))


def test_features_ignore_the_future(clean):
    """Removing every row at/after the cutoff must not change the features."""
    df, _ = clean
    cutoff = df["InvoiceDate"].min() + pd.Timedelta(days=200)
    full = build_features(df, cutoff)
    past_only = build_features(df[df["InvoiceDate"] < cutoff], cutoff)
    pd.testing.assert_frame_equal(full.sort_index(), past_only.sort_index())


def test_target_window_is_after_cutoff(clean):
    df, _ = clean
    cutoff = df["InvoiceDate"].min() + pd.Timedelta(days=200)
    y = build_target(df, cutoff, 90)
    w = df[(df["InvoiceDate"] >= cutoff) & (df["InvoiceDate"] < cutoff + pd.Timedelta(days=90))]
    assert np.isclose(y.sum(), w["Revenue"].sum())


def test_cutoffs_are_time_ordered(clean):
    df, _ = clean
    c = make_cutoffs(df, 90)
    h = pd.Timedelta(days=90)
    assert max(c["train"]) + h <= c["val"]          # train targets end before validation starts
    assert c["val"] + h <= c["test"]                # validation targets end before test starts
    assert c["test"] + h <= c["latest"]


def test_snapshot_target_zero_for_inactive(clean):
    df, _ = clean
    snap = build_snapshot(df, make_cutoffs(df, 90)["test"], 90)
    assert (snap["future_revenue"] >= 0).all()
    assert (snap["future_revenue"] == 0).any()


def test_input_validation():
    ok = dict(recency=10, tenure=100, frequency=5, monetary=500, avg_days_between_orders=20,
              orders_last_90d=2, revenue_last_90d=200, n_unique_products=12)
    assert validate_inputs(ok) == []
    assert validate_inputs({**ok, "recency": 500})                 # recency > tenure
    assert validate_inputs({**ok, "frequency": 0})
    assert validate_inputs({**ok, "monetary": -5})
    assert validate_inputs({**ok, "orders_last_90d": 9})
    assert validate_inputs({**ok, "tenure": float("nan")})


def test_segments_cover_everyone():
    s = assign_segments(pd.Series(np.arange(100.0)))
    assert s.notna().all() and s.str.startswith("Platinum").sum() == 10
