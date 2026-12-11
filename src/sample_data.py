"""Generate a SYNTHETIC transaction file with the same schema as UCI Online Retail.

Purpose: let anyone run and test the full pipeline without downloading data.
It also contains deliberately dirty rows (guest checkouts, cancellations, fees,
duplicates, bad prices) to exercise the cleaning step.
Results on this data say nothing about real-world accuracy.

Usage: python -m src.sample_data
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .config import SAMPLE_PATH


def generate(n_customers=3000, start="2010-12-01", end="2011-12-09", seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    span = (end - start).days

    n_products = 600
    codes = np.array([f"{rng.integers(10000, 99999)}{i%7}" for i in range(n_products)])
    prices = np.round(rng.lognormal(1.0, 0.7, n_products) + 0.3, 2)
    descs = np.array([f"PRODUCT {i}" for i in range(n_products)])

    rows, invoice_no = [], 536000
    for cid in range(12000, 12000 + n_customers):
        first = int(rng.beta(1.0, 2.5) * span)           # many customers join early
        rate = rng.gamma(1.3, 0.018)                      # orders per day
        lifetime = rng.exponential(220)                   # days until the customer churns
        t = first + rng.exponential(1 / max(rate, 1e-4))
        while t < min(first + lifetime, span):
            invoice_no += 1
            n_lines = int(np.clip(rng.geometric(0.15), 1, 40))
            idx = rng.integers(0, n_products, n_lines)
            qty = np.clip(rng.geometric(0.2, n_lines), 1, 60)
            ts = start + pd.Timedelta(days=float(t))
            for i, q in zip(idx, qty):
                rows.append((str(invoice_no), codes[i], descs[i], int(q), ts, prices[i], float(cid), "United Kingdom"))
            t += rng.exponential(1 / max(rate, 1e-4))
    df = pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Description", "Quantity",
                                     "InvoiceDate", "UnitPrice", "CustomerID", "Country"])

    # --- deliberately dirty rows ---
    n = len(df)
    df.loc[rng.random(n) < 0.20, "CustomerID"] = np.nan                       # guest checkouts
    cancel = df.sample(frac=0.02, random_state=1).copy()
    cancel["InvoiceNo"] = "C" + cancel["InvoiceNo"]; cancel["Quantity"] = -cancel["Quantity"]
    fees = df.sample(n=200, random_state=2).copy()
    fees["StockCode"] = rng.choice(["POST", "M", "BANK CHARGES"], 200); fees["UnitPrice"] = 15.0
    bad = df.sample(n=100, random_state=3).copy(); bad["UnitPrice"] = 0.0
    dups = df.sample(n=300, random_state=4).copy()
    df = pd.concat([df, cancel, fees, bad, dups], ignore_index=True)
    return df.sort_values("InvoiceDate").reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(SAMPLE_PATH))
    ap.add_argument("--customers", type=int, default=3000)
    a = ap.parse_args()
    d = generate(a.customers)
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False)
    print(f"Wrote {len(d):,} synthetic rows to {a.out}")
