"""Load and clean raw retail transactions.

Every cleaning decision is counted and returned in a report so nothing is
removed silently.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMN_ALIASES = {
    "Invoice": "InvoiceNo",
    "Price": "UnitPrice",
    "Customer ID": "CustomerID",
}
REQUIRED = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"]

# StockCodes that are fees/adjustments rather than products sold to the customer
NON_PRODUCT_CODES = {
    "POST", "D", "DOT", "M", "BANK CHARGES", "CRUK", "S", "AMAZONFEE", "B", "ADJUST", "ADJUST2",
}


def load_raw(path) -> pd.DataFrame:
    """Read a CSV or Excel transaction file and normalise column names."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. See data/README.md.")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="ISO-8859-1")
    df = df.rename(columns=COLUMN_ALIASES)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")
    return df


def clean_transactions(df: pd.DataFrame):
    """Clean transactions. Returns (clean_df, report).

    Decisions (each is counted in `report`):
      1. Unparseable dates are dropped (cannot be placed in time).
      2. Exact duplicate rows are dropped.
      3. Cancellation invoices (InvoiceNo starting with 'C') are removed from the
         revenue base. Revenue is therefore GROSS of returns; see README limitations.
      4. Rows without CustomerID are dropped (cannot be attributed to a customer).
      5. Non-positive quantity or unit price are dropped (adjustments / errors).
      6. Non-product stock codes (postage, fees, manual adjustments) are dropped.
    """
    report = {"rows_raw": int(len(df))}
    df = df.copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    n = len(df); df = df.dropna(subset=["InvoiceDate"])
    report["dropped_invalid_date"] = n - len(df)

    n = len(df); df = df.drop_duplicates()
    report["dropped_duplicates"] = n - len(df)

    n = len(df); is_cancel = df["InvoiceNo"].str.upper().str.startswith("C")
    df = df[~is_cancel]
    report["dropped_cancellations"] = n - len(df)

    n = len(df); df = df.dropna(subset=["CustomerID"])
    report["dropped_missing_customer"] = n - len(df)

    n = len(df)
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    report["dropped_invalid_qty_or_price"] = n - len(df)

    n = len(df); df = df[~df["StockCode"].isin(NON_PRODUCT_CODES)]
    report["dropped_non_product_codes"] = n - len(df)

    df["CustomerID"] = df["CustomerID"].astype(float).astype(int)
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    report["rows_clean"] = int(len(df))
    report["customers"] = int(df["CustomerID"].nunique())
    report["date_min"] = str(df["InvoiceDate"].min())
    report["date_max"] = str(df["InvoiceDate"].max())
    return df, report
