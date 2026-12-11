"""Central configuration: paths, prediction window and feature list."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SAMPLE_PATH = ROOT / "data" / "sample" / "sample_transactions.csv"
MODEL_DIR = ROOT / "models"

# Accepted file names for the real UCI Online Retail dataset (first match wins)
RAW_CANDIDATES = [
    RAW_DIR / "online_retail.csv",
    RAW_DIR / "Online Retail.xlsx",
    RAW_DIR / "online_retail.xlsx",
    RAW_DIR / "online_retail_II.csv",
]

HORIZON_DAYS = 90        # prediction window (about 3 months)
SNAPSHOT_STRIDE_DAYS = 30  # spacing between training snapshots
MIN_HISTORY_DAYS = 60    # a training snapshot needs at least this much history
RANDOM_STATE = 42

# Customer-level features (all computed ONLY from data before the cutoff date)
FEATURES = [
    "recency",                 # days since last purchase
    "frequency",               # distinct orders
    "monetary",                # total spend
    "avg_order_value",         # monetary / frequency
    "tenure",                  # days since first purchase
    "avg_days_between_orders", # purchase cadence
    "orders_last_90d",         # recent activity
    "revenue_last_90d",
    "n_unique_products",
]
TARGET = "future_revenue"


def find_dataset():
    """Return the first real dataset found in data/raw, or None."""
    for p in RAW_CANDIDATES:
        if p.exists():
            return p
    return None
