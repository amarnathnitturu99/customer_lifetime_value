"""Streamlit dashboard for CLV predictions.

Run:  streamlit run app.py      (after `python -m src.train_model ...`)
"""
import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import FEATURES, MODEL_DIR
from src.predict import load_artifacts, predict_single, validate_inputs

st.set_page_config(page_title="Customer Lifetime Value", page_icon="📈", layout="wide")


@st.cache_data
def load_tables():
    return {
        "metrics": json.loads((MODEL_DIR / "metrics.json").read_text()),
        "meta": json.loads((MODEL_DIR / "metadata.json").read_text()),
        "test": pd.read_csv(MODEL_DIR / "test_predictions.csv"),
        "latest": pd.read_csv(MODEL_DIR / "latest_predictions.csv"),
        "importance": pd.read_csv(MODEL_DIR / "feature_importance.csv"),
    }


@st.cache_resource
def load_model():
    return load_artifacts()[0]


if not (MODEL_DIR / "best_model.joblib").exists():
    st.title("Customer Lifetime Value Prediction")
    st.error("No trained model found. Train one first:")
    st.code("python -m src.train_model --data data/raw/online_retail.csv\n"
            "# or, for a pipeline check on synthetic data:\n"
            "python -m src.train_model --sample")
    st.stop()

T, model = load_tables(), load_model()
meta = T["meta"]
h = meta["horizon_days"]

st.title("📈 Customer Lifetime Value Prediction")
st.caption(f"Predicts each customer's revenue over the next {h} days · "
           f"best model: **{meta['best_model']}** · trained {meta['trained_at'][:10]}")
if meta.get("synthetic_data"):
    st.warning("This model was trained on SYNTHETIC sample data. Numbers illustrate the "
               "workflow only and say nothing about real customers.")

tab_over, tab_cust, tab_eval, tab_feat, tab_try = st.tabs(
    ["Overview", "Customer predictions", "Predicted vs actual", "Model drivers", "Try a customer"])

# ---------------------------------------------------------------- Overview
with tab_over:
    latest = T["latest"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers scored", f"{len(latest):,}")
    c2.metric(f"Total predicted revenue ({h}d)", f"{latest['predicted_revenue'].sum():,.0f}")
    c3.metric("Avg predicted per customer", f"{latest['predicted_revenue'].mean():,.1f}")
    top = latest[latest["segment"].str.startswith("Platinum")]
    share = top["predicted_revenue"].sum() / max(latest["predicted_revenue"].sum(), 1e-9)
    c4.metric("Revenue share of top 10%", f"{share:.0%}")

    st.subheader("Model comparison on the held-out test period")
    rows = []
    for name, r in T["metrics"].items():
        rows.append({"Model": name, "MAE": r["test"]["MAE"], "RMSE": r["test"]["RMSE"],
                     "R²": r["test"]["R2"], "Top-10% revenue capture": r["top_decile_capture"]})
    st.dataframe(pd.DataFrame(rows).set_index("Model").style.format("{:.3f}"))
    st.caption(f"Train snapshots: {', '.join(meta['train_cutoffs'])} · validation cutoff "
               f"{meta['val_cutoff']} · test cutoff {meta['test_cutoff']} (all later than training).")

    seg = latest.groupby("segment", observed=True)["predicted_revenue"].agg(["count", "sum"]).reset_index()
    st.subheader("Customer segments (by predicted revenue)")
    st.bar_chart(seg.set_index("segment")["sum"])

# ------------------------------------------------------ Customer predictions
with tab_cust:
    df = T["latest"].copy()
    col1, col2 = st.columns([1, 2])
    segs = col1.multiselect("Segment", sorted(df["segment"].unique()), default=sorted(df["segment"].unique()))
    cid = col2.text_input("Search CustomerID (optional)")
    view = df[df["segment"].isin(segs)]
    if cid.strip():
        if cid.strip().isdigit():
            view = view[view["CustomerID"] == int(cid.strip())]
            if view.empty:
                st.info("No customer with that ID in the current selection.")
        else:
            st.error("CustomerID must be a whole number.")
    st.dataframe(view.round(2), height=420)
    st.download_button("Download predictions (CSV)", view.to_csv(index=False).encode(),
                       "clv_predictions.csv", "text/csv")

# --------------------------------------------------------- Predicted vs actual
with tab_eval:
    ev = T["test"]
    st.write(f"Test period starts **{meta['test_cutoff']}**: the model had no access to this period.")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(ev["predicted_revenue"], ev["actual_revenue"], s=8, alpha=0.4)
    lim = max(ev["predicted_revenue"].max(), ev["actual_revenue"].max())
    ax.plot([0, lim], [0, lim], "r--", lw=1, label="perfect prediction")
    ax.set_xlabel("Predicted revenue"); ax.set_ylabel("Actual revenue"); ax.legend()
    st.pyplot(fig)
    by_seg = ev.groupby("segment", observed=True)[["predicted_revenue", "actual_revenue"]].mean()
    st.subheader("Average predicted vs actual by segment")
    st.dataframe(by_seg.round(2))

# --------------------------------------------------------------- Model drivers
with tab_feat:
    imp = T["importance"]
    st.write("Permutation importance: how much validation MAE worsens when a feature is shuffled.")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=imp, y="feature", x="importance", ax=ax, color="#4C78A8")
    st.pyplot(fig)

# ------------------------------------------------------------ Try a customer
with tab_try:
    st.write("Enter a customer's history up to today to get a prediction. Invalid combinations are rejected.")
    med = T["latest"][FEATURES].median()
    a, b = st.columns(2)
    v = {
        "recency": a.number_input("Days since last purchase", 0.0, value=float(med["recency"])),
        "tenure": a.number_input("Days since first purchase", 0.0, value=float(max(med["tenure"], med["recency"]))),
        "frequency": a.number_input("Number of orders", 0.0, value=float(max(med["frequency"], 1))),
        "monetary": a.number_input("Total spend", 0.0, value=float(med["monetary"])),
        "avg_days_between_orders": b.number_input("Avg days between orders", 0.0, value=float(med["avg_days_between_orders"])),
        "orders_last_90d": b.number_input("Orders in last 90 days", 0.0, value=float(med["orders_last_90d"])),
        "revenue_last_90d": b.number_input("Spend in last 90 days", 0.0, value=float(med["revenue_last_90d"])),
        "n_unique_products": b.number_input("Distinct products bought", 0.0, value=float(med["n_unique_products"])),
    }
    if st.button("Predict"):
        problems = validate_inputs(v)
        if problems:
            for p in problems:
                st.error(p)
        else:
            st.success(f"Predicted revenue over the next {h} days: **{predict_single(model, v):,.2f}**")
