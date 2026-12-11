# Customer Lifetime Value (CLV) Prediction

End-to-end machine learning project that predicts how much revenue each customer will generate in the **next 90 days**
from their past purchasing behaviour, with a Streamlit dashboard to explore the results.

**Stack:** Python · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib/Seaborn · Streamlit

## Problem
Given transaction history up to a cutoff date, predict each customer's revenue in `[cutoff, cutoff + 90 days)`.
This estimates **revenue, not profit** (no margins, acquisition cost or discounting).

## Method
| Step | Where |
|---|---|
| Load + clean transactions, every removal counted | `src/preprocessing.py` |
| RFM-style features (recency, frequency, monetary, AOV, tenure, cadence, last-90-day activity, product variety) | `src/feature_engineering.py` |
| Time-based target + train/validation/test split | `src/feature_engineering.py::make_cutoffs` |
| Baselines, Linear Regression, Random Forest, XGBoost; MAE / RMSE / R² | `src/train_model.py` |
| Scoring + segments + input validation | `src/predict.py` |
| Dashboard | `app.py` |

### Avoiding data leakage
- Features for a cutoff use **only** rows dated before it; the target uses only the 90 days after it (unit-tested).
- Splits are chronological: training snapshots → validation → test (the most recent 90 days). Training target windows
  end before validation begins; validation ends before test begins. No random row splitting.
- The model is chosen on the **validation** period only; the **test** period is reported, never tuned on.
- Note: XGBoost uses the validation set for early stopping, so its validation score is slightly optimistic. Use the test score.
- Models must beat two baselines: the training-mean and a historical run-rate (past spend per day × 90).
- Extra business metric: *top-10% capture* = share of actual revenue earned by customers the model ranked in its top 10%.

## Quick start
```bash
git clone <your-repo-url> && cd customer-lifetime-value
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Get the data (see data/README.md), or try the pipeline on synthetic data:
python -m src.train_model --data "data/raw/Online Retail.xlsx"
#   python -m src.train_model --sample

# 2. Launch the dashboard
streamlit run app.py

# 3. Optional: re-score all customers, run tests
python -m src.predict --data "data/raw/Online Retail.xlsx"
python -m pytest
```
Training writes `models/` (model, `metrics.json`, `metadata.json`, test and latest predictions, feature importance).

## Dashboard
Overview and segments · searchable customer predictions (CSV download) · predicted vs actual on the held-out period ·
feature importance · a "try a customer" form that rejects invalid input (e.g. recency greater than tenure, negative values).

## Project structure
```
customer-lifetime-value/
├── data/README.md          how to obtain the dataset (raw data is git-ignored)
├── notebooks/              01 cleaning · 02 EDA/features · 03 model training
├── src/                    config, preprocessing, feature_engineering, train_model, predict, sample_data
├── tests/                  cleaning, leakage, split-order and validation tests
├── models/                 generated locally (git-ignored)
├── app.py                  Streamlit dashboard
└── requirements.txt
```

## Results
*Run the project on the real dataset and paste your own numbers here (copy the table printed by `train_model`).*

| Model | Test MAE | Test RMSE | Test R² | Top-10% capture |
|---|---|---|---|---|
| _fill in after running_ | | | | |

## Limitations
- Revenue is **gross of returns** (cancellation invoices are excluded, not netted).
- Customer spend is heavily skewed; RMSE and R² are dominated by a few large customers, so compare MAE and top-10% capture too.
- One year of data gives few training snapshots and no full seasonal cycle (Q4 holiday effects are not learned from prior years).
- Predicts revenue for customers seen before the cutoff only; brand-new customers are not scored.
- No hyperparameter search yet; models use sensible fixed settings.

## Ideas for extension
Probabilistic models (BG/NBD + Gamma-Gamma) as another baseline, net-of-returns revenue, gross-margin weighting, SHAP explanations, hyperparameter tuning with time-series CV.

## Data
UCI Online Retail dataset (UK online retailer, 2010–2011). Check the dataset page for its license and citation requirements.
