# Data

Raw data is **not** committed (see `.gitignore`).

## Real dataset: UCI Online Retail
1. Download from the UCI Machine Learning Repository: search "Online Retail" at https://archive.ics.uci.edu
2. Save the file in `data/raw/` as `Online Retail.xlsx` (or convert to `online_retail.csv`).
3. Columns used: `InvoiceNo, StockCode, Quantity, InvoiceDate, UnitPrice, CustomerID`
   (the newer "Online Retail II" naming `Invoice / Price / Customer ID` is also accepted).

The dataset covers about Dec 2010 – Dec 2011 for a UK online retailer, so amounts are in **GBP (£)**, not rupees.

## Synthetic sample (for testing only)
`python -m src.sample_data` writes `data/sample/sample_transactions.csv` with the same schema plus deliberately
dirty rows. It exists so the pipeline, notebooks, tests and dashboard run without a download.
Never report results from it as real findings.
