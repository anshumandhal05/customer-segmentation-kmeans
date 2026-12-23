# Customer Segmentation using K-Means

An end-to-end unsupervised-learning project that groups customers by age, annual income, and spending score, then converts the clusters into business-readable segment profiles.

## What this project demonstrates

- Data validation and column normalisation with Pandas
- Feature scaling before distance-based clustering
- K-Means clustering with scikit-learn
- Selecting the number of clusters using silhouette score
- Segment profiling for marketing and retention decisions
- A Streamlit dashboard for exploring uploaded customer data

## Dataset

Use the **Mall Customers** dataset from Kaggle and save it as:

```text
data/Mall_Customers.csv
```

The dataset is not committed to this repository. For a quick smoke test, the training script can generate clearly labelled synthetic demo data; synthetic results should not be reported as real project results.

## Run the analysis

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train --data data/Mall_Customers.csv
```

Outputs are written to `outputs/`:

- `segmented_customers.csv`
- `segment_profiles.csv`
- `metrics.json`
- `segments.png`

To force a specific number of segments:

```bash
python -m src.train --data data/Mall_Customers.csv --k 5
```

## Run the dashboard

```bash
streamlit run app.py
```

## How to interpret the segments

Do not name segments from cluster numbers alone. Compare each segment's average age, income, and spending score, then assign a business label such as premium buyers, budget-conscious customers, or high-income low-spenders. Recommendations should follow from those observed profiles.

## Results to record after running on real data

| Item | Value |
|---|---|
| Selected k | _fill after running_ |
| Silhouette score | _fill after running_ |
| Largest segment | _fill after running_ |
| Key business insight | _fill after running_ |

## Limitations and next steps

- Mall Customers is a small dataset, so segment stability should be checked with repeated runs and silhouette analysis.
- RFM segmentation requires transaction history, which this dataset does not contain.
- A production version should monitor segment drift and validate campaign response by segment.

## Reference

Project idea referenced from Siddhardhan's Machine Learning Projects playlist, item 13: Customer Segmentation using K-Means Clustering. This repository contains an independently structured implementation with automatic k selection, segment profiles, tests, and a dashboard.
