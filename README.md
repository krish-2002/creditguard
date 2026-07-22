# CreditGuard — Credit Risk Scoring Model

A credit default prediction model built on the "Give Me Some Credit" dataset (150K borrowers), focused on realistic data cleaning, engineered risk features, and explainability — not just model accuracy.

## What it does

Predicts the probability that a borrower will experience serious delinquency (90+ days past due) within 2 years, using their credit history, income, and utilization data. Outputs both a risk probability and SHAP-based explanations for individual predictions.

## Dataset

[Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) — 150,000 borrowers, 10 features, binary target (`SeriousDlqin2yrs`). Class imbalance: 6.68% default rate.

## Data Cleaning

Investigated anomalies rather than blindly imputing:
- **DebtRatio outliers** — traced extreme values (max 329,664) to a division-by-near-zero/missing-income bug affecting ~19% of rows; winsorized at the 99th percentile computed from the reliable subset only (final cap: ~2.99)
- **Utilization outliers** — winsorized at the 99th percentile (cap: ~1.09)
- **Delinquency sentinel codes** — found 269 rows with placeholder values (96/98) in the late-payment columns; these rows had a 54.6% default rate vs 6.68% baseline, so they were capped to realistic values and preserved via a binary flag rather than dropped
- **Missing/near-zero income** — flagged (`Income_unreliable`) and median-imputed, rather than silently filling and losing the missingness signal

## Feature Engineering

- `Total_past_due` — sum of all late-payment counts across severity buckets (30-59, 60-89, 90+ days)
- `Income_unreliable` — binary flag for missing or near-zero reported income
- `Delinquency_code_flag` — binary flag marking rows with the original sentinel-code anomaly

## Models & Results

| Model | AUROC | KS Statistic |
|---|---|---|
| Logistic Regression | 0.861 | — |
| XGBoost | 0.866 | 57.6 |
| LightGBM | 0.867 | — |

KS statistic of 57.6 (computed on XGBoost) indicates strong separation between defaulters and non-defaulters — well above the ~50 threshold considered strong in credit risk practice.

## Explainability

Used SHAP (TreeExplainer) on the XGBoost model to identify feature-level drivers of individual predictions. Top predictors: `Total_past_due`, `RevolvingUtilizationOfUnsecuredLines`, and `age` — consistent with univariate EDA findings.

## Tech Stack

Python, Pandas, Scikit-learn, XGBoost, LightGBM, SHAP, Matplotlib, Seaborn

## Project Structure

```
├── notebook.ipynb          # Full pipeline: EDA, cleaning, feature engineering, modeling
├── models/                 # Saved model artifacts (.pkl)
└── README.md
```
