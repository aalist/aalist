# Predictive Patient Risk & Readmission Modeling

Compare classifiers on simulated tabular outcomes using training-only cross-validation and an untouched test split.

```mermaid
flowchart LR
 A[3000 synthetic records] --> B[Stratified split]
 B --> C[2250 train rows]
 C --> D[5-fold parameter search]
 D --> E[Selected model]
 B --> F[750 held-out rows]
 F --> G[ROC-AUC, AP, Brier]
 E --> G
```

```bash
python -m projects.patient_risk.benchmark
# Optional: pip install xgboost
python -m projects.patient_risk.benchmark --xgboost
```

The deterministic run selected logistic regression on training CV. Held-out ROC-AUC was 0.728 for logistic regression and 0.724 for Random Forest. See [benchmark results](../results/patient_risk.json). Optional XGBoost requires an additional dependency and was not executed here.

The features are age, prior visits and length of stay; outcomes are simulated, not clinical records. This is not a clinically validated prediction model and must not be used for medical decisions.
