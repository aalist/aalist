# Reproducible evaluation outputs

These files were produced by running the portfolio code on synthetic or fictional data. They are not employer results or evidence of clinical performance.

| Experiment | Result |
|---|---|
| Clinical NLP | Topic and sentiment each 8/9 correct; tiny handcrafted test |
| Patient risk | Logistic regression held-out ROC-AUC 0.728; Random Forest 0.724 |
| Healthcare retrieval | 8/8 relevant answers in top 2; 2/2 out-of-scope abstentions |
| ETL | 6 input, 2 rejects, 1 duplicate, 3 latest records |
| SQL assistant | 5 orders; regional West revenue 250.00 |

Run commands in each linked project README to reproduce these outputs. Python packages at validation: scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5. The optional cloud, transformer, XGBoost, Spark and MLflow integrations were not exercised.
