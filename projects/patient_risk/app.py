"""Educational readmission-risk classification. Synthetic data only; not clinical advice."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "prior_visits", "length_of_stay"]

def generate_data(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"age": rng.integers(18, 90, n),
                      "prior_visits": rng.poisson(2, n),
                      "length_of_stay": rng.integers(1, 15, n)})
    logit = -4 + .035*x.age + .40*x.prior_visits + .09*x.length_of_stay
    p = 1/(1+np.exp(-logit))
    x["readmitted"] = rng.binomial(1, p)
    return x

def train(seed=42):
    data = generate_data(seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data.readmitted, test_size=.25, random_state=seed,
        stratify=data.readmitted)
    candidates = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                  "random_forest": RandomForestClassifier(n_estimators=100, max_depth=5,
                                                        min_samples_leaf=10, random_state=seed)}
    # Both prespecified models are evaluated on a held-out split; no tuning on test set.
    metrics = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        p = model.predict_proba(X_test)[:,1]
        metrics[name] = {"roc_auc": float(roc_auc_score(y_test,p)),
                         "average_precision": float(average_precision_score(y_test,p)),
                         "brier_score": float(brier_score_loss(y_test,p))}
    # Preselect logistic regression for the demo API, independent of test scores.
    return candidates["logistic"], metrics

if __name__ == "__main__":
    print(json.dumps(train()[1], indent=2))
