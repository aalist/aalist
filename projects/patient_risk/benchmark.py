"""Train and validate models on simulated labels; no real clinical validity."""
import argparse
import json
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from projects.patient_risk.app import generate_data, FEATURES

def benchmark(use_xgboost=False, output="projects/results/patient_risk.json"):
    data=generate_data(n=3000)
    xtr, xte, ytr, yte=train_test_split(data[FEATURES],data.readmitted,test_size=.25,stratify=data.readmitted,random_state=42)
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    candidates={
      "logistic":(make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),{"logisticregression__C":[.1,1,10]}),
      "random_forest":(RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1),{"max_depth":[3,6],"min_samples_leaf":[5,15]})}
    if use_xgboost:
        from xgboost import XGBClassifier
        candidates["xgboost"]=(XGBClassifier(n_estimators=100,random_state=42,n_jobs=1,eval_metric="logloss"),{"max_depth":[2,4],"learning_rate":[.05,.15]})
    results={}
    for name,(model,grid) in candidates.items():
        search=GridSearchCV(model,grid,cv=cv,scoring="roc_auc",n_jobs=1)
        search.fit(xtr,ytr)
        prob=search.predict_proba(xte)[:,1]
        results[name]={"cv_roc_auc":float(search.best_score_),"parameters":search.best_params_,
            "test_roc_auc":float(roc_auc_score(yte,prob)),"test_average_precision":float(average_precision_score(yte,prob)),
            "test_brier":float(brier_score_loss(yte,prob))}
    result={"data":"synthetic","train_rows":len(xtr),"test_rows":len(xte),"test_positive_rate":float(yte.mean()),
        "selected_by_training_cv":max(results,key=lambda n:results[n]["cv_roc_auc"]),"models":results}
    p=Path(output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2)+"\n")
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--xgboost",action="store_true")
    print(json.dumps(benchmark(parser.parse_args().xgboost),indent=2))
