"""Train, persist and serve a synthetic demonstration model; optional MLflow tracking."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from projects.patient_risk.app import train, FEATURES

ARTIFACT = Path("artifacts/readmission.joblib")
app = FastAPI(title="Synthetic ML Model API")

class Features(BaseModel):
    age: int = Field(ge=18, le=120)
    prior_visits: int = Field(ge=0, le=100)
    length_of_stay: int = Field(ge=1, le=365)

def train_and_save(path=ARTIFACT, track=False):
    model, metrics = train()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    path.with_suffix(".json").write_text(json.dumps(metrics,indent=2))
    if track:
        import mlflow
        mlflow.set_experiment("synthetic-readmission")
        with mlflow.start_run():
            mlflow.log_params({"model":"logistic","seed":42})
            mlflow.log_metrics(metrics["logistic"])
            mlflow.log_artifact(str(path))
    return metrics

def predict(features, path=ARTIFACT):
    # Never load untrusted joblib files: deserialization can execute code.
    model = joblib.load(path)
    frame = pd.DataFrame([[features.age,features.prior_visits,features.length_of_stay]],columns=FEATURES)
    return {"synthetic_probability":float(model.predict_proba(frame)[0,1]),
            "disclaimer":"Educational synthetic model; not for clinical decisions."}

@app.get("/health")
def health():
    return {"status":"ready" if ARTIFACT.exists() else "model_not_trained"}

@app.post("/predict")
def serve(features: Features):
    if not ARTIFACT.exists():
        raise HTTPException(503, "Train the model before serving")
    return predict(features)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow",action="store_true")
    args = parser.parse_args()
    print(json.dumps(train_and_save(track=args.mlflow),indent=2))
