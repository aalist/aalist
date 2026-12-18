# End-to-End MLOps Demonstration

Train an educational model, serialize an artifact, serve predictions via FastAPI, validate request fields, and collect aggregate latency and error metrics. No prediction inputs are logged.

```mermaid
flowchart LR
 A[Synthetic data] --> B[Train and evaluate]
 B --> C[Trusted joblib artifact]
 C --> D[FastAPI prediction service]
 D --> E[Health and operational metrics]
 B --> F[Optional MLflow tracking]
```

```bash
python -m projects.mlops.app
uvicorn projects.mlops.monitor:app --port 8001
```
Open http://localhost:8001/docs. POST to /predict with `{"age":55,"prior_visits":2,"length_of_stay":4}`; GET /metrics for aggregate request counts, failures and mean latency. GET /health confirms the artifact exists.

Optional: install MLflow and run training with `--mlflow`, or build `docker build -f projects/Dockerfile -t portfolio-mlops .` then `docker run --rm -p 8001:8001 portfolio-mlops`. Docker, MLflow and cloud deployment have not been tested in this environment. Never load untrusted joblib artifacts; never use this model in medical settings.
