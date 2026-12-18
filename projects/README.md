# AI Engineering Portfolio

Six core runnable educational projects plus a Python/SQL foundation demo using synthetic data. These are independent portfolio demonstrations, not employer projects or clinical tools.

## Setup (Python 3.10+)

From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r projects/requirements.txt
python -m pytest projects/tests -q
python -m unittest discover -s projects/tests -p test_upgrades.py -v
```

| Project | Run from repository root | Demonstrates |
|---|---|---|
| [Python & SQL](python_sql/) | `python -m projects.python_sql.app` | SQLite, parameterized joins, aggregation, FastAPI |
| [Patient Risk](patient_risk/) | `python -m projects.patient_risk.benchmark` | Synthetic feature generation, logistic regression, Random Forest, held-out ROC-AUC, AP, Brier score |
| [Clinical NLP](clinical_nlp/) | `python -m projects.clinical_nlp.sentiment` | TF-IDF, classification, theme counts, held-out report |
| [Healthcare RAG](healthcare_rag/) | `python -m projects.healthcare_rag.app` | Sparse-vector retrieval, citations, abstention, optional generation |
| [SQL Analytics Assistant](ai_sql_agent/) | `python -m projects.ai_sql_agent.app` | Read-only query routing and REST API |
| [Data Pipeline](data_pipeline/) | `python -m projects.data_pipeline.batch` | ETL validation, deduplication, aggregation, optional PySpark |
| [MLOps](mlops/) | `python -m projects.mlops.app` | Train, serialize, serve, validate, optional MLflow |

## APIs

```sh
uvicorn projects.python_sql.app:app --port 8000
# Visit http://localhost:8000/docs
# In a separate terminal:
python -m projects.mlops.app
uvicorn projects.mlops.monitor:app --port 8001
# Visit http://localhost:8001/docs
curl -X POST http://localhost:8001/predict -H 'Content-Type: application/json' -d '{"age":55,"prior_visits":2,"length_of_stay":4}'
```

## Optional integrations

- RAG: set OPENAI_API_KEY privately and optionally RAG_MODEL, then call answer(question, generate=True). This makes an external, potentially billable request. Default mode is offline extractive retrieval; it does not use an LLM.
- PySpark: install a compatible PySpark and Java runtime, then run `python -m projects.data_pipeline.app --spark`.
- MLflow: install MLflow and run `python -m projects.mlops.app --mlflow`.
- Docker: `docker build -f projects/Dockerfile -t portfolio-mlops .` then `docker run --rm -p 8001:8001 portfolio-mlops`.

## Architecture

```mermaid
flowchart LR
 A[Synthetic data] --> B[Validation and feature engineering]
 B --> C[Model training]
 C --> D[Held-out evaluation]
 C --> E[Model artifact]
 E --> F[FastAPI inference]
 G[Fictional documents] --> H[TF-IDF vector retrieval]
 H --> I[Evidence and optional LLM]
```

## Limitations

These small datasets and simulated outcomes cannot demonstrate real-world clinical accuracy, fairness, scalability, or production reliability. The NLP test set is tiny and artificial. The RAG baseline uses sparse TF-IDF vectors, not neural embeddings or a persistent vector database; optional LLM responses are not automatically verified. The ETL Spark variant is a local demonstration, not a deployed Databricks pipeline. MLOps is a local serving example, not a managed cloud deployment. Never use actual patient data, secrets or confidential code.

## Reproduced evidence

See [evaluation outputs](results/README.md) and [upgrade tests](tests/test_upgrades.py). The optional frozen BERT, XGBoost, Spark, MLflow and LLM paths are documented in individual READMEs; they were not executed locally. The base suite (six tests), upgrade suite (six tests) and MLOps API integration passed locally.
