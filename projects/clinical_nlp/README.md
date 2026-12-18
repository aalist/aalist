# Clinical Text Intelligence & Patient Sentiment Analytics

**Goal:** Classify fictional patient feedback into service topics and positive/negative sentiment; export auditable analytics for a dashboard.

```mermaid
flowchart LR
 A[Synthetic feedback] --> B[TF-IDF features]
 B --> C[Topic and sentiment classifiers]
 C --> D[Held-out evaluation]
 C --> E[SQLite aggregation]
 E --> F[CSV for Power BI]
```

## Run locally

From the repository root, install `projects/requirements.txt`, then:

```bash
python -m projects.clinical_nlp.sentiment
```

The separate training (18 examples) and test (9 examples) sets are handcrafted. The tested run produced 8/9 correct topic labels and 8/9 correct sentiment labels. See [metrics](../results/clinical_nlp/metrics.json), [predictions](../results/clinical_nlp/predictions.csv), and [dashboard data](../results/clinical_nlp/dashboard.csv).

### Create the dashboard in Power BI

Import `dashboard.csv` via Get Data > Text/CSV. Use a stacked column chart with predicted topic as axis, predicted sentiment as legend, and sum of feedback count as values. Import predictions.csv for a drill-through table. A PBIX file has not been created.

### Optional BERT comparison

Install `torch` and `transformers` and supply a local, compatible BERT model folder:
```bash
python -m projects.clinical_nlp.bert_features --model-dir /path/to/local/bert
```
This uses frozen BERT features with mean pooling and logistic regression. Not executed in the offline validation environment. This project does not establish real clinical or patient sentiment performance.
