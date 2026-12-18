# Healthcare Operations Data Engineering Pipeline

A repeatable bronze/silver/gold ETL demonstration on fictional operational tracking records. Reject invalid IDs, dates, statuses and units; deduplicate to the latest event; aggregate by status.

```mermaid
flowchart LR
 A[Raw CSV-like events] --> B[Bronze]
 B --> C{Validate}
 C -->|Invalid| D[Reject audit]
 C -->|Valid| E[Silver: latest event]
 E --> F[Gold: status totals]
```

```bash
python -m projects.data_pipeline.batch
# Optional compatible Java + PySpark environment
python -m projects.data_pipeline.app --spark
```

The tested pandas batch processed 6 input events, rejected 2, removed 1 duplicate and retained 3 latest records with 6 total units. See [quality report](../results/etl/quality_report.json), [gold output](../results/etl/gold.csv) and [reject audit](../results/etl/rejected.csv). Running the same batch twice yields identical output.

The optional PySpark example in app.py is a simpler baseline and has not been executed here. There is no managed Databricks or Delta Lake deployment.
