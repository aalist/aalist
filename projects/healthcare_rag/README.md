# Healthcare Document Retrieval-Augmented Generation Assistant

Search fictional healthcare operations policy excerpts, return relevant source IDs, and abstain when no document matches. Optional generation uses a configurable LLM; the default offline system returns extractive evidence.

```mermaid
flowchart LR
 D[Fictional policy documents] --> V[TF-IDF index]
 Q[Question] --> R[Cosine similarity]
 V --> R
 R --> T{Score threshold}
 T -->|Match| S[Evidence and source IDs]
 T -->|No match| A[Abstain]
 S --> L[Optional LLM answer]
```

```bash
python -m projects.healthcare_rag.app
python -m projects.healthcare_rag.evaluate
```

The evaluation has 8 supported questions and 2 out-of-scope questions. This tiny test achieved hit@2 1.0, MRR 1.0 and abstention accuracy 1.0. See [case-by-case results](../results/rag.json).

This is a sparse vector retrieval baseline, not a neural vector database or a clinical advice system. The optional generation call is documented in the portfolio README and was not exercised; generated content needs separate evaluation. No actual patient information.
