# AI-Powered SQL Analytics Assistant

Natural-language business questions are routed to one of four approved read-only SQL queries. The local baseline uses deterministic intent rules. An optional LLM router returns only an allow-listed query identifier; it cannot execute arbitrary SQL.

```mermaid
flowchart LR
 Q[Question] --> R[Intent router]
 R --> A{Approved query?}
 A -->|Yes| S[Read-only SQLite]
 A -->|No| U[Unsupported response]
 S --> T[Structured results and SQL]
```

```bash
python -m projects.ai_sql_agent.app "Show monthly revenue"
uvicorn projects.ai_sql_agent.app:app --port 8002
```

Visit http://localhost:8002/docs or POST JSON `{"question":"Show revenue by region"}` to /ask. Supported intents: regional revenue, monthly revenue, order count, and average order value. Test result: West revenue 250.00; five total orders.

For optional LLM routing, set OPENAI_API_KEY privately and call `answer(question, use_llm=True)` using a fictional business query. It may incur charges and was not run here. The database contains synthetic sales rows only. A PostgreSQL or LangGraph deployment is a future extension, not included.
