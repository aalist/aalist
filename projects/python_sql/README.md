# Python & SQL for AI Engineering

A small SQLite database and parameterized SQL join exposed through FastAPI. Uses fictional customer orders.

```bash
python -m projects.python_sql.app
uvicorn projects.python_sql.app:app --port 8000
```

GET /revenue?region=West returns 3 orders and revenue 250.00. This project is a foundation for the [SQL analytics assistant](../ai_sql_agent/).
