"""Synthetic customer analytics: SQLite, parameterized SQL and a REST API."""
import sqlite3
from fastapi import FastAPI, Query

app = FastAPI(title="Customer Analytics API")

def database():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE customers(id INTEGER PRIMARY KEY, region TEXT NOT NULL);
        CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL,
          amount REAL NOT NULL CHECK(amount >= 0), FOREIGN KEY(customer_id) REFERENCES customers(id));
        INSERT INTO customers VALUES (1,'West'),(2,'West'),(3,'East');
        INSERT INTO orders VALUES (1,1,120),(2,1,80),(3,2,50),(4,3,90);
    """)
    return conn

def revenue(region=None):
    sql = """SELECT c.region, COUNT(o.id) AS orders, ROUND(SUM(o.amount),2) AS revenue
        FROM customers c JOIN orders o ON c.id=o.customer_id
        WHERE (? IS NULL OR c.region=?) GROUP BY c.region ORDER BY revenue DESC"""
    conn = database()
    try:
        return [dict(row) for row in conn.execute(sql, (region, region))]
    finally:
        conn.close()

@app.get("/revenue")
def get_revenue(region: str | None = Query(default=None, max_length=50)):
    return revenue(region)

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    print(revenue())
