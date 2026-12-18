import csv
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from projects.clinical_nlp.sentiment import evaluate_and_export
from projects.patient_risk.benchmark import benchmark
from projects.ai_sql_agent.app import answer, app
from projects.healthcare_rag.evaluate import evaluate
from projects.data_pipeline.batch import execute
from projects.mlops.monitor import Monitor

class PortfolioTests(unittest.TestCase):
    def test_clinical_nlp(self):
        with tempfile.TemporaryDirectory() as d:
            metrics=evaluate_and_export(d)
            self.assertEqual(set(metrics),{"topic","sentiment"})
            with open(Path(d)/"dashboard.csv") as f:
                self.assertEqual(sum(int(r["feedback_count"]) for r in csv.DictReader(f)),9)

    def test_risk_benchmark(self):
        with tempfile.TemporaryDirectory() as d:
            report=benchmark(output=Path(d)/"test.json")
            self.assertEqual(report["test_rows"],750)
            self.assertIn(report["selected_by_training_cv"],report["models"])

    def test_sql_agent(self):
        self.assertEqual(answer("Count orders")["rows"],[{"orders":5}])
        self.assertEqual(answer("DROP TABLE sales")["status"],"unsupported")
        self.assertEqual(answer("Show revenue by region")["rows"][0]["revenue"],250.0)
        with TestClient(app) as client:
            self.assertEqual(client.post("/ask",json={"question":"Show monthly sales"}).status_code,200)
            self.assertEqual(client.post("/ask",json={"question":""}).status_code,422)

    def test_rag_eval(self):
        with tempfile.TemporaryDirectory() as d:
            results=evaluate(Path(d)/"metrics.json")
            self.assertEqual(results["abstention_accuracy"],1.0)
            self.assertGreaterEqual(results["hit_at_2"],.5)

    def test_etl(self):
        with tempfile.TemporaryDirectory() as d:
            result=execute(destination=d)
            self.assertEqual(result["rejected"],2)
            self.assertEqual(result["silver_rows"],3)
            before=(Path(d)/"gold.csv").read_bytes()
            execute(destination=d)
            self.assertEqual((Path(d)/"gold.csv").read_bytes(),before)

    def test_monitor(self):
        m=Monitor();m.record(20,200);m.record(10,422)
        self.assertEqual(m.snapshot(),{"requests":2,"failures":1,"average_latency_ms":15.0})

if __name__=="__main__":unittest.main()
