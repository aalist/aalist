from projects.python_sql.app import revenue
from projects.patient_risk.app import train
from projects.clinical_nlp.app import fit, dashboard, report
from projects.healthcare_rag.app import answer
from projects.data_pipeline.app import run_pandas
from projects.mlops.app import train_and_save, predict, Features

def test_sql():
    assert revenue("West") == [{"region":"West","orders":3,"revenue":250.0}]
    assert revenue("' OR 1=1 --") == []

def test_model():
    _, metrics = train()
    for m in metrics.values():
        assert 0 <= m["roc_auc"] <= 1
        assert 0 <= m["brier_score"] <= 1

def test_nlp():
    model = fit()
    assert dashboard(model, []) == {}
    assert sum(dashboard(model, ["appointment delay","invoice charge"]).values()) == 2
    assert 0 <= report(model)["accuracy"] <= 1

def test_rag():
    result = answer("duplicate billing invoice")
    assert "S2" in result["sources"]
    assert answer("quasar telescope orbit")["mode"] == "abstain"

def test_etl():
    result = run_pandas()
    assert result["rejected"] == 2
    assert result["latest_records"] == 3
    assert sum(r["units"] for r in result["summary"]) == 6

def test_mlops(tmp_path):
    path = tmp_path / "model.joblib"
    train_and_save(path)
    result = predict(Features(age=55,prior_visits=2,length_of_stay=4),path)
    assert 0 <= result["synthetic_probability"] <= 1
