"""Synthetic patient feedback classification with separate topic and sentiment targets."""
import csv
import json
import sqlite3
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline

# Different wording in train and test; all feedback is invented.
TRAIN = [
 ("long appointment wait and frustrating delay", "wait_time", "negative"),
 ("appointment delayed and poor waiting experience", "wait_time", "negative"),
 ("happy with prompt appointment", "wait_time", "positive"),
 ("quick check in and excellent wait time", "wait_time", "positive"),
 ("waiting room delay was unacceptable", "wait_time", "negative"),
 ("short wait and smooth scheduling", "wait_time", "positive"),
 ("doctor gave clear instructions and helpful answers", "communication", "positive"),
 ("nurse communication was excellent", "communication", "positive"),
 ("doctor explanations were confusing and unclear", "communication", "negative"),
 ("staff ignored questions and gave poor instructions", "communication", "negative"),
 ("helpful nurse explained the process", "communication", "positive"),
 ("confusing instructions and no answers", "communication", "negative"),
 ("billing office corrected invoice promptly", "billing", "positive"),
 ("happy with clear payment instructions and invoice", "billing", "positive"),
 ("unexpected duplicate invoice charge was frustrating", "billing", "negative"),
 ("insurance bill had incorrect charge", "billing", "negative"),
 ("billing support was helpful and resolved payment", "billing", "positive"),
 ("incorrect invoice and poor billing support", "billing", "negative"),
]
TEST = [
 ("frustrating appointment delay", "wait_time", "negative"),
 ("prompt appointment and short wait", "wait_time", "positive"),
 ("nurse gave helpful clear explanations", "communication", "positive"),
 ("doctor gave confusing answers", "communication", "negative"),
 ("duplicate billing charge on invoice", "billing", "negative"),
 ("happy with prompt billing correction", "billing", "positive"),
 ("unacceptable wait before the appointment", "wait_time", "negative"),
 ("excellent nurse communication and answers", "communication", "positive"),
 ("helpful payment support resolved invoice", "billing", "positive"),
]
def fit_models():
    models = {}
    for i, name in [(1, "topic"), (2, "sentiment")]:
        m = make_pipeline(TfidfVectorizer(ngram_range=(1,2)), LogisticRegression(max_iter=1000, random_state=42))
        m.fit([r[0] for r in TRAIN], [r[i] for r in TRAIN])
        models[name] = m
    return models

def evaluate_and_export(output="projects/results/clinical_nlp"):
    dest = Path(output); dest.mkdir(parents=True, exist_ok=True)
    models = fit_models(); texts = [r[0] for r in TEST]
    predictions = {name: model.predict(texts) for name, model in models.items()}
    metrics = {}
    for i,name in [(1,"topic"),(2,"sentiment")]:
        truth = [r[i] for r in TEST]; pred = predictions[name]; labels = sorted(set(truth))
        metrics[name] = {"accuracy":float(accuracy_score(truth,pred)),
                         "macro_f1":float(f1_score(truth,pred,average="macro")),
                         "labels":labels,"confusion_matrix":confusion_matrix(truth,pred,labels=labels).tolist()}
    with sqlite3.connect(":memory:") as c:
        c.execute("CREATE TABLE feedback (id INTEGER, text TEXT, actual_topic TEXT, actual_sentiment TEXT, predicted_topic TEXT, predicted_sentiment TEXT)")
        c.executemany("INSERT INTO feedback VALUES (?,?,?,?,?,?)",[(i+1,*r,str(predictions["topic"][i]),str(predictions["sentiment"][i])) for i,r in enumerate(TEST)])
        for name,query in {
            "predictions":"SELECT * FROM feedback ORDER BY id",
            "dashboard":"SELECT predicted_topic, predicted_sentiment, COUNT(*) AS feedback_count FROM feedback GROUP BY 1,2 ORDER BY 1,2"
        }.items():
            rows=c.execute(query)
            with (dest/(name+".csv")).open("w",newline="") as f:
                w=csv.writer(f); w.writerow([d[0] for d in rows.description]); w.writerows(rows)
    (dest/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    return metrics
if __name__=="__main__": print(json.dumps(evaluate_and_export(),indent=2))
