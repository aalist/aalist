"""Classify synthetic patient feedback and summarize themes, not actual patient data."""
import json
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report

TRAIN = [
 ("waited an hour for appointment", "wait_time"),
 ("long waiting time at clinic", "wait_time"),
 ("appointment delayed for hours", "wait_time"),
 ("waiting room delay was long", "wait_time"),
 ("nurse explained medication clearly", "communication"),
 ("doctor answered my questions", "communication"),
 ("staff provided clear instructions", "communication"),
 ("communication with nurse was helpful", "communication"),
 ("invoice charge was incorrect", "billing"),
 ("insurance claim and bill issue", "billing"),
 ("billing office sent duplicate charge", "billing"),
 ("unexpected payment on invoice", "billing"),
]
TEST = [
 ("appointment had a long delay", "wait_time"),
 ("nurse answered questions clearly", "communication"),
 ("insurance invoice had an incorrect charge", "billing"),
 ("waiting time for clinic appointment", "wait_time"),
 ("doctor gave clear instructions", "communication"),
 ("duplicate payment on my bill", "billing"),
]

def fit():
    model = make_pipeline(TfidfVectorizer(ngram_range=(1,2)), LogisticRegression(max_iter=1000))
    x,y = zip(*TRAIN)
    return model.fit(x,y)

def report(model):
    x,y = zip(*TEST)
    return classification_report(y, model.predict(x), output_dict=True, zero_division=0)

def dashboard(model, feedback):
    return dict(Counter(model.predict(feedback))) if feedback else {}

if __name__ == "__main__":
    model = fit()
    print(json.dumps({"evaluation": report(model), "theme_counts": dashboard(model,[x for x,_ in TEST])}, indent=2))
