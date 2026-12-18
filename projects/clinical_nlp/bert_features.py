"""Optional frozen BERT feature experiment using an existing local model directory.
No network download, patient data, or cloud credentials are required.
"""
import argparse
import json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from projects.clinical_nlp.sentiment import TRAIN, TEST

def evaluate(model_dir):
    import torch
    from transformers import AutoTokenizer, AutoModel
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    encoder=AutoModel.from_pretrained(model_dir,local_files_only=True).eval()
    def encode(texts):
        batch=tokenizer(texts,padding=True,truncation=True,max_length=128,return_tensors="pt")
        with torch.no_grad():
            hidden=encoder(**batch).last_hidden_state
            mask=batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            return ((hidden*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1)).cpu().numpy()
    train=encode([r[0] for r in TRAIN]);test=encode([r[0] for r in TEST])
    results={}
    for i,name in [(1,"topic"),(2,"sentiment")]:
        model=LogisticRegression(max_iter=1000).fit(train,[r[i] for r in TRAIN])
        labels=[r[i] for r in TEST];pred=model.predict(test)
        results[name]={"accuracy":float(accuracy_score(labels,pred)),"macro_f1":float(f1_score(labels,pred,average="macro"))}
    return results
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--model-dir",required=True)
    print(json.dumps(evaluate(parser.parse_args().model_dir),indent=2))
