"""Evaluate retrieval relevance and abstention using a fixed fictional question set."""
import json
from pathlib import Path
from projects.healthcare_rag.app import answer, retrieve

CASES=[
 ("How do I book a routine appointment?", "S1"),
 ("Who confirms available appointment times?", "S1"),
 ("Who handles a duplicate payment or invoice?", "S2"),
 ("How do I correct an invoice charge?", "S2"),
 ("Who may access records?", "S3"),
 ("Can staff share credentials in public channels?", "S3"),
 ("How are demonstration samples labeled?", "S4"),
 ("Where should sample receipt be recorded?", "S4"),
 ("Who won the world cup?", None),
 ("How far away is the moon?", None),
]
def evaluate(output="projects/results/rag.json"):
    rows=[]
    for q,target in CASES:
        ids=[r["id"] for r in retrieve(q)]
        rows.append({"question":q,"expected":target,"retrieved":ids,"mode":answer(q)["mode"]})
    supported=[r for r in rows if r["expected"] is not None]
    unsupported=[r for r in rows if r["expected"] is None]
    result={"hit_at_2":sum(r["expected"] in r["retrieved"] for r in supported)/len(supported),
            "mrr":sum(1/(r["retrieved"].index(r["expected"])+1) if r["expected"] in r["retrieved"] else 0 for r in supported)/len(supported),
            "abstention_accuracy":sum(r["mode"]=="abstain" for r in unsupported)/len(unsupported),"cases":rows}
    p=Path(output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2)+"\n")
    return result
if __name__=="__main__": print(json.dumps(evaluate(),indent=2))
