"""Repeatable pandas bronze/silver/gold demonstration with data-quality audit CSVs."""
import json
from pathlib import Path
import pandas as pd
from projects.data_pipeline.app import ROWS,COLS

def execute(rows=ROWS, destination="projects/results/etl"):
    out=Path(destination);out.mkdir(parents=True,exist_ok=True)
    bronze=pd.DataFrame(rows,columns=COLS)
    bronze["event_date"]=pd.to_datetime(bronze["event_date"],format="%Y-%m-%d",errors="coerce")
    bronze["units"]=pd.to_numeric(bronze["units"],errors="coerce")
    invalid_id=bronze.record_id.fillna("").astype(str).str.strip().eq("")
    invalid_date=bronze.event_date.isna()
    invalid_status=~bronze.status.isin(["received","processed"])
    invalid_units=bronze.units.isna() | bronze.units.lt(0) | bronze.units.mod(1).ne(0)
    checks=pd.DataFrame({"missing_id":invalid_id,"invalid_date":invalid_date,"invalid_status":invalid_status,"invalid_units":invalid_units})
    bad=checks.any(axis=1)
    rejected=bronze[bad].copy();rejected["reason"]=checks[bad].apply(lambda r:",".join(r.index[r]),axis=1)
    silver=bronze[~bad].sort_values(["event_date","status","units"]).drop_duplicates("record_id",keep="last")
    gold=silver.groupby("status",as_index=False).agg(records=("record_id","count"),units=("units","sum"))
    for label,frame in (("bronze",bronze),("silver",silver),("gold",gold),("rejected",rejected)):
        frame.to_csv(out/(label+".csv"),index=False)
    report={"input_rows":len(bronze),"rejected":int(bad.sum()),"duplicate_events_removed":int((~bad).sum()-len(silver)),
            "silver_rows":len(silver),"gold_units":int(gold.units.sum())}
    (out/"quality_report.json").write_text(json.dumps(report,indent=2)+"\n")
    return report
if __name__=="__main__": print(json.dumps(execute(),indent=2))
