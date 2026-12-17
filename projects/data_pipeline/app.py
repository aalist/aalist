"""Synthetic healthcare operations ETL with pandas and an optional PySpark engine."""
import json
import pandas as pd

ROWS = [
 ("A001","2026-01-01","received",1),
 ("A001","2026-01-02","processed",2),
 ("A002","2026-01-01","received",1),
 ("A003","2026-01-01","processed",3),
 ("","2026-01-01","received",1),
 ("A004","2026-01-01","received",-1),
]
COLS = ["record_id","event_date","status","units"]

def run_pandas(rows=ROWS):
    df = pd.DataFrame(rows, columns=COLS)
    valid = df.record_id.ne("") & df.units.ge(0) & df.status.isin(["received","processed"])
    clean = df[valid].sort_values(["event_date","status","units"]).drop_duplicates("record_id",keep="last")
    counts = clean.groupby("status",as_index=False).agg(records=("record_id","count"),units=("units","sum"))
    return {"rejected":int((~valid).sum()),"latest_records":len(clean),
            "summary":counts.to_dict("records")}

def run_spark(rows=ROWS):
    from pyspark.sql import SparkSession, functions as F, Window
    spark = SparkSession.builder.master("local[2]").appName("SyntheticETL").getOrCreate()
    try:
        df = spark.createDataFrame(rows,COLS)
        valid = (F.col("record_id") != "") & (F.col("units") >= 0) & F.col("status").isin("received","processed")
        w = Window.partitionBy("record_id").orderBy(F.desc("event_date"),F.desc("status"),F.desc("units"))
        clean = df.filter(valid).withColumn("rank",F.row_number().over(w)).filter("rank=1")
        summary = clean.groupBy("status").agg(F.count("record_id").alias("records"),F.sum("units").alias("units")).orderBy("status")
        return {"rejected":df.filter(~valid).count(),"latest_records":clean.count(),
                "summary":[r.asDict() for r in summary.collect()]}
    finally:
        spark.stop()

if __name__ == "__main__":
    import sys
    print(json.dumps(run_spark() if "--spark" in sys.argv else run_pandas(), indent=2))
