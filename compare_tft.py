"""Compare the authors' daily score files. Requires duckdb."""
import json
from pathlib import Path
import duckdb

root = Path(__file__).resolve().parent
out = root
db = duckdb.connect()
for name, path in [
    ("baseline", root / "censored_res_last_epoch.parquet"),
    ("recovered", out / "recovered_res_last_epoch.parquet"),
]:
    db.read_parquet(str(path)).create_view(name)
    valid = db.sql(f"""
        select count(*)=21 and count(distinct (group_type,date))=21
          and bool_and(coalesce(actuals_sum>0 and sample_cnt>0
            and abs(wape-mae*sample_cnt/actuals_sum)<1e-7
            and abs(wpe-(preds_sum-actuals_sum)/actuals_sum)<1e-7,false))
        from {name}
    """).fetchone()[0]
    if not valid:
        raise ValueError(f"Invalid scores in {path}")

db.sql("""
    create view paired as
    select date,group_type,a.sample_cnt,a.actuals_sum,
           100*a.wape raw_wape_pct,100*b.wape recovered_wape_pct,
           100*a.wpe raw_wpe_pct,100*b.wpe recovered_wpe_pct
    from baseline a join recovered b using(date,group_type)
    where a.sample_cnt=b.sample_cnt and abs(a.actuals_sum-b.actuals_sum)<1e-5
""")
if db.sql("select count(*) from paired").fetchone()[0] != 21:
    raise ValueError("Evaluation populations differ")
overall = db.sql("""
    select count(distinct date), sum(sample_cnt), avg(raw_wape_pct),
           avg(recovered_wape_pct), avg(raw_wpe_pct), avg(recovered_wpe_pct),
           count(*) filter(where recovered_wape_pct<raw_wape_pct)
    from paired where group_type='psd>=0'
""").fetchone()
days, rows, raw, rec, bias, new_bias, wins = overall
if days != 7 or rows != 206562:
    raise ValueError("Unexpected test week")
summary = dict(days=days, observations=rows, raw_wape_pct=raw,
               recovered_wape_pct=rec, raw_wpe_pct=bias, recovered_wpe_pct=new_bias,
               wape_reduction_pp=raw-rec, relative_wape_reduction_pct=100*(raw-rec)/raw,
               absolute_bias_reduction_pp=abs(bias)-abs(new_bias), days_lower_wape=wins,
               vs_table3_wape_pp=rec-29.26, vs_table3_wpe_pp=new_bias-0.57)
db.sql("select * from paired order by group_type,date").write_csv(
    str(out / "daily_comparison.csv"), header=True)
report = json.dumps(summary, indent=2)
(out / "tft_results.json").write_text(report + "\n", encoding="utf8")
print(report)
