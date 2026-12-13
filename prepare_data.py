"""Prepare either profile from the same immutable FreshRetailNet release."""

import argparse
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

import duckdb

ROOT = Path(__file__).resolve().parent
REVISION = "c374e85975c82816c495acfa904cc55ab14a47d3"
DATASET = "Dingdong-Inc/FreshRetailNet-50K"
COLUMNS = "store_id, product_id, dt, sale_amount, hours_sale, hours_stock_status"


def configuration():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="laptop.json")
    parser.add_argument("--source-dir", help="Directory containing official train.parquet and eval.parquet")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    return config, args.source_dir


def prepare(config, source_dir):
    target = ROOT / config["data_dir"]
    target.mkdir(parents=True, exist_ok=True)
    source = Path(source_dir).resolve() if source_dir else ROOT / "data" / REVISION
    source.mkdir(parents=True, exist_ok=True)
    for split in ("train", "eval"):
        dest = source / f"{split}.parquet"
        if not dest.exists():
            if source_dir:
                raise FileNotFoundError(dest)
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/{split}.parquet"
            with urlopen(url, timeout=120) as response, dest.with_suffix(".part").open("wb") as file:
                shutil.copyfileobj(response, file)
            dest.with_suffix(".part").replace(dest)
    db = duckdb.connect()
    db.execute("SET threads = ?", [config["threads"]])
    db.execute("SET memory_limit = ?", [config["reader_memory"]])
    for split in ("train", "eval"):
        db.read_parquet(str(source / f"{split}.parquet")).create_view(f"{split}_data")
    limit = config["series_limit"]
    keys = "SELECT DISTINCT store_id, product_id FROM train_data"
    if limit is not None:
        keys += (" ORDER BY md5(concat_ws('/', store_id, product_id)), store_id, product_id"
                 f" LIMIT {int(limit)}")
    db.execute("CREATE TEMP TABLE selected AS " + keys)
    for split in ("train", "eval"):
        query = f"SELECT {COLUMNS} FROM {split}_data SEMI JOIN selected USING (store_id, product_id)"
        temp = target / f"{split}.tmp.parquet"
        db.sql(query).write_parquet(str(temp))
        temp.replace(target / f"{split}.parquet")
    info = {"dataset": DATASET, "revision": REVISION, "series": db.sql("FROM selected").count("*").fetchone()[0],
            "sampling": "first series by MD5(store_id/product_id)" if limit else "all series"}
    (target / "source.json").write_text(json.dumps(info, indent=2))
    # Generate the small worked example locally from the same release.
    sample = db.sql("""SELECT dt AS date, sale_amount, to_json(hours_sale) AS hours_sale,
                        to_json(hours_stock_status) AS hours_stock_status
                        FROM train_data WHERE store_id=0 AND product_id=38
                        AND dt BETWEEN '2024-03-28' AND '2024-04-07' ORDER BY dt""")
    sample.write_csv(str(ROOT / "store_0_product_38.csv"), header=True)
    db.close()
    print(info)


if __name__ == "__main__":
    prepare(*configuration())
