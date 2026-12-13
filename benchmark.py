"""Train and compare two weekly demand forecasts on the same official test rows."""

import argparse
import csv
import itertools
import json
import tempfile
import warnings
from pathlib import Path

import duckdb
import numpy as np
import xgboost as xgb

from prepare_data import ROOT

FEATURES = ["weekday", "sales_7_days_ago", "sales_14_days_ago", "previous_week_mean"]


def ordered_series(directory, config):
    with duckdb.connect() as db:
        db.execute("SET threads = ?", [config["threads"]])
        db.execute("SET memory_limit = ?", [config["reader_memory"]])
        files = [str(directory / f"{split}.parquet") for split in ("train", "eval")]
        stores = db.execute("SELECT DISTINCT store_id FROM read_parquet(?) ORDER BY store_id", files[:1]).fetchall()
        for start in range(0, len(stores), 48):
            batch = stores[start:start + 48]
            db.execute("""
                SELECT store_id, product_id, CAST(dt AS DATE), sale_amount,
                       hours_sale, hours_stock_status, held_out
                FROM (SELECT *, false AS held_out FROM read_parquet(?)
                      UNION ALL SELECT *, true AS held_out FROM read_parquet(?))
                WHERE store_id BETWEEN ? AND ?
                ORDER BY store_id, product_id, dt
            """, [*files, batch[0][0], batch[-1][0]])
            rows = itertools.chain.from_iterable(iter(lambda: db.fetchmany(512), []))
            for key, group in itertools.groupby(rows, key=lambda row: row[:2]):
                yield key, list(group)
            print(f"Prepared {start + len(batch)} of {len(stores)} stores", flush=True)


def make_features(targets, dates, indices, cutoff):
    # Each seven-day block has one forecast origin. Hold that origin fixed
    # for its weekly average, even when predicting the final day of the block.
    origins = indices - (indices - cutoff) % 7
    previous_week = targets[origins[:, None] - np.arange(1, 8)].mean(axis=1)
    return np.column_stack(([dates[i].weekday() for i in indices], targets[indices - 7],
                            targets[indices - 14], previous_week)).astype("float32")


def score(actual, predicted):
    denominator = actual.sum(dtype="float64")
    if denominator <= 0:
        raise ValueError("Percentage metrics require positive total observed sales.")
    error = predicted.astype("float64") - actual
    return {"wape_percent": float(100 * np.abs(error).sum() / denominator),
            "wpe_percent": float(100 * error.sum() / denominator)}


def train(config, output):
    directory = ROOT / config["data_dir"]
    inputs = {mode: [] for mode in ("raw", "recovered")}
    labels = {mode: [] for mode in inputs}
    held_out = {mode: [] for mode in inputs}
    metadata = []
    for (store, product), rows in ordered_series(directory, config):
        dates = [r[2] for r in rows]
        cutoff = sum(not r[6] for r in rows)
        if (cutoff < 21 or len(rows) - cutoff != 7 or any(r[6] for r in rows[:cutoff])
                or any((b - a).days != 1 for a, b in zip(dates, dates[1:]))):
            raise ValueError(f"Incomplete or overlapping daily series: {(store, product)}")
        raw = np.array([r[3] for r in rows], dtype=float)
        status = np.array([r[5][6:22] for r in rows], dtype=bool)
        hourly = np.array([r[4][6:22] for r in rows[:cutoff]], dtype=float)
        available = ~status[:cutoff]
        # Cumulative totals exclude today. Unsupported hours get no correction.
        history_count = available.cumsum(axis=0) - available
        observed = np.where(available, hourly, 0)
        history_sum = observed.cumsum(axis=0) - observed
        typical = np.divide(history_sum, history_count, out=np.zeros_like(hourly),
                            where=history_count > 0)
        added = np.where(available, 0, np.maximum(typical - hourly, 0)).sum(axis=1)
        recovered = raw[:cutoff] + added
        train_indices = np.arange(14, cutoff)
        test_indices = np.arange(cutoff, len(rows))
        for mode, target in (("raw", raw[:cutoff]), ("recovered", recovered)):
            inputs[mode].append(make_features(target, dates, train_indices, cutoff))
            labels[mode].append(target[train_indices].astype("float32"))
            held_out[mode].append(make_features(target, dates, test_indices, cutoff))
        for i in test_indices:
            ref = i - 7
            metadata.append((store, product, dates[i], dates[ref], raw[ref], int(status[ref].sum()),
                             added[ref], int((status[ref] & (history_count[ref] == 0)).sum()),
                             raw[i], not status[i].any()))
    if not metadata:
        raise ValueError("No series found.")
    actual = np.array([r[-2] for r in metadata])
    eligible = np.array([r[-1] for r in metadata], dtype=bool)
    forecasts = {"last_week": np.array([r[4] for r in metadata])}
    for mode in inputs:
        matrix = xgb.DMatrix(np.concatenate(inputs[mode]), label=np.concatenate(labels[mode]),
                             feature_names=FEATURES, nthread=config["threads"])
        params = dict(objective="reg:squarederror", tree_method="hist", device=config["device"],
                      max_depth=4, eta=0.08, nthread=config["threads"], seed=config["seed"])
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*No visible GPU.*")
            model = xgb.train(params, matrix, num_boost_round=config["rounds"])
        device = json.loads(model.save_config())["learner"]["generic_param"]["device"]
        if config["device"].startswith("cuda") and not device.startswith("cuda"):
            raise RuntimeError("GPU profile requested but XGBoost did not train on CUDA.")
        test = xgb.DMatrix(np.concatenate(held_out[mode]), feature_names=FEATURES, nthread=config["threads"])
        forecasts[mode] = np.maximum(0, model.predict(test))
        model.save_model(output / f"{mode}.ubj")
    scores = {mode: score(actual[eligible], values[eligible]) for mode, values in forecasts.items()}
    with (output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["store", "product", "date", "reference_date", "reference_sales",
                         "reference_stockout_hours", "reference_estimated_missed",
                         "unsupported_stockout_hours", "actual", "eligible", *forecasts])
        writer.writerows((*row, *(float(values[i]) for values in forecasts.values()))
                         for i, row in enumerate(metadata))
    report = {"source": json.loads((directory / "source.json").read_text()), "config": config,
              "train_rows_per_model": sum(map(len, labels["raw"])), "forecast_rows": len(actual),
              "scored_rows": int(eligible.sum()), "forecast_dates": sorted({str(r[2]) for r in metadata}),
              "device_used": device, "scores": scores}
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="laptop.json")
    config = json.loads((ROOT / parser.parse_args().config).read_text())
    destination = ROOT / config["run_dir"]
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp)
        report = train(config, staging)
        for path in sorted(staging.iterdir(), key=lambda f: f.name == "summary.json"):
            path.replace(destination / path.name)
    print(json.dumps(report, indent=2))
