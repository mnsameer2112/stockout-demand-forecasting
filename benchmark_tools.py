"""Read the selected benchmark run. Set GROCERY_CONFIG to switch profiles."""

import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_folder():
    profile = ROOT / os.environ.get("GROCERY_CONFIG", "laptop.json")
    return ROOT / json.loads(profile.read_text())["run_dir"]


def prediction_row(store: int, product: int, day: str):
    with (run_folder() / "predictions.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if (row["store"], row["product"], row["date"]) == (str(store), str(product), day):
                return row
    raise ValueError("No saved forecast for this store, product and date.")


def inspect_reference_day(store: int, product: int, day: str) -> dict:
    """Check last week's sales and availability for a saved forecast date (YYYY-MM-DD)."""
    row = prediction_row(store, product, day)
    return {"reference_date": row["reference_date"], "recorded_sales": float(row["reference_sales"]),
            "stockout_hours": int(row["reference_stockout_hours"])}


def inspect_missed_sales(store: int, product: int, day: str) -> dict:
    """Look up estimated lost sales on the reference day when it had a stockout."""
    row = prediction_row(store, product, day)
    return {"reference_date": row["reference_date"], "estimated_missed": float(row["reference_estimated_missed"]),
            "hours_without_earlier_examples": int(row["unsupported_stockout_hours"])}


def get_demand_forecast(store: int, product: int, day: str) -> dict:
    """Return the trained models' precomputed daily forecasts, in scaled sales units."""
    row = prediction_row(store, product, day)
    return {"forecast_date": day, "raw_model": float(row["raw"]), "recovered_model": float(row["recovered"]),
            "last_week_baseline": float(row["last_week"]), "unit": "scaled sales"}


def benchmark_scores() -> dict:
    """Return measured test-week error and bias for each method."""
    report = json.loads((run_folder() / "summary.json").read_text())
    return {key: report[key] for key in ("source", "scored_rows", "forecast_dates", "scores")}
