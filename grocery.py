"""A one-store, one-product forecast. All sales use FreshRetailNet scaled units."""

import csv
import json
from datetime import date, timedelta
from pathlib import Path
from statistics import mean


def load_sample():
    records = {}
    with Path(__file__).with_name("store_0_product_38.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            records[row["date"]] = (
                float(row["sale_amount"]),
                json.loads(row["hours_sale"]),
                json.loads(row["hours_stock_status"]),
            )
    return records


RECORDS = load_sample()


def check_stock_history(day: str) -> dict:
    """Look up recorded sales and stockout hours, 06:00â€“22:00, for an ISO date."""
    if day not in RECORDS:
        raise ValueError(f"No sample record for {day}.")
    sales, _, status = RECORDS[day]
    return {"date": day, "recorded_sales": sales,
            "stockout_hours": [hour for hour in range(6, 22) if status[hour]]}


def estimate_missed_sales(day: str) -> dict:
    """Estimate lost sales using earlier in-stock observations at the same hour."""
    history = check_stock_history(day)
    evidence = []
    for hour in history["stockout_hours"]:
        observations = [sales[hour] for earlier, (_, sales, status) in RECORDS.items()
                        if earlier < day and not status[hour]]
        if not observations:
            raise ValueError(f"No earlier in-stock observation for hour {hour} on {day}.")
        # A flagged hour can include sales before the shelf emptied.
        missed = max(0.0, mean(observations) - RECORDS[day][1][hour])
        evidence.append({"hour": hour, "observations": len(observations), "missed": missed})
    return {"date": day, "estimated_missed_sales": sum((e["missed"] for e in evidence), 0.0),
            "hourly_evidence": evidence}


def forecast_next_day(as_of: str) -> dict:
    """Forecast the day after as_of using the previous week's same weekday."""
    tomorrow = date.fromisoformat(as_of) + timedelta(days=1)
    reference = (tomorrow - timedelta(days=7)).isoformat()
    history = check_stock_history(reference)
    baseline = history["recorded_sales"]
    missed = 0.0
    if history["stockout_hours"]:
        missed = estimate_missed_sales(reference)["estimated_missed_sales"]
    return {"forecast_date": tomorrow.isoformat(), "reference_date": reference,
            "baseline_sales": baseline, "estimated_missed_sales": missed,
            "forecast_demand": baseline + missed}


if __name__ == "__main__":
    forecast = forecast_next_day("2024-04-06")
    print(json.dumps(forecast, indent=2))
    observed = check_stock_history(forecast["forecast_date"])["recorded_sales"]
    print(f"Recorded sales on April 7 (checked after forecasting): {observed}")
