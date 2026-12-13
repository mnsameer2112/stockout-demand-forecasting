# Retail demand forecasting during stockouts

If a store sells its last box of strawberries at noon, the checkout system records zero sales for the afternoon. How much demand does a forecasting model miss when it learns from those zeros?

On FreshRetailNet-50K, estimating demand during stockouts before training a Temporal Fusion Transformer (TFT) **reduced forecast error by 11.69%**. Error fell on all seven test days. A simpler correction for XGBoost increased error, which shows why the choice of recovery method matters.

## Results

The training split contains 4.5 million daily records across 50,000 store-product pairs. Each model generated 350,000 forecasts for June 26 through July 2, 2024. Evaluation covered 206,562 in-stock observations.

| TFT training target | Mean daily WAPE ↓ | Mean daily WPE |
|---|---:|---:|
| Recorded sales | 32.46% | −7.29% |
| Demand estimated with iTransformer | **28.66%** | **+1.16%** |
| Published iTransformer + TFT, Table 3 | 29.26% | +0.57% |

WAPE measures absolute forecast error relative to total sales. WPE measures signed bias. Negative values indicate underforecasting. The recovered model slightly overforecast on average. This is a single run on one test week. Sales lost during stockouts remain unobserved.

[Daily comparison](daily_comparison.csv) · [TFT metrics](tft_results.json) · [XGBoost metrics](xgboost_results.json)

## How it works

1. Mask hourly sales when products are unavailable. Use iTransformer with time, price discount, holiday and weather features to estimate missing demand in 30-day windows.
2. Aggregate the hourly estimates into daily training targets. Train separate TFTs on recorded and recovered targets for five epochs each.
3. Match daily evaluation counts and actual sales totals across both runs, verify metric arithmetic, then average the seven daily percentages equally.
4. In a separate pipeline, train XGBoost and expose its historical forecasts through the Model Context Protocol (MCP). The agent checks the reference day's availability and looks up estimated missed sales when a stockout occurred.

The XGBoost experiment pools the week for scoring. WAPE reached 38.91% for repeating last week's sales, 33.63% for recorded-sales XGBoost and 34.12% for the simple adjustment. Compare models within each experiment because the aggregation methods differ.

## Reproduce the scores without a GPU

Use Python 3.12 in a virtual environment. The two included Parquet files each contain 21 aggregate score rows. No training data or model weights are needed for this check.

```sh
python -m pip install duckdb==1.4.3
python compare_tft.py
```

## Run the CPU demo

The first command after installation downloads the official train and evaluation files and prepares a deterministic 128-series sample. To reuse local splits, pass `--source-dir PATH` to the preparation script.

```sh
python -m pip install -r requirements.txt
python prepare_data.py
python benchmark.py
python agent.py
```

The default demo uses a local MCP server over standard input and output. It needs no API key. For optional model-driven tool selection, set `GROCERY_MODEL`, `GROCERY_API_BASE` and, if needed, `GROCERY_API_KEY` in the environment. Run `python agent.py --ask "Show the demo forecast and explain the stockout"`. This sends the question and tool results to the configured chat provider. Predictions are historical and use anonymized sales units.

## Full GPU experiments

- [Recorded-sales TFT](Paper%20TFT%20Baseline.ipynb) and [iTransformer + TFT](Experiment%202%20-%20iTransformer%20TFT.ipynb) use the authors' training code. The recorded runs shared a Colab T4 environment. The standalone recovery notebook setup has not been tested in a fresh runtime. [Recovery code](recover_colab.py) uses DuckDB and batched inference to limit memory use.
- [XGBoost notebook](Grocery%20GPU%20Benchmark.ipynb) runs the full benchmark. Alternatively, pass `--config full_gpu.json` to both preparation and benchmark scripts on a CUDA machine. Set `GROCERY_CONFIG=full_gpu.json` for the agent.

## Research and data

[FreshRetailNet-50K paper](https://arxiv.org/abs/2505.16319) · [Dingdong dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) · [Original implementation and pinned revision](https://github.com/Dingdong-Inc/frn-50k-baseline/tree/8af694a09a5a427d1d50648d348c022565a781f2)
