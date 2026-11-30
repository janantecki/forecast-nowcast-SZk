# Project Map

## Purpose
Forecast of the KSE contracting state (SK report by PSE) at 15-min resolution:
a D-1 forecast frozen at 20:00 the day before, plus an intraday nowcast correction.
Results are published to Mongo (GridFS parquet) and read by a Power BI dataflow.

## Requirements
- 4 D-1 variants (n_history 15/30/60/90) + nowcast per variant, 1 row per interval.
- Forward-only publish: started intervals are frozen.
- Runs on GitLab schedules: `publish today` every 15 min, `publish tomorrow` at 20:05.
- Power BI semantic model drops the timezone of datetime columns (user, 2026-10-26).

## Components
- `main.py`: CLI `publish`, Mongo write, Power BI dataflow refresh.
- `config.py`: TZ, cache paths, Mongo read configs (6 JSON sources + 3 GridFS files), write config, Power BI ids per branch.
- `config_models.py`, `ml_config.py`: data facts and model knobs.
- `utils/download_data.py`: Mongo download, converts `datetime_timezone` to tz-aware.
- `utils/features.py`: per-day stores in `data_cache/`, PIT feature table.
- `utils/data_processing.py`: as-of filter at 20:00 cutoff, source joins, calendar features; interval grid comes from SK.
- `utils/inference.py`, `utils/model.py`, `utils/backtesting.py`: D-1 HGBR per day type, walk-forward folds.
- `utils/nowcast.py`: Ridge correction per lead bucket.
- `utils/post_process.py`: shapes the publish frame (columns, dtypes, ID).
- `utils/production.py`: orchestrates one publish run.

## Main Flow
Mongo (pse, entsoe, nordpool, BOS) --download_data--> tz-aware frames
  --features/data_processing--> PIT table (grid from SK, stores in data_cache/)
  --inference--> D-1 forecast x4 variants
  --nowcast (today only)--> correction per variant
  --post_process--> dense frame --main/PyXoog update_file_experimental-->
  GridFS xoog_operator/PL_StanZakontraktowania_forecast.parquet.gzip (monthly files)
  --refresh--> Power BI dataflow --> semantic model (join key: ?)

## Data and Trust Boundaries
- Mongo credentials from env (MONGO_USER/MONGO_PASSWORD/MONGO_IP); local creds are read-only on xoog_operator.
- PyXoog merges new rows into the existing monthly parquet by `ID`.
- Upstream scrapers are separate projects (e.g. scraper-bpkd-pse).

## Build and Deployment
- `.gitlab-ci.yml`: shell runner `python3.11`, venv and data_cache survive git clean, input `run-command`.
- Tests: `python -m unittest discover -s tests`.

## Unknowns
- Which column the Power BI model uses to join SZk with other tables, and whether BPKD in Power BI comes from the JSON collection or the parquet file.
