# Stan Zakontraktowania KSE (SZk)

Forecast of the KSE contracting state (the SK report published by PSE) at 15-minute
resolution - 96 intervals per day. The project produces two forecasts:

| layer | what it does | when | model |
|---|---|---|---|
| **Forecast (D-1)** | forecast for the whole next day | frozen at **20:00 the day before** (cutoff) | HistGradientBoostingRegressor |
| **Nowcast (D)** | intraday correction of the D-1 forecast | updated every 15 minutes during the delivery day | Linear Regression (Ridge) |

## How the forecast (D-1) works

1. At 20:00 on day D-1 a **point-in-time** table is assembled: only data that was
   already published at that hour goes in (for each source we take the last value
   known before the cutoff).
2. Features: the SK report (PSE's D-1 forecast), BPKD/PKD/PK5 plans (demand, reserves,
   PV/wind generation), balancing capacity prices (CMB), day-ahead prices (ENTSO-E
   [EUR] and TGE fixing [PLN + volume]), and calendar.
3. Model: **HistGradientBoostingRegressor** — a separate model per day type:

| day type | training window (`n_history`) | parameters |
|---|---|---|
| workday | last 90 workdays | regularized (`WORKDAY_REGULARIZED_PARAMS`) |
| Saturday | last 15 Saturdays | default |
| Sunday/holiday | last 15 Sundays | default |

**Why HGBR:** it captures nonlinearities and interactions between sources, tolerates
gaps in patchy sources, needs no feature scaling, and works well on 15–90 day windows.
The model predicts the full SZk value (not a delta) — that approach won a fair
backtest against predicting deltas, across all day types.

**Validation:** walk-forward on honest folds (as-of labels), `utils/backtesting.py` —
each day is forecast by a model trained only on earlier days.

## How the nowcast (D) works

During the delivery day PSE publishes `prognoza_d` quarter-hour by quarter-hour
(~30 min after the interval ends). The nowcast runs every 15 minutes (96 runs per
day) and, for every future interval, corrects the frozen D-1 forecast:

```
nowcast = forecast_D-1 + correction(intraday signals)
```

The correction is a simple linear regression (Ridge), fit separately per day type
and lead-time bucket — on a small sample (15–30 days) a simpler model is more
stable than trees, and when no signal is available the correction is 0, so the
nowcast just equals the D-1 forecast.

Features:
- `gap_own` — deviation of the published `prognoza_d` from our own D-1,
- BPKD/PK5 deltas relative to the D-1 cutoff snapshot,
- RES redispatch (redoze) and the IDA2 − day-ahead price spread.

`lead` = how many minutes before the interval the correction was computed; the
further out from the interval, the less is known and the weaker the correction.


## Project structure

Top level:

| file | contents |
|---|---|
| `config.py` | constants (timezone, cache directory and files, publish variants) plus every Mongo read config: `create_mongo_read_configs(start, end)` builds the 6 JSON-collection sources explicitly (arbitrage/redoze style — literal `database_name`/`collection_name` per source, no spec dict, no dispatcher), `BPKD_FILE`/`PK5_FILE`/`ENTSOE_FILE` name the 3 GridFS sources that need a fresh config per month, and `mongo_update_config` is the PyXoog write config |
| `ml_config.py` | model knobs: `n_history` windows, workday regularization, Ridge correction features and parameters |
| `main.py` | CLI `publish` + writing the frame to Mongo; all logic lives in `utils/` |
| `config_models.py` | typed objects: enums of SK column names, BPKD/PK5/redoze name maps, data lifecycle (final SK value ~D+4, `prognoza_d` publication lag ~30 min), `NowcastInputs` (the set of intraday sources) |

`utils/` package:

| file | contents |
|---|---|
| `download_data.py` | pulls sources from MongoDB (PyXoog): SK, BPKD, PKD, PK5, CMB, RDN (ENTSO-E), TGE fixing, IDA, redoze. Configs come from `config.py`; this module only connects and downloads (`_download_sk`, `_download_pkd`, ... each taking a ready config, arbitrage style) plus the GridFS month-by-month loop for BPKD/PK5/ENTSO-E, since those need a fresh config per month. Every frame leaves this module already in `datetime_timezone` (converted once, via PyXoog's `convert_datetime_timezone_datatype`) — no downstream module converts again. GridFS files (BPKD, PK5, ENTSO-E) come down month by month and each month is reduced immediately (only the needed columns; out of ~600 scraper snapshots per day, only the ones that changed value survive — the answer to "last publication before moment T" is identical either way), otherwise raw BPKD for 200 days is 11.5M rows / 8.6 GB RAM. Retries on the GridFS upload race (today's file can still be mid-write) |
| `data_processing.py` | builds the feature table: "what was known at 20:00" filter, DST handling, source joins, calendar features, labels computed at decision time, feature set selection (`feature_columns`) |
| `model.py` | `make_model` (D-1 HGBR, fixed seed); feature names are tracked by sklearn itself (`feature_names_in_`); models train in memory on every `publish`, nothing is persisted to disk |
| `backtesting.py` | D-1 walk-forward on as-of labels (`walk_forward_backtest`), training-row construction, `build_honest_fold_records` (validated per-day-type config — the nowcast's training input) |
| `inference.py` | production D-1: `train_models` (one model per day type, `n_history` window of that day type), `forecast_day` (96 quarter-hours with decision metadata) |
| `nowcast.py` | as-of BPKD/PK5 tables (one builder, 15-minute or hourly key), the nowcast table (interval × run), Ridge correction per lead bucket, `nowcast_live` (a single day, possibly still unsettled — "today"), and `nowcast_board` (reduction to 1 row per interval) |
| `features.py` | per-day stores in `data_cache/` (PIT table, as-of BPKD/PK5, `prognoza_d`, IDA, redoze): `refresh_stores` fetches and recomputes only days that are missing or newer than `STORE_REFRESH_DAYS` (SK settles ~4 days after delivery); older days are final and read from disk. One fetch feeds all stores. `build_pit_table_cached` and `build_nowcast_inputs` only read. History window picked from the day type |
| `production.py` | production runs: `nowcast_for_date` (live D-1 + correction for one day) and `build_publish_frame` (4 D-1 variants (15/30/60/90 days), correction computed separately per variant, forward-only) |
| `post_process.py` | shapes the frame for the database: 1 row per interval, `forecast_d1_<n>`/`nowcast_<n>` columns, columns required by PyXoog and Power BI, dtypes |

Publish: `python main.py publish today` — a dense frame (1 row per interval, 4 D-1
variants + nowcast per variant) goes to GridFS `xoog_operator`, monthly files.
Intervals that have already started are frozen (forward-only); `--dry-run` writes
the frame to `data_cache/` without writing to Mongo. After the write the Power BI
dataflow is refreshed (only the dataflow, not the dataset; `main` → production
workspace, other branches → dev)

`data_cache/` survives between runs on the runner (`GIT_CLEAN_FLAGS` in
`.gitlab-ci.yml`), so the first run builds ~200 days of stores (a few minutes),
every later run only pulls in the last `STORE_REFRESH_DAYS` days.
`--force-refresh-caches` recomputes the whole window from scratch.