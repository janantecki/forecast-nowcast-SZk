from __future__ import annotations

import json
import os

import pandas as pd

from config import CACHE_DIR, TZ
from ml_config import METRICS_FILENAME, MODEL_VERSION, MODELS_DIR, PER_DAY_TYPE
from utils.backtesting import build_training_rows
from utils.data_processing import (
    build_cutoff_map,
    dates_of_type,
    day_type_of,
)
from utils.features import build_pit_table, build_pit_table_cached
from utils.model import D1Model, model_path


def _varying_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if features[c].nunique(dropna=True) > 1]


def train_models(
    pit_history: pd.DataFrame,
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
    feature_set_name: str = "full",
    per_day_type: dict | None = None,
) -> dict[str, D1Model]:
    per_day_type = per_day_type or PER_DAY_TYPE
    models: dict[str, D1Model] = {}
    for dt, cfg in per_day_type.items():
        dates = dates_of_type(
            pit_history, dt, as_of_date=as_of_date, min_age_days=min_age_days
        )
        if len(dates) < cfg["n_history"]:
            continue  # not enough settled history of that day type
        train_dates = dates[-cfg["n_history"]:]
        features, target, _ = build_training_rows(
            train_dates, pit_history, feature_set_name
        )
        varying = _varying_columns(features)
        model = D1Model(**(cfg["model_params"] or {})).fit(features[varying], target)
        models[dt] = model
    return models


def forecast_day(
    pit_history: pd.DataFrame,
    target_date: str,
    models: dict[str, D1Model],
    feature_set_name: str = "full",
    cutoff_hour: int = 20,
    exec_ts: pd.Timestamp | None = None,
) -> pd.DataFrame:
    dt_name = day_type_of(target_date)
    if dt_name not in models:
        raise ValueError(f"no trained model for day type '{dt_name}'")
    model = models[dt_name]

    features, _, rows = build_training_rows(
        [target_date], pit_history, feature_set_name
    )
    if len(rows) == 0:
        raise ValueError(f"no feature rows for {target_date} in pit_history")
    y_pred = model.predict(features[model.feature_names_])

    decision_ts = build_cutoff_map(pd.Series([target_date]), cutoff_hour=cutoff_hour).iloc[0]
    out = rows[["date_cet", "interval_index", "datetime_timezone"]].copy()
    out["y_pred_d1"] = y_pred
    out["day_type"] = dt_name
    out["decision_ts"] = decision_ts
    out["model_version"] = MODEL_VERSION
    out["exec_datetime_cet"] = exec_ts
    return out.reset_index(drop=True)


def append_forecasts(forecasts: pd.DataFrame, path: str) -> int:
    df = forecasts.copy()
    df["ID"] = (
        df["date_cet"].astype(str) + "|"
        + df["interval_index"].astype(str) + "|"
        + df["decision_ts"].astype(str) + "|"
        + df["model_version"].astype(str)
    )
    if os.path.exists(path):
        existing = pd.read_parquet(path)
        fresh = df[~df["ID"].isin(set(existing["ID"]))]
        combined = pd.concat([existing, fresh], ignore_index=True)
    else:
        fresh = df
        combined = df
    combined.to_parquet(path)
    return int(len(fresh))


def train_and_save(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    force_refresh: bool = False,
    feature_set: str = "full",
) -> dict:
    """Fit the per-day-type D-1 models over [start, end] and save them with their metrics.

    :param force_refresh: rebuild the PIT feature cache from source
    :return: training summary written next to the models
    """
    pit_table = build_pit_table_cached(
        start, end, cutoff_hour=cutoff_hour, force_refresh=force_refresh
    )
    models = train_models(pit_table, as_of_date=end, feature_set_name=feature_set)
    if not models:
        raise RuntimeError("not enough settled history to train any day type")

    os.makedirs(MODELS_DIR, exist_ok=True)
    for day_type_name, model in models.items():
        model.save(model_path(day_type_name))
    summary = {
        "model_version": MODEL_VERSION,
        "trained_day_types": sorted(models),
        "as_of": str(end),
        "feature_set": feature_set,
        "n_features": {dt: len(m.feature_names_ or []) for dt, m in models.items()},
    }
    with open(os.path.join(MODELS_DIR, METRICS_FILENAME), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def predict_day(
    target_date: str,
    history_days: int = 14,
    cutoff_hour: int = 20,
    feature_set: str = "full",
    store_path: str | None = None,
) -> tuple[pd.DataFrame, int, str]:
    """Forecast one delivery day from the saved models and append it to the local store.

    :param history_days: calendar days of features downloaded before the target date
    :return: forecast rows, number of appended rows, store path
    """
    store_path = store_path or os.path.join(CACHE_DIR, "forecasts_appendonly.parquet")
    start = (pd.Timestamp(target_date) - pd.Timedelta(days=history_days)).strftime("%Y-%m-%d")
    pit_table = build_pit_table(start, target_date, cutoff_hour=cutoff_hour)

    models = {
        dt: D1Model.load(model_path(dt))
        for dt in PER_DAY_TYPE
        if os.path.exists(model_path(dt))
    }
    if not models:
        raise RuntimeError("no saved models -- run `train` first")

    forecasts = forecast_day(
        pit_table,
        target_date,
        models,
        feature_set_name=feature_set,
        cutoff_hour=cutoff_hour,
        exec_ts=pd.Timestamp.now(tz=TZ),
    )
    return forecasts, append_forecasts(forecasts, store_path), store_path
