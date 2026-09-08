from __future__ import annotations

import pandas as pd

from ml_config import MODEL_VERSION, PER_DAY_TYPE
from utils.backtesting import build_training_rows
from utils.data_processing import (
    build_cutoff_map,
    dates_of_type,
    day_type_of,
)
from utils.model import D1Model


def _varying_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if features[c].nunique(dropna=True) > 1]


def train_models(
    pit_history: pd.DataFrame,
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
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
        features, target, _ = build_training_rows(train_dates, pit_history)
        varying = _varying_columns(features)
        model = D1Model(**(cfg["model_params"] or {})).fit(features[varying], target)
        models[dt] = model
    return models


def forecast_day(
    pit_history: pd.DataFrame,
    target_date: str,
    models: dict[str, D1Model],
    cutoff_hour: int = 20,
    exec_ts: pd.Timestamp | None = None,
) -> pd.DataFrame:
    dt_name = day_type_of(target_date)
    if dt_name not in models:
        raise ValueError(f"no trained model for day type '{dt_name}'")
    model = models[dt_name]

    features, _, rows = build_training_rows([target_date], pit_history)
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
