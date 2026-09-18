from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ml_config import MODEL_VERSION, PER_DAY_TYPE
from utils.backtesting import build_training_rows, varying_columns
from utils.data_processing import build_cutoff_map, dates_of_type, day_type_of
from utils.model import make_model


def train_models(
    pit_history: pd.DataFrame,
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
    per_day_type: dict | None = None,
) -> dict[str, HistGradientBoostingRegressor]:
    """One D-1 model per day type, trained on its last n_history settled days.

    :param as_of_date: only days settled by this date enter the training window
    :param per_day_type: n_history and model_params per day type, defaults to PER_DAY_TYPE
    :return: day type -> fitted model, a type short of history is left out
    """
    per_day_type = per_day_type or PER_DAY_TYPE
    models: dict[str, HistGradientBoostingRegressor] = {}
    for day_type_name, cfg in per_day_type.items():
        dates = dates_of_type(
            pit_history, day_type_name, as_of_date=as_of_date, min_age_days=min_age_days
        )
        if len(dates) < cfg["n_history"]:
            continue
        features, target, _ = build_training_rows(dates[-cfg["n_history"]:], pit_history)
        features = features[varying_columns(features)]
        models[day_type_name] = make_model(**(cfg["model_params"] or {})).fit(features, target)
    return models


def forecast_day(
    pit_history: pd.DataFrame,
    target_date: str,
    models: dict[str, HistGradientBoostingRegressor],
    cutoff_hour: int = 20,
    exec_ts: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """D-1 forecast of every interval of target_date with the model of its day type.

    :param exec_ts: run timestamp written to exec_datetime_cet
    :return: date_cet, interval_index, datetime_timezone, y_pred_d1 + decision metadata
    """
    day_type_name = day_type_of(target_date)
    if day_type_name not in models:
        raise ValueError(f"no trained model for day type '{day_type_name}'")
    model = models[day_type_name]

    features, _, rows = build_training_rows([target_date], pit_history)
    if rows.empty:
        raise ValueError(f"no feature rows for {target_date} in pit_history")

    out = rows[["date_cet", "interval_index", "datetime_timezone"]].copy()
    out["y_pred_d1"] = model.predict(features[list(model.feature_names_in_)])
    out["day_type"] = day_type_name
    out["decision_ts"] = build_cutoff_map(pd.Series([target_date]), cutoff_hour=cutoff_hour).iloc[0]
    out["model_version"] = MODEL_VERSION
    out["exec_datetime_cet"] = exec_ts
    return out.reset_index(drop=True)
