import os

import pandas as pd

from ml_config import DEFAULT_N_HISTORY, WORKDAY_REGULARIZED_PARAMS
from utils.backtesting import build_training_rows
from utils.data_processing import (
    build_cutoff_map,
    dates_of_type,
    day_type,
    polish_holidays_set,
)
from utils.model import D1Model

MODEL_VERSION = "d1_absolute_v1"

# Konfiguracja per typ dnia -- ten sam zwyciezki uklad co `build_honest_fold_records`.
PER_DAY_TYPE = {
    "workday": {"n_history": 90, "model_params": WORKDAY_REGULARIZED_PARAMS},
    "saturday": {"n_history": DEFAULT_N_HISTORY["saturday"], "model_params": None},
    "sunday": {"n_history": DEFAULT_N_HISTORY["sunday"], "model_params": None},
}


def _varying_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if features[c].nunique(dropna=True) > 1]


def train_models(
    pit_history: pd.DataFrame,
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
    feature_set_name: str = "full",
    per_day_type: dict | None = None,
) -> dict[str, D1Model]:
    """Fit jeden `D1Model` na typ dnia na najnowszym rozliczonym oknie. Zwraca {day_type: model}
    (model pamieta swoje `feature_names_`). ``as_of_date`` wlacza filtr finalnosci targetu na
    puli dat treningowych (jak w backtescie). ``per_day_type`` mozna nadpisac (np. w testach z
    malym n_history)."""
    per_day_type = per_day_type or PER_DAY_TYPE
    models: dict[str, D1Model] = {}
    for dt, cfg in per_day_type.items():
        dates = dates_of_type(
            pit_history, dt, as_of_date=as_of_date, min_age_days=min_age_days
        )
        if len(dates) < cfg["n_history"]:
            continue  # za malo rozliczonej historii tego typu dnia -> pomijamy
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
    """Prognoza D-1 wszystkich kwadransow ``target_date`` (formulacja "absolute"). Wybiera model
    po typie dnia, uzywa jego zapisanych `feature_names_`. Zwraca append-only-gotowa ramke z
    metadanymi (decision_ts = cutoff 20:00 D-1, model_version, exec)."""
    holidays = polish_holidays_set([pd.Timestamp(target_date).year])
    dt_name = day_type(pd.Series([pd.Timestamp(target_date)]), holidays).iloc[0]
    if dt_name not in models:
        raise ValueError(f"brak wytrenowanego modelu dla typu dnia '{dt_name}'")
    model = models[dt_name]

    features, _, rows = build_training_rows(
        [target_date], pit_history, feature_set_name
    )
    if len(rows) == 0:
        raise ValueError(f"brak wierszy cech dla {target_date} w pit_history")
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
    """Dopisz prognozy do APPEND-ONLY magazynu (parquet). Klucz niezmiennosci:
    (date_cet, interval_index, decision_ts, model_version). Wiersze o kluczu juz obecnym sa
    POMIJANE (pierwsza zapisana prognoza jest niezmienna); zwraca liczbe faktycznie dopisanych."""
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