import numpy as np
import pandas as pd

from config_models import BASE_FORECAST_COL, TARGET_COL
from ml_config import DEFAULT_N_HISTORY, WORKDAY_REGULARIZED_PARAMS
from utils.data_processing import (
    build_cutoff_map,
    build_training_target_asof,
    dates_of_type,
    feature_columns,
)
from utils.model import make_model


def select_rolling_instances(
    available_dates_sorted: list[str],
    target_date: str,
    n: int,
) -> list[str] | None:
    past_dates = [date for date in available_dates_sorted if date < target_date]
    if len(past_dates) < n:
        return None
    return past_dates[-n:]


def build_training_rows(
    dates: list[str],
    pit_table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    rows = pit_table[pit_table["date_cet"].isin(dates)].copy()
    features = rows[feature_columns(pit_table)]
    target = rows[TARGET_COL]
    return features, target, rows


def walk_forward_backtest(
    pit_table: pd.DataFrame,
    day_type_name: str,
    n_history: int,
    prognoza_d_table: pd.DataFrame,
    model_params: dict | None = None,
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
    cutoff_hour: int = 20,
    diagnostics_sink: list | None = None,
    only_dates: list[str] | None = None,
) -> pd.DataFrame:
    """Out-of-sample D-1 predictions, one fold per settled delivery date.

    Training labels are rebuilt as of each fold's cutoff: settled days keep the final
    value, fresher days fall back to the published prognoza_d.

    :param prognoza_d_table: PSE intraday forecast (date_cet, interval_index, prognoza_d)
    :param only_dates: restrict evaluation to these dates, training pool stays full
    :param diagnostics_sink: list collecting per-fold label-source counts
    :return: date_cet, interval_index, y_true, y_pred, baseline_d1, day_type, n_history
    """
    model_params = model_params or {}

    # evaluation: settled days only; training pool: also the freshest days, relabelled per fold
    evaluation_dates = dates_of_type(
        pit_table, day_type_name, as_of_date=as_of_date, min_age_days=min_age_days
    )
    training_candidate_dates = dates_of_type(pit_table, day_type_name)
    if only_dates is not None:
        requested = {str(date) for date in only_dates}
        evaluation_dates = [date for date in evaluation_dates if date in requested]
    cutoff_map = build_cutoff_map(pd.Series(evaluation_dates), cutoff_hour=cutoff_hour)

    records = []

    for target_date in evaluation_dates:
        # pula treningowa pelna (sprzed filtra only_dates); daty >= target odcina
        # select_rolling_instances
        train_dates = select_rolling_instances(
            training_candidate_dates,
            target_date,
            n_history,
        )
        if train_dates is None:
            continue
        assert all(date < target_date for date in train_dates), (
            f"leakage: data treningowa >= target {target_date}"
        )

        x_train, y_train, train_rows = build_training_rows(train_dates, pit_table)
        x_test, _, test_rows = build_training_rows([target_date], pit_table)

        # y_train rebuilt as of THIS fold's cutoff (fresh days: proxy from prognoza_d)
        y_train, label_source = build_training_target_asof(
            train_rows,
            prognoza_d_table,
            decision_ts=cutoff_map.loc[target_date],
            historical=True,
            min_age_days=min_age_days,
            return_source=True,
        )

        if (
            len(x_test) == 0
            or y_train.isna().all()
            or x_train.isna().all(axis=None)
        ):
            continue

        train_mask = y_train.notna()
        if diagnostics_sink is not None:
            src_kept = label_source[train_mask]
            diagnostics_sink.append({
                "date_cet": target_date,
                "day_type": day_type_name,
                "n_history": n_history,
                "n_train_total": int(len(y_train)),
                "n_train_final": int((src_kept == "final").sum()),
                "n_train_proxy": int((src_kept == "proxy").sum()),
                "n_train_dropped": int((~train_mask).sum()),
            })
        x_train, y_train = x_train[train_mask], y_train[train_mask]
        if len(x_train) == 0:
            continue

        varying_columns = [
            column
            for column in x_train.columns
            if x_train[column].nunique(dropna=True) > 1
        ]
        if not varying_columns:
            continue
        x_train = x_train[varying_columns]
        x_test = x_test[varying_columns]

        assert not y_train.isna().any(), "y_train zawiera NaN po maskowaniu -- blad logiki as-of"
        model = make_model(**model_params).fit(x_train, y_train)
        y_pred_raw = model.predict(x_test)
        y_pred = np.asarray(y_pred_raw, dtype=float)
        if np.isnan(y_pred).any():
            continue

        fold = test_rows[["date_cet", "interval_index"]].copy()
        fold["y_true"] = test_rows[TARGET_COL].to_numpy(dtype=float)
        fold["y_pred"] = y_pred
        fold["baseline_d1"] = test_rows[BASE_FORECAST_COL].to_numpy(dtype=float)
        fold["day_type"] = day_type_name
        fold["n_history"] = n_history
        records.append(fold)

    return (
        pd.concat(records, ignore_index=True)
        if records
        else pd.DataFrame()
    )


def build_honest_fold_records(
    pit_table: pd.DataFrame,
    prognoza_d_table: pd.DataFrame,
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
    diagnostics_sink: list | None = None,
    per_day_type: dict | None = None,
) -> pd.DataFrame:
    """Walk-forward folds of the validated D-1 setup, the training base of the nowcast.

    :param per_day_type: n_history and model_params per day type, defaults to the
        validated production setup
    :return: concatenated folds of every day type
    """
    per_day_type = per_day_type or {
        "workday": {"n_history": 90, "model_params": WORKDAY_REGULARIZED_PARAMS},
        "saturday": {"n_history": DEFAULT_N_HISTORY["saturday"], "model_params": None},
        "sunday": {"n_history": DEFAULT_N_HISTORY["sunday"], "model_params": None},
    }
    all_folds = []
    for day_type_name, cfg in per_day_type.items():
        folds = walk_forward_backtest(
            pit_table,
            day_type_name,
            cfg["n_history"],
            model_params=cfg["model_params"],
            as_of_date=as_of_date,
            min_age_days=min_age_days,
            prognoza_d_table=prognoza_d_table,
            diagnostics_sink=diagnostics_sink,
        )
        if not folds.empty:
            all_folds.append(folds)
    return pd.concat(all_folds, ignore_index=True) if all_folds else pd.DataFrame()
