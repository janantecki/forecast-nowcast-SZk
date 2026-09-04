import numpy as np
import pandas as pd

from config import (
    BASE_FORECAST_COL,
    DAY_TYPES,
    TARGET_COL,
)
from ml_config import (
    DEFAULT_N_HISTORY,
    N_HISTORY_OPTIONS,
    WORKDAY_REGULARIZED_PARAMS,
)
from utils.data_processing import (
    build_cutoff_map,
    build_training_target_asof,
    climatology_asof,
    climatology_table,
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
    feature_set_name: str,
    extra_exclude_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    rows = pit_table[pit_table["date_cet"].isin(dates)].copy()
    columns = feature_columns(feature_set_name, pit_table)
    if extra_exclude_cols:
        columns = [
            column for column in columns if column not in extra_exclude_cols
        ]
    features = rows[columns]
    target = rows[TARGET_COL]
    return features, target, rows


def compute_metrics(
    y_true,
    y_pred,
    mape_epsilon: float = 20.0,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_pred - y_true
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error**2))
    mask = np.abs(y_true) > mape_epsilon
    mape = (
        np.mean(np.abs(error[mask] / y_true[mask])) * 100
        if mask.any()
        else np.nan
    )
    return {
        "mae": mae,
        "rmse": rmse,
        "mape_guarded": mape,
        "mape_excluded_frac": 1 - mask.mean(),
        "n": len(y_true),
    }


def walk_forward_backtest(
    pit_table: pd.DataFrame,
    day_type_name: str,
    n_history: int,
    feature_set_name: str,
    model_params: dict | None = None,
    extra_exclude_cols: list[str] | None = None,
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
    prognoza_d_table: pd.DataFrame | None = None,
    asof_labels: bool = False,
    cutoff_hour: int = 20,
    diagnostics_sink: list | None = None,
    only_dates: list[str] | None = None,
) -> pd.DataFrame:
    model_params = model_params or {}
    if asof_labels and prognoza_d_table is None:
        raise ValueError("asof_labels=True wymaga prognoza_d_table")

    # ewaluacja: tylko doby rozliczone; trening (asof_labels): takze najswiezsze,
    # relabelowane per fold
    evaluation_dates = dates_of_type(
        pit_table, day_type_name, as_of_date=as_of_date, min_age_days=min_age_days
    )
    training_candidate_dates = (
        dates_of_type(pit_table, day_type_name) if asof_labels else evaluation_dates
    )
    if only_dates is not None:
        requested = {str(date) for date in only_dates}
        evaluation_dates = [date for date in evaluation_dates if date in requested]
    cutoff_map = build_cutoff_map(pd.Series(evaluation_dates), cutoff_hour=cutoff_hour) \
        if asof_labels else None

    if prognoza_d_table is not None:
        climatology_df = climatology_asof(
            pit_table,
            day_type_name,
            prognoza_d_table,
            n=n_history,
            min_age_days=min_age_days,
        )
    else:
        climatology_df = climatology_table(
            pit_table,
            day_type_name,
            n=n_history,
            as_of_date=as_of_date,
            min_age_days=min_age_days,
        )
    pit_table = pit_table.merge(
        climatology_df,
        on=["date_cet", "interval_index"],
        how="left",
    )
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

        x_train, y_train, train_rows = build_training_rows(
            train_dates,
            pit_table,
            feature_set_name,
            extra_exclude_cols,
        )
        x_test, _, test_rows = build_training_rows(
            [target_date],
            pit_table,
            feature_set_name,
            extra_exclude_cols,
        )

        label_source = None
        if asof_labels:
            # etykiety y_train odtworzone na moment cutoffu TEGO folda (swieze doby: proxy z prognoza_d)
            y_asof, label_source = build_training_target_asof(
                train_rows,
                prognoza_d_table,
                decision_ts=cutoff_map.loc[target_date],
                historical=True,
                min_age_days=min_age_days,
                return_source=True,
            )
            y_train = y_asof

        if (
            len(x_test) == 0
            or y_train.isna().all()
            or x_train.isna().all(axis=None)
        ):
            continue

        train_mask = y_train.notna()
        if diagnostics_sink is not None and asof_labels:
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
        fold["climatology"] = test_rows["climatology"].to_numpy(dtype=float)
        fold["day_type"] = day_type_name
        fold["n_history"] = n_history
        fold["feature_set"] = feature_set_name
        records.append(fold)

    return (
        pd.concat(records, ignore_index=True)
        if records
        else pd.DataFrame()
    )


def run_full_backtest(
    pit_table: pd.DataFrame,
    feature_set_name: str = "full",
) -> pd.DataFrame:
    all_folds = [
        walk_forward_backtest(
            pit_table,
            day_type_name,
            n_history,
            feature_set_name,
        )
        for day_type_name in DAY_TYPES
        for n_history in N_HISTORY_OPTIONS
    ]
    all_folds = [folds for folds in all_folds if not folds.empty]
    return (
        pd.concat(all_folds, ignore_index=True)
        if all_folds
        else pd.DataFrame()
    )


def build_honest_fold_records(
    pit_table: pd.DataFrame,
    feature_set_name: str = "full",
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
    prognoza_d_table: pd.DataFrame | None = None,
    asof_labels: bool = False,
    diagnostics_sink: list | None = None,
    per_day_type: dict | None = None,
) -> pd.DataFrame:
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
            feature_set_name,
            model_params=cfg["model_params"],
            as_of_date=as_of_date,
            min_age_days=min_age_days,
            prognoza_d_table=prognoza_d_table,
            asof_labels=asof_labels,
            diagnostics_sink=diagnostics_sink,
        )
        if not folds.empty:
            all_folds.append(folds)
    return pd.concat(all_folds, ignore_index=True) if all_folds else pd.DataFrame()


def compare_to_baseline(fold_records: pd.DataFrame) -> pd.DataFrame:
    from scipy import stats

    rows = []
    group_columns = [
        "day_type",
        "n_history",
        "feature_set",
    ]
    for keys, group in fold_records.groupby(group_columns):
        model_metrics = compute_metrics(group["y_true"], group["y_pred"])
        baseline_metrics = compute_metrics(
            group["y_true"],
            group["baseline_d1"],
        )

        climatology_mask = group["climatology"].notna()
        if climatology_mask.any():
            climatology_metrics = compute_metrics(
                group.loc[climatology_mask, "y_true"],
                group.loc[climatology_mask, "climatology"],
            )
            model_metrics_climatology = compute_metrics(
                group.loc[climatology_mask, "y_true"],
                group.loc[climatology_mask, "y_pred"],
            )
            climatology_mae = climatology_metrics["mae"]
            skill_score = (
                1
                - model_metrics_climatology["mae"] / climatology_mae
            )
        else:
            climatology_mae = np.nan
            skill_score = np.nan

        by_day = group.groupby("date_cet").apply(
            lambda day: np.mean(np.abs(day["y_pred"] - day["y_true"]))
            - np.mean(np.abs(day["baseline_d1"] - day["y_true"]))
        )
        if len(by_day) > 1 and by_day.std() > 0:
            t_statistic, p_value = stats.ttest_1samp(by_day, 0)
        else:
            t_statistic, p_value = np.nan, np.nan

        row = dict(zip(group_columns, keys))
        row.update(
            {
                "model_mae": model_metrics["mae"],
                "baseline_mae": baseline_metrics["mae"],
                "model_rmse": model_metrics["rmse"],
                "baseline_rmse": baseline_metrics["rmse"],
                "climatology_mae": climatology_mae,
                "skill_score": skill_score,
                "n_folds": len(by_day),
                "paired_t": t_statistic,
                "paired_p": p_value,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)