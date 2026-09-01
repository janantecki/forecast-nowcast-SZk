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
) -> pd.DataFrame:
    """``as_of_date`` opts into the SK settlement-finality filter (see
    ``data_processing.dates_of_type``) for the pool of candidate EVALUATION
    (target) dates: dates too young relative to ``as_of_date`` are excluded even
    if all 96 quarters are already non-null, because y_true must be a real
    settled value. Needed when the table is extended close to "now".

    ``prognoza_d_table`` (optional, (date_cet, interval_index, prognoza_d)) opts
    the CLIMATOLOGY BENCHMARK into ``data_processing.climatology_asof`` instead
    of the plain ``climatology_table``, and is REQUIRED when ``asof_labels`` is
    set. Climatology isn't a model feature under formulation="absolute" (the only
    formulation), only the reported benchmark.

    ``asof_labels`` (session 2026-08-27): builds each fold's TRAINING label with
    ``data_processing.build_training_target_asof`` relative to that fold's own
    D-1 decision time (``build_cutoff_map`` at ``cutoff_hour``), instead of using
    today's final ``TARGET_COL`` for every historical training row. For a target
    date X, X's most-recent predecessors (within ``min_age_days`` of X, typically
    D-1/D-2/D-3 for workday) had NO settled value at X's cutoff -- their today's
    TARGET_COL is a later D+4 revision that leaks. With ``asof_labels`` those rows
    fall back to the published prognoza_d proxy or are dropped; older rows keep
    the final value. EVALUATION and TRAINING date pools are decoupled: evaluation
    uses the settled-only pool (age filter), training draws from ALL prior
    fully-populated days and relabels them per-fold. ``y_test``/``y_true`` always
    stays the final ``TARGET_COL`` (evaluation is on settled days). prognoza_d is
    NEVER added to X. Per-fold label-source counts append to ``diagnostics_sink``
    when provided (a list); those counts must never become model features.

    Climatology's own window always equals ``n_history`` (session 2026-08-26): a
    model trained on n days must be scored against a benchmark whose window is
    also n days -- otherwise not apples-to-apples. So ``climatology_mae``/
    ``skill_score`` for one day_type differ across n_history.
    """
    model_params = model_params or {}
    if asof_labels and prognoza_d_table is None:
        raise ValueError("asof_labels=True wymaga prognoza_d_table")

    # Evaluation (target) dates: settled-only -- they provide final y_true.
    evaluation_dates = dates_of_type(
        pit_table, day_type_name, as_of_date=as_of_date, min_age_days=min_age_days
    )
    # Training-candidate dates: all fully-populated days of this type. Under
    # asof_labels each fold relabels its own recent members via prognoza_d, so
    # they must NOT be pre-dropped by the age filter (that is decoupled here from
    # evaluation eligibility). Without asof_labels this is the same list as the
    # evaluation pool (dates[:index] slicing is identical to <target filtering).
    training_candidate_dates = (
        dates_of_type(pit_table, day_type_name) if asof_labels else evaluation_dates
    )
    cutoff_map = build_cutoff_map(pd.Series(evaluation_dates), cutoff_hour=cutoff_hour) \
        if asof_labels else None

    # Climatology is always joined because it is the benchmark for every formulation.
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

    for index, target_date in enumerate(evaluation_dates):
        train_dates = select_rolling_instances(
            training_candidate_dates if asof_labels else evaluation_dates[:index],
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
            # Rebuild y_train as-of THIS fold's D-1 cutoff: recent predecessors of
            # target_date (age < min_age_days) get published prognoza_d instead of
            # today's possibly-revised TARGET_COL; older rows keep the final value.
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

        # asof_labels drops rows where neither final nor proxy label existed.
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
    """Concatenate walk-forward folds using each day_type's currently-validated
    best config (HANDOFF.md): workday at n_history=90 with
    config.WORKDAY_REGULARIZED_PARAMS, saturday/sunday at their
    DEFAULT_N_HISTORY. Unlike ``run_full_backtest`` (an unweighted
    DAY_TYPES x N_HISTORY_OPTIONS sweep), this is the reproducible builder for
    the single best-known fold set per slot -- no such builder previously
    existed in-repo (see HANDOFF.md cache ledger).

    Pass ``as_of_date`` (and optionally ``min_age_days``) to also apply the SK
    settlement-finality filter when ``pit_table`` has been extended close to
    "now" -- required for validating anything (like nowcast) against days near
    the present, where TARGET_COL may still be provisional.

    Pass ``prognoza_d_table`` to additionally use ``data_processing.climatology_asof``
    for the reported climatology benchmark instead of dropping recent days from it
    outright (see ``walk_forward_backtest`` docstring) -- recommended whenever the
    caller already has prognoza_d handy (e.g. from ``download_data.fetch_sk``).

    Pass ``per_day_type`` (``{day_type: {"n_history": int, "model_params": dict|None}}``)
    to override the validated defaults above -- e.g. from a notebook n_history switch.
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
    """Compare model with PSE D-1 and compute skill against climatology."""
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