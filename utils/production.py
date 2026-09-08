from __future__ import annotations

import logging
import os

import pandas as pd

from config import (
    CACHE_DIR,
    D1_FOLDS_CACHE_FILENAME,
    PUBLISH_D1_N_HISTORY_VARIANTS,
    TZ,
)
from config_models import NowcastInputs
from ml_config import MODEL_VERSION, NOWCAST_TRAIN_N_HISTORY, PER_DAY_TYPE
from utils import nowcast, post_process
from utils.backtesting import build_honest_fold_records, walk_forward_backtest
from utils.data_processing import dates_of_type, day_type_of
from utils.features import (
    assemble_nowcast_table,
    auto_history_days,
    build_nowcast_inputs,
    build_pit_table_cached,
    override_n_history,
)
from utils.inference import forecast_day, train_models

FOLD_KEY_COLUMNS = ["day_type", "n_history", "feature_set", "model_version", "cutoff_hour"]


def resolve_target_date(date_arg: str) -> str:
    """Resolve "today"/"tomorrow" in TZ, since the CI runner works in UTC.

    Calendar arithmetic on the naive date, not on the timestamp: adding 24h absolute
    misses on the days of the time change.

    :return: date as YYYY-MM-DD
    """
    today = pd.Timestamp(pd.Timestamp.now(tz=TZ).date())
    if date_arg in ("today", "dzis", "dzisiaj"):
        return today.strftime("%Y-%m-%d")
    if date_arg in ("tomorrow", "jutro"):
        return (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return pd.Timestamp(date_arg).strftime("%Y-%m-%d")


def _history_window(target_date: str, dt_target: str, d1_n: dict, nowcast_n: dict) -> str:
    days = auto_history_days(dt_target, d1_n, nowcast_n)
    return (pd.Timestamp(target_date) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")


def _with_live_fold(fold_records: pd.DataFrame, live_forecast: pd.DataFrame) -> pd.DataFrame:
    """Inject the live D-1 forecast as a fold row.

    The unsettled target day is filtered out of build_honest_fold_records, so the
    correction would otherwise have no base for it.

    :return: fold records including the target date
    """
    live_fold = live_forecast.rename(columns={"y_pred_d1": "y_pred"})[
        ["date_cet", "interval_index", "y_pred"]
    ]
    combined = (
        pd.concat([fold_records, live_fold], ignore_index=True)
        if not fold_records.empty
        else live_fold
    )
    return combined.drop_duplicates(["date_cet", "interval_index"], keep="last")


def nowcast_for_date(
    target_date: str,
    history_days: int | None = None,
    variant: str = "ols_ridge",
    cutoff_hour: int = 20,
    force_refresh_caches: bool = False,
    d1_n_history: int | dict | None = None,
    nowcast_n_history: int | dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """D-1 forecast of one day plus its live intraday correction, one n_history variant.

    :param history_days: calendar window to download, None picks it from the day type
    :param d1_n_history: override of the validated D-1 n_history (int or per day type)
    :param nowcast_n_history: override of the correction training window
    :return: D-1 forecast rows, live nowcast rows
    """
    target_date = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    d1_n = override_n_history(
        d1_n_history, {dt: cfg["n_history"] for dt, cfg in PER_DAY_TYPE.items()}
    )
    d1_config = {
        dt: {"n_history": d1_n[dt], "model_params": PER_DAY_TYPE[dt]["model_params"]}
        for dt in PER_DAY_TYPE
    }
    nowcast_n = override_n_history(nowcast_n_history, NOWCAST_TRAIN_N_HISTORY)
    dt_target = day_type_of(target_date)

    start = (
        (pd.Timestamp(target_date) - pd.Timedelta(days=history_days)).strftime("%Y-%m-%d")
        if history_days is not None
        else _history_window(target_date, dt_target, d1_n, nowcast_n)
    )
    pit_table = build_pit_table_cached(
        start, target_date, cutoff_hour=cutoff_hour, force_refresh=force_refresh_caches
    )
    inputs = build_nowcast_inputs(
        pit_table, target_date, cutoff_hour=cutoff_hour, force_refresh=force_refresh_caches
    )

    models = train_models(
        pit_table, as_of_date=target_date, feature_set_name="full", per_day_type=d1_config
    )
    if not models:
        raise RuntimeError("not enough settled history to train the D-1 models")
    d1_forecast = forecast_day(pit_table, target_date, models, cutoff_hour=cutoff_hour)

    fold_records = build_honest_fold_records(
        pit_table,
        as_of_date=target_date,
        prognoza_d_table=inputs.prognoza_d,
        asof_labels=True,
        per_day_type=d1_config,
    )
    nowcast_table = assemble_nowcast_table(
        pit_table, _with_live_fold(fold_records, d1_forecast), inputs
    )
    live_rows = nowcast.nowcast_live(
        nowcast_table,
        dt_target,
        target_date,
        nowcast_n[dt_target],
        variant=variant,
        asof_labels=True,
        prognoza_d_table=inputs.prognoza_d,
    )
    return d1_forecast, live_rows


def _variant_forecasts(
    pit_table: pd.DataFrame,
    target_date: str,
    dt_target: str,
    variants: list[int],
    cutoff_hour: int,
    exec_ts: pd.Timestamp,
) -> dict[int, pd.DataFrame]:
    """D-1 forecast of the target date for every published n_history variant.

    :return: n_history -> forecast rows, a variant short of history is skipped
    """
    forecasts: dict[int, pd.DataFrame] = {}
    for n_history in variants:
        override = {
            dt_target: {
                "n_history": n_history,
                "model_params": PER_DAY_TYPE[dt_target]["model_params"],
            }
        }
        models = train_models(pit_table, as_of_date=target_date, per_day_type=override)
        if dt_target not in models:
            logging.warning(
                "variant %dd: not enough settled %s history, skipping", n_history, dt_target
            )
            continue
        forecasts[n_history] = forecast_day(
            pit_table, target_date, models, cutoff_hour=cutoff_hour, exec_ts=exec_ts
        )
    return forecasts


def _cached_variant_folds(
    pit_table: pd.DataFrame,
    day_type_name: str,
    n_history: int,
    model_params: dict | None,
    as_of_date: str,
    prognoza_d: pd.DataFrame,
    cutoff_hour: int = 20,
    feature_set_name: str = "full",
) -> pd.DataFrame:
    """Settled D-1 folds of one variant, computing and caching only the missing dates.

    :return: date_cet, interval_index, y_pred for every eligible date
    """
    path = os.path.join(CACHE_DIR, D1_FOLDS_CACHE_FILENAME)
    cached = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()
    subset = (
        cached[
            (cached["day_type"] == day_type_name)
            & (cached["n_history"] == n_history)
            & (cached["feature_set"] == feature_set_name)
            & (cached["model_version"] == MODEL_VERSION)
            & (cached["cutoff_hour"] == cutoff_hour)
        ]
        if not cached.empty
        else pd.DataFrame()
    )

    eligible = dates_of_type(pit_table, day_type_name, as_of_date=as_of_date)
    have = set(subset["date_cet"]) if not subset.empty else set()
    missing = [date for date in eligible if date not in have]
    if missing:
        fresh = walk_forward_backtest(
            pit_table,
            day_type_name,
            n_history,
            feature_set_name,
            model_params=model_params,
            as_of_date=as_of_date,
            prognoza_d_table=prognoza_d,
            asof_labels=True,
            cutoff_hour=cutoff_hour,
            only_dates=missing,
        )
        if not fresh.empty:
            fresh = fresh[["date_cet", "interval_index", "y_pred"]].copy()
            fresh["day_type"] = day_type_name
            fresh["n_history"] = n_history
            fresh["feature_set"] = feature_set_name
            fresh["model_version"] = MODEL_VERSION
            fresh["cutoff_hour"] = cutoff_hour
            os.makedirs(CACHE_DIR, exist_ok=True)
            combined = pd.concat([cached, fresh], ignore_index=True).drop_duplicates(
                ["date_cet", "interval_index"] + FOLD_KEY_COLUMNS, keep="first"
            )
            combined.to_parquet(path)
            subset = pd.concat([subset, fresh], ignore_index=True)
    if subset.empty:
        return pd.DataFrame()
    folds = subset[subset["date_cet"].isin(set(eligible))]
    return folds[["date_cet", "interval_index", "y_pred"]].reset_index(drop=True)


def _variant_nowcast_boards(
    pit_table: pd.DataFrame,
    variant_forecasts: dict[int, pd.DataFrame],
    inputs: NowcastInputs,
    target_date: str,
    dt_target: str,
    nowcast_variant: str,
    cutoff_hour: int,
    exec_ts: pd.Timestamp,
) -> dict[int, pd.DataFrame]:
    """Live nowcast board per D-1 variant, each corrected against its own folds.

    :param exec_ts: "now" of the run, the board is cut at that timestamp
    :return: n_history -> nowcast board, a variant without a live nowcast is skipped
    """
    n_train = NOWCAST_TRAIN_N_HISTORY[dt_target]
    boards: dict[int, pd.DataFrame] = {}
    for n_history in sorted(variant_forecasts):
        folds = _cached_variant_folds(
            pit_table,
            dt_target,
            n_history,
            PER_DAY_TYPE[dt_target]["model_params"],
            target_date,
            inputs.prognoza_d,
            cutoff_hour=cutoff_hour,
        )
        nowcast_table = assemble_nowcast_table(
            pit_table, _with_live_fold(folds, variant_forecasts[n_history]), inputs
        )
        try:
            live_rows = nowcast.nowcast_live(
                nowcast_table,
                dt_target,
                target_date,
                n_train,
                variant=nowcast_variant,
                asof_labels=True,
                prognoza_d_table=inputs.prognoza_d,
            )
        except RuntimeError as exc:
            logging.warning(
                "nowcast of variant %dd unavailable (%s), correction stays 0", n_history, exc
            )
            continue
        boards[n_history] = nowcast.nowcast_board(live_rows, now_ts=exec_ts)
    return boards


def build_publish_frame(
    target_date: str = "today",
    history_days: int | None = None,
    cutoff_hour: int = 20,
    nowcast_variant: str = "ols_ridge",
    force_refresh_caches: bool = False,
) -> pd.DataFrame:
    """Build the dense per-interval frame published to Mongo.

    One row per interval with a forecast_d1_<n>/nowcast_<n> pair per variant. The nowcast
    correction is only computed for the current day. Intervals that already started are
    dropped, they stay frozen in the database.

    :param target_date: YYYY-MM-DD, "today" or "tomorrow"
    :return: frame ready for update_file_experimental, empty when there is nothing to send
    """
    target_date = resolve_target_date(target_date)
    exec_ts = pd.Timestamp.now(tz=TZ)
    today = exec_ts.strftime("%Y-%m-%d")
    if target_date < today:
        logging.info("publish %s: date in the past, forward-only, nothing to send", target_date)
        return pd.DataFrame()

    variants = PUBLISH_D1_N_HISTORY_VARIANTS
    dt_target = day_type_of(target_date)
    # one PIT window for the whole run: widest D-1 window + correction training window
    start = (
        (pd.Timestamp(target_date) - pd.Timedelta(days=history_days)).strftime("%Y-%m-%d")
        if history_days is not None
        else _history_window(
            target_date,
            dt_target,
            {dt_target: max(variants)},
            {dt_target: NOWCAST_TRAIN_N_HISTORY[dt_target]},
        )
    )
    pit_table = build_pit_table_cached(
        start, target_date, cutoff_hour=cutoff_hour, force_refresh=force_refresh_caches
    )

    variant_forecasts = _variant_forecasts(
        pit_table, target_date, dt_target, variants, cutoff_hour, exec_ts
    )
    boards: dict[int, pd.DataFrame] = {}
    if target_date == today and variant_forecasts:
        inputs = build_nowcast_inputs(
            pit_table, target_date, cutoff_hour=cutoff_hour, force_refresh=force_refresh_caches
        )
        boards = _variant_nowcast_boards(
            pit_table,
            variant_forecasts,
            inputs,
            target_date,
            dt_target,
            nowcast_variant=nowcast_variant,
            cutoff_hour=cutoff_hour,
            exec_ts=exec_ts,
        )

    df = post_process.build_d1_publish_rows(variant_forecasts)
    df = post_process.attach_nowcast(df, boards)
    df = post_process.add_required_columns_for_db(df, exec_ts)

    n_all = len(df)
    df = df[df["datetime_timezone"] > exec_ts]
    if len(df) < n_all:
        logging.info("forward-only: skipping %d started intervals", n_all - len(df))
    if df.empty:
        logging.info("nothing to send, every interval of the day already started")
        return df

    logging.info("publish %s: %s", target_date, post_process.summarize(df))
    return df
