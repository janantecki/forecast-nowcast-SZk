import argparse
import json
import logging
import math
import os

import pandas as pd

from PyXoog.mongo_db import connect_client_file, update_file_experimental

from config import (
    BPKD_ASOF_CACHE_FILENAME,
    CACHE_DIR,
    PK5_ASOF_CACHE_FILENAME,
    PUBLISH_D1_N_HISTORY_VARIANTS,
    TZ,
    mongo_update_config,
)
from config_models import (
    DAY_TYPES,
    INTRADAY_FORECAST_COL,
    BacktestConfiguration,
    DatesConfiguration,
)
from ml_config import (
    DEFAULT_BACKTEST_CONFIGURATION,
    MODEL_VERSION,
    NOWCAST_TRAIN_N_HISTORY,
    PER_DAY_TYPE,
)
from utils import nowcast
from utils import post_process
from utils.backtesting import (
    build_honest_fold_records,
    compare_to_baseline,
    walk_forward_backtest,
)
from utils.data_processing import (
    create_pit_feature_table,
    dates_of_type,
    day_type,
    polish_holidays_set,
)
from utils.download_data import (
    download_model_inputs,
    fetch_bpkd,
    fetch_ida_auctions,
    fetch_pk5,
    fetch_redoze,
    fetch_sk,
)
from utils.inference import (
    append_forecasts,
    forecast_day,
    train_models,
)
from utils.model import D1Model

MODELS_DIR = "models"


def _prognoza_d_table(date_min: str, date_max: str) -> pd.DataFrame:
    df_sk = fetch_sk(date_min, date_max)
    prognoza_d = df_sk[["date_cet", "interval_index", INTRADAY_FORECAST_COL]].copy()
    prognoza_d["date_cet"] = prognoza_d["date_cet"].astype(str)
    prognoza_d["interval_index"] = prognoza_d["interval_index"].astype(int)
    return prognoza_d.rename(columns={INTRADAY_FORECAST_COL: "prognoza_d"})


def _load_or_build_asof(pit_table, filename, builder, fetcher, loader, force=False):
    path = os.path.join(CACHE_DIR, filename)
    if os.path.exists(path) and not force:
        return loader(filename)
    grid = pit_table[["date_cet", "interval_index", "datetime_timezone"]].drop_duplicates()
    raw = fetcher(pit_table["date_cet"].min(), pit_table["date_cet"].max())
    asof = builder(raw, grid)
    asof.to_parquet(path)
    return asof


def _model_path(day_type_name: str) -> str:
    return os.path.join(MODELS_DIR, f"last_model_{day_type_name}.pkl")


def build_pit_feature_table(
    start: str,
    end: str,
    cutoff_hour: int = 20,
) -> pd.DataFrame:
    downloaded_data = download_model_inputs(start, end)
    return create_pit_feature_table(downloaded_data, cutoff_hour=cutoff_hour)


def build_pit_feature_table_cached(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    force_refresh: bool = False,
) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(
        CACHE_DIR,
        f"pit_features_{start}_{end}_{cutoff_hour}.parquet",
    )
    if os.path.exists(cache_path) and not force_refresh:
        return pd.read_parquet(cache_path)

    pit_table = build_pit_feature_table(
        start,
        end,
        cutoff_hour=cutoff_hour,
    )
    pit_table.to_parquet(cache_path)
    return pit_table


def run_configured_backtest(
    pit_table: pd.DataFrame,
    backtest_configuration: BacktestConfiguration,
) -> pd.DataFrame:
    all_folds = [
        walk_forward_backtest(
            pit_table,
            day_type_name,
            n_history,
            backtest_configuration.feature_set_name,
        )
        for day_type_name in backtest_configuration.day_types
        for n_history in backtest_configuration.n_history_options
    ]
    all_folds = [folds for folds in all_folds if not folds.empty]
    return (
        pd.concat(all_folds, ignore_index=True)
        if all_folds
        else pd.DataFrame()
    )


def process_analysis(
    dates_configuration: DatesConfiguration,
    backtest_configuration: BacktestConfiguration = DEFAULT_BACKTEST_CONFIGURATION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
   
    pit_table = build_pit_feature_table_cached(
        dates_configuration.start,
        dates_configuration.end,
        cutoff_hour=dates_configuration.cutoff_hour,
        force_refresh=dates_configuration.force_refresh,
    )
    fold_records = run_configured_backtest(
        pit_table,
        backtest_configuration,
    )
    comparison = (
        compare_to_baseline(fold_records)
        if not fold_records.empty
        else pd.DataFrame()
    )
    return pit_table, fold_records, comparison


def train(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    force_refresh: bool = False,
    feature_set: str = "full",
) -> None:
    
    pit_table = build_pit_feature_table_cached(
        start, end, cutoff_hour=cutoff_hour, force_refresh=force_refresh
    )
    pit_table["interval_index"] = pit_table["interval_index"].astype(int)
    models = train_models(pit_table, as_of_date=end, feature_set_name=feature_set)
    if not models:
        raise RuntimeError("za malo rozliczonej historii do treningu jakiegokolwiek typu dnia")
    os.makedirs(MODELS_DIR, exist_ok=True)
    for day_type_name, model in models.items():
        model.save(_model_path(day_type_name))
    summary = {
        "model_version": MODEL_VERSION,
        "trained_day_types": sorted(models),
        "as_of": str(end),
        "feature_set": feature_set,
        "n_features": {dt: len(m.feature_names_ or []) for dt, m in models.items()},
    }
    with open(os.path.join(MODELS_DIR, "last_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"trained + saved {sorted(models)} -> {MODELS_DIR}/ (version {MODEL_VERSION})")


def predict(
    target_date: str,
    history_days: int = 14,
    cutoff_hour: int = 20,
    feature_set: str = "full",
    store_path: str | None = None,
) -> None:
    store_path = store_path or os.path.join(CACHE_DIR, "forecasts_appendonly.parquet")
    start = (pd.Timestamp(target_date) - pd.Timedelta(days=history_days)).strftime("%Y-%m-%d")
    pit_table = build_pit_feature_table(start, target_date, cutoff_hour=cutoff_hour)
    pit_table["interval_index"] = pit_table["interval_index"].astype(int)

    models = {
        dt: D1Model.load(_model_path(dt))
        for dt in PER_DAY_TYPE
        if os.path.exists(_model_path(dt))
    }
    if not models:
        raise RuntimeError("brak zapisanych modeli -- uruchom `train` najpierw")

    exec_ts = pd.Timestamp.now(tz=TZ)
    forecasts = forecast_day(
        pit_table, target_date, models,
        feature_set_name=feature_set, cutoff_hour=cutoff_hour, exec_ts=exec_ts,
    )
    n_appended = append_forecasts(forecasts, store_path)
    print(
        f"forecast {target_date} ({forecasts['day_type'].iloc[0]}): "
        f"{len(forecasts)} intervals, appended {n_appended} -> {store_path}"
    )


def nowcast_backtest(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    variant: str = "ols_ridge",
    force_refresh_caches: bool = False,
    store_path: str | None = None,
) -> pd.DataFrame:
    
    store_path = store_path or os.path.join(CACHE_DIR, "nowcast_folds.parquet")

    pit = build_pit_feature_table_cached(
        start, end, cutoff_hour=cutoff_hour, force_refresh=force_refresh_caches
    )
    pit["interval_index"] = pit["interval_index"].astype(int)
    date_min = pit["date_cet"].min()

    prognoza_d = _prognoza_d_table(date_min, end)
    fold_records = build_honest_fold_records(
        pit, as_of_date=end, prognoza_d_table=prognoza_d, asof_labels=True
    )
    if fold_records.empty:
        raise RuntimeError("brak out-of-sample foldow D-1 -- za malo rozliczonej historii")

    bpkd_asof = _load_or_build_asof(
        pit,
        BPKD_ASOF_CACHE_FILENAME,
        lambda raw, grid: nowcast.build_bpkd_asof_table(raw, grid, cutoff_hour=cutoff_hour),
        fetch_bpkd,
        nowcast.load_bpkd_intraday_cache,
        force=force_refresh_caches,
    )
    pk5_asof = _load_or_build_asof(
        pit,
        PK5_ASOF_CACHE_FILENAME,
        lambda raw, grid: nowcast.build_pk5_asof_table(raw, grid, cutoff_hour=cutoff_hour),
        fetch_pk5,
        nowcast.load_pk5_intraday_cache,
        force=force_refresh_caches,
    )
    ida_table = nowcast.prepare_ida_table(fetch_ida_auctions(date_min, end))
    redoze_table = fetch_redoze(date_min, end)

    nowcast_table = nowcast.build_nowcast_table(
        pit,
        fold_records,
        bpkd_asof,
        prognoza_d,
        ida_table=ida_table,
        pk5_asof=pk5_asof,
        redoze_table=redoze_table,
    )

    variants = ["static"] if variant == "static" else ["static", variant]
    all_folds = []
    for day_type_name in DAY_TYPES:
        n_history = NOWCAST_TRAIN_N_HISTORY[day_type_name]
        for v in variants:
            f = nowcast.walk_forward_nowcast_backtest(
                nowcast_table,
                day_type_name,
                n_history,
                variant=v,
                asof_labels=True,
                prognoza_d_table=prognoza_d,
            )
            if not f.empty:
                f = f.copy()
                f["run"] = v
                all_folds.append(f)
    if not all_folds:
        raise RuntimeError("nowcast backtest nie zwrocil zadnych foldow")
    folds = pd.concat(all_folds, ignore_index=True)
    folds.to_parquet(store_path)

    chosen = folds[folds["run"] == variant]
    print(f"\n=== nowcast backtest [{start} .. {end}] variant={variant} ===")
    print(f"foldy -> {store_path}  (n={len(folds)})")
    print("\nMAE per horyzont (nowcast vs moj static D-1 vs PSE d-1):")
    print(nowcast.nowcast_metrics_by_lead(chosen).to_string(index=False))
    sig = nowcast.nowcast_day_to_day_significance(chosen)
    print(
        f"\ndzien-do-dnia (0-inf min): n_days={sig['n_days']}, "
        f"mean_delta_mae={sig['mean_delta_mae']:.3f} (ujemne = nowcast lepszy), "
        f"paired_p={sig['paired_p']:.4f}"
    )
    return folds


def _override_n_history(override, native: dict) -> dict:
    if override is None:
        return dict(native)
    if isinstance(override, dict):
        return {dt: override.get(dt, native[dt]) for dt in native}
    return {dt: int(override) for dt in native}


# Kalendarzowych dni na 1 dzien danego typu (z zapasem na swieta/rozliczenie): workday ~5/7
# tygodnia (mniej przez swieta -> wiekszy mnoznik), weekend dokladnie 1/tydzien = 7.
_CAL_PER_TYPE_DAY = {"workday": 1.6, "saturday": 7.2, "sunday": 7.2}


def _auto_history_days(day_type_name: str, d1_n: dict, nowcast_n: dict, buffer_days: int = 10) -> int:
    needed = d1_n[day_type_name] + nowcast_n[day_type_name]
    return int(math.ceil(needed * _CAL_PER_TYPE_DAY[day_type_name])) + buffer_days


def nowcast_today(
    target_date: str,
    history_days: int | None = None,
    variant: str = "ols_ridge",
    cutoff_hour: int = 20,
    force_refresh_caches: bool = False,
    d1_n_history=None,
    nowcast_n_history=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_date = pd.Timestamp(target_date).strftime("%Y-%m-%d")

    # n_history per typ dnia -- natywne (D-1: workday 90 / weekend 15), z opcja nadpisania
    d1_n = _override_n_history(
        d1_n_history, {dt: cfg["n_history"] for dt, cfg in PER_DAY_TYPE.items()}
    )
    d1_config = {
        dt: {"n_history": d1_n[dt], "model_params": PER_DAY_TYPE[dt]["model_params"]}
        for dt in PER_DAY_TYPE
    }
    nowcast_n = _override_n_history(nowcast_n_history, NOWCAST_TRAIN_N_HISTORY)

    # okno pobierania: None -> auto z typu dnia target i (d1_n + nowcast_n) tego typu
    dt_target = day_type(
        pd.Series([pd.Timestamp(target_date)]),
        polish_holidays_set([pd.Timestamp(target_date).year]),
    ).iloc[0]
    if history_days is None:
        history_days = _auto_history_days(dt_target, d1_n, nowcast_n)

    start = (pd.Timestamp(target_date) - pd.Timedelta(days=history_days)).strftime("%Y-%m-%d")
    pit = build_pit_feature_table_cached(
        start, target_date, cutoff_hour=cutoff_hour, force_refresh=force_refresh_caches
    )
    pit["interval_index"] = pit["interval_index"].astype(int)
    pit["date_cet"] = pit["date_cet"].astype(str)
    date_min = pit["date_cet"].min()

    prognoza_d = _prognoza_d_table(date_min, target_date)

    # rozliczone foldy D-1 (out-of-sample, etykiety as-of) -- baza treningowa korekty nowcast
    fold_records = build_honest_fold_records(
        pit, as_of_date=target_date, prognoza_d_table=prognoza_d, asof_labels=True,
        per_day_type=d1_config,
    )

    # zywa prognoza D-1 dla target_date jako wiersz fold: nierozliczony target nie wejdzie do
    # build_honest_fold_records (filtr finalnosci), wiec wstrzykujemy go osobno
    models = train_models(
        pit, as_of_date=target_date, feature_set_name="full", per_day_type=d1_config
    )
    if not models:
        raise RuntimeError("za malo rozliczonej historii do treningu modeli D-1")
    today_d1 = forecast_day(pit, target_date, models, cutoff_hour=cutoff_hour)
    today_fold = today_d1.rename(columns={"y_pred_d1": "y_pred"})[
        ["date_cet", "interval_index", "y_pred"]
    ]
    fold_records = (
        pd.concat([fold_records, today_fold], ignore_index=True)
        if not fold_records.empty else today_fold
    ).drop_duplicates(["date_cet", "interval_index"], keep="last")

    bpkd_asof = _load_or_build_asof(
        pit, BPKD_ASOF_CACHE_FILENAME,
        lambda raw, grid: nowcast.build_bpkd_asof_table(raw, grid, cutoff_hour=cutoff_hour),
        fetch_bpkd, nowcast.load_bpkd_intraday_cache, force=force_refresh_caches,
    )
    pk5_asof = _load_or_build_asof(
        pit, PK5_ASOF_CACHE_FILENAME,
        lambda raw, grid: nowcast.build_pk5_asof_table(raw, grid, cutoff_hour=cutoff_hour),
        fetch_pk5, nowcast.load_pk5_intraday_cache, force=force_refresh_caches,
    )
    ida_table = nowcast.prepare_ida_table(fetch_ida_auctions(date_min, target_date))
    redoze_table = fetch_redoze(date_min, target_date)

    nowcast_table = nowcast.build_nowcast_table(
        pit, fold_records, bpkd_asof, prognoza_d,
        ida_table=ida_table, pk5_asof=pk5_asof, redoze_table=redoze_table,
    )

    dt_name = today_d1["day_type"].iloc[0]
    n_history = nowcast_n[dt_name]
    live_rows = nowcast.nowcast_live(
        nowcast_table, dt_name, target_date, n_history,
        variant=variant, asof_labels=True, prognoza_d_table=prognoza_d,
    )
    return today_d1, live_rows


D1_FOLDS_CACHE_FILENAME = "d1_folds_variants.parquet"


def _d1_variant_forecast_rows(
    pit: pd.DataFrame,
    target_date: str,
    dt_target: str,
    variants: list[int],
    cutoff_hour: int,
    exec_ts: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    variant_forecasts: dict[int, pd.DataFrame] = {}
    for n_history in variants:
        override = {
            dt_target: {
                "n_history": n_history,
                "model_params": PER_DAY_TYPE[dt_target]["model_params"],
            }
        }
        models = train_models(pit, as_of_date=target_date, per_day_type=override)
        if dt_target not in models:
            print(
                f"[warn] wariant {n_history}d: za malo rozliczonej historii "
                f"typu '{dt_target}' -- pomijam"
            )
            continue
        variant_forecasts[n_history] = forecast_day(
            pit, target_date, models, cutoff_hour=cutoff_hour, exec_ts=exec_ts
        )
    wide = post_process.build_d1_publish_rows(variant_forecasts)
    return wide, variant_forecasts


def _cached_variant_folds(
    pit: pd.DataFrame,
    day_type_name: str,
    n_history: int,
    model_params: dict | None,
    as_of_date: str,
    prognoza_d: pd.DataFrame,
    cutoff_hour: int = 20,
    feature_set_name: str = "full",
) -> pd.DataFrame:
    path = os.path.join(CACHE_DIR, D1_FOLDS_CACHE_FILENAME)
    key_columns = ["day_type", "n_history", "feature_set", "model_version", "cutoff_hour"]
    cached = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()
    if cached.empty:
        subset = pd.DataFrame()
    else:
        subset = cached[
            (cached["day_type"] == day_type_name)
            & (cached["n_history"] == n_history)
            & (cached["feature_set"] == feature_set_name)
            & (cached["model_version"] == MODEL_VERSION)
            & (cached["cutoff_hour"] == cutoff_hour)
        ]

    eligible = dates_of_type(pit, day_type_name, as_of_date=as_of_date)
    have = set(subset["date_cet"]) if not subset.empty else set()
    missing = [date for date in eligible if date not in have]
    if missing:
        fresh = walk_forward_backtest(
            pit, day_type_name, n_history, feature_set_name,
            model_params=model_params, as_of_date=as_of_date,
            prognoza_d_table=prognoza_d, asof_labels=True,
            cutoff_hour=cutoff_hour, only_dates=missing,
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
                ["date_cet", "interval_index"] + key_columns, keep="first"
            )
            combined.to_parquet(path)
            subset = pd.concat([subset, fresh], ignore_index=True)
    if subset.empty:
        return pd.DataFrame()
    folds = subset[subset["date_cet"].isin(set(eligible))]
    return folds[["date_cet", "interval_index", "y_pred"]].reset_index(drop=True)


def _variant_nowcast_boards(
    pit: pd.DataFrame,
    variant_forecasts: dict[int, pd.DataFrame],
    target_date: str,
    dt_target: str,
    nowcast_variant: str,
    cutoff_hour: int,
    exec_ts: pd.Timestamp,
    force_refresh: bool,
) -> dict[int, pd.DataFrame]:
    date_min = pit["date_cet"].min()
    prognoza_d = _prognoza_d_table(date_min, target_date)
    bpkd_asof = _load_or_build_asof(
        pit, BPKD_ASOF_CACHE_FILENAME,
        lambda raw, grid: nowcast.build_bpkd_asof_table(raw, grid, cutoff_hour=cutoff_hour),
        fetch_bpkd, nowcast.load_bpkd_intraday_cache, force=force_refresh,
    )
    pk5_asof = _load_or_build_asof(
        pit, PK5_ASOF_CACHE_FILENAME,
        lambda raw, grid: nowcast.build_pk5_asof_table(raw, grid, cutoff_hour=cutoff_hour),
        fetch_pk5, nowcast.load_pk5_intraday_cache, force=force_refresh,
    )
    ida_table = nowcast.prepare_ida_table(fetch_ida_auctions(date_min, target_date))
    redoze_table = fetch_redoze(date_min, target_date)

    n_train = NOWCAST_TRAIN_N_HISTORY[dt_target]
    now_ts = exec_ts  # widok "na teraz" (publish liczy nowcast tylko dla doby biezacej)

    boards: dict[int, pd.DataFrame] = {}
    for n_history in sorted(variant_forecasts):
        folds = _cached_variant_folds(
            pit, dt_target, n_history,
            PER_DAY_TYPE[dt_target]["model_params"],
            target_date, prognoza_d, cutoff_hour=cutoff_hour,
        )
        today_fold = variant_forecasts[n_history].rename(columns={"y_pred_d1": "y_pred"})[
            ["date_cet", "interval_index", "y_pred"]
        ]
        folds = (
            pd.concat([folds, today_fold], ignore_index=True)
            if not folds.empty else today_fold
        ).drop_duplicates(["date_cet", "interval_index"], keep="last")
        nowcast_table = nowcast.build_nowcast_table(
            pit, folds, bpkd_asof, prognoza_d,
            ida_table=ida_table, pk5_asof=pk5_asof, redoze_table=redoze_table,
        )
        try:
            live_rows = nowcast.nowcast_live(
                nowcast_table, dt_target, target_date, n_train,
                variant=nowcast_variant, asof_labels=True, prognoza_d_table=prognoza_d,
            )
        except RuntimeError as exc:
            print(f"[warn] nowcast wariantu {n_history}d niedostepny ({exc}) -- korekta 0")
            continue
        boards[n_history] = nowcast.nowcast_board(live_rows, now_ts=now_ts)
    return boards


def _resolve_target_date(date_arg: str) -> str:
    # "today"/"tomorrow" w strefie TZ (runner CI chodzi w UTC); arytmetyka na naiwnej
    # dacie kalendarzowej, nie timestampie -- +24h absolutne myli sie w doby zmiany czasu
    today = pd.Timestamp(pd.Timestamp.now(tz=TZ).date())
    if date_arg in ("today", "dzis", "dzisiaj"):
        return today.strftime("%Y-%m-%d")
    if date_arg in ("tomorrow", "jutro"):
        return (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return pd.Timestamp(date_arg).strftime("%Y-%m-%d")


def publish_forecasts(
    target_date: str = "today",
    history_days: int | None = None,
    cutoff_hour: int = 20,
    nowcast_variant: str = "ols_ridge",
    force_refresh_caches: bool = False,
    dry_run: bool = False,
) -> pd.DataFrame:
    target_date = _resolve_target_date(target_date)
    variants = PUBLISH_D1_N_HISTORY_VARIANTS
    exec_ts = pd.Timestamp.now(tz=TZ)
    today = exec_ts.strftime("%Y-%m-%d")
    if target_date < today:
        logging.info("publish %s: date in the past, forward-only publishing, nothing to send", target_date)
        return pd.DataFrame()

    dt_target = day_type(
        pd.Series([pd.Timestamp(target_date)]),
        polish_holidays_set([pd.Timestamp(target_date).year]),
    ).iloc[0]
    # one PIT window for the whole publish: widest D-1 window + correction training window
    if history_days is None:
        history_days = _auto_history_days(
            dt_target,
            {dt_target: max(variants)},
            {dt_target: NOWCAST_TRAIN_N_HISTORY[dt_target]},
        )
    start = (pd.Timestamp(target_date) - pd.Timedelta(days=history_days)).strftime("%Y-%m-%d")
    pit = build_pit_feature_table_cached(
        start, target_date, cutoff_hour=cutoff_hour, force_refresh=force_refresh_caches
    )
    pit["interval_index"] = pit["interval_index"].astype(int)
    pit["date_cet"] = pit["date_cet"].astype(str)

    d1_rows, variant_forecasts = _d1_variant_forecast_rows(
        pit, target_date, dt_target, variants, cutoff_hour=cutoff_hour, exec_ts=exec_ts
    )

    boards: dict[int, pd.DataFrame] = {}
    if target_date == today and variant_forecasts:
        boards = _variant_nowcast_boards(
            pit, variant_forecasts, target_date, dt_target,
            nowcast_variant=nowcast_variant, cutoff_hour=cutoff_hour,
            exec_ts=exec_ts, force_refresh=force_refresh_caches,
        )

    df = post_process.attach_nowcast(d1_rows, boards)
    df = post_process.add_required_columns_for_db(df, exec_ts)

    n_all = len(df)
    # forward-only: already started intervals stay frozen in the database
    df = df[df["datetime_timezone"] > exec_ts]
    if len(df) < n_all:
        logging.info("forward-only publishing: skipping %d started intervals", n_all - len(df))
    if df.empty:
        logging.info("nothing to send, all intervals of the day already started")
        return df

    logging.info("publish %s: %s", target_date, post_process.summarize(df))

    if dry_run:
        out_path = os.path.join(CACHE_DIR, f"publish_dryrun_{target_date}.parquet")
        df.to_parquet(out_path)
        logging.info("dry run, no Mongo write, frame saved to %s", out_path)
        return df

    fs, collection = connect_client_file(mongo_config_files=mongo_update_config)
    update_file_experimental(
        mongo_config_files=mongo_update_config,
        df=df,
        fs=fs,
        collection=collection,
    )
    logging.info(
        "sent %d rows to %s/%s",
        len(df), mongo_update_config.database_name, mongo_update_config.file_name,
    )
    return df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SZK pipeline: backtest / train / predict.",
    )
    sub = parser.add_subparsers(dest="command", required=True, help="run mode")

    p_bt = sub.add_parser("backtest", help="walk-forward backtest over [start, end]")
    p_bt.add_argument("start", help="first delivery date (YYYY-MM-DD)")
    p_bt.add_argument("end", help="last delivery date (YYYY-MM-DD)")
    p_bt.add_argument("--cutoff-hour", type=int, default=20)
    p_bt.add_argument("--force-refresh", action="store_true")
    p_bt.add_argument("--feature-set", default="full")

    p_tr = sub.add_parser("train", help="fit + save per-day-type D-1 models over [start, end]")
    p_tr.add_argument("start", help="first delivery date (YYYY-MM-DD)")
    p_tr.add_argument("end", help="last delivery date (YYYY-MM-DD)")
    p_tr.add_argument("--cutoff-hour", type=int, default=20)
    p_tr.add_argument("--force-refresh", action="store_true")
    p_tr.add_argument("--feature-set", default="full")

    p_pr = sub.add_parser("predict", help="forecast one delivery day from saved models")
    p_pr.add_argument("date", help="target delivery date (YYYY-MM-DD)")
    p_pr.add_argument("--history-days", type=int, default=14)
    p_pr.add_argument("--cutoff-hour", type=int, default=20)
    p_pr.add_argument("--feature-set", default="full")

    p_nc = sub.add_parser(
        "nowcast", help="walk-forward intraday nowcast backtest over [start, end]"
    )
    p_nc.add_argument("start", help="first delivery date (YYYY-MM-DD)")
    p_nc.add_argument("end", help="last delivery date (YYYY-MM-DD)")
    p_nc.add_argument("--cutoff-hour", type=int, default=20)
    p_nc.add_argument(
        "--variant",
        default="ols_ridge",
        help="nowcast correction variant (default: ols_ridge, the validated best)",
    )
    p_nc.add_argument(
        "--force-refresh-caches",
        action="store_true",
        help="rebuild PIT + as-of BPKD/PK5 caches from source",
    )

    p_pub = sub.add_parser(
        "publish",
        help="send dense per-interval rows (D-1 variants + nowcast) to Mongo (Power BI)",
    )
    p_pub.add_argument(
        "date",
        nargs="?",
        default="today",
        help="target delivery date: YYYY-MM-DD, 'today' (default) or 'tomorrow'",
    )
    p_pub.add_argument("--history-days", type=int, default=None)
    p_pub.add_argument("--cutoff-hour", type=int, default=20)
    p_pub.add_argument(
        "--nowcast-variant",
        default="ols_ridge",
        help="nowcast correction variant (default: ols_ridge, the validated best)",
    )
    p_pub.add_argument("--force-refresh-caches", action="store_true")
    p_pub.add_argument(
        "--dry-run",
        action="store_true",
        help="build the frame and store it locally, skip the Mongo write",
    )
    return parser.parse_args()


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module="sklearn.utils.parallel",
    )
    args = _parse_args()
    if args.command == "backtest":
        dates_config = DatesConfiguration(
            start=args.start,
            end=args.end,
            cutoff_hour=args.cutoff_hour,
            force_refresh=args.force_refresh,
        )
        backtest_config = BacktestConfiguration(feature_set_name=args.feature_set)
        _, _, comparison_df = process_analysis(dates_config, backtest_config)
        print(comparison_df.to_string(index=False))
    elif args.command == "train":
        train(
            args.start, args.end,
            cutoff_hour=args.cutoff_hour,
            force_refresh=args.force_refresh,
            feature_set=args.feature_set,
        )
    elif args.command == "predict":
        predict(
            args.date,
            history_days=args.history_days,
            cutoff_hour=args.cutoff_hour,
            feature_set=args.feature_set,
        )
    elif args.command == "nowcast":
        nowcast_backtest(
            args.start,
            args.end,
            cutoff_hour=args.cutoff_hour,
            variant=args.variant,
            force_refresh_caches=args.force_refresh_caches,
        )
    elif args.command == "publish":
        publish_forecasts(
            args.date,
            history_days=args.history_days,
            cutoff_hour=args.cutoff_hour,
            nowcast_variant=args.nowcast_variant,
            force_refresh_caches=args.force_refresh_caches,
            dry_run=args.dry_run,
        )
    else:
        raise NotImplementedError(args.command)