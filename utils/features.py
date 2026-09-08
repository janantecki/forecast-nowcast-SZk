from __future__ import annotations

import math
import os
from typing import Callable

import pandas as pd

from config import BPKD_ASOF_CACHE_FILENAME, CACHE_DIR, PK5_ASOF_CACHE_FILENAME
from config_models import INTRADAY_FORECAST_COL, NowcastInputs
from utils import nowcast
from utils.data_processing import create_pit_feature_table
from utils.download_data import (
    download_model_inputs,
    fetch_bpkd,
    fetch_ida_auctions,
    fetch_pk5,
    fetch_redoze,
    fetch_sk,
)

# calendar days needed per one day of a given type; holidays thin out workdays
CALENDAR_DAYS_PER_TYPE_DAY = {"workday": 1.6, "saturday": 7.2, "sunday": 7.2}


def _normalize_keys(pit_table: pd.DataFrame) -> pd.DataFrame:
    pit_table["date_cet"] = pit_table["date_cet"].astype(str)
    pit_table["interval_index"] = pit_table["interval_index"].astype(int)
    return pit_table


def build_pit_table(start: str, end: str, cutoff_hour: int = 20) -> pd.DataFrame:
    """Download every source and build the point-in-time feature table.

    :param start: first delivery date (YYYY-MM-DD)
    :param end: last delivery date (YYYY-MM-DD)
    :param cutoff_hour: D-1 decision hour the features are frozen at
    :return: feature table keyed by date_cet + interval_index
    """
    downloaded_data = download_model_inputs(start, end)
    return _normalize_keys(create_pit_feature_table(downloaded_data, cutoff_hour=cutoff_hour))


def build_pit_table_cached(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Same as build_pit_table, backed by a parquet cache keyed by the window.

    :param force_refresh: rebuild from source even when the cache file exists
    :return: feature table keyed by date_cet + interval_index
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"pit_features_{start}_{end}_{cutoff_hour}.parquet")
    if os.path.exists(cache_path) and not force_refresh:
        return _normalize_keys(pd.read_parquet(cache_path))

    pit_table = build_pit_table(start, end, cutoff_hour=cutoff_hour)
    pit_table.to_parquet(cache_path)
    return pit_table


def prognoza_d_table(date_min: str, date_max: str) -> pd.DataFrame:
    """Fetch the PSE intraday forecast published during the delivery day.

    :return: date_cet + interval_index + prognoza_d
    """
    df_sk = fetch_sk(date_min, date_max)
    prognoza_d = df_sk[["date_cet", "interval_index", INTRADAY_FORECAST_COL]].copy()
    prognoza_d["date_cet"] = prognoza_d["date_cet"].astype(str)
    prognoza_d["interval_index"] = prognoza_d["interval_index"].astype(int)
    return prognoza_d.rename(columns={INTRADAY_FORECAST_COL: "prognoza_d"})


def _load_or_build_asof(
    pit_table: pd.DataFrame,
    filename: str,
    builder: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame],
    fetcher: Callable[[str, str], pd.DataFrame],
    loader: Callable[[str], pd.DataFrame],
    force: bool = False,
) -> pd.DataFrame:
    path = os.path.join(CACHE_DIR, filename)
    if os.path.exists(path) and not force:
        return loader(filename)
    grid = pit_table[["date_cet", "interval_index", "datetime_timezone"]].drop_duplicates()
    asof = builder(fetcher(pit_table["date_cet"].min(), pit_table["date_cet"].max()), grid)
    asof.to_parquet(path)
    return asof


def build_nowcast_inputs(
    pit_table: pd.DataFrame,
    end: str,
    cutoff_hour: int = 20,
    force_refresh: bool = False,
) -> NowcastInputs:
    """Assemble every intraday source the nowcast correction reads.

    :param pit_table: feature table defining the date range and the target grid
    :param end: last delivery date the intraday sources are fetched for
    :param force_refresh: rebuild the as-of BPKD/PK5 caches from source
    :return: NowcastInputs bundle
    """
    date_min = pit_table["date_cet"].min()
    return NowcastInputs(
        prognoza_d=prognoza_d_table(date_min, end),
        bpkd_asof=_load_or_build_asof(
            pit_table,
            BPKD_ASOF_CACHE_FILENAME,
            lambda raw, grid: nowcast.build_bpkd_asof_table(raw, grid, cutoff_hour=cutoff_hour),
            fetch_bpkd,
            nowcast.load_bpkd_intraday_cache,
            force=force_refresh,
        ),
        pk5_asof=_load_or_build_asof(
            pit_table,
            PK5_ASOF_CACHE_FILENAME,
            lambda raw, grid: nowcast.build_pk5_asof_table(raw, grid, cutoff_hour=cutoff_hour),
            fetch_pk5,
            nowcast.load_pk5_intraday_cache,
            force=force_refresh,
        ),
        ida_table=nowcast.prepare_ida_table(fetch_ida_auctions(date_min, end)),
        redoze_table=fetch_redoze(date_min, end),
    )


def assemble_nowcast_table(
    pit_table: pd.DataFrame,
    fold_records: pd.DataFrame,
    inputs: NowcastInputs,
) -> pd.DataFrame:
    """Join the D-1 folds with the intraday sources into the nowcast training table.

    :param fold_records: out-of-sample D-1 predictions (date_cet, interval_index, y_pred)
    :return: nowcast table accepted by nowcast.nowcast_live / walk_forward_nowcast_backtest
    """
    return nowcast.build_nowcast_table(
        pit_table,
        fold_records,
        inputs.bpkd_asof,
        inputs.prognoza_d,
        ida_table=inputs.ida_table,
        pk5_asof=inputs.pk5_asof,
        redoze_table=inputs.redoze_table,
    )


def override_n_history(override: int | dict | None, native: dict) -> dict:
    """Apply a CLI/notebook override on top of the validated per-day-type n_history.

    :param override: None (keep native), an int (same value for every type) or a partial dict
    :return: n_history per day type
    """
    if override is None:
        return dict(native)
    if isinstance(override, dict):
        return {dt: override.get(dt, native[dt]) for dt in native}
    return {dt: int(override) for dt in native}


def auto_history_days(
    day_type_name: str,
    d1_n: dict,
    nowcast_n: dict,
    buffer_days: int = 10,
) -> int:
    """Calendar window wide enough to hold the D-1 and the correction training history.

    :param d1_n: n_history per day type used by the D-1 models
    :param nowcast_n: n_history per day type used by the correction
    :return: number of calendar days to download before the target date
    """
    needed = d1_n[day_type_name] + nowcast_n[day_type_name]
    return int(math.ceil(needed * CALENDAR_DAYS_PER_TYPE_DAY[day_type_name])) + buffer_days
