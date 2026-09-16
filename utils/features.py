from __future__ import annotations

import logging
import math
import os

import pandas as pd

from config import (
    BPKD_ASOF_STORE_FILENAME,
    CACHE_DIR,
    IDA_STORE_FILENAME,
    PIT_STORE_FILENAME,
    PK5_ASOF_STORE_FILENAME,
    PROGNOZA_D_STORE_FILENAME,
    REDOZE_STORE_FILENAME,
    STORE_REFRESH_DAYS,
    TZ,
)
from config_models import INTRADAY_FORECAST_COL, NowcastInputs
from utils import nowcast
from utils.data_processing import create_pit_feature_table
from utils.download_data import download_model_inputs, fetch_ida_auctions, fetch_redoze

# calendar days needed per one day of a given type; holidays thin out workdays
CALENDAR_DAYS_PER_TYPE_DAY = {"workday": 1.6, "saturday": 7.2, "sunday": 7.2}


def _normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    df["date_cet"] = df["date_cet"].astype(str)
    df["interval_index"] = df["interval_index"].astype(int)
    return df


def _only(df: pd.DataFrame, dates) -> pd.DataFrame:
    if df.empty:
        return df
    return df[df["date_cet"].astype(str).isin(dates)].reset_index(drop=True)


def _read_store(filename: str) -> pd.DataFrame:
    path = os.path.join(CACHE_DIR, filename)
    return pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()


def _upsert_store(filename: str, fresh: pd.DataFrame, dates: list[str]) -> None:
    """Replace the rows of `dates` in a per-day store with `fresh`.

    :param fresh: rebuilt rows, all with date_cet in `dates`; an empty frame leaves the
        store untouched
    """
    if fresh.empty:
        return
    store = _read_store(filename)
    if not store.empty:
        store = store[~store["date_cet"].astype(str).isin(dates)]
    combined = pd.concat([store, fresh], ignore_index=True)
    combined = combined.sort_values("date_cet", kind="stable").reset_index(drop=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    combined.to_parquet(os.path.join(CACHE_DIR, filename))


def _dates_to_build(store: pd.DataFrame, wanted: list[str], force: bool) -> list[str]:
    """Days of `wanted` that are missing from the store or still young enough to change.

    :return: subset of wanted, in order
    """
    if force or store.empty:
        return list(wanted)
    refresh_from = (
        pd.Timestamp.now(tz=TZ).normalize() - pd.Timedelta(days=STORE_REFRESH_DAYS)
    ).strftime("%Y-%m-%d")
    have = set(store["date_cet"].astype(str))
    return [date for date in wanted if date not in have or date >= refresh_from]


def _prognoza_d_from_sk(df_sk: pd.DataFrame) -> pd.DataFrame:
    prognoza_d = df_sk[["date_cet", "interval_index", INTRADAY_FORECAST_COL]].copy()
    return _normalize_keys(prognoza_d.rename(columns={INTRADAY_FORECAST_COL: "prognoza_d"}))


def refresh_stores(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    force_refresh: bool = False,
) -> None:
    """Bring the per-day stores up to date for [start, end].

    Only the days missing from the PIT store or younger than STORE_REFRESH_DAYS are
    downloaded and rebuilt (SK settles ~4 days after delivery, intraday sources close
    with the day); older days are final and stay on disk. Every source is keyed by the
    delivery date, so a day needs no data outside itself, and one download feeds the
    PIT table, both as-of tables and prognoza_d.

    :param force_refresh: rebuild every day of the window from source
    """
    wanted = [date.strftime("%Y-%m-%d") for date in pd.date_range(start, end)]
    todo = _dates_to_build(_read_store(PIT_STORE_FILENAME), wanted, force_refresh)
    if not todo:
        return
    dl_start, dl_end = min(todo), max(todo)
    logging.info("refreshing stores: %d days, download window %s .. %s", len(todo), dl_start, dl_end)

    data = download_model_inputs(dl_start, dl_end)
    pit_fresh = _only(_normalize_keys(create_pit_feature_table(data, cutoff_hour=cutoff_hour)), todo)
    if pit_fresh.empty:
        logging.warning("no SK rows for %s .. %s, stores left unchanged", dl_start, dl_end)
        return
    grid = pit_fresh[["date_cet", "interval_index", "datetime_timezone"]].drop_duplicates()

    _upsert_store(PIT_STORE_FILENAME, pit_fresh, todo)
    _upsert_store(
        BPKD_ASOF_STORE_FILENAME,
        nowcast.build_bpkd_asof_table(data.bpkd, grid, cutoff_hour=cutoff_hour),
        todo,
    )
    _upsert_store(
        PK5_ASOF_STORE_FILENAME,
        nowcast.build_pk5_asof_table(data.pk5, grid, cutoff_hour=cutoff_hour),
        todo,
    )
    _upsert_store(PROGNOZA_D_STORE_FILENAME, _only(_prognoza_d_from_sk(data.sk), todo), todo)

    ida_raw = fetch_ida_auctions(dl_start, dl_end)
    ida_fresh = nowcast.prepare_ida_table(ida_raw) if not ida_raw.empty else ida_raw
    _upsert_store(IDA_STORE_FILENAME, _only(ida_fresh, todo), todo)
    redoze_raw = fetch_redoze(dl_start, dl_end)
    redoze_fresh = _normalize_keys(redoze_raw) if not redoze_raw.empty else redoze_raw
    _upsert_store(REDOZE_STORE_FILENAME, _only(redoze_fresh, todo), todo)


def build_pit_table_cached(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Point-in-time feature table for [start, end], served from the per-day store.

    :param cutoff_hour: D-1 decision hour the features are frozen at
    :param force_refresh: rebuild every day of the window from source
    :return: feature table keyed by date_cet + interval_index
    """
    refresh_stores(start, end, cutoff_hour=cutoff_hour, force_refresh=force_refresh)
    store = _read_store(PIT_STORE_FILENAME)
    if store.empty:
        raise RuntimeError(f"no PIT rows for {start} .. {end}, is SK published for that window?")
    store = _normalize_keys(store)
    return store[store["date_cet"].between(start, end)].reset_index(drop=True)


def build_nowcast_inputs(pit_table: pd.DataFrame) -> NowcastInputs:
    """Intraday sources for the days of `pit_table`, read from the per-day stores.

    The stores are kept current by build_pit_table_cached, nothing is downloaded here.

    :return: NowcastInputs bundle
    """
    dates = set(pit_table["date_cet"].astype(str))

    def part(filename: str) -> pd.DataFrame:
        store = _read_store(filename)
        return _normalize_keys(_only(store, dates)) if not store.empty else store

    return NowcastInputs(
        prognoza_d=part(PROGNOZA_D_STORE_FILENAME),
        bpkd_asof=part(BPKD_ASOF_STORE_FILENAME),
        pk5_asof=part(PK5_ASOF_STORE_FILENAME),
        ida_table=part(IDA_STORE_FILENAME),
        redoze_table=part(REDOZE_STORE_FILENAME),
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
