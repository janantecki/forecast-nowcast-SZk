from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

import pandas as pd
import pytz
from gridfs.errors import NoFile

from PyXoog import convert_datetime_timezone_datatype
from PyXoog.mongo_db import (
    connect_client_file,
    connect_client_json,
    create_read_config_file,
    download_file,
    download_json,
)
from PyXoog.mongo_db.mongo_config import MongoReadFileConfig

from config import (
    BPKD_FILE,
    ENTSOE_FILE,
    PK5_FILE,
    TZ,
    create_mongo_read_configs,
)
from config_models import (
    BPKD_FEATURE_COLS,
    ENTSOE_PRICE_COLS,
    PK5_FEATURE_COLS,
    REDOZE_COLS,
    REDOZE_RENAME,
)

GRIDFS_RETRIES = 4
GRIDFS_RETRY_DELAY_S = 4.0


def tz_aware_datetime_timezone(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "datetime_timezone" not in df.columns:
        return df
    return convert_datetime_timezone_datatype(df, time_zone=pytz.timezone(TZ), sort_values=False)


def _download_sk(mongo_read_config_sk) -> pd.DataFrame:
    collection = connect_client_json(mongo_read_config_sk)
    df_sk = download_json(mongo_read_config_sk, collection)
    return tz_aware_datetime_timezone(df_sk)


def _download_pkd(mongo_read_config_pkd) -> pd.DataFrame:
    collection = connect_client_json(mongo_read_config_pkd)
    df_pkd = download_json(mongo_read_config_pkd, collection)
    return tz_aware_datetime_timezone(df_pkd)


def _download_cmb(mongo_read_config_cmb) -> pd.DataFrame:
    collection = connect_client_json(mongo_read_config_cmb)
    df_cmb = download_json(mongo_read_config_cmb, collection)
    return tz_aware_datetime_timezone(df_cmb)


def _download_fix1(mongo_read_config_fix1) -> pd.DataFrame:
    collection = connect_client_json(mongo_read_config_fix1)
    df_fix1 = download_json(mongo_read_config_fix1, collection)
    return tz_aware_datetime_timezone(df_fix1)


def _download_ida2(mongo_read_config_ida) -> pd.DataFrame:
    collection = connect_client_json(mongo_read_config_ida)
    df_ida = download_json(mongo_read_config_ida, collection, get_exec_datetime_cet=True)
    return tz_aware_datetime_timezone(df_ida)


def _download_redoze(mongo_read_config_redoze) -> pd.DataFrame:
    collection = connect_client_json(mongo_read_config_redoze)
    df_redoze = download_json(mongo_read_config_redoze, collection)
    return tz_aware_datetime_timezone(df_redoze)


def _download_file_with_retry(config: MongoReadFileConfig) -> pd.DataFrame:
    file_system, _ = connect_client_file(config)
    for attempt in range(1, GRIDFS_RETRIES + 1):
        try:
            return download_file(config, file_system)
        except NoFile:
            if attempt == GRIDFS_RETRIES:
                raise
            logging.warning(
                "GridFS NoFile for %s (attempt %d/%d), upload race, retrying in %.0fs",
                config.file_name, attempt, GRIDFS_RETRIES, GRIDFS_RETRY_DELAY_S,
            )
            time.sleep(GRIDFS_RETRY_DELAY_S)


def _month_windows(start: str, end: str) -> list[tuple[str, str]]:
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    windows = []
    for month_start in pd.date_range(first.replace(day=1), last, freq="MS"):
        month_end = month_start + pd.offsets.MonthEnd(0)
        windows.append(
            (max(first, month_start).strftime("%Y-%m-%d"), min(last, month_end).strftime("%Y-%m-%d"))
        )
    return windows


def _download_file_by_month(
    start: str,
    end: str,
    database_name: str,
    file_name: str,
    reduce: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    parts = []
    for month_start, month_end in _month_windows(start, end):
        mongo_read_config_file = create_read_config_file(
            start=month_start, end=month_end, database_name=database_name, file_name=file_name,
        )
        raw = _download_file_with_retry(mongo_read_config_file)
        if not raw.empty:
            parts.append(reduce(tz_aware_datetime_timezone(raw)))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _keep_changed_publications(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    value_cols = [column for column in value_cols if column in df.columns]
    reduced = df[["date_cet", "datetime_timezone", "exec_datetime_cet"] + value_cols].copy()
    reduced["exec_datetime_cet"] = (
        pd.to_datetime(reduced["exec_datetime_cet"], utc=True).dt.tz_convert(TZ)
    )
    reduced = reduced.dropna(subset=["exec_datetime_cet"]).sort_values(
        ["datetime_timezone", "exec_datetime_cet"]
    )
    same_interval = reduced["datetime_timezone"].eq(reduced["datetime_timezone"].shift())
    changed = reduced[value_cols].ne(reduced[value_cols].shift()).any(axis=1)
    return reduced[changed | ~same_interval].reset_index(drop=True)


def _polish_dayahead(df: pd.DataFrame) -> pd.DataFrame:
    columns = ["datetime_timezone", "interval_type"] + [
        column for column in ENTSOE_PRICE_COLS if column in df.columns
    ]
    return df.loc[df["country_code"] == "PL", columns].reset_index(drop=True)


@dataclass(frozen=True)
class DownloadedData:
    sk: pd.DataFrame
    bpkd: pd.DataFrame
    pkd: pd.DataFrame
    pk5: pd.DataFrame
    cmb: pd.DataFrame
    entsoe: pd.DataFrame
    fix1: pd.DataFrame


def download_model_inputs(start: str, end: str) -> DownloadedData:
    return DownloadedData(
        sk=fetch_sk(start, end),
        bpkd=fetch_bpkd(start, end),
        pkd=fetch_pkd(start, end),
        pk5=fetch_pk5(start, end),
        cmb=fetch_cmb_prices(start, end),
        entsoe=fetch_entsoe_dayahead(start, end),
        fix1=fetch_fix1(start, end),
    )


def fetch_sk(start: str, end: str) -> pd.DataFrame:
    return _download_sk(create_mongo_read_configs(start, end)["sk"])


def fetch_bpkd(start: str, end: str) -> pd.DataFrame:
    database_name, file_name = BPKD_FILE
    return _download_file_by_month(
        start, end,
        database_name=database_name, file_name=file_name,
        reduce=lambda df: _keep_changed_publications(df, BPKD_FEATURE_COLS),
    )


def fetch_pkd(start: str, end: str) -> pd.DataFrame:
    return _download_pkd(create_mongo_read_configs(start, end)["pkd"])


def fetch_pk5(start: str, end: str) -> pd.DataFrame:
    database_name, file_name = PK5_FILE
    return _download_file_by_month(
        start, end,
        database_name=database_name, file_name=file_name,
        reduce=lambda df: _keep_changed_publications(df, PK5_FEATURE_COLS),
    )


def fetch_cmb_prices(start: str, end: str) -> pd.DataFrame:
    return _download_cmb(create_mongo_read_configs(start, end)["cmb"])


def fetch_entsoe_dayahead(start: str, end: str) -> pd.DataFrame:
    database_name, file_name = ENTSOE_FILE
    return _download_file_by_month(
        start, end,
        database_name=database_name, file_name=file_name,
        reduce=_polish_dayahead,
    )


def fetch_fix1(start: str, end: str) -> pd.DataFrame:
    return _download_fix1(create_mongo_read_configs(start, end)["fix1"])


def fetch_ida2(start: str, end: str) -> pd.DataFrame:
    df = _download_ida2(create_mongo_read_configs(start, end)["ida"])
    if df.empty:
        return df
    df = df[df["step"] == "PL"].copy()
    df["date_cet"] = df["date_cet"].astype(str)
    df["interval_index"] = df["interval_index"].astype(int)
    # mixed formats in the source: some timestamps carry fractional seconds, some do not
    df["exec_datetime_cet"] = pd.to_datetime(
        df["exec_datetime_cet"], utc=True, format="ISO8601"
    ).dt.tz_convert(TZ)
    df = df.drop_duplicates(["date_cet", "interval_index"], keep="first")

    exec_ts = df.groupby("date_cet")["exec_datetime_cet"].first().rename("ida_exec_ts")
    prices = df[["date_cet", "interval_index", "price[EUR]"]].rename(columns={"price[EUR]": "ida2_price"})
    return prices.merge(exec_ts, on="date_cet", how="left")


def fetch_redoze(start: str, end: str) -> pd.DataFrame:
    df = _download_redoze(create_mongo_read_configs(start, end)["redoze"]).rename(columns=REDOZE_RENAME)
    if df.empty:
        return df
    return df[["date_cet", "interval_index"] + REDOZE_COLS]


def select_existing(df: pd.DataFrame, cols: list[str], label: str = "") -> list[str]:
    existing = [column for column in cols if column in df.columns]
    missing = [column for column in cols if column not in df.columns]
    if missing:
        logging.warning("%s: missing columns, skipped: %s", label, missing)
    return existing
