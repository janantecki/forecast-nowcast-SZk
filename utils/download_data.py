from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

import pandas as pd
from gridfs.errors import NoFile

from PyXoog.mongo_db import (
    connect_client_file,
    connect_client_json,
    download_file,
    download_json,
)
from PyXoog.mongo_db.mongo_config import MongoReadFileConfig

from config import TZ, create_mongo_read_configs
from config_models import (
    BPKD_FEATURE_COLS,
    ENTSOE_PRICE_COLS,
    PK5_FEATURE_COLS,
    REDOZE_RENAME,
)

GRIDFS_RETRIES = 4
GRIDFS_RETRY_DELAY_S = 4.0


def _download_file_with_retry(config: MongoReadFileConfig) -> pd.DataFrame:
    """Download a GridFS file, retrying on the upload race of the current-day file.

    :param config: PyXoog read config of the file
    :return: downloaded DataFrame
    """
    last_error: Exception | None = None
    for attempt in range(1, GRIDFS_RETRIES + 1):
        file_system, _ = connect_client_file(config)
        try:
            return download_file(config, file_system)
        except NoFile as exc:
            last_error = exc
            if attempt < GRIDFS_RETRIES:
                logging.warning(
                    "GridFS NoFile for %s (attempt %d/%d), upload race, retrying in %.0fs",
                    config.file_name, attempt, GRIDFS_RETRIES, GRIDFS_RETRY_DELAY_S,
                )
                time.sleep(GRIDFS_RETRY_DELAY_S)
    raise last_error


def _month_windows(start: str, end: str) -> list[tuple[str, str]]:
    """Split [start, end] into windows that each stay inside one calendar month.

    :return: (first_day, last_day) pairs as YYYY-MM-DD, clipped to the requested range
    """
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    windows = []
    for month_start in pd.date_range(first.replace(day=1), last, freq="MS"):
        month_end = month_start + pd.offsets.MonthEnd(0)
        windows.append(
            (max(first, month_start).strftime("%Y-%m-%d"), min(last, month_end).strftime("%Y-%m-%d"))
        )
    return windows


def _download_file_by_month(
    source: str,
    start: str,
    end: str,
    reduce: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    """Download a GridFS source one monthly file at a time, reducing each before the next.

    PyXoog loads whole monthly parquet files into memory; reducing right after each one
    keeps the peak at a single raw month instead of the whole window.

    :param source: key in create_mongo_read_configs
    :param reduce: drops the rows and columns the pipeline does not read
    :return: concatenated reduced months, empty frame when nothing was found
    """
    parts = []
    for month_start, month_end in _month_windows(start, end):
        raw = _download_file_with_retry(create_mongo_read_configs(month_start, month_end)[source])
        if not raw.empty:
            parts.append(reduce(raw))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _keep_changed_publications(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """Keep only the publications that changed a value of their delivery interval.

    Scrapers store a snapshot every few minutes. Both consumers ask "latest publication
    before a moment", which gives the same answer on the first snapshot of a run of
    identical values, so the repeats are dropped.

    :param value_cols: source columns the pipeline reads
    :return: date_cet, datetime_timezone, exec_datetime_cet (tz-aware) + value_cols
    """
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
    config = create_mongo_read_configs(start, end)["sk"]
    return download_json(config, connect_client_json(config))


def fetch_bpkd(start: str, end: str) -> pd.DataFrame:
    return _download_file_by_month(
        "bpkd", start, end, lambda df: _keep_changed_publications(df, BPKD_FEATURE_COLS)
    )


def fetch_pkd(start: str, end: str) -> pd.DataFrame:
    config = create_mongo_read_configs(start, end)["pkd"]
    return download_json(config, connect_client_json(config))


def fetch_pk5(start: str, end: str) -> pd.DataFrame:
    return _download_file_by_month(
        "pk5", start, end, lambda df: _keep_changed_publications(df, PK5_FEATURE_COLS)
    )


def fetch_cmb_prices(start: str, end: str) -> pd.DataFrame:
    config = create_mongo_read_configs(start, end)["cmb"]
    return download_json(config, connect_client_json(config))


def fetch_entsoe_dayahead(start: str, end: str) -> pd.DataFrame:
    return _download_file_by_month("entsoe", start, end, _polish_dayahead)


def fetch_fix1(start: str, end: str) -> pd.DataFrame:
    config = create_mongo_read_configs(start, end)["fix1"]
    return download_json(config, connect_client_json(config))


def fetch_ida_auctions(start: str, end: str) -> pd.DataFrame:
    config = create_mongo_read_configs(start, end)["ida"]
    df = download_json(config, connect_client_json(config), get_exec_datetime_cet=True)
    if df.empty:
        return df
    return df[df["step"] == "PL"].rename(columns={"object": "auction"}).drop(columns=["step"])


def fetch_redoze(start: str, end: str) -> pd.DataFrame:
    config = create_mongo_read_configs(start, end)["redoze"]
    df = download_json(config, connect_client_json(config))
    return df.rename(columns=REDOZE_RENAME)


def select_existing(df: pd.DataFrame, cols: list[str], label: str = "") -> list[str]:
    existing = [column for column in cols if column in df.columns]
    missing = [column for column in cols if column not in df.columns]
    if missing:
        logging.warning("%s: missing columns, skipped: %s", label, missing)
    return existing
