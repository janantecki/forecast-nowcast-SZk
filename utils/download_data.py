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
    create_read_config_json,
    download_file,
    download_json,
)
from PyXoog.mongo_db.mongo_config import MongoReadFileConfig, MongoReadJsonConfig

from config import MONGO_SOURCES, TZ
from config_models import (
    BPKD_FEATURE_COLS,
    ENTSOE_PRICE_COLS,
    PK5_FEATURE_COLS,
    REDOZE_COLS,
    REDOZE_RENAME,
)

GRIDFS_RETRIES = 4
GRIDFS_RETRY_DELAY_S = 4.0


def read_config(source: str, start: str, end: str) -> MongoReadJsonConfig | MongoReadFileConfig:
    """PyXoog read config of a MONGO_SOURCES entry for the delivery dates [start, end].

    :param source: key in MONGO_SOURCES
    :return: file config for GridFS sources, JSON config for collections
    """
    spec = MONGO_SOURCES[source]
    factory = create_read_config_file if "file_name" in spec else create_read_config_json
    return factory(start=start, end=end, **spec)


def tz_aware_datetime_timezone(df: pd.DataFrame) -> pd.DataFrame:
    """Convert datetime_timezone to tz-aware TZ with PyXoog, once, at the download boundary.

    Every frame leaving this module carries a tz-aware datetime_timezone; downstream code
    relies on that and never converts again.

    :return: the frame with the column converted in place, frames without it pass through
    """
    if df.empty or "datetime_timezone" not in df.columns:
        return df
    return convert_datetime_timezone_datatype(df, time_zone=pytz.timezone(TZ), sort_values=False)


def _download_json(source: str, start: str, end: str, **kwargs) -> pd.DataFrame:
    """Download a JSON collection source.

    :param kwargs: passed to PyXoog download_json, e.g. get_exec_datetime_cet
    :return: rows with tz-aware datetime_timezone
    """
    config = read_config(source, start, end)
    return tz_aware_datetime_timezone(download_json(config, connect_client_json(config), **kwargs))


def _download_file_with_retry(config: MongoReadFileConfig) -> pd.DataFrame:
    """Download a GridFS file, retrying on the upload race of the current-day file.

    :return: downloaded DataFrame
    """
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

    :param source: key in MONGO_SOURCES
    :param reduce: drops the rows and columns the pipeline does not read
    :return: concatenated reduced months, empty frame when nothing was found
    """
    parts = []
    for month_start, month_end in _month_windows(start, end):
        raw = _download_file_with_retry(read_config(source, month_start, month_end))
        if not raw.empty:
            parts.append(reduce(tz_aware_datetime_timezone(raw)))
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
    return _download_json("sk", start, end)


def fetch_bpkd(start: str, end: str) -> pd.DataFrame:
    return _download_file_by_month(
        "bpkd", start, end, lambda df: _keep_changed_publications(df, BPKD_FEATURE_COLS)
    )


def fetch_pkd(start: str, end: str) -> pd.DataFrame:
    return _download_json("pkd", start, end)


def fetch_pk5(start: str, end: str) -> pd.DataFrame:
    return _download_file_by_month(
        "pk5", start, end, lambda df: _keep_changed_publications(df, PK5_FEATURE_COLS)
    )


def fetch_cmb_prices(start: str, end: str) -> pd.DataFrame:
    return _download_json("cmb", start, end)


def fetch_entsoe_dayahead(start: str, end: str) -> pd.DataFrame:
    return _download_file_by_month("entsoe", start, end, _polish_dayahead)


def fetch_fix1(start: str, end: str) -> pd.DataFrame:
    return _download_json("fix1", start, end)


def fetch_ida_auctions(start: str, end: str) -> pd.DataFrame:
    df = _download_json("ida", start, end, get_exec_datetime_cet=True)
    if df.empty:
        return df
    return df[df["step"] == "PL"].rename(columns={"object": "auction"}).drop(columns=["step"])


def fetch_redoze(start: str, end: str) -> pd.DataFrame:
    """Non-market RES redispatch per interval, only the columns the nowcast reads.

    :return: date_cet, interval_index + REDOZE_COLS, empty frame when nothing was found
    """
    df = _download_json("redoze", start, end).rename(columns=REDOZE_RENAME)
    if df.empty:
        return df
    return df[["date_cet", "interval_index"] + REDOZE_COLS]


def select_existing(df: pd.DataFrame, cols: list[str], label: str = "") -> list[str]:
    existing = [column for column in cols if column in df.columns]
    missing = [column for column in cols if column not in df.columns]
    if missing:
        logging.warning("%s: missing columns, skipped: %s", label, missing)
    return existing
