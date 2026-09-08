from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import pandas as pd
from gridfs.errors import NoFile

from PyXoog.mongo_db import (
    connect_client_file,
    connect_client_json,
    download_file,
    download_json,
)

from PyXoog.mongo_db.mongo_config import MongoReadFileConfig

from config import create_mongo_read_configs
from config_models import REDOZE_RENAME


def _download_file_with_retry(
    config: MongoReadFileConfig, retries: int = 4, delay: float = 4.0
) -> pd.DataFrame:
    """Download a GridFS file, retrying on the upload race of the current-day file.

    :param config: PyXoog read config of the file
    :return: downloaded DataFrame
    """
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        file_system, _ = connect_client_file(config)
        try:
            return download_file(config, file_system)
        except NoFile as exc:
            last_error = exc
            if attempt < retries:
                logging.warning(
                    "GridFS NoFile for %s (attempt %d/%d), upload race, retrying in %.0fs",
                    config.file_name, attempt, retries, delay,
                )
                time.sleep(delay)
    raise last_error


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
    return _download_file_with_retry(create_mongo_read_configs(start, end)["bpkd"])


def fetch_pkd(start: str, end: str) -> pd.DataFrame:
    config = create_mongo_read_configs(start, end)["pkd"]
    return download_json(config, connect_client_json(config))


def fetch_pk5(start: str, end: str) -> pd.DataFrame:
    return _download_file_with_retry(create_mongo_read_configs(start, end)["pk5"])


def fetch_cmb_prices(start: str, end: str) -> pd.DataFrame:
    config = create_mongo_read_configs(start, end)["cmb"]
    return download_json(config, connect_client_json(config))


def fetch_entsoe_dayahead(start: str, end: str) -> pd.DataFrame:
    df_dayahead = _download_file_with_retry(create_mongo_read_configs(start, end)["entsoe"])
    return df_dayahead[df_dayahead["country_code"] == "PL"].copy()


def fetch_fix1(start: str, end: str) -> pd.DataFrame:
    config = create_mongo_read_configs(start, end)["fix1"]
    return download_json(config, connect_client_json(config))


def fetch_ida_auctions(start: str, end: str) -> pd.DataFrame:
    config = create_mongo_read_configs(start, end)["ida"]
    df = download_json(config, connect_client_json(config), get_exec_datetime_cet=True)
    return df[df["step"] == "PL"].rename(columns={"object": "auction"}).drop(columns=["step"])


def fetch_redoze(start: str, end: str) -> pd.DataFrame:
    """Download non-market RES redispatch, one row per (date_cet, interval_index).

    :return: DataFrame with redoze_* columns, negative values mean curtailment
    """
    config = create_mongo_read_configs(start, end)["redoze"]
    df = download_json(config, connect_client_json(config))
    return df.rename(columns=REDOZE_RENAME)


def select_existing(df: pd.DataFrame, cols: list[str], label: str = "") -> list[str]:
    existing = [column for column in cols if column in df.columns]
    missing = [column for column in cols if column not in df.columns]
    if missing:
        logging.warning("%s: missing columns, skipped: %s", label, missing)
    return existing
