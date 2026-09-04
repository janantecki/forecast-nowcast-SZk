import time
from dataclasses import dataclass

import pandas as pd
from gridfs.errors import NoFile

from PyXoog.mongo_db import (
    connect_client_file,
    connect_client_json,
    create_read_config_file,
    create_read_config_json,
    download_file,
    download_json,
)


def _download_file_with_retry(config, retries: int = 4, delay: float = 4.0) -> pd.DataFrame:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        file_system, _ = connect_client_file(config)
        try:
            return download_file(config, file_system)
        except NoFile as exc:
            last_error = exc
            if attempt < retries:
                print(
                    f"[warn] GridFS NoFile (proba {attempt}/{retries}) -- wyscig uploadu pliku, "
                    f"ponawiam za {delay:.0f}s..."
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


def fetch_bpkd(start: str, end: str) -> pd.DataFrame:
    config = create_read_config_file(
        start=start,
        end=end,
        database_name="pse",
        file_name="PL_bpkd_scraper_15min.parquet.gzip",
    )
    return _download_file_with_retry(config)


def fetch_pkd(start: str, end: str) -> pd.DataFrame:
    config = create_read_config_json(
        start=start,
        end=end,
        database_name="pse",
        collection_name="PL_pkd_scraper",
        objects=["pkd"],
    )
    collection = connect_client_json(config)
    return download_json(config, collection)


def fetch_pk5(start: str, end: str) -> pd.DataFrame:
    config = create_read_config_file(
        start=start,
        end=end,
        database_name="pse",
        file_name="PL_pk5_scraper.parquet.gzip",
    )
    return _download_file_with_retry(config)


def fetch_cmb_prices(start: str, end: str) -> pd.DataFrame:
    config = create_read_config_json(
        start=start,
        end=end,
        database_name="pse",
        collection_name="PL_CenyMocyBilansujacych_scraper",
        objects=["cmbp-tp"],
    )
    collection = connect_client_json(config)
    return download_json(config, collection)


def fetch_entsoe_dayahead(start: str, end: str) -> pd.DataFrame:
    config = create_read_config_file(
        start=start,
        end=end,
        database_name="entsoe",
        file_name="EU_DayAheadPrices_scraper.parquet.gzip",
    )
    df_dayahead = _download_file_with_retry(config)
    return df_dayahead[df_dayahead["country_code"] == "PL"].copy()


def fetch_ida_auctions(start: str, end: str) -> pd.DataFrame:
    config = create_read_config_json(
        start=start,
        end=end,
        database_name="nordpool",
        collection_name="EU_IntradayAuctionsPrices_scraper",
        objects=["IDA1", "IDA2", "IDA3"],
    )
    collection = connect_client_json(config)
    df = download_json(config, collection, get_exec_datetime_cet=True)
    return df[df["step"] == "PL"].rename(columns={"object": "auction"}).drop(columns=["step"])


_REDOZE_RENAME = {
    "fw_zarzadzanie_ograniczeniami_systemowymi[MW]": "redoze_fw_sys",
    "pv_zarzadzanie_ograniczeniami_systemowymi[MW]": "redoze_pv_sys",
    "fw_bilansowanie_KSE[MW]": "redoze_fw_bal",
    "pv_bilansowanie_KSE[MW]": "redoze_pv_bal",
}


def fetch_redoze(start: str, end: str) -> pd.DataFrame:
    from pymongo import MongoClient
    config = create_read_config_json(
        start=start, end=end, database_name="pse",
        collection_name="PL_NierynkoweRedysponowanieOZE_scraper", objects=["redoze"],
    )
    col = MongoClient(config._connection_string)["pse"]["PL_NierynkoweRedysponowanieOZE_scraper"]
    rows = []
    for doc in col.find({"date_cet": {"$gte": str(start), "$lte": str(end)}}):
        for iv in doc.get("redoze", []):
            row = {"date_cet": doc["date_cet"], "interval_index": int(iv["interval_index"])}
            for raw, short in _REDOZE_RENAME.items():
                row[short] = iv.get(raw)
            rows.append(row)
    df = pd.DataFrame(rows)
    for short in _REDOZE_RENAME.values():
        df[short] = pd.to_numeric(df[short], errors="coerce")
    return df


def fetch_fix1(start: str, end: str) -> pd.DataFrame:
    config = create_read_config_json(
        start=start,
        end=end,
        database_name="bank_ochrony_srodowiska",
        collection_name="PL_Fix1PriceVolume_scraper",
        objects=["fix1"],
    )
    collection = connect_client_json(config)
    return download_json(config, collection)


def fetch_sk(start: str, end: str) -> pd.DataFrame:
    config = create_read_config_json(
        start=start,
        end=end,
        database_name="pse",
        collection_name="PL_StanZakontraktowania_scraper",
        objects=["sk"],
    )
    collection = connect_client_json(config)
    return download_json(config, collection)


def select_existing(
    df: pd.DataFrame,
    cols: list[str],
    label: str = "",
) -> list[str]:
    existing = [column for column in cols if column in df.columns]
    missing = [column for column in cols if column not in df.columns]
    if missing:
        print(f"[warn] {label}: brak kolumn, pominiete: {missing}")
    return existing