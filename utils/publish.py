import os

import numpy as np
import pandas as pd

from PyXoog.mongo_db import create_update_config_file, update_file
from PyXoog.utils.df_operation import convert_df_to_df_list

PUBLISH_DATABASE_NAME = "xoog_operator"
PUBLISH_FILE_NAME = "PL_SZk_forecast_nowcast.parquet.gzip"


def publish_write_ip() -> str:
    # host zapisu celowo TYLKO z env -- zadnych IP w repo
    ip = os.getenv("MONGO_IP")
    if not ip:
        raise RuntimeError(
            "brak zmiennej srodowiskowej MONGO_IP (host:port Mongo do zapisu publikacji)"
        )
    return ip

D1_VALUE_COLUMN_PREFIX = "forecast_d1_"
NOWCAST_VALUE_COLUMN_PREFIX = "nowcast_"
INTERVAL_TYPE = "15min"

METADATA = {
    "GitLab_project_name": "XO-FORECAST-NOWCAST-SZk",
    "GitLab_project_ID": 324,
}


def d1_value_columns(n_history_variants: list[int]) -> list[str]:
    return [f"{D1_VALUE_COLUMN_PREFIX}{n}" for n in n_history_variants]


def nowcast_value_columns(n_history_variants: list[int]) -> list[str]:
    return [f"{NOWCAST_VALUE_COLUMN_PREFIX}{n}" for n in n_history_variants]


def columns_to_document(n_history_variants: list[int]) -> list[str]:
    return [
        "date_cet",
        "interval_index",
        "interval_type",
        "year",
        "month",
        "hour",
        "datetime_timezone",
        "day_type",
        *d1_value_columns(n_history_variants),
        *nowcast_value_columns(n_history_variants),
        "lead_min",
        "exec_datetime_cet",
        "ID",
    ]


def create_publish_config(n_history_variants: list[int]):
    return create_update_config_file(
        database_name=PUBLISH_DATABASE_NAME,
        file_name=PUBLISH_FILE_NAME,
        columns_to_document=columns_to_document(n_history_variants),
        metadata=METADATA,
        delete_after_x_days=0,
        mongo_ip=publish_write_ip(),
    )


def build_d1_publish_rows(
    variant_forecasts: dict[int, pd.DataFrame],
    n_history_variants: list[int],
) -> pd.DataFrame:
    if not variant_forecasts:
        raise ValueError("brak prognoz D-1 do publikacji (zaden wariant nie mial historii)")
    base_keys = ["date_cet", "interval_index"]
    merged = None
    meta_cols = ["datetime_timezone", "day_type"]
    for n_history, forecast in variant_forecasts.items():
        col = f"{D1_VALUE_COLUMN_PREFIX}{n_history}"
        part = forecast.rename(columns={"y_pred_d1": col})
        keep = base_keys + ([col] if merged is not None else meta_cols + [col])
        part = part[keep].copy()
        merged = part if merged is None else merged.merge(part, on=base_keys, how="outer")
    for col in d1_value_columns(n_history_variants):
        if col not in merged.columns:
            merged[col] = np.nan
    return merged


def attach_nowcast(
    d1_rows: pd.DataFrame,
    boards: dict[int, pd.DataFrame] | None,
    n_history_variants: list[int],
) -> pd.DataFrame:
    out = d1_rows.copy()
    out["interval_index"] = out["interval_index"].astype(int)
    boards = boards or {}

    meta_attached = False
    for n_history in n_history_variants:
        d1_col = f"{D1_VALUE_COLUMN_PREFIX}{n_history}"
        nc_col = f"{NOWCAST_VALUE_COLUMN_PREFIX}{n_history}"
        board = boards.get(n_history)
        if board is None:
            out[nc_col] = out[d1_col]
            continue
        b = board.copy()
        b["date_cet"] = b["date_cet"].astype(str)
        b["interval_index"] = b["interval_index"].astype(int)
        korekta_col = f"_korekta_{n_history}"
        b[korekta_col] = b["y_pred_nowcast"] - b["y_pred_d1"]
        keep = ["date_cet", "interval_index", korekta_col]
        if not meta_attached:
            keep.append("lead_min")
        out = out.merge(b[keep], on=["date_cet", "interval_index"], how="left")
        meta_attached = True
        out[nc_col] = out[d1_col] + out[korekta_col].fillna(0.0)
        out = out.drop(columns=[korekta_col])

    if "lead_min" not in out.columns:
        out["lead_min"] = np.nan
    return out


def finalize_for_db(
    df: pd.DataFrame,
    exec_ts: pd.Timestamp,
    n_history_variants: list[int],
) -> pd.DataFrame:
    df = df.copy()
    df["date_cet"] = df["date_cet"].astype(str)
    df["interval_type"] = INTERVAL_TYPE
    df["year"] = df["datetime_timezone"].dt.year
    df["month"] = df["datetime_timezone"].dt.month
    df["hour"] = df["datetime_timezone"].dt.hour + 1  # konwencja 1..24 jak w innych plikach xoog_operator
    df["exec_datetime_cet"] = exec_ts
    df["ID"] = df["datetime_timezone"].astype(str)
    target_dtypes = {
        "year": int,
        "month": int,
        "hour": int,
        "interval_index": int,
        "lead_min": float,
        **{col: float for col in d1_value_columns(n_history_variants)},
        **{col: float for col in nowcast_value_columns(n_history_variants)},
        **{col: str for col in ["date_cet", "interval_type", "day_type", "ID"]},
    }
    df = df.astype(target_dtypes, errors="ignore")
    return df[columns_to_document(n_history_variants)]


def drop_started_intervals(df: pd.DataFrame, exec_ts: pd.Timestamp) -> pd.DataFrame:
    return df[df["datetime_timezone"] > exec_ts].copy()


def publish_to_mongo(df: pd.DataFrame, n_history_variants: list[int]) -> None:
    config = create_publish_config(n_history_variants)
    df_list = convert_df_to_df_list(df, ["year", "month"])
    try:
        update_file(mongo_config_files=config, df_list=df_list, id_column="ID")
    finally:
        # update_file zapisuje parquet przejsciowo na dysk pod nazwa docelowa (w cwd)
        # i nie sprzata po sobie
        if os.path.exists(config.file_name):
            os.remove(config.file_name)


def summarize(df: pd.DataFrame) -> str:
    d1_cols = [c for c in df.columns if c.startswith(D1_VALUE_COLUMN_PREFIX)]
    nc_cols = [c for c in df.columns if c.startswith(NOWCAST_VALUE_COLUMN_PREFIX)]
    filled = {c: int(df[c].notna().sum()) for c in d1_cols + nc_cols}
    corrected = {
        nc: int(((df[nc] - df[d1]).fillna(0.0) != 0.0).sum())
        for d1, nc in zip(d1_cols, nc_cols)
    }
    return (
        f"{len(df)} wierszy (1/interwal); niepuste wartosci: {filled}; "
        f"interwaly z korekta != 0: {corrected}; "
        f"zakres dat: {df['date_cet'].min()} .. {df['date_cet'].max()}"
    )
