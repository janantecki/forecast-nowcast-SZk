from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    D1_VALUE_COLUMN_PREFIX,
    D1_VALUE_COLUMNS,
    NOWCAST_VALUE_COLUMNS,
    PUBLISH_D1_N_HISTORY_VARIANTS,
    mongo_update_config,
)


def build_d1_publish_rows(variant_forecasts: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Merge per-training-window D-1 forecasts into one wide row per interval.

    :param variant_forecasts: mapping n_history -> forecast_day frame; a variant without
        enough history may be absent (its column stays NaN)
    :return: wide frame with forecast_d1_<n> columns
    """
    if not variant_forecasts:
        raise ValueError("no D-1 forecast to publish (no variant had enough history)")
    base_keys = ["date_cet", "interval_index"]
    meta_columns = ["datetime_timezone", "day_type"]
    merged = None
    for n_history, forecast in variant_forecasts.items():
        column = f"{D1_VALUE_COLUMN_PREFIX}{n_history}"
        keep = base_keys + ([column] if merged is not None else meta_columns + [column])
        part = forecast.rename(columns={"y_pred_d1": column})[keep].copy()
        merged = part if merged is None else merged.merge(part, on=base_keys, how="outer")
    for column in D1_VALUE_COLUMNS:
        if column not in merged.columns:
            merged[column] = np.nan
    return merged


def attach_nowcast(
    d1_rows: pd.DataFrame,
    boards: dict[int, pd.DataFrame] | None,
) -> pd.DataFrame:
    """Add nowcast_<n> = forecast_d1_<n> + the variant's own correction.

    :param d1_rows: wide D-1 rows from build_d1_publish_rows
    :param boards: mapping n_history -> nowcast_board frame (carries y_pred_d1 of its own
        base and y_pred_nowcast); a variant without a board gets zero correction, shared
        metadata (lead_min) comes from the first available board
    :return: d1_rows extended with nowcast_<n> and lead_min columns
    """
    out = d1_rows.copy()
    out["interval_index"] = out["interval_index"].astype(int)
    boards = boards or {}

    meta_attached = False
    for n_history, d1_column, nowcast_column in zip(
        PUBLISH_D1_N_HISTORY_VARIANTS, D1_VALUE_COLUMNS, NOWCAST_VALUE_COLUMNS
    ):
        board = boards.get(n_history)
        if board is None:
            out[nowcast_column] = out[d1_column]
            continue
        board = board.copy()
        board["date_cet"] = board["date_cet"].astype(str)
        board["interval_index"] = board["interval_index"].astype(int)
        correction_column = f"_correction_{n_history}"
        board[correction_column] = board["y_pred_nowcast"] - board["y_pred_d1"]
        keep = ["date_cet", "interval_index", correction_column]
        if not meta_attached:
            keep.append("lead_min")
        out = out.merge(board[keep], on=["date_cet", "interval_index"], how="left")
        meta_attached = True
        out[nowcast_column] = out[d1_column] + out[correction_column].fillna(0.0)
        out = out.drop(columns=[correction_column])

    if "lead_min" not in out.columns:
        out["lead_min"] = np.nan
    return out


def add_required_columns_for_db(df: pd.DataFrame, exec_ts: pd.Timestamp) -> pd.DataFrame:
    """Add columns required by PyXoog update_file and Power BI, set dtypes, order columns.

    :param df: frame from attach_nowcast
    :param exec_ts: shared tz-aware timestamp of the publish run
    :return: frame limited to mongo_update_config.columns_to_document
    """
    df = df.copy()
    df["date_cet"] = df["date_cet"].astype(str)
    df["interval_type"] = "15min"
    df["year"] = df["datetime_timezone"].dt.year
    df["month"] = df["datetime_timezone"].dt.month
    # xoog convention: hour 1..24, 1..23 / 1..25 on time-change days, so from the interval
    # position, not from the clock (the clock repeats 02:00 in October)
    df["hour"] = (df["interval_index"] - 1) // 4 + 1
    df["exec_datetime_cet"] = exec_ts
    df["ID"] = df["datetime_timezone"].astype(str)
    target_dtypes = {
        "year": int,
        "month": int,
        "hour": int,
        "interval_index": int,
        "lead_min": float,
        **{column: float for column in D1_VALUE_COLUMNS + NOWCAST_VALUE_COLUMNS},
        **{column: str for column in ["date_cet", "interval_type", "day_type", "ID"]},
    }
    df = df.astype(target_dtypes, errors="ignore")
    return df[mongo_update_config.columns_to_document]


def summarize(df: pd.DataFrame) -> str:
    """Build a one-line run summary for logs.

    :param df: final publish frame
    :return: row count, non-null counts, corrected-interval counts and date range
    """
    filled = {c: int(df[c].notna().sum()) for c in D1_VALUE_COLUMNS + NOWCAST_VALUE_COLUMNS}
    corrected = {
        nowcast_column: int(((df[nowcast_column] - df[d1_column]).fillna(0.0) != 0.0).sum())
        for d1_column, nowcast_column in zip(D1_VALUE_COLUMNS, NOWCAST_VALUE_COLUMNS)
    }
    return (
        f"{len(df)} rows (1 per interval); non-null values: {filled}; "
        f"intervals with non-zero correction: {corrected}; "
        f"date range: {df['date_cet'].min()} .. {df['date_cet'].max()}"
    )
