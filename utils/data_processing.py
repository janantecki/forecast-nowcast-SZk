from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from config import TZ
from config_models import (
    BPKD_FEATURE_COLS,
    CMB_PRICE_COLS,
    ENTSOE_PRICE_COLS,
    FIX1_PRICE_COLS,
    PK5_FEATURE_COLS,
    PKD_FEATURE_COLS,
    PROGNOZA_D_PUB_LAG_MIN,
    SK_FINAL_SETTLEMENT_DAYS,
    SK_FORECAST_COLS,
    SK_PRICE_COLS_ACTUAL,
    SK_PRICE_COLS_INTRADAY,
    SOURCE_PREFIXES,
    TARGET_COL,
)
from ml_config import CALENDAR_FEATURE_COLS
from utils.download_data import DownloadedData, select_existing

KEYS = ["date_cet", "interval_index"]


def build_cutoff_map(
    dates: pd.Series,
    cutoff_hour: int = 20,
    tz: str = TZ,
) -> pd.Series:
    """D-1 decision timestamp of every delivery date: cutoff_hour on the day before.

    :return: tz-aware cutoffs indexed by date_cet (YYYY-MM-DD)
    """
    unique_dates = sorted(set(pd.to_datetime(pd.Series(dates)).dt.strftime("%Y-%m-%d")))
    normalized_dates = pd.to_datetime(pd.Series(unique_dates))
    cutoffs = (normalized_dates - pd.Timedelta(days=1)) + pd.Timedelta(hours=cutoff_hour)
    cutoffs = cutoffs.dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
    # Assigning .values would silently drop timezone information.
    cutoffs.index = unique_dates
    return cutoffs


def value_as_of(
    df: pd.DataFrame,
    cutoff_map: pd.Series,
    group_keys: list[str],
    time_col: str,
    date_col: str = "date_cet",
) -> pd.DataFrame:
    """Latest row of every group published at or before the cutoff of its delivery date.

    :param time_col: tz-aware publication time of the row
    :return: one row per group, rows published after the cutoff never enter
    """
    cutoff_df = cutoff_map.rename("_cutoff").rename_axis(date_col).reset_index()
    df_filtered = df.copy()
    df_filtered[date_col] = df_filtered[date_col].astype(str)
    df_filtered = df_filtered.merge(cutoff_df, on=date_col, how="left")
    df_filtered = df_filtered.dropna(subset=["_cutoff", time_col])
    df_filtered = df_filtered[df_filtered[time_col] <= df_filtered["_cutoff"]]
    if df_filtered.empty:
        return df_filtered.drop(columns=["_cutoff"])
    latest_index = df_filtered.groupby(group_keys)[time_col].idxmax()
    return df_filtered.loc[latest_index].drop(columns=["_cutoff"])


def _to_tz_aware(series: pd.Series, tz: str = TZ) -> pd.Series:
    """Parse a UTC or offset-carrying timestamp column into tz-aware tz."""
    return pd.to_datetime(series, utc=True).dt.tz_convert(tz)


def absolute_hour(dtz_series: pd.Series, tz: str = TZ) -> pd.Series:
    """Floor tz-aware timestamps to the hour in UTC, so both 02:00 of the October time change stay apart.

    :return: tz-aware hour starts in tz
    """
    return dtz_series.dt.tz_convert("UTC").dt.floor("h").dt.tz_convert(tz)


def value_as_of_pkd(df_pkd: pd.DataFrame, cutoff_map: pd.Series) -> pd.DataFrame:
    """PKD rows known at the cutoff; source_datetime is naive Warsaw time, not UTC."""
    df_prepared = df_pkd.copy()
    df_prepared["source_datetime"] = (
        pd.to_datetime(df_prepared["source_datetime"])
        .dt.tz_localize(TZ, ambiguous="NaT", nonexistent="shift_forward")
    )
    return value_as_of(
        df_prepared, cutoff_map, group_keys=["datetime_timezone"], time_col="source_datetime"
    )


def value_as_of_bpkd(df_bpkd: pd.DataFrame, cutoff_map: pd.Series) -> pd.DataFrame:
    """BPKD rows known at the cutoff, one per 15-minute interval."""
    return value_as_of(
        df_bpkd, cutoff_map, group_keys=["datetime_timezone"], time_col="exec_datetime_cet"
    )


def value_as_of_pk5_hourly(df_pk5: pd.DataFrame, cutoff_map: pd.Series) -> pd.DataFrame:
    """PK5 rows known at the cutoff, one per absolute hour (_abs_hour)."""
    df_prepared = df_pk5.copy()
    df_prepared["_abs_hour"] = absolute_hour(df_prepared["datetime_timezone"])
    return value_as_of(df_prepared, cutoff_map, group_keys=["_abs_hour"], time_col="exec_datetime_cet")


def value_as_of_cmb_hourly(df_cmb: pd.DataFrame, cutoff_map: pd.Series) -> pd.DataFrame:
    """CMB prices known at the cutoff, one per absolute hour (_abs_hour)."""
    df_prepared = df_cmb.copy()
    df_prepared["publication_ts_utc"] = _to_tz_aware(df_prepared["publication_ts_utc"])
    df_prepared["_abs_hour"] = absolute_hour(df_prepared["datetime_timezone"])
    return value_as_of(df_prepared, cutoff_map, group_keys=["_abs_hour"], time_col="publication_ts_utc")


def broadcast_hourly_to_15min(df_hourly: pd.DataFrame, target_grid: pd.DataFrame) -> pd.DataFrame:
    """Attach hourly values (keyed by _abs_hour) to every 15-minute interval of the grid.

    :return: date_cet, interval_index, _abs_hour + the hourly columns
    """
    df_left = target_grid[KEYS + ["datetime_timezone"]].copy()
    df_left["date_cet"] = df_left["date_cet"].astype(str)
    df_left["_abs_hour"] = absolute_hour(df_left["datetime_timezone"])
    return df_left.drop(columns=["datetime_timezone"]).merge(df_hourly, on="_abs_hour", how="left")


def merge_rdn_price(df_raw: pd.DataFrame, price_col: str, grid: pd.DataFrame) -> pd.DataFrame:
    """Day-ahead price per grid interval: hourly rows are broadcast, quarter-hourly rows joined 1:1.

    :param df_raw: source rows with datetime_timezone, interval_type and price_col
    :return: date_cet, interval_index, price_col
    """
    parts = []
    df_hourly = df_raw[df_raw["interval_type"] == "1h"]
    if len(df_hourly):
        df_hourly = df_hourly.assign(_abs_hour=absolute_hour(df_hourly["datetime_timezone"]))
        broadcast = broadcast_hourly_to_15min(df_hourly[["_abs_hour", price_col]], grid)
        parts.append(broadcast.loc[broadcast[price_col].notna(), KEYS + [price_col]])

    df_quarter = df_raw[df_raw["interval_type"] == "15min"]
    if len(df_quarter):
        grid_slim = grid[KEYS + ["datetime_timezone"]].copy()
        grid_slim["date_cet"] = grid_slim["date_cet"].astype(str)
        quarter_merged = grid_slim.merge(
            df_quarter[["datetime_timezone", price_col]], on="datetime_timezone", how="inner"
        )
        parts.append(quarter_merged[KEYS + [price_col]])

    if not parts:
        return grid[KEYS].drop_duplicates().assign(**{price_col: np.nan})
    return pd.concat(parts, ignore_index=True)


def build_target_grid(df_sk: pd.DataFrame) -> pd.DataFrame:
    """One row per delivery interval of the SK report.

    :return: date_cet (str), interval_index, hour, datetime_timezone, sorted
    """
    grid = df_sk[KEYS + ["hour", "datetime_timezone"]].drop_duplicates().copy()
    grid["date_cet"] = grid["date_cet"].astype(str)
    return grid.sort_values(KEYS).reset_index(drop=True)


def _merge_prefixed(
    target: pd.DataFrame,
    source: pd.DataFrame,
    columns: list[str],
    prefix: str,
    on: list[str],
) -> pd.DataFrame:
    """Left-join the given columns of source onto target, renamed with prefix."""
    slim = source[on + columns].rename(columns={column: f"{prefix}{column}" for column in columns})
    return target.merge(slim, on=on, how="left")


def create_pit_feature_table(
    downloaded_data: DownloadedData,
    cutoff_hour: int = 20,
) -> pd.DataFrame:
    """Point-in-time feature table: every source as it was known at the D-1 cutoff.

    :return: SK grid + prefixed source columns + SK labels + calendar features
    """
    df_sk = downloaded_data.sk
    df_bpkd = downloaded_data.bpkd
    df_pkd = downloaded_data.pkd
    df_pk5 = downloaded_data.pk5
    df_cmb = downloaded_data.cmb

    grid = build_target_grid(df_sk)
    cutoff_map = build_cutoff_map(grid["date_cet"], cutoff_hour=cutoff_hour)

    bpkd_columns = select_existing(df_bpkd, BPKD_FEATURE_COLS, "BPKD")
    pkd_columns = select_existing(df_pkd, PKD_FEATURE_COLS, "PKD")
    pk5_columns = select_existing(df_pk5, PK5_FEATURE_COLS, "PK5")
    cmb_columns = select_existing(df_cmb, CMB_PRICE_COLS, "CMB")

    df_output = _merge_prefixed(
        grid.copy(), value_as_of_bpkd(df_bpkd, cutoff_map),
        bpkd_columns, SOURCE_PREFIXES["bpkd"], ["datetime_timezone"],
    )
    df_output = _merge_prefixed(
        df_output, value_as_of_pkd(df_pkd, cutoff_map),
        pkd_columns, SOURCE_PREFIXES["pkd"], ["datetime_timezone"],
    )
    pk5_15min = broadcast_hourly_to_15min(
        value_as_of_pk5_hourly(df_pk5, cutoff_map)[["_abs_hour"] + pk5_columns], grid
    )
    df_output = _merge_prefixed(df_output, pk5_15min, pk5_columns, SOURCE_PREFIXES["pk5"], KEYS)
    cmb_15min = broadcast_hourly_to_15min(
        value_as_of_cmb_hourly(df_cmb, cutoff_map)[["_abs_hour"] + cmb_columns], grid
    )
    df_output = _merge_prefixed(df_output, cmb_15min, cmb_columns, SOURCE_PREFIXES["cmb"], KEYS)

    # each RDN source is validated against its own columns (entsoe vs fix1)
    rdn_sources = [
        (downloaded_data.entsoe, ENTSOE_PRICE_COLS, "entsoe"),
        (downloaded_data.fix1, FIX1_PRICE_COLS, "fix1"),
    ]
    for df_source, source_columns, label in rdn_sources:
        for column in select_existing(df_source, source_columns, label):
            df_output = _merge_prefixed(
                df_output, merge_rdn_price(df_source, column, grid),
                [column], SOURCE_PREFIXES["rdn"], KEYS,
            )

    sk_columns = select_existing(
        df_sk, SK_FORECAST_COLS + SK_PRICE_COLS_INTRADAY + [TARGET_COL] + SK_PRICE_COLS_ACTUAL, "SK"
    )
    sk_slim = df_sk[KEYS + sk_columns].copy()
    sk_slim["date_cet"] = sk_slim["date_cet"].astype(str)
    df_output = df_output.merge(sk_slim, on=KEYS, how="left")

    return add_calendar_features(df_output)


def polish_holidays_set(years: list[int]) -> set:
    """Dates of Polish public holidays of the given years."""
    return set(holidays.Poland(years=years).keys())


def day_type(date_series: pd.Series, holidays_set: set) -> pd.Series:
    """workday / saturday / sunday (Sundays and holidays) of every date."""
    dates = pd.to_datetime(date_series)
    is_holiday = dates.dt.date.isin(holidays_set)
    weekday = dates.dt.weekday
    result = np.where(
        is_holiday | (weekday == 6),
        "sunday",
        np.where(weekday == 5, "saturday", "workday"),
    )
    return pd.Series(result, index=dates.index)


def day_type_of(date: str | pd.Timestamp) -> str:
    """Day type of a single delivery date.

    :return: "workday", "saturday" or "sunday"
    """
    timestamp = pd.Timestamp(date)
    return day_type(pd.Series([timestamp]), polish_holidays_set([timestamp.year])).iloc[0]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add day_type, is_holiday, month and the cyclic month / day-of-year / interval encodings."""
    df_features = df.copy()
    dates = pd.to_datetime(df_features["date_cet"])
    years = sorted(dates.dt.year.unique().tolist())
    holidays_set = polish_holidays_set(years)

    df_features["day_type"] = day_type(dates, holidays_set).values
    df_features["is_holiday"] = dates.dt.date.isin(holidays_set).values
    df_features["month"] = dates.dt.month.values
    df_features["month_sin"] = np.sin(2 * np.pi * df_features["month"] / 12)
    df_features["month_cos"] = np.cos(2 * np.pi * df_features["month"] / 12)
    day_of_year = dates.dt.dayofyear.values
    df_features["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df_features["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    # Use the actual number of intervals (92/96/100), not a fixed 96, on DST days.
    interval_index = df_features["interval_index"].astype(float)
    n_intervals = df_features.groupby("date_cet")["interval_index"].transform("max").astype(float)
    df_features["interval_sin"] = np.sin(2 * np.pi * interval_index / n_intervals)
    df_features["interval_cos"] = np.cos(2 * np.pi * interval_index / n_intervals)
    return df_features


def dates_of_type(
    pit_table: pd.DataFrame,
    day_type_name: str,
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
) -> list[str]:
    """Fully settled delivery dates of one day type.

    :param as_of_date: keep only dates at least min_age_days (default SK_FINAL_SETTLEMENT_DAYS) before it
    :return: sorted dates as YYYY-MM-DD
    """
    df_type = pit_table[pit_table["day_type"] == day_type_name]
    settled = df_type.groupby("date_cet")[TARGET_COL].apply(lambda series: series.notna().all())
    valid_dates = list(settled[settled].index)
    if as_of_date is not None:
        age_threshold = min_age_days if min_age_days is not None else SK_FINAL_SETTLEMENT_DAYS
        cutoff = pd.Timestamp(as_of_date) - pd.Timedelta(days=age_threshold)
        valid_dates = [d for d in valid_dates if pd.Timestamp(d) <= cutoff]
    return sorted(valid_dates)


def _value_asof_core(
    rows: pd.DataFrame,
    decision_ts: pd.Timestamp,
    historical: bool,
    min_age_days: int,
    tz: str = TZ,
) -> tuple[pd.Series, pd.Series]:
    """Label of every row as known at decision_ts: the final value, the published prognoza_d, or NaN.

    :param historical: only rows at least min_age_days old may use the final value
    :return: label, label source ("final", "proxy" or "none")
    """
    decision_ts = pd.Timestamp(decision_ts)
    if decision_ts.tzinfo is None:
        decision_ts = decision_ts.tz_localize(tz)

    interval_end = rows["datetime_timezone"] + pd.Timedelta(minutes=15)
    prognoza_available_at = interval_end + pd.Timedelta(minutes=PROGNOZA_D_PUB_LAG_MIN)
    prognoza_published = rows["prognoza_d"].notna() & (prognoza_available_at <= decision_ts)
    target_notna = rows[TARGET_COL].notna()

    decision_date = decision_ts.tz_convert(tz).normalize().tz_localize(None)
    age_days = (decision_date - pd.to_datetime(rows["date_cet"])).dt.days

    use_final = ((age_days >= min_age_days) & target_notna) if historical else target_notna
    use_proxy = (~use_final) & prognoza_published

    y = pd.Series(np.nan, index=rows.index, dtype=float)
    y[use_final] = rows[TARGET_COL][use_final].astype(float)
    y[use_proxy] = rows["prognoza_d"][use_proxy].astype(float)

    source = pd.Series("none", index=rows.index, dtype=object)
    source[use_final] = "final"
    source[use_proxy] = "proxy"
    return y, source


def _attach_prognoza_d(rows: pd.DataFrame, prognoza_d_table: pd.DataFrame) -> pd.DataFrame:
    """Left-join prognoza_d onto rows, keeping the index of rows."""
    if "prognoza_d" in rows.columns:
        return rows
    prog = prognoza_d_table[KEYS + ["prognoza_d"]].drop_duplicates(KEYS)
    base = rows.reset_index(names="_orig_idx")
    merged = base.merge(prog, on=KEYS, how="left")
    return merged.set_index("_orig_idx").rename_axis(None)


def build_training_target_asof(
    rows: pd.DataFrame,
    prognoza_d_table: pd.DataFrame,
    decision_ts: str | pd.Timestamp,
    historical: bool = True,
    min_age_days: int | None = None,
    return_source: bool = False,
) -> pd.Series | tuple[pd.Series, pd.Series]:
    """Training label as of decision_ts, see _value_asof_core.

    :return: label aligned with rows, plus its source when return_source
    """
    age_threshold = min_age_days if min_age_days is not None else SK_FINAL_SETTLEMENT_DAYS
    rows = _attach_prognoza_d(rows, prognoza_d_table)
    y, source = _value_asof_core(rows, decision_ts, historical, age_threshold)
    if return_source:
        return y, source
    return y


def feature_columns(pit_table: pd.DataFrame) -> list[str]:
    """Model features: calendar, the PSE D-1 forecast and every merged source column.

    :param pit_table: point-in-time feature table
    :return: feature column names present in pit_table
    """
    columns = list(CALENDAR_FEATURE_COLS) + [
        column for column in SK_FORECAST_COLS if column in pit_table.columns
    ]
    for prefix in SOURCE_PREFIXES.values():
        columns += [column for column in pit_table.columns if column.startswith(prefix)]
    return [column for column in columns if column in pit_table.columns]
