import numpy as np
import pandas as pd

from config import (
    BPKD_FEATURE_COLS,
    CALENDAR_FEATURE_COLS,
    CMB_PRICE_COLS,
    PK5_FEATURE_COLS,
    PKD_FEATURE_COLS,
    PROGNOZA_D_PUB_LAG_MIN,
    SK_FINAL_SETTLEMENT_DAYS,
    SK_FORECAST_COLS,
    SK_PRICE_COLS_ACTUAL,
    SK_PRICE_COLS_FORECAST,
    SOURCE_PREFIXES,
    TARGET_COL,
    TZ,
)
from ml_config import CLIMATOLOGY_N
from utils.download_data import DownloadedData, select_existing


def build_cutoff_map(
    dates: pd.Series,
    cutoff_hour: int = 20,
    tz: str = TZ,
) -> pd.Series:
    """Map delivery date D to the forecast cutoff at ``cutoff_hour`` on D-1."""
    unique_dates = sorted(
        set(pd.to_datetime(pd.Series(dates)).dt.strftime("%Y-%m-%d"))
    )
    normalized_dates = pd.to_datetime(pd.Series(unique_dates))
    cutoffs = (
        normalized_dates - pd.Timedelta(days=1)
    ) + pd.Timedelta(hours=cutoff_hour)
    cutoffs = cutoffs.dt.tz_localize(
        tz,
        ambiguous="NaT",
        nonexistent="shift_forward",
    )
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
    """Keep the newest record in each group that was known by its date cutoff."""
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


def audit_cutoff_compliance(
    df: pd.DataFrame,
    cutoff_map: pd.Series,
    group_keys: list[str],
    time_col: str,
    date_col: str = "date_cet",
) -> pd.DataFrame:
    """Return records selected after their cutoff; a correct pipeline returns none."""
    collapsed = value_as_of(
        df,
        cutoff_map,
        group_keys,
        time_col,
        date_col,
    )
    cutoff_df = cutoff_map.rename("_cutoff").rename_axis(date_col).reset_index()
    checked = collapsed.merge(cutoff_df, on=date_col, how="left")
    return checked[checked[time_col] > checked["_cutoff"]]


def _to_tz_aware(series: pd.Series, tz: str = TZ) -> pd.Series:
    """Normalize mixed CET/CEST offsets to one timezone-aware pandas dtype."""
    return pd.to_datetime(series, utc=True).dt.tz_convert(tz)


def _abs_hour(dtz_series: pd.Series, tz: str = TZ) -> pd.Series:
    """Return an absolute-hour key that preserves both autumn DST 02:00 hours."""
    return (
        _to_tz_aware(dtz_series, tz)
        .dt.tz_convert("UTC")
        .dt.floor("h")
        .dt.tz_convert(tz)
    )


def value_as_of_pkd(
    df_pkd: pd.DataFrame,
    cutoff_map: pd.Series,
) -> pd.DataFrame:
    df_prepared = df_pkd.copy()
    # source_datetime is naive local Warsaw time, not UTC.
    df_prepared["source_datetime"] = (
        pd.to_datetime(df_prepared["source_datetime"])
        .dt.tz_localize(TZ, ambiguous="NaT", nonexistent="shift_forward")
    )
    df_prepared["datetime_timezone"] = _to_tz_aware(
        df_prepared["datetime_timezone"]
    )
    return value_as_of(
        df_prepared,
        cutoff_map,
        group_keys=["datetime_timezone"],
        time_col="source_datetime",
    )


def value_as_of_bpkd(
    df_bpkd: pd.DataFrame,
    cutoff_map: pd.Series,
) -> pd.DataFrame:
    df_prepared = df_bpkd.copy()
    df_prepared["datetime_timezone"] = _to_tz_aware(
        df_prepared["datetime_timezone"]
    )
    return value_as_of(
        df_prepared,
        cutoff_map,
        group_keys=["datetime_timezone"],
        time_col="exec_datetime_cet",
    )


def value_as_of_pk5_hourly(
    df_pk5: pd.DataFrame,
    cutoff_map: pd.Series,
) -> pd.DataFrame:
    df_prepared = df_pk5.copy()
    df_prepared["date_cet"] = df_prepared["date_cet"].astype(str)
    df_prepared["_abs_hour"] = _abs_hour(df_prepared["datetime_timezone"])
    return value_as_of(
        df_prepared,
        cutoff_map,
        group_keys=["_abs_hour"],
        time_col="exec_datetime_cet",
    )


def value_as_of_cmb_hourly(
    df_cmb: pd.DataFrame,
    cutoff_map: pd.Series,
) -> pd.DataFrame:
    """Validate CMB availability with PSE's publication timestamp."""
    df_prepared = df_cmb.copy()
    df_prepared["publication_ts_utc"] = (
        pd.to_datetime(df_prepared["publication_ts_utc"], utc=True)
        .dt.tz_convert(TZ)
    )
    df_prepared["date_cet"] = df_prepared["date_cet"].astype(str)
    df_prepared["_abs_hour"] = _abs_hour(df_prepared["datetime_timezone"])
    return value_as_of(
        df_prepared,
        cutoff_map,
        group_keys=["_abs_hour"],
        time_col="publication_ts_utc",
    )


def broadcast_hourly_to_15min(
    df_hourly: pd.DataFrame,
    target_grid: pd.DataFrame,
) -> pd.DataFrame:
    """Broadcast hourly values to quarters using the DST-safe absolute hour."""
    df_left = target_grid[
        ["date_cet", "interval_index", "datetime_timezone"]
    ].copy()
    df_left["date_cet"] = df_left["date_cet"].astype(str)
    df_left["_abs_hour"] = _abs_hour(df_left["datetime_timezone"])

    df_right = df_hourly.copy()
    if "_abs_hour" not in df_right.columns:
        raise ValueError(
            "df_hourly bez kolumny _abs_hour -- uzyj value_as_of_*_hourly"
        )
    return df_left.drop(columns=["datetime_timezone"]).merge(
        df_right,
        on="_abs_hour",
        how="left",
    )


def merge_rdn_price(
    df_raw: pd.DataFrame,
    price_col: str,
    grid: pd.DataFrame,
) -> pd.DataFrame:
    """Merge a DAMC/Fix1 field at its native 1h or 15-minute resolution.

    The source ``exec_datetime_cet`` fields are scraper/backfill timestamps, not
    reliable publication timestamps. RDN prices are therefore joined by delivery
    time; their D-1 availability follows the market auction schedule.
    """
    df_source = df_raw.copy()
    df_source["datetime_timezone"] = _to_tz_aware(
        df_source["datetime_timezone"]
    )

    parts = []
    df_hourly = df_source[df_source["interval_type"] == "1h"]
    if len(df_hourly):
        df_hourly = df_hourly.copy()
        df_hourly["_abs_hour"] = _abs_hour(df_hourly["datetime_timezone"])
        broadcast = broadcast_hourly_to_15min(
            df_hourly[["_abs_hour", price_col]],
            grid,
        )
        parts.append(
            broadcast.loc[
                broadcast[price_col].notna(),
                ["date_cet", "interval_index", price_col],
            ]
        )

    df_quarter = df_source[df_source["interval_type"] == "15min"]
    if len(df_quarter):
        grid_slim = grid[
            ["date_cet", "interval_index", "datetime_timezone"]
        ].copy()
        grid_slim["date_cet"] = grid_slim["date_cet"].astype(str)
        quarter_merged = grid_slim.merge(
            df_quarter[["datetime_timezone", price_col]],
            on="datetime_timezone",
            how="inner",
        )
        parts.append(
            quarter_merged[["date_cet", "interval_index", price_col]]
        )

    if not parts:
        return (
            grid[["date_cet", "interval_index"]]
            .drop_duplicates()
            .assign(**{price_col: np.nan})
        )
    return pd.concat(parts, ignore_index=True)


def build_target_grid(df_sk: pd.DataFrame) -> pd.DataFrame:
    columns = ["date_cet", "interval_index", "hour", "datetime_timezone"]
    grid = df_sk[columns].drop_duplicates().copy()
    grid["date_cet"] = grid["date_cet"].astype(str)
    grid["datetime_timezone"] = _to_tz_aware(grid["datetime_timezone"])
    return grid.sort_values(["date_cet", "interval_index"]).reset_index(drop=True)


def create_pit_feature_table(
    downloaded_data: DownloadedData,
    cutoff_hour: int = 20,
) -> pd.DataFrame:
    """Transform downloaded source frames into a point-in-time feature table."""
    df_sk = downloaded_data.sk
    df_bpkd = downloaded_data.bpkd
    df_pkd = downloaded_data.pkd
    df_pk5 = downloaded_data.pk5
    df_cmb = downloaded_data.cmb
    df_entsoe = downloaded_data.entsoe
    df_fix1 = downloaded_data.fix1

    grid = build_target_grid(df_sk)
    cutoff_map = build_cutoff_map(grid["date_cet"], cutoff_hour=cutoff_hour)

    bpkd_columns = select_existing(df_bpkd, BPKD_FEATURE_COLS, "BPKD")
    pkd_columns = select_existing(df_pkd, PKD_FEATURE_COLS, "PKD")
    pk5_columns = select_existing(df_pk5, PK5_FEATURE_COLS, "PK5")

    bpkd_pit = value_as_of_bpkd(df_bpkd, cutoff_map)
    pkd_pit = value_as_of_pkd(df_pkd, cutoff_map)
    pk5_pit_hourly = value_as_of_pk5_hourly(df_pk5, cutoff_map)
    cmb_pit_hourly = value_as_of_cmb_hourly(df_cmb, cutoff_map)

    df_output = grid.copy()

    bpkd_slim = bpkd_pit[["datetime_timezone"] + bpkd_columns].copy()
    bpkd_slim.columns = ["datetime_timezone"] + [
        f"bpkd__{column}" for column in bpkd_columns
    ]
    df_output = df_output.merge(
        bpkd_slim,
        on="datetime_timezone",
        how="left",
    )

    pkd_slim = pkd_pit[["datetime_timezone"] + pkd_columns].copy()
    pkd_slim.columns = ["datetime_timezone"] + [
        f"pkd__{column}" for column in pkd_columns
    ]
    df_output = df_output.merge(
        pkd_slim,
        on="datetime_timezone",
        how="left",
    )

    pk5_broadcast = broadcast_hourly_to_15min(
        pk5_pit_hourly[["_abs_hour"] + pk5_columns],
        grid,
    )
    pk5_slim = pk5_broadcast[
        ["date_cet", "interval_index"] + pk5_columns
    ].copy()
    pk5_slim.columns = ["date_cet", "interval_index"] + [
        f"pk5__{column}" for column in pk5_columns
    ]
    df_output = df_output.merge(
        pk5_slim,
        on=["date_cet", "interval_index"],
        how="left",
    )

    cmb_columns = select_existing(df_cmb, CMB_PRICE_COLS, "CMB")
    cmb_broadcast = broadcast_hourly_to_15min(
        cmb_pit_hourly[["_abs_hour"] + cmb_columns],
        grid,
    )
    cmb_slim = cmb_broadcast[
        ["date_cet", "interval_index"] + cmb_columns
    ].copy()
    cmb_slim.columns = ["date_cet", "interval_index"] + [
        f"cmb__{column}" for column in cmb_columns
    ]
    df_output = df_output.merge(
        cmb_slim,
        on=["date_cet", "interval_index"],
        how="left",
    )

    # Kazde zrodlo RDN niesie TYLKO swoje kolumny (entsoe: dayahead_price EUR; fix1:
    # cena/wolumen fixingu PLN) -- walidujemy kazde osobno o jego wlasne kolumny, bez
    # krzyzowego sprawdzania (inaczej select_existing falszywie ostrzega, ze np. fix1 nie
    # ma dayahead_price -- kolumny entsoe -- i odwrotnie).
    rdn_sources = [
        (df_entsoe, ["dayahead_price[EUR/MWh]"], "entsoe"),
        (df_fix1, ["cena_fixingu[PLN/MWh]", "wolumen_fixingu[MWh]"], "fix1"),
    ]
    for df_source, source_columns, label in rdn_sources:
        for column in select_existing(df_source, source_columns, label):
            rdn_slim = merge_rdn_price(df_source, column, grid)
            rdn_slim = rdn_slim.rename(columns={column: f"rdn__{column}"})
            df_output = df_output.merge(
                rdn_slim,
                on=["date_cet", "interval_index"],
                how="left",
            )

    sk_extra_columns = select_existing(
        df_sk,
        SK_FORECAST_COLS
        + SK_PRICE_COLS_FORECAST
        + [TARGET_COL]
        + SK_PRICE_COLS_ACTUAL,
        "SK",
    )
    sk_slim = df_sk[
        ["date_cet", "interval_index"] + sk_extra_columns
    ].copy()
    sk_slim["date_cet"] = sk_slim["date_cet"].astype(str)
    df_output = df_output.merge(
        sk_slim,
        on=["date_cet", "interval_index"],
        how="left",
    )

    return add_calendar_features(df_output)


def polish_holidays_set(years: list[int]) -> set:
    import holidays as holidays_lib

    return set(holidays_lib.Poland(years=years).keys())


def day_type(date_series: pd.Series, holidays_set: set) -> pd.Series:
    dates = pd.to_datetime(date_series)
    is_holiday = dates.dt.date.isin(holidays_set)
    weekday = dates.dt.weekday
    result = np.where(
        is_holiday | (weekday == 6),
        "sunday",
        np.where(weekday == 5, "saturday", "workday"),
    )
    return pd.Series(result, index=dates.index)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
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
    n_intervals = (
        df_features.groupby("date_cet")["interval_index"]
        .transform("max")
        .astype(float)
    )
    df_features["interval_sin"] = np.sin(
        2 * np.pi * interval_index / n_intervals
    )
    df_features["interval_cos"] = np.cos(
        2 * np.pi * interval_index / n_intervals
    )
    return df_features


def dates_of_type(
    pit_table: pd.DataFrame,
    day_type_name: str,
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
) -> list[str]:
    """Return dates of one type whose target is fully settled.

    ``as_of_date`` opts into an additional finality filter: SK's TARGET_COL is
    only PROVISIONAL until ~SK_FINAL_SETTLEMENT_DAYS after the delivery date
    (measured -- see the constant's definition in config.py), so dates younger
    than ``min_age_days`` (default SK_FINAL_SETTLEMENT_DAYS) relative to
    ``as_of_date`` are dropped even when all 96 quarters are already non-null.
    Omitting ``as_of_date`` preserves the old notna()-only behaviour for
    existing callers (offline backtests over a window that already ended a
    while ago, where this doesn't matter -- see HANDOFF.md).
    """
    df_type = pit_table[pit_table["day_type"] == day_type_name]
    settled = df_type.groupby("date_cet")[TARGET_COL].apply(
        lambda series: series.notna().all()
    )
    valid_dates = list(settled[settled].index)
    if as_of_date is not None:
        age_threshold = (
            min_age_days if min_age_days is not None else SK_FINAL_SETTLEMENT_DAYS
        )
        cutoff = pd.Timestamp(as_of_date) - pd.Timedelta(days=age_threshold)
        valid_dates = [d for d in valid_dates if pd.Timestamp(d) <= cutoff]
    return sorted(valid_dates)


def climatology_table(
    pit_table: pd.DataFrame,
    day_type_name: str,
    n: int = CLIMATOLOGY_N,
    as_of_date: str | pd.Timestamp | None = None,
    min_age_days: int | None = None,
) -> pd.DataFrame:
    """Build a leakage-free rolling climatology for one day type and interval."""
    valid_dates = dates_of_type(
        pit_table, day_type_name, as_of_date=as_of_date, min_age_days=min_age_days
    )
    df_type = (
        pit_table[pit_table["date_cet"].isin(valid_dates)]
        .sort_values(["interval_index", "date_cet"])
        .copy()
    )
    df_type["climatology"] = df_type.groupby("interval_index")[
        TARGET_COL
    ].transform(lambda series: series.shift(1).rolling(n, min_periods=n).mean())
    return df_type[["date_cet", "interval_index", "climatology"]]


def _value_asof_core(
    rows: pd.DataFrame,
    decision_ts: pd.Timestamp,
    historical: bool,
    min_age_days: int,
    tz: str = TZ,
) -> tuple[pd.Series, pd.Series]:
    """Rdzen logiki "najlepsza dostepna wartosc etykiety o chwili T", zwracany jako
    (y, source) -- OBA wyrownane do ``rows.index``. ``rows`` musi miec kolumny:
    ``date_cet``, ``datetime_timezone`` (tz-aware lub konwertowalny), ``TARGET_COL``,
    ``prognoza_d``.

    Zasady (patrz CLAUDE.md/HANDOFF.md "Settlement lag targetu"):
    - prognoza_d dla interwalu jest "opublikowana o T" tylko gdy
      end(interwalu) + PROGNOZA_D_PUB_LAG_MIN <= decision_ts, gdzie
      end = datetime_timezone + 15 min (per-interwalowa dostepnosc, nie per-doba);
    - historical=True: TARGET_COL wolno uzyc TYLKO dla dob starszych niz
      ``min_age_days`` wzgledem daty decyzyjnej (dzisiejszy TARGET_COL dla mlodszej
      doby to potencjalnie pozniejsza rewizja D+4, ktora NIE istniala o T) -- dla
      mlodszych uzywamy opublikowanej prognoza_d; nigdy `combine_first` bez sprawdzenia
      wieku;
    - historical=False (biezaca inferencja/trening): dzisiejszy TARGET_COL jest tym, co
      naprawde mamy teraz -- uzyc go gdy notna (nawet prowizoryczny D+2); inaczej
      opublikowana prognoza_d;
    - gdy zadna wartosc niedostepna -> NaN (wiersz do wykluczenia z treningu).

    Braki wykrywane WYLACZNIE przez isna/notna -- 0 i wartosci ujemne to poprawne dane.
    """
    decision_ts = pd.Timestamp(decision_ts)
    if decision_ts.tzinfo is None:
        decision_ts = decision_ts.tz_localize(tz)

    interval_end = _to_tz_aware(rows["datetime_timezone"], tz) + pd.Timedelta(minutes=15)
    prognoza_available_at = interval_end + pd.Timedelta(minutes=PROGNOZA_D_PUB_LAG_MIN)
    prognoza_published = rows["prognoza_d"].notna() & (prognoza_available_at <= decision_ts)
    target_notna = rows[TARGET_COL].notna()

    decision_date = decision_ts.tz_convert(tz).normalize().tz_localize(None)
    row_dates = pd.to_datetime(rows["date_cet"])
    age_days = (decision_date - row_dates).dt.days

    if historical:
        use_final = (age_days >= min_age_days) & target_notna
    else:
        use_final = target_notna
    use_proxy = (~use_final) & prognoza_published

    y = pd.Series(np.nan, index=rows.index, dtype=float)
    y[use_final] = rows[TARGET_COL][use_final].astype(float)
    y[use_proxy] = rows["prognoza_d"][use_proxy].astype(float)

    source = pd.Series("none", index=rows.index, dtype=object)
    source[use_final] = "final"
    source[use_proxy] = "proxy"
    return y, source


def _attach_prognoza_d(rows: pd.DataFrame, prognoza_d_table: pd.DataFrame) -> pd.DataFrame:
    """Dolacz kolumne ``prognoza_d`` do ``rows`` po (date_cet, interval_index),
    ZACHOWUJAC oryginalny indeks ``rows`` (merge sam go resetuje). Jesli kolumna juz
    jest -- zwraca rows bez zmian."""
    if "prognoza_d" in rows.columns:
        return rows
    prog = prognoza_d_table[["date_cet", "interval_index", "prognoza_d"]].drop_duplicates(
        ["date_cet", "interval_index"]
    )
    base = rows.reset_index(names="_orig_idx")
    merged = base.merge(prog, on=["date_cet", "interval_index"], how="left")
    return merged.set_index("_orig_idx").rename_axis(None)


def build_training_target_asof(
    rows: pd.DataFrame,
    prognoza_d_table: pd.DataFrame,
    decision_ts: str | pd.Timestamp,
    historical: bool = True,
    min_age_days: int | None = None,
    return_source: bool = False,
) -> pd.Series | tuple[pd.Series, pd.Series]:
    """Etykieta treningowa "as-of" dla ``rows`` (per (date_cet, interval_index)),
    wyrownana do ``rows.index``. To wartosc BEZWZGLEDNA celu (y_asof), uzywana wprost
    jako etykieta treningowa formulacji "absolute".

    Nie dodaje prognoza_d do cech modelu -- jest wylacznie fallbackiem ETYKIETY.
    ``decision_ts`` powinien byc tz-aware momentem decyzyjnym danego folda (dla modelu
    D-1: cutoff 20:00 z ``build_cutoff_map``; dla nowcastu: poczatek doby docelowej).
    Zwraca Series (albo (y, source) gdy ``return_source``), source in
    {"final","proxy","none"} -- do diagnostyki liczebnosci zrodel etykiet.
    """
    age_threshold = (
        min_age_days if min_age_days is not None else SK_FINAL_SETTLEMENT_DAYS
    )
    rows = _attach_prognoza_d(rows, prognoza_d_table)
    y, source = _value_asof_core(rows, decision_ts, historical, age_threshold)
    if return_source:
        return y, source
    return y


def climatology_asof(
    pit_table: pd.DataFrame,
    day_type_name: str,
    prognoza_d_table: pd.DataFrame,
    target_dates: list[str] | None = None,
    n: int = CLIMATOLOGY_N,
    min_age_days: int | None = None,
) -> pd.DataFrame:
    """Rolling klimatologia, gdzie okno kazdej daty docelowej X uzywa logiki
    "najlepszej dostepnej wartosci as-of" (jak ``build_training_target_asof``)
    liczonej WZGLEDEM WLASNEGO momentu
    decyzyjnego X (nie "dzisiaj"/momentu budowy tabeli): doba D' z okna wnosi swoj
    ostateczny TARGET_COL tylko jesli byla juz naprawde rozliczona wzgledem X (X - D'
    >= min_age_days), inaczej wnosi prognoza_d. To odzyskuje ostatnie kilka dob, ktore
    prosty filtr wieku (`dates_of_type(as_of_date=..., min_age_days=...)`) odrzucalby
    w calosci -- lepsze, bo wykorzystuje informacje faktycznie dostepna w danym
    momencie zamiast ja porzucac. Patrz CLAUDE.md "Settlement lag targetu".

    ``dates_of_type``/jego filtr wieku zostaja bez zmian jako mechanizm dla PULI DAT
    TRENINGOWYCH/TESTOWYCH modelu D-1 (tam etykieta MUSI byc prawdziwa wartoscia
    rozliczona, nie proxy z prognoza_d) -- ta funkcja dotyczy WYLACZNIE benchmarku
    klimatologii (kolumna raportujaca/porownawcza, nie cecha modelu przy formulacji
    "absolute", ktora dzis wygrywa we wszystkich slotach).

    ``target_dates``: daty, DLA KTORYCH liczyc klimatologie (kazda wlasny moment
    decyzyjny) -- domyslnie kazda "odzyskiwalna" doba tego day_type (uzywane przez
    ``backtesting.walk_forward_backtest`` jako benchmark per fold). Mozna podac
    pojedyncza, jeszcze nierozliczona, przyszla date (np. "jutro" w
    generate_dashboard.py) -- nie musi byc czescia puli kandydatow.
    """
    age_threshold = (
        min_age_days if min_age_days is not None else SK_FINAL_SETTLEMENT_DAYS
    )

    df_type = pit_table.loc[
        pit_table["day_type"] == day_type_name,
        ["date_cet", "interval_index", TARGET_COL],
    ].merge(
        prognoza_d_table[["date_cet", "interval_index", "prognoza_d"]],
        on=["date_cet", "interval_index"],
        how="left",
    )
    usable = df_type[TARGET_COL].notna() | df_type["prognoza_d"].notna()
    complete = usable.groupby(df_type["date_cet"]).transform("all")
    candidate_dates = sorted(df_type.loc[complete, "date_cet"].unique())
    if not candidate_dates:
        return pd.DataFrame(columns=["date_cet", "interval_index", "climatology"])

    pivot_target = (
        df_type[df_type["date_cet"].isin(candidate_dates)]
        .pivot(index="date_cet", columns="interval_index", values=TARGET_COL)
        .reindex(candidate_dates)
    )
    pivot_prog = (
        df_type[df_type["date_cet"].isin(candidate_dates)]
        .pivot(index="date_cet", columns="interval_index", values="prognoza_d")
        .reindex(candidate_dates)
    )
    target_arr = pivot_target.to_numpy(dtype=float)
    prog_arr = pivot_prog.to_numpy(dtype=float)
    dates_index = pd.DatetimeIndex(pd.to_datetime(candidate_dates))

    if target_dates is None:
        target_dates = candidate_dates
    target_dates = sorted(set(target_dates))

    n_intervals = target_arr.shape[1]
    rows = []
    for target_date in target_dates:
        p = int(dates_index.searchsorted(pd.Timestamp(target_date), side="left"))
        start = max(0, p - n)
        if p - start < n:
            continue  # za malo historii jeszcze -- ten sam prog co rolling(n, min_periods=n)
        boundary = int(
            dates_index.searchsorted(
                pd.Timestamp(target_date) - pd.Timedelta(days=age_threshold),
                side="right",
            )
        )
        boundary = min(max(boundary, start), p)

        final_part = target_arr[start:boundary, :]
        final_fallback = np.where(
            np.isnan(final_part), prog_arr[start:boundary, :], final_part
        )
        early_part = prog_arr[boundary:p, :]
        combined = np.vstack([final_fallback, early_part])
        mean_row = (
            np.nanmean(combined, axis=0)
            if combined.shape[0]
            else np.full(n_intervals, np.nan)
        )
        for interval_index, value in zip(pivot_target.columns, mean_row):
            rows.append((target_date, interval_index, value))

    return pd.DataFrame(rows, columns=["date_cet", "interval_index", "climatology"])


def feature_columns(
    feature_set_name: str,
    pit_table: pd.DataFrame,
) -> list[str]:
    """Return model features, explicitly excluding intraday SK fields."""
    sk_feature_columns = [
        column for column in SK_FORECAST_COLS if column in pit_table.columns
    ]
    columns = list(CALENDAR_FEATURE_COLS) + sk_feature_columns
    if feature_set_name.startswith("full"):
        excluded_source = (
            None
            if feature_set_name == "full"
            else feature_set_name[len("full_minus_") :]
        )
        for source_name, prefix in SOURCE_PREFIXES.items():
            if source_name != excluded_source:
                columns += [
                    column
                    for column in pit_table.columns
                    if column.startswith(prefix)
                ]
    return [column for column in columns if column in pit_table.columns]