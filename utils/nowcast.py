from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from config import TZ
from config_models import (
    BPKD_FEATURE_COLS,
    BPKD_RENAME,
    PK5_FEATURE_COLS,
    PK5_RENAME,
    PROGNOZA_D_PUB_LAG_MIN,
    REDOZE_COLS,
    TARGET_COL,
)
from ml_config import (
    NOWCAST_FEATURES_RIDGE,
    NOWCAST_LEAD_BUCKETS,
    NOWCAST_RESID_CAP_Q,
    NOWCAST_RIDGE_ALPHAS,
    NOWCAST_SOFAR_K,
)
from utils.data_processing import absolute_hour, build_cutoff_map, build_training_target_asof

KEYS = ["date_cet", "interval_index"]
IDA_COLS = ["ida2_price"]
RDN_EUR_COL = "rdn__dayahead_price[EUR/MWh]"
MIN_TRAIN_ROWS_PER_BUCKET = 30


def _lead_bucket_index(lead_min: np.ndarray) -> np.ndarray:
    return np.searchsorted(NOWCAST_LEAD_BUCKETS, lead_min, side="right")


def _select_alpha_grouped(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alphas: tuple[float, ...] = NOWCAST_RIDGE_ALPHAS,
) -> float:
    unique_groups = np.unique(groups)
    fallback = alphas[len(alphas) // 2]
    if len(unique_groups) < 3:
        return fallback
    splitter = GroupKFold(n_splits=int(min(5, len(unique_groups))))
    best_alpha, best_mse = fallback, np.inf
    for alpha in alphas:
        fold_mse = [
            float(np.mean((Ridge(alpha=alpha).fit(x[train], y[train]).predict(x[valid]) - y[valid]) ** 2))
            for train, valid in splitter.split(x, y, groups)
        ]
        mse = float(np.mean(fold_mse))
        if mse < best_mse:
            best_mse, best_alpha = mse, alpha
    return best_alpha


def _ridge_correction(
    train: pd.DataFrame,
    test: pd.DataFrame,
    resid: pd.Series,
    feats: list[str],
) -> np.ndarray:
    feats = [column for column in feats if column in train.columns and column in test.columns]
    resid = np.asarray(resid, dtype=float)
    y_pred = test["y_pred_d1"].to_numpy(dtype=float).copy()
    correction = np.zeros(len(test), dtype=float)

    train_bucket = _lead_bucket_index(train["lead_min"].to_numpy())
    test_bucket = _lead_bucket_index(test["lead_min"].to_numpy())
    train_has_gap = train["gap_own_mean"].notna().to_numpy()
    train_dates = train["date_cet"].to_numpy()
    x_train_all = np.nan_to_num(train[feats].to_numpy(dtype=float), nan=0.0)
    x_test_all = np.nan_to_num(test[feats].to_numpy(dtype=float), nan=0.0)

    for bucket in range(len(NOWCAST_LEAD_BUCKETS)):
        test_mask = test_bucket == bucket
        train_mask = (train_bucket == bucket) & train_has_gap & ~np.isnan(resid)
        if test_mask.sum() == 0 or train_mask.sum() < MIN_TRAIN_ROWS_PER_BUCKET:
            continue  # too little data, this bucket keeps correction 0
        std = x_train_all[train_mask].std(axis=0)
        std[(std == 0) | ~np.isfinite(std)] = 1.0  # constant column: no influence, no division by 0
        x_train = x_train_all[train_mask] / std
        x_test = x_test_all[test_mask] / std
        y_train = resid[train_mask]
        alpha = _select_alpha_grouped(x_train, y_train, train_dates[train_mask])
        model = Ridge(alpha=alpha).fit(x_train, y_train)
        cap = float(np.quantile(np.abs(y_train), NOWCAST_RESID_CAP_Q))
        correction[test_mask] = np.clip(model.predict(x_test), -cap, cap)

    # availability rule: no published prognoza_d yet, no correction
    correction[test["gap_own_mean"].isna().to_numpy()] = 0.0
    return y_pred + correction


def _run_timestamps_for_dates(dates, tz: str = TZ) -> pd.DataFrame:
    unique_dates = sorted(set(dates))
    grid = pd.MultiIndex.from_product(
        [unique_dates, range(96)], names=["date_cet", "run_step"]
    ).to_frame(index=False)
    naive = pd.to_datetime(grid["date_cet"]) + pd.to_timedelta(grid["run_step"] * 15, unit="m")
    grid["run_ts"] = naive.dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
    return grid


def _asof_table(
    df_source: pd.DataFrame,
    pit_grid: pd.DataFrame,
    value_cols: list[str],
    rename: dict[str, str],
    key: str,
    cutoff_hour: int,
    tz: str,
) -> pd.DataFrame:
    tz_ns = f"datetime64[ns, {tz}]"
    value_cols = [column for column in value_cols if column in df_source.columns]

    raw = df_source[["datetime_timezone", "exec_datetime_cet"] + value_cols].copy()
    # merge_asof needs an exact dtype match on the by column, the sources mix ns/us precision
    raw["datetime_timezone"] = raw["datetime_timezone"].astype(tz_ns)
    raw["exec_datetime_cet"] = raw["exec_datetime_cet"].astype(tz_ns)
    if key == "_abs_hour":
        raw["_abs_hour"] = absolute_hour(raw["datetime_timezone"], tz=tz).astype(tz_ns)
    raw = raw.dropna(subset=["exec_datetime_cet"]).sort_values([key, "exec_datetime_cet"])
    changed = raw[value_cols].ne(raw[value_cols].shift()).any(axis=1)
    same_key = raw[key].eq(raw[key].shift())
    raw = raw.loc[changed | ~same_key, [key, "exec_datetime_cet"] + value_cols]
    # merge_asof needs the on column globally sorted, by only restricts the candidates
    raw = raw.sort_values("exec_datetime_cet").reset_index(drop=True)

    grid = pit_grid[KEYS + ["datetime_timezone"]].drop_duplicates().copy()
    grid["date_cet"] = grid["date_cet"].astype(str)
    grid["datetime_timezone"] = grid["datetime_timezone"].astype(tz_ns)
    if key == "_abs_hour":
        grid["_abs_hour"] = absolute_hour(grid["datetime_timezone"], tz=tz).astype(tz_ns)

    run_grid = _run_timestamps_for_dates(grid["date_cet"].unique(), tz=tz)
    run_grid["run_ts"] = run_grid["run_ts"].astype(tz_ns)
    queries = grid.merge(run_grid, on="date_cet", how="inner").rename(
        columns={"run_ts": "_query_ts", "run_step": "asof_step"}
    )

    cutoff_map = build_cutoff_map(grid["date_cet"], cutoff_hour=cutoff_hour, tz=tz)
    sentinel = grid.copy()
    sentinel["asof_step"] = -1
    sentinel["_query_ts"] = pd.to_datetime(sentinel["date_cet"].map(cutoff_map)).astype(tz_ns)

    queries = pd.concat([queries, sentinel], ignore_index=True)
    queries = queries.dropna(subset=["_query_ts"]).sort_values("_query_ts").reset_index(drop=True)

    merged = pd.merge_asof(
        queries, raw, left_on="_query_ts", right_on="exec_datetime_cet", by=key, direction="backward"
    )
    drop = ["_query_ts", "exec_datetime_cet", "datetime_timezone"]
    if key == "_abs_hour":
        drop.append("_abs_hour")
    return merged.drop(columns=drop).rename(columns=rename)


def build_bpkd_asof_table(
    df_bpkd: pd.DataFrame, pit_grid: pd.DataFrame, cutoff_hour: int = 20, tz: str = TZ
) -> pd.DataFrame:
    return _asof_table(
        df_bpkd, pit_grid, BPKD_FEATURE_COLS, BPKD_RENAME, "datetime_timezone", cutoff_hour, tz
    )


def build_pk5_asof_table(
    df_pk5: pd.DataFrame, pit_grid: pd.DataFrame, cutoff_hour: int = 20, tz: str = TZ
) -> pd.DataFrame:
    return _asof_table(df_pk5, pit_grid, PK5_FEATURE_COLS, PK5_RENAME, "_abs_hour", cutoff_hour, tz)


def _sofar_features(day_df: pd.DataFrame, run_ts: pd.Timestamp) -> dict[str, float]:
    interval_end = day_df["datetime_timezone"] + pd.Timedelta(minutes=15)
    published_mask = interval_end + pd.Timedelta(minutes=PROGNOZA_D_PUB_LAG_MIN) <= run_ts
    published = day_df[published_mask]
    published = published[published["prognoza_d"].notna()].sort_values("interval_index")
    if published.empty:
        return {"gap_own_last": np.nan, "gap_own_mean": np.nan}
    tail = published.tail(NOWCAST_SOFAR_K)
    gap_own = tail["prognoza_d"] - tail["y_pred_d1"]
    return {"gap_own_last": gap_own.iloc[-1], "gap_own_mean": gap_own.mean()}


def _attach_asof_deltas(
    rows: pd.DataFrame,
    asof_table: pd.DataFrame,
    renamed_cols: list[str],
    prefix: str,
) -> pd.DataFrame:
    per_run = asof_table[asof_table["asof_step"] >= 0].rename(columns={"asof_step": "run_step"})
    rows = rows.merge(per_run, on=KEYS + ["run_step"], how="left")
    snapshot = asof_table[asof_table["asof_step"] == -1].drop(columns=["asof_step"])
    rows = rows.merge(snapshot, on=KEYS, how="left", suffixes=("", "_d1snap"))
    for column in renamed_cols:
        name = column.removeprefix(f"{prefix}_")
        rows[f"{prefix}_delta_{name}"] = rows[column] - rows[f"{column}_d1snap"]
    return rows


def build_nowcast_table(
    pit_table: pd.DataFrame,
    fold_records: pd.DataFrame,
    bpkd_asof: pd.DataFrame,
    prognoza_d_table: pd.DataFrame,
    ida_table: pd.DataFrame,
    pk5_asof: pd.DataFrame,
    redoze_table: pd.DataFrame,
) -> pd.DataFrame:
    best = fold_records[KEYS + ["y_pred"]].rename(columns={"y_pred": "y_pred_d1"})
    best["interval_index"] = best["interval_index"].astype(int)
    assert not best.duplicated(KEYS).any(), (
        "fold_records must be unique per (date_cet, interval_index), pass one selected configuration"
    )

    base = pit_table.copy()
    base["interval_index"] = base["interval_index"].astype(int)
    base = base.merge(best, on=KEYS, how="inner")
    base = base.merge(prognoza_d_table, on=KEYS, how="left")
    redoze = redoze_table.copy()
    redoze["interval_index"] = redoze["interval_index"].astype(int)
    base = base.merge(redoze[KEYS + REDOZE_COLS], on=KEYS, how="left")
    base = base.merge(ida_table, on=KEYS, how="left")

    run_grid = _run_timestamps_for_dates(base["date_cet"].unique())
    runs_by_date = {
        date_cet: group.reset_index(drop=True) for date_cet, group in run_grid.groupby("date_cet")
    }
    day_frames = []
    for date_cet, day_df in base.groupby("date_cet"):
        day_df = day_df.sort_values("interval_index")
        day_runs = runs_by_date.get(date_cet)
        if day_runs is None:
            continue
        ida_exec_ts = day_df["ida_exec_ts"].iloc[0]
        for run_step, run_ts in zip(day_runs["run_step"], day_runs["run_ts"]):
            if pd.isna(run_ts):
                continue
            future = day_df[day_df["datetime_timezone"] >= run_ts].copy()
            if future.empty:
                continue
            future["run_step"] = run_step
            future["lead_min"] = (future["datetime_timezone"] - run_ts).dt.total_seconds() / 60.0
            for name, value in _sofar_features(day_df, run_ts).items():
                future[name] = value
            if pd.isna(ida_exec_ts) or run_ts < ida_exec_ts:
                future[IDA_COLS] = np.nan  # auction results not fetched yet at this run
            day_frames.append(future)
    rows = pd.concat(day_frames, ignore_index=True).drop(columns=["ida_exec_ts"])

    rows = _attach_asof_deltas(rows, bpkd_asof, list(BPKD_RENAME.values()), "bpkd")
    rows = _attach_asof_deltas(rows, pk5_asof, list(PK5_RENAME.values()), "pk5")
    if "ida2_price" in rows.columns and RDN_EUR_COL in rows.columns:
        rows["ida2_minus_rdn"] = rows["ida2_price"] - rows[RDN_EUR_COL]
    else:
        rows["ida2_minus_rdn"] = np.nan
    return rows


def _training_residuals(
    train: pd.DataFrame,
    prognoza_d_table: pd.DataFrame,
    decision_ts: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.Series]:
    y_label = build_training_target_asof(train, prognoza_d_table, decision_ts=decision_ts)
    ok = y_label.notna() & train["y_pred_d1"].notna()
    return train[ok], (y_label - train["y_pred_d1"])[ok]


def nowcast_live(
    nowcast_table: pd.DataFrame,
    day_type_name: str,
    target_date: str | pd.Timestamp,
    n_history: int,
    prognoza_d_table: pd.DataFrame,
) -> pd.DataFrame:
    td = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    settled = sorted(nowcast_table.loc[
        (nowcast_table["day_type"] == day_type_name)
        & nowcast_table[TARGET_COL].notna()
        & (nowcast_table["date_cet"] < td),
        "date_cet",
    ].unique())
    train_dates = settled[-n_history:]
    if not train_dates:
        raise RuntimeError(f"no settled '{day_type_name}' history before {td}")
    train = nowcast_table[nowcast_table["date_cet"].isin(train_dates)]
    test = nowcast_table[nowcast_table["date_cet"] == td].copy()
    if test.empty:
        raise RuntimeError(f"no nowcast rows for {td}, is there a D-1 fold and prognoza_d?")

    train, resid = _training_residuals(train, prognoza_d_table, pd.Timestamp(td, tz=TZ))
    if train.empty:
        raise RuntimeError("no usable training rows, every residual is NaN")

    test["y_pred_nowcast"] = _ridge_correction(train, test, resid, NOWCAST_FEATURES_RIDGE)
    test["day_type"] = day_type_name
    test["n_history"] = n_history
    return test.reset_index(drop=True)


def nowcast_board(
    live_rows: pd.DataFrame,
    now_ts: pd.Timestamp | None = None,
    tz: str = TZ,
) -> pd.DataFrame:
    d = live_rows.copy()
    d["run_ts"] = d["datetime_timezone"] - pd.to_timedelta(d["lead_min"], unit="m")
    if now_ts is None:
        picked = d.sort_values("lead_min").groupby("interval_index", as_index=False).head(1)
        return picked.sort_values("interval_index").reset_index(drop=True)

    now_ts = pd.Timestamp(now_ts)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize(tz)
    available = d[d["run_ts"] <= now_ts]
    picked = available.sort_values("run_ts").groupby("interval_index", as_index=False).tail(1)
    missing = set(d["interval_index"]) - set(picked["interval_index"])
    if missing:
        fallback = (
            d[d["interval_index"].isin(missing)]
            .sort_values("lead_min")
            .groupby("interval_index", as_index=False)
            .head(1)
        )
        picked = pd.concat([picked, fallback], ignore_index=True)
    return picked.sort_values("interval_index").reset_index(drop=True)
