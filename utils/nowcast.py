import numpy as np
import pandas as pd
import os

from config import TARGET_COL, BASE_FORECAST_COL, CACHE_DIR, TZ, PROGNOZA_D_PUB_LAG_MIN
from utils.backtesting import select_rolling_instances
from utils.data_processing import build_training_target_asof
from utils.model import make_model, make_nowcast_model

NOWCAST_TRAIN_N_HISTORY = {"workday": 30, "saturday": 15, "sunday": 15}

NOWCAST_SOFAR_K = 8  # ile ostatnich opublikowanych interwalow wchodzi do cech "biezacego bledu doby"

BPKD_DELTA_FEATURES = [
    "bpkd_delta_zapotrzebowanie", "bpkd_delta_rezerwa_ponad", "bpkd_delta_rezerwa_ponizej",
    "bpkd_delta_pv", "bpkd_delta_wiatr",
]

PK5_DELTA_FEATURES = [
    "pk5_delta_zapotrzebowanie", "pk5_delta_rezerwa_wymagana", "pk5_delta_nadwyzka",
    "pk5_delta_moc_dyspozycyjna", "pk5_delta_moc_dyspozycyjna_dla_osp",
    "pk5_delta_saldo_wymiany", "pk5_delta_obowiazki_mocowe", "pk5_delta_wiatr", "pk5_delta_pv",
]

IDA_FEATURES = ["ida2_price", "ida3_price", "ida3_minus_ida2"]

REDOZE_COLS = ["redoze_fw_sys", "redoze_pv_sys", "redoze_fw_bal", "redoze_pv_bal"]

NOWCAST_FEATURES = [
    "lead_min", "run_step", "n_published",
    "interval_index", "hour", "interval_sin", "interval_cos",
    "month_sin", "month_cos", "doy_sin", "doy_cos", "is_holiday",
    BASE_FORECAST_COL, "y_pred_d1",
    *BPKD_DELTA_FEATURES,
    *PK5_DELTA_FEATURES,
    "gap_d1_last", "gap_d1_mean", "gap_own_last", "gap_own_mean",
    *IDA_FEATURES,
]

NOWCAST_FEATURES_MIN = ["lead_min", "n_published", "gap_own_mean", "gap_own_last",
                        "interval_sin", "interval_cos", "hour"]

NOWCAST_FEATURES_DELTAS = NOWCAST_FEATURES_MIN + BPKD_DELTA_FEATURES + PK5_DELTA_FEATURES + IDA_FEATURES

NOWCAST_FEATURES_RIDGE = (
    ["gap_own_mean", "gap_own_last"]
    + BPKD_DELTA_FEATURES + PK5_DELTA_FEATURES + REDOZE_COLS
    + ["ida2_minus_rdn"]
)

NOWCAST_LEAD_BUCKETS = (30, 60, 180, 360, 1440)

_BPKD_RENAME = {
    "zapotrzebowanie_na_moc_KSE[MW]": "bpkd_zapotrzebowanie",
    "rezerwa_mocy_ponad_zapotrzebowanie[MW]": "bpkd_rezerwa_ponad",
    "rezerwa_mocy_ponizej_zapotrzebowania[MW]": "bpkd_rezerwa_ponizej",
    "sumaryczna_generacja_zrodel_fotowoltaicznych[MW]": "bpkd_pv",
    "sumaryczna_generacja_zrodel_wiatrowych[MW]": "bpkd_wiatr",
}

BPKD_ASOF_CACHE_FILENAME = "bpkd_intraday_asof15min_12mo.parquet"

_PK5_RENAME = {
    "prognozowane_zapotrzebowanie_sieci[MW]": "pk5_zapotrzebowanie",
    "wymagana_rezerwa_mocy_OSP[MW]": "pk5_rezerwa_wymagana",
    "nadwyzka_mocy_dostepna_dla_OSP[MW]": "pk5_nadwyzka",
    "moc_dyspozycyjna_JW_i_magazynow_energii_swiadczacych_uslugi_bilansujace_w_ramach_RB[MW]": "pk5_moc_dyspozycyjna",
    "moc_dyspozycyjna_JW_i_magazynow_energii_swiadczacych_uslugi_bilansujace_w_ramach_RB_dostepna_dla_OSP[MW]": "pk5_moc_dyspozycyjna_dla_osp",
    "planowane_saldo_wymiany_miedzysystemowej[MW]": "pk5_saldo_wymiany",
    "obowiazki_mocowe_wszystkich_jednostek_rynku_mocy[MW]": "pk5_obowiazki_mocowe",
    "prognozowana_sumaryczna_generacja_zrodel_wiatrowych[MW]": "pk5_wiatr",
    "prognozowana_sumaryczna_generacja_zrodel_fotowoltaicznych[MW]": "pk5_pv",
}

PK5_ASOF_CACHE_FILENAME = "pk5_intraday_asof15min_12mo.parquet"


def _lead_bucket_index(lead_min):
    return np.searchsorted(NOWCAST_LEAD_BUCKETS, lead_min, side="right")


def _fit_ols_beta(train, resid=None):
    if resid is None:
        resid = (train[TARGET_COL] - train["y_pred_d1"]).to_numpy()
    else:
        resid = np.asarray(resid, dtype=float)
    gap = train["gap_own_mean"].to_numpy()
    bucket = _lead_bucket_index(train["lead_min"].to_numpy())
    betas = {}
    for b in range(len(NOWCAST_LEAD_BUCKETS)):
        m = (bucket == b) & ~np.isnan(gap) & ~np.isnan(resid)
        betas[b] = float(np.sum(gap[m] * resid[m]) / np.sum(gap[m] ** 2)) if m.sum() >= 20 else 0.0
    return betas


def _predict_ols_beta(betas, test):
    gap = test["gap_own_mean"].fillna(0).to_numpy()
    bucket = _lead_bucket_index(test["lead_min"].to_numpy())
    beta_vec = np.array([betas[b] for b in bucket])
    return test["y_pred_d1"].to_numpy() + beta_vec * gap


NOWCAST_RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


def _select_alpha_grouped(X, y, groups, alphas=NOWCAST_RIDGE_ALPHAS):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    uniq = np.unique(groups)
    if len(uniq) < 3:
        return alphas[len(alphas) // 2]  # za malo dob na CV -> srodkowa alpha (bezpieczna)
    n_splits = int(min(5, len(uniq)))
    gkf = GroupKFold(n_splits=n_splits)
    best_alpha, best_mse = alphas[len(alphas) // 2], np.inf
    for a in alphas:
        mses = []
        for tr_idx, va_idx in gkf.split(X, y, groups):
            m = Ridge(alpha=a).fit(X[tr_idx], y[tr_idx])
            mses.append(float(np.mean((m.predict(X[va_idx]) - y[va_idx]) ** 2)))
        mse = float(np.mean(mses))
        if mse < best_mse:
            best_mse, best_alpha = mse, a
    return best_alpha


def _ridge_correction(train, test, resid, feats, cap_q=0.99, coef_sink=None):
    from sklearn.linear_model import Ridge

    feats = [c for c in feats if c in train.columns and c in test.columns]
    resid = np.asarray(resid, dtype=float)
    y_pred = test["y_pred_d1"].to_numpy(dtype=float).copy()
    corr = np.zeros(len(test), dtype=float)

    tr_bucket = _lead_bucket_index(train["lead_min"].to_numpy())
    te_bucket = _lead_bucket_index(test["lead_min"].to_numpy())
    gap_tr = train["gap_own_mean"].notna().to_numpy()
    tr_dates = train["date_cet"].to_numpy()

    Xtr_all = np.nan_to_num(train[feats].to_numpy(dtype=float), nan=0.0)
    Xte_all = np.nan_to_num(test[feats].to_numpy(dtype=float), nan=0.0)

    for b in range(len(NOWCAST_LEAD_BUCKETS)):
        te_mask = te_bucket == b
        tr_mask = (tr_bucket == b) & gap_tr & ~np.isnan(resid)
        if te_mask.sum() == 0 or tr_mask.sum() < 30:
            continue  # za malo danych -> brak korekty dla tego bucketu (corr=0)
        std = Xtr_all[tr_mask].std(axis=0)
        std[(std == 0) | ~np.isfinite(std)] = 1.0  # kolumna staly/0 -> brak wplywu, bez dzielenia przez 0
        Xtr = Xtr_all[tr_mask] / std
        Xte = Xte_all[te_mask] / std
        ytr = resid[tr_mask]
        alpha = _select_alpha_grouped(Xtr, ytr, tr_dates[tr_mask])
        model = Ridge(alpha=alpha).fit(Xtr, ytr)
        cap = float(np.quantile(np.abs(ytr), cap_q))
        corr[te_mask] = np.clip(model.predict(Xte), -cap, cap)
        if coef_sink is not None:
            coef_sink.append({"bucket": b, "alpha": float(alpha), "n_train": int(tr_mask.sum()),
                              **{f: float(w) for f, w in zip(feats, model.coef_)}})

    # regula dostepnosci: brak gap_own -> brak korekty
    corr[test["gap_own_mean"].isna().to_numpy()] = 0.0
    return y_pred + corr


def _run_timestamps_for_dates(dates, tz=TZ):
    unique_dates = sorted(set(dates))
    grid = pd.MultiIndex.from_product(
        [unique_dates, range(96)], names=["date_cet", "run_step"]
    ).to_frame(index=False)
    naive = pd.to_datetime(grid["date_cet"]) + pd.to_timedelta(grid["run_step"] * 15, unit="m")
    grid["run_ts"] = naive.dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
    return grid


def build_bpkd_asof_table(df_bpkd, pit_grid, cutoff_hour=20, tz=TZ):
    from utils.data_processing import _to_tz_aware, build_cutoff_map
    from config import BPKD_FEATURE_COLS

    value_cols = [c for c in BPKD_FEATURE_COLS if c in df_bpkd.columns]
    raw = df_bpkd[["datetime_timezone", "exec_datetime_cet"] + value_cols].copy()
    # merge_asof's `by` column requires an EXACT dtype match (unlike a plain merge,
    # which coerces) -- source frames mix ns/us datetime64 precision, so force both
    # sides (raw and queries, below) to the same precision explicitly.
    raw["datetime_timezone"] = _to_tz_aware(raw["datetime_timezone"]).astype(
        "datetime64[ns, %s]" % tz
    )
    raw["exec_datetime_cet"] = (
        pd.to_datetime(raw["exec_datetime_cet"], utc=True)
        .dt.tz_convert(tz)
        .astype("datetime64[ns, %s]" % tz)
    )
    raw = raw.dropna(subset=["exec_datetime_cet"])
    raw = raw.sort_values(["datetime_timezone", "exec_datetime_cet"])
    changed = (raw[value_cols].ne(raw[value_cols].shift())).any(axis=1)
    same_interval = raw["datetime_timezone"].eq(raw["datetime_timezone"].shift())
    raw = raw[changed | ~same_interval]
    # merge_asof requires global monotonic order on the "on" column (grouping via
    # `by` restricts candidate matches, it does not relax this requirement).
    raw = raw.sort_values("exec_datetime_cet").reset_index(drop=True)

    grid = pit_grid[["date_cet", "interval_index", "datetime_timezone"]].drop_duplicates().copy()
    grid["date_cet"] = grid["date_cet"].astype(str)
    grid["datetime_timezone"] = _to_tz_aware(grid["datetime_timezone"]).astype(
        "datetime64[ns, %s]" % tz
    )

    run_grid = _run_timestamps_for_dates(grid["date_cet"].unique(), tz=tz)
    run_grid["run_ts"] = run_grid["run_ts"].astype("datetime64[ns, %s]" % tz)
    queries = grid.merge(run_grid, on="date_cet", how="inner")
    queries = queries.rename(columns={"run_ts": "_query_ts", "run_step": "asof_step"})

    cutoff_map = build_cutoff_map(grid["date_cet"], cutoff_hour=cutoff_hour, tz=tz)
    sentinel = grid.copy()
    sentinel["asof_step"] = -1
    sentinel["_query_ts"] = pd.to_datetime(
        sentinel["date_cet"].map(cutoff_map)
    ).astype("datetime64[ns, %s]" % tz)

    queries = pd.concat([queries, sentinel], ignore_index=True)
    queries = queries.dropna(subset=["_query_ts"]).sort_values("_query_ts").reset_index(drop=True)

    merged = pd.merge_asof(
        queries,
        raw,
        left_on="_query_ts",
        right_on="exec_datetime_cet",
        by="datetime_timezone",
        direction="backward",
    )
    merged = merged.drop(columns=["_query_ts", "exec_datetime_cet", "datetime_timezone"])
    return merged.rename(columns=_BPKD_RENAME)


def load_bpkd_intraday_cache(filename=BPKD_ASOF_CACHE_FILENAME):
    path = os.path.join(CACHE_DIR, filename)
    d = pd.read_parquet(path)
    d["interval_index"] = d["interval_index"].astype(int)
    d["asof_step"] = d["asof_step"].astype(int)
    return d


def build_pk5_asof_table(df_pk5, pit_grid, cutoff_hour=20, tz=TZ):
    from utils.data_processing import _abs_hour, _to_tz_aware, build_cutoff_map
    from config import PK5_FEATURE_COLS

    value_cols = [c for c in PK5_FEATURE_COLS if c in df_pk5.columns]
    raw = df_pk5[["datetime_timezone", "exec_datetime_cet"] + value_cols].copy()
    raw["datetime_timezone"] = _to_tz_aware(raw["datetime_timezone"])
    raw["_abs_hour"] = _abs_hour(raw["datetime_timezone"], tz=tz).astype(
        "datetime64[ns, %s]" % tz
    )
    raw["exec_datetime_cet"] = (
        pd.to_datetime(raw["exec_datetime_cet"], utc=True)
        .dt.tz_convert(tz)
        .astype("datetime64[ns, %s]" % tz)
    )
    raw = raw.dropna(subset=["exec_datetime_cet"])
    raw = raw.sort_values(["_abs_hour", "exec_datetime_cet"])
    changed = (raw[value_cols].ne(raw[value_cols].shift())).any(axis=1)
    same_hour = raw["_abs_hour"].eq(raw["_abs_hour"].shift())
    raw = raw[changed | ~same_hour]
    raw = raw[["_abs_hour", "exec_datetime_cet"] + value_cols]
    # merge_asof requires global monotonic order on the "on" column.
    raw = raw.sort_values("exec_datetime_cet").reset_index(drop=True)

    grid = pit_grid[["date_cet", "interval_index", "datetime_timezone"]].drop_duplicates().copy()
    grid["date_cet"] = grid["date_cet"].astype(str)
    grid["datetime_timezone"] = _to_tz_aware(grid["datetime_timezone"])
    grid["_abs_hour"] = _abs_hour(grid["datetime_timezone"], tz=tz).astype(
        "datetime64[ns, %s]" % tz
    )

    run_grid = _run_timestamps_for_dates(grid["date_cet"].unique(), tz=tz)
    run_grid["run_ts"] = run_grid["run_ts"].astype("datetime64[ns, %s]" % tz)
    queries = grid.merge(run_grid, on="date_cet", how="inner")
    queries = queries.rename(columns={"run_ts": "_query_ts", "run_step": "asof_step"})

    cutoff_map = build_cutoff_map(grid["date_cet"], cutoff_hour=cutoff_hour, tz=tz)
    sentinel = grid.copy()
    sentinel["asof_step"] = -1
    sentinel["_query_ts"] = pd.to_datetime(
        sentinel["date_cet"].map(cutoff_map)
    ).astype("datetime64[ns, %s]" % tz)

    queries = pd.concat([queries, sentinel], ignore_index=True)
    queries = queries.dropna(subset=["_query_ts"]).sort_values("_query_ts").reset_index(drop=True)

    merged = pd.merge_asof(
        queries,
        raw,
        left_on="_query_ts",
        right_on="exec_datetime_cet",
        by="_abs_hour",
        direction="backward",
    )
    merged = merged.drop(columns=["_query_ts", "exec_datetime_cet", "_abs_hour", "datetime_timezone"])
    return merged.rename(columns=_PK5_RENAME)


def load_pk5_intraday_cache(filename=PK5_ASOF_CACHE_FILENAME):
    path = os.path.join(CACHE_DIR, filename)
    d = pd.read_parquet(path)
    d["interval_index"] = d["interval_index"].astype(int)
    d["asof_step"] = d["asof_step"].astype(int)
    return d


def _sofar_features(day_df, run_ts):
    interval_end = day_df["datetime_timezone"] + pd.Timedelta(minutes=15)
    published_mask = interval_end + pd.Timedelta(minutes=PROGNOZA_D_PUB_LAG_MIN) <= run_ts
    published = day_df[published_mask]
    published = published[published["prognoza_d"].notna()].sort_values("interval_index")
    if published.empty:
        return {"n_published": 0, "gap_d1_last": np.nan, "gap_d1_mean": np.nan,
                "gap_own_last": np.nan, "gap_own_mean": np.nan}
    tail = published.tail(NOWCAST_SOFAR_K)
    gap_d1 = tail["prognoza_d"] - tail[BASE_FORECAST_COL]
    gap_own = tail["prognoza_d"] - tail["y_pred_d1"]
    return {"n_published": len(published),
            "gap_d1_last": gap_d1.iloc[-1], "gap_d1_mean": gap_d1.mean(),
            "gap_own_last": gap_own.iloc[-1], "gap_own_mean": gap_own.mean()}


def prepare_ida_table(df_ida, tz=TZ):
    d = df_ida[df_ida["auction"].isin(["IDA2", "IDA3"])].copy()
    d["date_cet"] = d["date_cet"].astype(str)
    d["interval_index"] = d["interval_index"].astype(int)
    # mixed formats in the source: some timestamps carry fractional seconds, some don't.
    d["exec_datetime_cet"] = pd.to_datetime(
        d["exec_datetime_cet"], utc=True, format="ISO8601"
    ).dt.tz_convert(tz)

    pivot = d.pivot_table(
        index=["date_cet", "interval_index"],
        columns="auction",
        values="price[EUR]",
        aggfunc="first",
    ).reset_index()
    pivot = pivot.rename(columns={"IDA2": "ida2_price", "IDA3": "ida3_price"})
    for col in ("ida2_price", "ida3_price"):
        if col not in pivot.columns:
            pivot[col] = np.nan
    pivot["ida3_minus_ida2"] = pivot["ida3_price"] - pivot["ida2_price"]

    exec_ts = d.groupby("date_cet")["exec_datetime_cet"].first().rename("ida_exec_ts")
    return pivot.merge(exec_ts, on="date_cet", how="left")


def build_nowcast_table(pit_table, fold_records, bpkd_asof, prognoza_d_table, ida_table=None,
                         pk5_asof=None, redoze_table=None):
    best = fold_records[["date_cet", "interval_index", "y_pred"]].rename(
        columns={"y_pred": "y_pred_d1"}
    )
    best["interval_index"] = best["interval_index"].astype(int)
    assert not best.duplicated(["date_cet", "interval_index"]).any(), (
        "fold_records ma duplikaty (date_cet, interval_index) -- podaj juz "
        "wyselekcjonowany zbior (np. backtesting.build_honest_fold_records()), "
        "nie surowy sweep wielu konfiguracji n_history/formulation"
    )

    base = pit_table.copy()
    base["interval_index"] = base["interval_index"].astype(int)
    base = base.merge(best, on=["date_cet", "interval_index"], how="inner")
    base = base.merge(prognoza_d_table, on=["date_cet", "interval_index"], how="left")

    if redoze_table is not None:
        rt = redoze_table.copy()
        rt["interval_index"] = rt["interval_index"].astype(int)
        base = base.merge(
            rt[["date_cet", "interval_index"] + REDOZE_COLS],
            on=["date_cet", "interval_index"], how="left",
        )
    else:
        for c in REDOZE_COLS:
            base[c] = np.nan

    if ida_table is not None:
        base = base.merge(ida_table, on=["date_cet", "interval_index"], how="left")
    else:
        base["ida2_price"] = np.nan
        base["ida3_price"] = np.nan
        base["ida3_minus_ida2"] = np.nan
        base["ida_exec_ts"] = pd.NaT

    run_grid = _run_timestamps_for_dates(base["date_cet"].unique())
    run_grid_by_date = {
        date_cet: group.reset_index(drop=True)
        for date_cet, group in run_grid.groupby("date_cet")
    }

    ida_cols = ["ida2_price", "ida3_price", "ida3_minus_ida2"]
    day_frames = []
    for date_cet, day_df in base.groupby("date_cet"):
        day_df = day_df.sort_values("interval_index")
        day_runs = run_grid_by_date.get(date_cet)
        if day_runs is None:
            continue
        day_ida_exec_ts = day_df["ida_exec_ts"].iloc[0]
        for run_step, run_ts in zip(day_runs["run_step"], day_runs["run_ts"]):
            if pd.isna(run_ts):
                continue
            future = day_df[day_df["datetime_timezone"] >= run_ts].copy()
            if future.empty:
                continue
            future["run_step"] = run_step
            future["lead_min"] = (
                (future["datetime_timezone"] - run_ts).dt.total_seconds() / 60.0
            )
            for k, v in _sofar_features(day_df, run_ts).items():
                future[k] = v
            if pd.isna(day_ida_exec_ts) or run_ts < day_ida_exec_ts:
                future[ida_cols] = np.nan
            day_frames.append(future)
    rows = pd.concat(day_frames, ignore_index=True)
    rows = rows.drop(columns=["ida_exec_ts"])

    asof = bpkd_asof[bpkd_asof["asof_step"] >= 0].rename(columns={"asof_step": "run_step"})
    rows = rows.merge(asof, on=["date_cet", "interval_index", "run_step"], how="left")
    base_snap = bpkd_asof[bpkd_asof["asof_step"] == -1].drop(columns=["asof_step"])
    rows = rows.merge(base_snap, on=["date_cet", "interval_index"], how="left", suffixes=("", "_d1snap"))
    for c in _BPKD_RENAME.values():
        rows[f"bpkd_delta_{c.removeprefix('bpkd_')}"] = rows[c] - rows[f"{c}_d1snap"]

    if pk5_asof is not None:
        pk5_step = pk5_asof[pk5_asof["asof_step"] >= 0].rename(columns={"asof_step": "run_step"})
        rows = rows.merge(pk5_step, on=["date_cet", "interval_index", "run_step"], how="left")
        pk5_base_snap = pk5_asof[pk5_asof["asof_step"] == -1].drop(columns=["asof_step"])
        rows = rows.merge(
            pk5_base_snap, on=["date_cet", "interval_index"], how="left", suffixes=("", "_d1snap")
        )
        for c in _PK5_RENAME.values():
            rows[f"pk5_delta_{c.removeprefix('pk5_')}"] = rows[c] - rows[f"{c}_d1snap"]

    rdn_col = "rdn__dayahead_price[EUR/MWh]"
    if "ida2_price" in rows.columns and rdn_col in rows.columns:
        rows["ida2_minus_rdn"] = rows["ida2_price"] - rows[rdn_col]
    else:
        rows["ida2_minus_rdn"] = np.nan

    return rows


def walk_forward_nowcast_backtest(nowcast_table, day_type_name, n_history, variant="ols_beta",
                                   features=None, asof_labels=False, prognoza_d_table=None,
                                   diagnostics_sink=None):
    dates = sorted(nowcast_table.loc[
        (nowcast_table["day_type"] == day_type_name) & nowcast_table[TARGET_COL].notna(), "date_cet"
    ].unique())
    records = []
    for i, target_date in enumerate(dates):
        train_dates = select_rolling_instances(dates[:i], target_date, n_history)
        if train_dates is None:
            continue
        train = nowcast_table[nowcast_table["date_cet"].isin(train_dates)]
        test = nowcast_table[nowcast_table["date_cet"] == target_date]

        if asof_labels:
            if prognoza_d_table is None:
                raise ValueError("asof_labels=True wymaga prognoza_d_table")
            # jeden moment decyzyjny na dobe X = jej poczatek (00:00 Europe/Warsaw)
            decision_ts = pd.Timestamp(target_date, tz=TZ)
            y_label, src = build_training_target_asof(
                train, prognoza_d_table, decision_ts=decision_ts,
                historical=True, return_source=True,
            )
        else:
            y_label = train[TARGET_COL]
            src = None
        resid_full = y_label - train["y_pred_d1"]
        ok = y_label.notna() & train["y_pred_d1"].notna()
        if ok.sum() == 0:
            continue
        if diagnostics_sink is not None and asof_labels:
            src_kept = src[ok]
            diagnostics_sink.append({
                "date_cet": target_date, "day_type": day_type_name,
                "variant": variant, "n_train_rows": int(ok.sum()),
                "n_final": int((src_kept == "final").sum()),
                "n_proxy": int((src_kept == "proxy").sum()),
                "n_dropped": int((~ok).sum()),
            })
        train = train[ok]
        resid = resid_full[ok]

        y_pred = _apply_nowcast_variant(train, test, resid, variant, features)

        fold = test[["date_cet", "interval_index", "run_step", "lead_min",
                     "gap_own_mean", "gap_own_last",
                     TARGET_COL, BASE_FORECAST_COL, "y_pred_d1"]].copy()
        fold["y_pred_nowcast"] = y_pred
        fold["day_type"] = day_type_name
        fold["n_history"] = n_history
        fold["variant"] = variant
        records.append(fold)
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()


def _apply_nowcast_variant(train, test, resid, variant, features=None):
    if variant == "static":
        return test["y_pred_d1"].to_numpy()
    if variant == "last_gap":
        return test["y_pred_d1"].to_numpy() + test["gap_own_last"].fillna(0).to_numpy()
    if variant == "ols_beta":
        return _predict_ols_beta(_fit_ols_beta(train, resid=resid), test)
    if variant == "ols_ridge":
        feats = features if features is not None else NOWCAST_FEATURES_RIDGE
        return _ridge_correction(train, test, resid, feats)
    if variant in ("hgbr_min", "hgbr_deltas", "hgbr_full", "hgbr_custom"):
        feats = features if features is not None else {
            "hgbr_min": NOWCAST_FEATURES_MIN,
            "hgbr_deltas": NOWCAST_FEATURES_DELTAS,
            "hgbr_full": NOWCAST_FEATURES,
        }[variant]
        # Drop columns with no usable variance in THIS training slice (all-NaN or
        # constant) -- HGBR's binning raises on an all-NaN feature. Sparse sources
        # like redoze_*_sys are frequently all-NaN for a given fold's window.
        feats = [c for c in feats if train[c].notna().any() and train[c].nunique(dropna=True) > 1]
        mk = make_model if variant == "hgbr_full" else make_nowcast_model
        assert not np.isnan(np.asarray(resid, dtype=float)).any(), "resid ma NaN po maskowaniu"
        model = mk().fit(train[feats], resid)
        return test["y_pred_d1"].to_numpy() + model.predict(test[feats])
    raise ValueError(variant)


def nowcast_live(nowcast_table, day_type_name, target_date, n_history,
                 variant="ols_ridge", features=None, asof_labels=True,
                 prognoza_d_table=None):
    td = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    settled = sorted(nowcast_table.loc[
        (nowcast_table["day_type"] == day_type_name)
        & nowcast_table[TARGET_COL].notna()
        & (nowcast_table["date_cet"] < td),
        "date_cet",
    ].unique())
    train_dates = settled[-n_history:] if len(settled) >= n_history else settled
    if not train_dates:
        raise RuntimeError(
            f"brak rozliczonej historii typu '{day_type_name}' przed {td}"
        )
    train = nowcast_table[nowcast_table["date_cet"].isin(train_dates)]
    test = nowcast_table[nowcast_table["date_cet"] == td].copy()
    if test.empty:
        raise RuntimeError(
            f"brak wierszy nowcast dla {td} -- czy sa prognoza D-1 (fold) i prognoza_d?"
        )

    if asof_labels:
        if prognoza_d_table is None:
            raise ValueError("asof_labels=True wymaga prognoza_d_table")
        decision_ts = pd.Timestamp(td, tz=TZ)
        y_label, _ = build_training_target_asof(
            train, prognoza_d_table, decision_ts=decision_ts,
            historical=True, return_source=True,
        )
    else:
        y_label = train[TARGET_COL]
    resid_full = y_label - train["y_pred_d1"]
    ok = y_label.notna() & train["y_pred_d1"].notna()
    if ok.sum() == 0:
        raise RuntimeError("brak poprawnych wierszy treningowych (residuum all-NaN)")
    train = train[ok]
    resid = resid_full[ok]

    test["y_pred_nowcast"] = _apply_nowcast_variant(train, test, resid, variant, features)
    test["day_type"] = day_type_name
    test["n_history"] = n_history
    test["variant"] = variant
    return test.reset_index(drop=True)


def nowcast_board(live_rows, now_ts=None, tz=TZ):
    d = live_rows.copy()
    d["run_ts"] = d["datetime_timezone"] - pd.to_timedelta(d["lead_min"], unit="m")
    if now_ts is not None:
        now_ts = pd.Timestamp(now_ts)
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize(tz)
        avail = d[d["run_ts"] <= now_ts]
        picked = (
            avail.sort_values("run_ts")
            .groupby("interval_index", as_index=False)
            .tail(1)
        )
        missing = set(d["interval_index"]) - set(picked["interval_index"])
        if missing:
            fallback = (
                d[d["interval_index"].isin(missing)]
                .sort_values("lead_min")
                .groupby("interval_index", as_index=False)
                .head(1)
            )
            picked = pd.concat([picked, fallback], ignore_index=True)
    else:
        picked = (
            d.sort_values("lead_min")
            .groupby("interval_index", as_index=False)
            .head(1)
        )
    return picked.sort_values("interval_index").reset_index(drop=True)


def nowcast_metrics_by_lead(nowcast_folds, buckets=NOWCAST_LEAD_BUCKETS):
    d = nowcast_folds.dropna(subset=[TARGET_COL]).copy()
    lo = 0
    out = []
    for hi in buckets:
        b = d[(d["lead_min"] >= lo) & (d["lead_min"] < hi)]
        if len(b):
            out.append({
                "lead_bucket": f"{lo}-{hi} min",
                "mae_nowcast": np.mean(np.abs(b["y_pred_nowcast"] - b[TARGET_COL])),
                "mae_moj_d1": np.mean(np.abs(b["y_pred_d1"] - b[TARGET_COL])),
                "mae_pse_d1": np.mean(np.abs(b[BASE_FORECAST_COL] - b[TARGET_COL])),
                "n": len(b),
            })
        lo = hi
    return pd.DataFrame(out)


def nowcast_day_to_day_significance(nowcast_folds_variant, lead_lo=0, lead_hi=None):
    from scipy import stats

    d = nowcast_folds_variant.dropna(subset=[TARGET_COL]).copy()
    d = d[d["lead_min"] >= lead_lo]
    if lead_hi is not None:
        d = d[d["lead_min"] < lead_hi]
    if d.empty:
        return {"n_days": 0, "mean_delta_mae": np.nan, "paired_t": np.nan, "paired_p": np.nan}

    by_day = d.groupby("date_cet").apply(
        lambda day: np.mean(np.abs(day["y_pred_nowcast"] - day[TARGET_COL]))
        - np.mean(np.abs(day["y_pred_d1"] - day[TARGET_COL])),
        include_groups=False,
    )
    if len(by_day) > 1 and by_day.std() > 0:
        t_statistic, p_value = stats.ttest_1samp(by_day, 0)
    else:
        t_statistic, p_value = np.nan, np.nan
    return {
        "n_days": len(by_day),
        "mean_delta_mae": float(by_day.mean()),
        "paired_t": float(t_statistic) if pd.notna(t_statistic) else np.nan,
        "paired_p": float(p_value) if pd.notna(p_value) else np.nan,
    }