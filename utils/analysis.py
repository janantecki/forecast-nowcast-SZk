from __future__ import annotations

import logging
import os

import pandas as pd

from config import CACHE_DIR
from config_models import DAY_TYPES, BacktestConfiguration, DatesConfiguration
from ml_config import DEFAULT_BACKTEST_CONFIGURATION, NOWCAST_TRAIN_N_HISTORY
from utils import nowcast
from utils.backtesting import (
    build_honest_fold_records,
    compare_to_baseline,
    walk_forward_backtest,
)
from utils.features import (
    assemble_nowcast_table,
    build_nowcast_inputs,
    build_pit_table_cached,
)


def run_configured_backtest(
    pit_table: pd.DataFrame,
    backtest_configuration: BacktestConfiguration,
) -> pd.DataFrame:
    """Walk-forward D-1 backtest for every day type x n_history of the configuration.

    :return: fold records of all combinations, empty frame when none produced folds
    """
    all_folds = [
        walk_forward_backtest(
            pit_table,
            day_type_name,
            n_history,
        )
        for day_type_name in backtest_configuration.day_types
        for n_history in backtest_configuration.n_history_options
    ]
    all_folds = [folds for folds in all_folds if not folds.empty]
    return pd.concat(all_folds, ignore_index=True) if all_folds else pd.DataFrame()


def run_analysis(
    dates_configuration: DatesConfiguration,
    backtest_configuration: BacktestConfiguration = DEFAULT_BACKTEST_CONFIGURATION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the feature table, backtest it and compare the result to the PSE baseline.

    :return: feature table, fold records, comparison table
    """
    pit_table = build_pit_table_cached(
        dates_configuration.start,
        dates_configuration.end,
        cutoff_hour=dates_configuration.cutoff_hour,
        force_refresh=dates_configuration.force_refresh,
    )
    fold_records = run_configured_backtest(pit_table, backtest_configuration)
    comparison = (
        compare_to_baseline(fold_records) if not fold_records.empty else pd.DataFrame()
    )
    return pit_table, fold_records, comparison


def run_nowcast_backtest(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    force_refresh_caches: bool = False,
    store_path: str | None = None,
) -> pd.DataFrame:
    """Walk-forward intraday nowcast backtest of the correction against the D-1 forecast.

    Every fold row carries both y_pred_nowcast and the uncorrected y_pred_d1, so the
    baseline needs no run of its own.

    :param force_refresh_caches: rebuild the PIT and as-of BPKD/PK5 caches from source
    :return: fold records, also stored as parquet
    """
    store_path = store_path or os.path.join(CACHE_DIR, "nowcast_folds.parquet")

    pit_table = build_pit_table_cached(
        start, end, cutoff_hour=cutoff_hour, force_refresh=force_refresh_caches
    )
    inputs = build_nowcast_inputs(
        pit_table, end, cutoff_hour=cutoff_hour, force_refresh=force_refresh_caches
    )
    fold_records = build_honest_fold_records(
        pit_table, as_of_date=end, prognoza_d_table=inputs.prognoza_d, asof_labels=True
    )
    if fold_records.empty:
        raise RuntimeError("no out-of-sample D-1 folds -- not enough settled history")

    nowcast_table = assemble_nowcast_table(pit_table, fold_records, inputs)

    all_folds = [
        nowcast.walk_forward_nowcast_backtest(
            nowcast_table,
            day_type_name,
            NOWCAST_TRAIN_N_HISTORY[day_type_name],
            asof_labels=True,
            prognoza_d_table=inputs.prognoza_d,
        )
        for day_type_name in DAY_TYPES
    ]
    all_folds = [folds for folds in all_folds if not folds.empty]
    if not all_folds:
        raise RuntimeError("nowcast backtest produced no folds")

    folds = pd.concat(all_folds, ignore_index=True)
    folds.to_parquet(store_path)
    logging.info("nowcast folds -> %s (n=%d)", store_path, len(folds))
    return folds


def nowcast_backtest_report(folds: pd.DataFrame) -> str:
    """Format MAE per lead bucket and the day-to-day significance of the correction.

    :param folds: fold records returned by run_nowcast_backtest
    :return: multi-line report for the log
    """
    significance = nowcast.nowcast_day_to_day_significance(folds)
    return (
        f"MAE per lead (nowcast vs our D-1 vs PSE prognoza_d):\n"
        f"{nowcast.nowcast_metrics_by_lead(folds).to_string(index=False)}\n"
        f"day-to-day (0-inf min): n_days={significance['n_days']}, "
        f"mean_delta_mae={significance['mean_delta_mae']:.3f} (negative = nowcast better), "
        f"paired_p={significance['paired_p']:.4f}"
    )
