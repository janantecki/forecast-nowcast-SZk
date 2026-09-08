from __future__ import annotations

import argparse
import logging
import os
import warnings

from PyXoog.logger import setup_logging
from PyXoog.mongo_db import connect_client_file, update_file_experimental

from config import CACHE_DIR, mongo_update_config
from config_models import BacktestConfiguration, DatesConfiguration
from utils import analysis, production
from utils.inference import predict_day, train_and_save


def backtest(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    force_refresh: bool = False,
    feature_set: str = "full",
) -> None:
    dates_configuration = DatesConfiguration(
        start=start, end=end, cutoff_hour=cutoff_hour, force_refresh=force_refresh
    )
    backtest_configuration = BacktestConfiguration(feature_set_name=feature_set)
    _, _, comparison = analysis.run_analysis(dates_configuration, backtest_configuration)
    logging.info("backtest %s .. %s\n%s", start, end, comparison.to_string(index=False))


def train(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    force_refresh: bool = False,
    feature_set: str = "full",
) -> None:
    summary = train_and_save(
        start,
        end,
        cutoff_hour=cutoff_hour,
        force_refresh=force_refresh,
        feature_set=feature_set,
    )
    logging.info(
        "trained and saved %s (version %s)",
        summary["trained_day_types"], summary["model_version"],
    )


def predict(
    target_date: str,
    history_days: int = 14,
    cutoff_hour: int = 20,
    feature_set: str = "full",
) -> None:
    forecasts, n_appended, store_path = predict_day(
        target_date,
        history_days=history_days,
        cutoff_hour=cutoff_hour,
        feature_set=feature_set,
    )
    logging.info(
        "forecast %s (%s): %d intervals, appended %d -> %s",
        target_date, forecasts["day_type"].iloc[0], len(forecasts), n_appended, store_path,
    )


def nowcast_backtest(
    start: str,
    end: str,
    cutoff_hour: int = 20,
    variant: str = "ols_ridge",
    force_refresh_caches: bool = False,
) -> None:
    folds = analysis.run_nowcast_backtest(
        start,
        end,
        cutoff_hour=cutoff_hour,
        variant=variant,
        force_refresh_caches=force_refresh_caches,
    )
    logging.info("%s .. %s\n%s", start, end, analysis.nowcast_backtest_report(folds, variant))


def publish(
    target_date: str = "today",
    history_days: int | None = None,
    cutoff_hour: int = 20,
    nowcast_variant: str = "ols_ridge",
    force_refresh_caches: bool = False,
    dry_run: bool = False,
) -> None:
    df = production.build_publish_frame(
        target_date,
        history_days=history_days,
        cutoff_hour=cutoff_hour,
        nowcast_variant=nowcast_variant,
        force_refresh_caches=force_refresh_caches,
    )
    if df.empty:
        return

    if dry_run:
        out_path = os.path.join(CACHE_DIR, f"publish_dryrun_{df['date_cet'].iloc[0]}.parquet")
        df.to_parquet(out_path)
        logging.info("dry run, no Mongo write, frame saved to %s", out_path)
        return

    fs, collection = connect_client_file(mongo_config_files=mongo_update_config)
    update_file_experimental(
        mongo_config_files=mongo_update_config,
        df=df,
        fs=fs,
        collection=collection,
    )
    logging.info(
        "sent %d rows to %s/%s",
        len(df), mongo_update_config.database_name, mongo_update_config.file_name,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SZk D-1 forecast and intraday nowcast: backtest / train / predict / publish",
        epilog="EXAMPLE: python main.py publish today",
    )
    sub = parser.add_subparsers(dest="command", required=True, help="run mode")

    p_bt = sub.add_parser("backtest", help="walk-forward D-1 backtest over [start, end]")
    p_bt.add_argument("start", help="first delivery date (YYYY-MM-DD)")
    p_bt.add_argument("end", help="last delivery date (YYYY-MM-DD)")
    p_bt.add_argument("--cutoff-hour", type=int, default=20)
    p_bt.add_argument("--force-refresh", action="store_true")
    p_bt.add_argument("--feature-set", default="full")

    p_tr = sub.add_parser("train", help="fit and save per-day-type D-1 models over [start, end]")
    p_tr.add_argument("start", help="first delivery date (YYYY-MM-DD)")
    p_tr.add_argument("end", help="last delivery date (YYYY-MM-DD)")
    p_tr.add_argument("--cutoff-hour", type=int, default=20)
    p_tr.add_argument("--force-refresh", action="store_true")
    p_tr.add_argument("--feature-set", default="full")

    p_pr = sub.add_parser("predict", help="forecast one delivery day from saved models")
    p_pr.add_argument("date", help="target delivery date (YYYY-MM-DD)")
    p_pr.add_argument("--history-days", type=int, default=14)
    p_pr.add_argument("--cutoff-hour", type=int, default=20)
    p_pr.add_argument("--feature-set", default="full")

    p_nc = sub.add_parser(
        "nowcast", help="walk-forward intraday nowcast backtest over [start, end]"
    )
    p_nc.add_argument("start", help="first delivery date (YYYY-MM-DD)")
    p_nc.add_argument("end", help="last delivery date (YYYY-MM-DD)")
    p_nc.add_argument("--cutoff-hour", type=int, default=20)
    p_nc.add_argument(
        "--variant",
        default="ols_ridge",
        help="nowcast correction variant (default: ols_ridge, the validated best)",
    )
    p_nc.add_argument(
        "--force-refresh-caches",
        action="store_true",
        help="rebuild PIT and as-of BPKD/PK5 caches from source",
    )

    p_pub = sub.add_parser(
        "publish",
        help="send dense per-interval rows (D-1 variants + nowcast) to Mongo for Power BI",
    )
    p_pub.add_argument(
        "date",
        nargs="?",
        default="today",
        help="target delivery date: YYYY-MM-DD, 'today' (default) or 'tomorrow'",
    )
    p_pub.add_argument("--history-days", type=int, default=None)
    p_pub.add_argument("--cutoff-hour", type=int, default=20)
    p_pub.add_argument(
        "--nowcast-variant",
        default="ols_ridge",
        help="nowcast correction variant (default: ols_ridge, the validated best)",
    )
    p_pub.add_argument("--force-refresh-caches", action="store_true")
    p_pub.add_argument(
        "--dry-run",
        action="store_true",
        help="build the frame and store it locally, skip the Mongo write",
    )
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging()
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")
    args = parse_args()

    if args.command == "backtest":
        backtest(
            args.start,
            args.end,
            cutoff_hour=args.cutoff_hour,
            force_refresh=args.force_refresh,
            feature_set=args.feature_set,
        )
    elif args.command == "train":
        train(
            args.start,
            args.end,
            cutoff_hour=args.cutoff_hour,
            force_refresh=args.force_refresh,
            feature_set=args.feature_set,
        )
    elif args.command == "predict":
        predict(
            args.date,
            history_days=args.history_days,
            cutoff_hour=args.cutoff_hour,
            feature_set=args.feature_set,
        )
    elif args.command == "nowcast":
        nowcast_backtest(
            args.start,
            args.end,
            cutoff_hour=args.cutoff_hour,
            variant=args.variant,
            force_refresh_caches=args.force_refresh_caches,
        )
    elif args.command == "publish":
        publish(
            args.date,
            history_days=args.history_days,
            cutoff_hour=args.cutoff_hour,
            nowcast_variant=args.nowcast_variant,
            force_refresh_caches=args.force_refresh_caches,
            dry_run=args.dry_run,
        )
    else:
        raise NotImplementedError(args.command)
