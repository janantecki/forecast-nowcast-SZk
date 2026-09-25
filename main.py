from __future__ import annotations

import argparse
import logging
import os
import warnings

from PyXoog.logger import setup_logging
from PyXoog.mongo_db import connect_client_file, update_file_experimental
from PyXoog.utils.power_bi import refresh_data_flow, wait_for_refresh

from config import (
    CACHE_DIR,
    PBI_REFRESH_ATTEMPTS,
    PBI_REFRESH_INTERVAL_S,
    PBI_REFRESH_TIMEOUT_S,
    api_xoog_config,
    mongo_update_config,
    pbi_config_dataflow,
)
from utils import production


def publish(
    target_date: str = "today",
    history_days: int | None = None,
    cutoff_hour: int = 20,
    force_refresh_caches: bool = False,
    dry_run: bool = False,
    skip_powerbi: bool = False,
) -> None:
    df = production.build_publish_frame(
        target_date,
        history_days=history_days,
        cutoff_hour=cutoff_hour,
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

    if skip_powerbi:
        logging.warning("--skip-powerbi applied, Power BI dataflow not refreshed")
        return
    refresh_data_flow(api_xoog_config, pbi_config_dataflow)
    wait_for_refresh(
        api_xoog_config,
        pbi_config_dataflow,
        resource="data_flow",
        attempts=PBI_REFRESH_ATTEMPTS,
        interval=PBI_REFRESH_INTERVAL_S,
        timeout=PBI_REFRESH_TIMEOUT_S,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SZk D-1 forecast and intraday nowcast: publish",
        epilog="EXAMPLE: python main.py publish today",
    )
    sub = parser.add_subparsers(dest="command", required=True, help="run mode")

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
    p_pub.add_argument("--force-refresh-caches", action="store_true")
    p_pub.add_argument(
        "--dry-run",
        action="store_true",
        help="build the frame and store it locally, skip the Mongo write",
    )
    p_pub.add_argument(
        "--skip-powerbi",
        action="store_true",
        help="write to Mongo but skip the Power BI dataflow refresh",
    )
    return parser.parse_args()


if __name__ == "__main__":
    setup_logging()
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")
    args = parse_args()

    if args.command == "publish":
        publish(
            args.date,
            history_days=args.history_days,
            cutoff_hour=args.cutoff_hour,
            force_refresh_caches=args.force_refresh_caches,
            dry_run=args.dry_run,
            skip_powerbi=args.skip_powerbi,
        )
    else:
        raise NotImplementedError(args.command)
