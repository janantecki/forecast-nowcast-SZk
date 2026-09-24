from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from config import TZ, mongo_update_config  # noqa: E402
from utils import post_process  # noqa: E402


def _fake_d1_forecast(n_intervals: int = 4, value: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range("2026-09-02", periods=n_intervals, freq="15min", tz=TZ)
    return pd.DataFrame(
        {
            "date_cet": "2026-09-02",
            "interval_index": range(1, n_intervals + 1),
            "datetime_timezone": idx,
            "y_pred_d1": value,
            "day_type": "workday",
            "decision_ts": pd.Timestamp("2026-09-01 20:00", tz=TZ),
            "model_version": "d1_absolute_v1",
            "exec_datetime_cet": pd.Timestamp("2026-09-01 20:30", tz=TZ),
        }
    )


def _fake_nowcast_board(
    n_intervals: int = 4, d1: float = 100.0, nc: float = 95.0
) -> pd.DataFrame:
    idx = pd.date_range("2026-09-02", periods=n_intervals, freq="15min", tz=TZ)
    return pd.DataFrame(
        {
            "date_cet": "2026-09-02",
            "interval_index": range(1, n_intervals + 1),
            "datetime_timezone": idx,
            "day_type": "workday",
            "y_pred_d1": d1,
            "y_pred_nowcast": nc,
            "variant": "ols_ridge",
            "lead_min": 30.0,
            "prognoza_d": 97.0,
        }
    )


class PublishFrameTests(unittest.TestCase):
    def test_d1_rows_wide_layout_with_missing_variant(self):
        rows = post_process.build_d1_publish_rows(
            {15: _fake_d1_forecast(value=101.0), 30: _fake_d1_forecast(value=102.0)}
        )
        self.assertEqual(len(rows), 4)
        self.assertTrue((rows["forecast_d1_15"] == 101.0).all())
        self.assertTrue((rows["forecast_d1_30"] == 102.0).all())
        # variants without history (e.g. weekend 60/90) keep an empty column
        self.assertTrue(rows["forecast_d1_60"].isna().all())
        self.assertTrue(rows["forecast_d1_90"].isna().all())

    def test_d1_rows_require_at_least_one_variant(self):
        with self.assertRaises(ValueError):
            post_process.build_d1_publish_rows({})

    def test_attach_nowcast_uses_each_variants_own_correction(self):
        d1 = post_process.build_d1_publish_rows(
            {15: _fake_d1_forecast(value=101.0), 30: _fake_d1_forecast(value=102.0)}
        )
        boards = {
            15: _fake_nowcast_board(d1=101.0, nc=96.0),   # correction_15 = -5
            30: _fake_nowcast_board(d1=102.0, nc=104.0),  # correction_30 = +2
        }
        rows = post_process.attach_nowcast(d1, boards)
        # nowcast_<n> reproduces y_pred_nowcast of its OWN board (no model mixing)
        self.assertTrue((rows["nowcast_15"] == 96.0).all())
        self.assertTrue((rows["nowcast_30"] == 104.0).all())
        # empty D-1 variant keeps an empty nowcast column
        self.assertTrue(rows["nowcast_60"].isna().all())
        self.assertTrue(rows["nowcast_90"].isna().all())
        self.assertTrue((rows["lead_min"] == 30.0).all())

    def test_attach_nowcast_without_boards_gives_zero_correction(self):
        d1 = post_process.build_d1_publish_rows({15: _fake_d1_forecast(value=101.0)})
        rows = post_process.attach_nowcast(d1, None)
        self.assertTrue((rows["nowcast_15"] == rows["forecast_d1_15"]).all())
        self.assertTrue(rows["lead_min"].isna().all())

    def test_attach_nowcast_variant_without_board_falls_back_to_forecast(self):
        d1 = post_process.build_d1_publish_rows(
            {15: _fake_d1_forecast(value=101.0), 30: _fake_d1_forecast(value=102.0)}
        )
        rows = post_process.attach_nowcast(d1, {15: _fake_nowcast_board(d1=101.0, nc=96.0)})
        self.assertTrue((rows["nowcast_15"] == 96.0).all())
        # variant without a trainable correction falls back to its own forecast
        self.assertTrue((rows["nowcast_30"] == rows["forecast_d1_30"]).all())

    def test_attach_nowcast_fills_missing_board_intervals_with_zero(self):
        d1 = post_process.build_d1_publish_rows({15: _fake_d1_forecast(value=101.0)})
        board = _fake_nowcast_board(d1=101.0, nc=96.0).iloc[:2]  # last 2 intervals missing
        rows = post_process.attach_nowcast(d1, {15: board})
        self.assertListEqual(rows["nowcast_15"].tolist(), [96.0, 96.0, 101.0, 101.0])

    def test_add_required_columns_builds_dense_per_interval_rows(self):
        exec_ts = pd.Timestamp("2026-09-02 10:00", tz=TZ)
        d1 = post_process.build_d1_publish_rows({15: _fake_d1_forecast()})
        rows = post_process.attach_nowcast(d1, {15: _fake_nowcast_board()})
        df = post_process.add_required_columns_for_db(rows, exec_ts)
        self.assertListEqual(list(df.columns), mongo_update_config.columns_to_document)
        # dense layout: 1 row per interval, ID = interval datetime
        self.assertEqual(len(df), 4)
        self.assertEqual(df["ID"].nunique(), len(df))
        self.assertTrue((df["ID"] == df["datetime_timezone"].astype(str)).all())
        self.assertTrue((df["interval_type"] == "15min").all())
        self.assertTrue((df["year"] == 2026).all())
        self.assertTrue((df["month"] == 9).all())
        # hour convention 1..24
        self.assertEqual(df["hour"].min(), 1)
        self.assertTrue((df["exec_datetime_cet"] == exec_ts).all())

    def test_mongo_update_config_covers_required_columns(self):
        self.assertEqual(mongo_update_config.database_name, "xoog_operator")
        self.assertEqual(
            mongo_update_config.file_name, "PL_StanZakontraktowania_forecast.parquet.gzip"
        )
        # required by update_file: mandatory columns + monthly grouping by year/month
        for column in ["date_cet", "exec_datetime_cet", "year", "month", "ID"]:
            self.assertIn(column, mongo_update_config.columns_to_document)


if __name__ == "__main__":
    unittest.main()
