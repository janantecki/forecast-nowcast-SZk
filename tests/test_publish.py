
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from config import TZ  # noqa: E402
from utils import publish  # noqa: E402


VARIANTS = [15, 30, 60, 90]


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
        rows = publish.build_d1_publish_rows(
            {15: _fake_d1_forecast(value=101.0), 30: _fake_d1_forecast(value=102.0)},
            VARIANTS,
        )
        self.assertEqual(len(rows), 4)
        self.assertTrue((rows["forecast_d1_15"] == 101.0).all())
        self.assertTrue((rows["forecast_d1_30"] == 102.0).all())
        # warianty bez historii (np. weekendowe 60/90) -> kolumna istnieje, ale pusta
        self.assertTrue(rows["forecast_d1_60"].isna().all())
        self.assertTrue(rows["forecast_d1_90"].isna().all())

    def test_d1_rows_require_at_least_one_variant(self):
        with self.assertRaises(ValueError):
            publish.build_d1_publish_rows({}, VARIANTS)

    def test_attach_nowcast_uses_each_variants_own_correction(self):
        d1 = publish.build_d1_publish_rows(
            {15: _fake_d1_forecast(value=101.0), 30: _fake_d1_forecast(value=102.0)},
            VARIANTS,
        )
        boards = {
            15: _fake_nowcast_board(d1=101.0, nc=96.0),   # korekta_15 = -5
            30: _fake_nowcast_board(d1=102.0, nc=104.0),  # korekta_30 = +2
        }
        rows = publish.attach_nowcast(d1, boards, VARIANTS)
        # nowcast_n odtwarza doslownie y_pred_nowcast SWOJEGO boardu (bez miksu modeli)
        self.assertTrue((rows["nowcast_15"] == 96.0).all())
        self.assertTrue((rows["nowcast_30"] == 104.0).all())
        # wariant D-1 pusty -> nowcast tego wariantu tez pusty
        self.assertTrue(rows["nowcast_60"].isna().all())
        self.assertTrue(rows["nowcast_90"].isna().all())
        self.assertTrue((rows["lead_min"] == 30.0).all())

    def test_attach_nowcast_without_boards_gives_zero_correction(self):
        d1 = publish.build_d1_publish_rows({15: _fake_d1_forecast(value=101.0)}, VARIANTS)
        rows = publish.attach_nowcast(d1, None, VARIANTS)
        self.assertTrue((rows["nowcast_15"] == rows["forecast_d1_15"]).all())
        self.assertTrue(rows["lead_min"].isna().all())

    def test_attach_nowcast_variant_without_board_falls_back_to_forecast(self):
        d1 = publish.build_d1_publish_rows(
            {15: _fake_d1_forecast(value=101.0), 30: _fake_d1_forecast(value=102.0)},
            VARIANTS,
        )
        rows = publish.attach_nowcast(
            d1, {15: _fake_nowcast_board(d1=101.0, nc=96.0)}, VARIANTS
        )
        self.assertTrue((rows["nowcast_15"] == 96.0).all())
        # wariant 30 bez trenowalnej korekty -> nowcast = wlasny forecast, bez pozyczania
        self.assertTrue((rows["nowcast_30"] == rows["forecast_d1_30"]).all())

    def test_attach_nowcast_fills_missing_board_intervals_with_zero(self):
        d1 = publish.build_d1_publish_rows({15: _fake_d1_forecast(value=101.0)}, VARIANTS)
        board = _fake_nowcast_board(d1=101.0, nc=96.0).iloc[:2]  # bez 2 ostatnich interwalow
        rows = publish.attach_nowcast(d1, {15: board}, VARIANTS)
        self.assertListEqual(rows["nowcast_15"].tolist(), [96.0, 96.0, 101.0, 101.0])

    def test_finalize_builds_dense_per_interval_rows(self):
        exec_ts = pd.Timestamp("2026-09-02 10:00", tz=TZ)
        d1 = publish.build_d1_publish_rows({15: _fake_d1_forecast()}, VARIANTS)
        rows = publish.attach_nowcast(d1, {15: _fake_nowcast_board()}, VARIANTS)
        df = publish.finalize_for_db(rows, exec_ts, VARIANTS)
        self.assertListEqual(list(df.columns), publish.columns_to_document(VARIANTS))
        # wymagane przez update_file + grupowanie miesieczne
        for col in ["date_cet", "exec_datetime_cet", "year", "month", "ID"]:
            self.assertIn(col, df.columns)
        # uklad gesty: 1 wiersz na interwal, ID = datetime interwalu
        self.assertEqual(len(df), 4)
        self.assertEqual(df["ID"].nunique(), len(df))
        self.assertTrue((df["ID"] == df["datetime_timezone"].astype(str)).all())
        self.assertTrue((df["interval_type"] == "15min").all())
        for col in [
            "datetime_timezone_str", "exec_datetime_cet_str",
            "prognoza_d", "nowcast_variant", "model_version",
        ]:
            self.assertNotIn(col, df.columns)
        self.assertEqual(list(df.columns)[-1], "ID")
        self.assertTrue((df["year"] == 2026).all())
        self.assertTrue((df["month"] == 9).all())
        # konwencja hour 1..24
        self.assertEqual(df["hour"].min(), 1)
        self.assertTrue((df["exec_datetime_cet"] == exec_ts).all())

    def test_drop_started_intervals_keeps_only_future(self):
        exec_ts = pd.Timestamp("2026-09-02 00:20", tz=TZ)  # w trakcie 2. interwalu
        d1 = publish.build_d1_publish_rows({15: _fake_d1_forecast()}, VARIANTS)
        rows = publish.attach_nowcast(d1, None, VARIANTS)
        df = publish.finalize_for_db(rows, exec_ts, VARIANTS)
        kept = publish.drop_started_intervals(df, exec_ts)
        # interwaly 00:00 i 00:15 juz rozpoczete -> zostaja 00:30 i 00:45
        self.assertEqual(len(kept), 2)
        self.assertTrue((kept["datetime_timezone"] > exec_ts).all())

    def test_publish_config_validates_against_schema(self):
        env = {
            "MONGO_USER": "user", "MONGO_PASSWORD": "pass", "MONGO_DB_AUTH": "admin",
            "MONGO_IP": "203.0.113.7:27017",
        }
        with mock.patch.dict(os.environ, env):
            config = publish.create_publish_config(VARIANTS)
        self.assertEqual(config.database_name, publish.PUBLISH_DATABASE_NAME)
        self.assertEqual(config.file_name, publish.PUBLISH_FILE_NAME)
        # wymagane przez update_file: kolumny obowiazkowe + grupowanie miesieczne po year/month
        for col in ["date_cet", "exec_datetime_cet", "year", "month", "ID"]:
            self.assertIn(col, config.columns_to_document)
        # host zapisu wylacznie z env -- zadnych IP w repo
        self.assertEqual(config.mongo_ip, "203.0.113.7:27017")

    def test_publish_write_ip_requires_env(self):
        clean = {k: v for k, v in os.environ.items() if k != "MONGO_IP"}
        with mock.patch.dict(os.environ, clean, clear=True):
            with self.assertRaises(RuntimeError):
                publish.publish_write_ip()


if __name__ == "__main__":
    unittest.main()
