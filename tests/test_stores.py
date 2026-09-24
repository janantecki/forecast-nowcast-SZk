from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from config import TZ  # noqa: E402
from utils import download_data, features  # noqa: E402


class DownloadReductionTests(unittest.TestCase):

    def test_month_windows_clip_to_requested_range(self):
        self.assertEqual(
            download_data._month_windows("2026-02-17", "2026-04-03"),
            [("2026-02-17", "2026-02-28"), ("2026-03-01", "2026-03-31"), ("2026-04-01", "2026-04-03")],
        )
        self.assertEqual(
            download_data._month_windows("2026-09-05", "2026-09-08"), [("2026-09-05", "2026-09-08")]
        )

    def test_keep_changed_publications_preserves_as_of_answers(self):
        interval = pd.Timestamp("2026-09-08 10:00", tz=TZ)
        other = pd.Timestamp("2026-09-08 10:15", tz=TZ)
        execs = pd.date_range("2026-09-07 18:00", periods=6, freq="2min", tz=TZ)
        raw = pd.DataFrame({
            "date_cet": "2026-09-08",
            "datetime_timezone": [interval] * 5 + [other],
            "exec_datetime_cet": list(execs[:5]) + [execs[0]],
            "a[MW]": [1.0, 1.0, 1.0, 2.0, 2.0, 9.0],
            "b[MW]": [5.0, 5.0, 6.0, 6.0, 6.0, 9.0],
            "unused": 0,
        })
        reduced = download_data._keep_changed_publications(raw, ["a[MW]", "b[MW]"])

        # first snapshot, the b change, the a change, and the other interval survive
        self.assertEqual(len(reduced), 4)
        self.assertNotIn("unused", reduced.columns)
        # latest publication before any moment is unchanged
        for moment in execs[1:5] + pd.Timedelta(seconds=30):
            raw_rows = raw[(raw["datetime_timezone"] == interval) & (raw["exec_datetime_cet"] <= moment)]
            red_rows = reduced[(reduced["datetime_timezone"] == interval) & (reduced["exec_datetime_cet"] <= moment)]
            expected = raw_rows.sort_values("exec_datetime_cet").iloc[-1]
            actual = red_rows.sort_values("exec_datetime_cet").iloc[-1]
            self.assertEqual((expected["a[MW]"], expected["b[MW]"]), (actual["a[MW]"], actual["b[MW]"]))


class StoreTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        patcher = mock.patch.object(features, "CACHE_DIR", self.tmp)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _rows(dates, value):
        return pd.DataFrame({
            "date_cet": [d for d in dates for _ in range(2)],
            "interval_index": [1, 2] * len(dates),
            "value": value,
        })

    def test_upsert_replaces_only_the_given_dates(self):
        features._upsert_store("s.parquet", self._rows(["2026-09-01", "2026-09-02"], 1.0), ["2026-09-01", "2026-09-02"])
        features._upsert_store("s.parquet", self._rows(["2026-09-02", "2026-09-03"], 2.0), ["2026-09-02", "2026-09-03"])
        store = features._read_store("s.parquet")
        by_date = store.groupby("date_cet")["value"].first()
        self.assertEqual(by_date.to_dict(), {"2026-09-01": 1.0, "2026-09-02": 2.0, "2026-09-03": 2.0})
        self.assertEqual(len(store), 6)

    def test_upsert_with_empty_fresh_leaves_store_untouched(self):
        features._upsert_store("s.parquet", self._rows(["2026-09-01"], 1.0), ["2026-09-01"])
        features._upsert_store("s.parquet", pd.DataFrame(), ["2026-09-01"])
        self.assertEqual(len(features._read_store("s.parquet")), 2)

    def test_dates_to_build_missing_and_young_days(self):
        today = pd.Timestamp.now(tz=TZ).normalize()
        old = (today - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        old_missing = (today - pd.Timedelta(days=29)).strftime("%Y-%m-%d")
        young = (today - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        store = self._rows([old, young], 1.0)
        wanted = [old, old_missing, young]

        self.assertEqual(features._dates_to_build(store, wanted, force=False), [old_missing, young])
        self.assertEqual(features._dates_to_build(store, wanted, force=True), wanted)
        self.assertEqual(features._dates_to_build(pd.DataFrame(), wanted, force=False), wanted)


if __name__ == "__main__":
    unittest.main()
