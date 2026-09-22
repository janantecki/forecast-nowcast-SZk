
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import config  # noqa: E402
import config_models  # noqa: E402
from utils import (  # noqa: E402
    backtesting,
    data_processing,
    download_data,
)


class ModularPipelineTests(unittest.TestCase):
    def _synthetic_downloaded_data(self) -> download_data.DownloadedData:
        tz = config.TZ
        date_cet = "2026-03-02"
        grid_times = pd.date_range(f"{date_cet} 00:00", periods=4, freq="15min", tz=tz)
        before_cutoff = pd.Timestamp("2026-03-01 10:00", tz=tz)  # well before the 20:00 D-1 cutoff
        hour_start = pd.Timestamp(f"{date_cet} 00:00", tz=tz)

        sk = pd.DataFrame({
            "date_cet": date_cet, "interval_index": range(1, 5), "hour": 1,
            "datetime_timezone": grid_times,
            config_models.TARGET_COL: [100.0, 101.0, 102.0, 103.0],
            config_models.BASE_FORECAST_COL: [90.0, 91.0, 92.0, 93.0],
        })
        bpkd_col = config_models.BPKD_FEATURE_COLS[0]
        bpkd = pd.DataFrame({
            "date_cet": date_cet, "datetime_timezone": grid_times,
            "exec_datetime_cet": before_cutoff, bpkd_col: 10.0,
        })
        pkd_col = config_models.PKD_FEATURE_COLS[0]
        pkd = pd.DataFrame({
            "date_cet": date_cet, "datetime_timezone": grid_times,
            "source_datetime": before_cutoff.tz_localize(None).strftime("%Y-%m-%d %H:%M:%S"),
            pkd_col: 20.0,
        })
        pk5_col = config_models.PK5_FEATURE_COLS[0]
        pk5 = pd.DataFrame({
            "date_cet": date_cet, "datetime_timezone": [hour_start],
            "exec_datetime_cet": [before_cutoff], pk5_col: [30.0],
        })
        cmb_col = config_models.CMB_PRICE_COLS[0]
        cmb = pd.DataFrame({
            "date_cet": date_cet, "datetime_timezone": [hour_start],
            "publication_ts_utc": [before_cutoff.tz_convert("UTC")], cmb_col: [40.0],
        })
        entsoe = pd.DataFrame({
            "datetime_timezone": [hour_start],
            "interval_type": ["1h"], config_models.ENTSOE_PRICE_COLS[0]: [50.0],
        })
        fix1 = pd.DataFrame({
            "datetime_timezone": grid_times, "interval_type": "15min",
            config_models.FIX1_PRICE_COLS[0]: 60.0, config_models.FIX1_PRICE_COLS[1]: 1000.0,
        })
        return download_data.DownloadedData(
            sk=sk, bpkd=bpkd, pkd=pkd, pk5=pk5, cmb=cmb, entsoe=entsoe, fix1=fix1
        )

    def test_pit_table_has_no_duplicate_intervals_and_hides_the_label(self):
        pit_table = data_processing.create_pit_feature_table(self._synthetic_downloaded_data())
        self.assertFalse(pit_table.duplicated(["date_cet", "interval_index"]).any())

        feats = data_processing.feature_columns(pit_table)
        self.assertNotIn(config_models.TARGET_COL, feats)
        self.assertNotIn(config_models.INTRADAY_FORECAST_COL, feats)
        # every source actually merged in and got picked up as a feature, not a coincidental pass
        self.assertTrue(any(f.startswith("bpkd__") for f in feats))
        self.assertTrue(any(f.startswith("pk5__") for f in feats))
        self.assertTrue(pit_table[f"bpkd__{config_models.BPKD_FEATURE_COLS[0]}"].notna().all())

    def test_value_as_of_rejects_records_after_cutoff(self):
        cutoff_map = data_processing.build_cutoff_map(pd.Series(["2026-01-02"]))
        df_source = pd.DataFrame(
            {
                "date_cet": ["2026-01-02", "2026-01-02"],
                "source": ["same", "same"],
                "published_at": pd.to_datetime(
                    ["2026-01-01 19:00:00+01:00", "2026-01-01 21:00:00+01:00"],
                    utc=True,
                ).tz_convert(config.TZ),
                "value": [1, 2],
            }
        )
        selected = data_processing.value_as_of(
            df_source,
            cutoff_map,
            group_keys=["source"],
            time_col="published_at",
        )
        self.assertEqual(selected["value"].tolist(), [1])

    def test_absolute_hour_distinguishes_autumn_dst_repetition(self):
        repeated_hour = pd.to_datetime(
            pd.Series(["2026-10-25T02:00:00+02:00", "2026-10-25T02:00:00+01:00"]), utc=True
        ).dt.tz_convert(config.TZ)
        absolute_hours = data_processing.absolute_hour(repeated_hour)
        self.assertEqual(absolute_hours.nunique(), 2)
        self.assertEqual(absolute_hours.dt.hour.tolist(), [2, 2])


class AsofLabelTests(unittest.TestCase):

    TZ = config.TZ
    TARGET = config_models.TARGET_COL

    def _rows(self, specs):
        rows = []
        for date_cet, interval, hh, mm, target in specs:
            ts = pd.Timestamp(f"{date_cet} {hh:02d}:{mm:02d}", tz=self.TZ)
            rows.append({
                "date_cet": date_cet, "interval_index": interval,
                "datetime_timezone": ts, self.TARGET: target,
            })
        df = pd.DataFrame(rows)
        # non-default index to prove alignment is preserved:
        df.index = [1000 + i for i in range(len(df))]
        return df

    def _prog(self, specs):
        return pd.DataFrame(
            [{"date_cet": d, "interval_index": i, "prognoza_d": p} for d, i, p in specs]
        )

    def test_1_old_observation_uses_target(self):
        rows = self._rows([("2026-03-01", 1, 0, 0, 100.0)])
        prog = self._prog([("2026-03-01", 1, 90.0)])
        # decision 10 days later -> age >= 4 -> final
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-11 20:00", tz=self.TZ),
        )
        self.assertEqual(y.tolist(), [100.0])
        self.assertEqual(y.index.tolist(), [1000])  # alignment preserved

    def test_2_young_observation_uses_published_prognoza(self):
        rows = self._rows([("2026-03-10", 1, 0, 0, 110.0)])  # today's (final) value
        prog = self._prog([("2026-03-10", 1, 95.0)])
        # decision 2 days later -> age < 4 -> proxy (prognoza published long before)
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-12 20:00", tz=self.TZ),
        )
        self.assertEqual(y.tolist(), [95.0])

    def test_5_missing_target_falls_back_to_published_prognoza(self):
        rows = self._rows([("2026-03-01", 1, 0, 0, np.nan)])
        prog = self._prog([("2026-03-01", 1, 88.0)])
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-11 20:00", tz=self.TZ),
        )
        self.assertEqual(y.tolist(), [88.0])

    def test_6_unpublished_prognoza_on_young_date_is_nan(self):
        # young date (age<4) so TARGET not allowed; prognoza exists in table but its
        # interval had NOT been published by the historical decision_ts -> NaN.
        rows = self._rows([("2026-03-12", 90, 22, 15, 110.0)])
        prog = self._prog([("2026-03-12", 90, 95.0)])
        # interval end 22:30 + 30min = 23:00; decision at 22:45 same day -> not yet published
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-12 22:45", tz=self.TZ),
        )
        self.assertTrue(y.isna().all())

    def test_7_d1_cutoff_late_intervals_not_published(self):
        # D-1 forecast for X: decision at 20:00 on X-1. X-1's late intervals whose
        # prognoza is not published by 20:00 must be NaN (dropped from y_train);
        # early X-1 intervals are published and become proxy (X-1 is age 1 < 4).
        rows = self._rows([
            ("2026-03-09", 10, 2, 15, 100.0),   # early: end 02:30 +30 = 03:00 <= 20:00 -> published
            ("2026-03-09", 90, 22, 15, 120.0),  # late: end 22:30 +30 = 23:00 > 20:00 -> NaN
        ])
        prog = self._prog([("2026-03-09", 10, 90.0), ("2026-03-09", 90, 118.0)])
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-09 20:00", tz=self.TZ),
        )
        self.assertEqual(y.loc[1000], 90.0)      # early -> published proxy
        self.assertTrue(pd.isna(y.loc[1001]))    # late -> unavailable

    def test_representative_contiguous_workdays(self):
        # X-1..X-3 (age 1-3) get the published prognoza, X-5..X-7 (age 5-7) get the
        # settled TARGET; one late X-1 interval has no published prognoza by the cutoff.
        specs, prog_specs = [], []
        for age, d in [(1, "2026-03-09"), (2, "2026-03-08"), (3, "2026-03-07"),
                       (5, "2026-03-05"), (6, "2026-03-04"), (7, "2026-03-03")]:
            specs.append((d, 10, 2, 15, 100.0 + age))       # early interval, always published
            prog_specs.append((d, 10, 50.0 + age))
        specs.append(("2026-03-09", 90, 22, 15, 200.0))     # late X-1 interval
        prog_specs.append(("2026-03-09", 90, 150.0))
        rows = self._rows(specs)
        prog = self._prog(prog_specs)
        # target X = 2026-03-10 -> D-1 decision at 20:00 on X-1 = 2026-03-09
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-09 20:00", tz=self.TZ),
        )
        by_date = {(rows.loc[i, "date_cet"], rows.loc[i, "interval_index"]): y.loc[i] for i in rows.index}
        # young early intervals -> proxy (prognoza)
        self.assertEqual(by_date[("2026-03-09", 10)], 50.0 + 1)
        self.assertEqual(by_date[("2026-03-08", 10)], 50.0 + 2)
        # old intervals -> final (TARGET)
        self.assertEqual(by_date[("2026-03-05", 10)], 100.0 + 5)
        self.assertEqual(by_date[("2026-03-03", 10)], 100.0 + 7)
        # late young interval unpublished at 20:00 -> dropped
        self.assertTrue(pd.isna(by_date[("2026-03-09", 90)]))

    def _synth_pit(self, dates, n_intervals=4):
        rows, prog = [], []
        for di, d in enumerate(dates):
            times = pd.date_range(f"{d} 00:00", periods=n_intervals, freq="15min", tz=self.TZ)
            for i in range(n_intervals):
                target = 100.0 + 5 * di + i
                rows.append({
                    "date_cet": d, "interval_index": i + 1, "hour": int(times[i].hour),
                    "datetime_timezone": times[i], "day_type": "workday", "is_holiday": False,
                    self.TARGET: target, config_models.BASE_FORECAST_COL: target - 7.0,
                    "bpkd__x": target * 0.5,
                    "month_sin": 0.1 * i, "month_cos": 0.2 * di,
                    "doy_sin": 0.05 * di, "doy_cos": 0.03 * i,
                    "interval_sin": 0.1 * i, "interval_cos": 0.2 * i,
                })
                prog.append({"date_cet": d, "interval_index": i + 1, "prognoza_d": target - 4.0})
        return pd.DataFrame(rows), pd.DataFrame(prog)

    def test_8_backtest_asof_yields_final_ytrue_for_evaluated_folds(self):
        dates = [f"2026-03-{day:02d}" for day in range(2, 14)]  # contiguous daily
        pit, prog = self._synth_pit(dates)
        # contiguous window -> recent training predecessors get relabelled via the
        # prognoza proxy inside the fold (walk_forward_backtest asserts no fit sees a
        # NaN y, so a passing run already proves that path worked)
        folds = backtesting.walk_forward_backtest(
            pit, "workday", 5, as_of_date="2027-01-01", prognoza_d_table=prog,
        )
        self.assertFalse(folds.empty)
        # y_true is the final TARGET_COL for each evaluated (date, interval)
        target_lookup = pit.set_index(["date_cet", "interval_index"])[self.TARGET]
        for _, r in folds.iterrows():
            self.assertEqual(
                r["y_true"], target_lookup.loc[(r["date_cet"], r["interval_index"])]
            )

    def test_9_prognoza_d_not_a_feature(self):
        df = pd.DataFrame({
            "date_cet": ["2026-03-01"] * 2, "interval_index": [1, 2],
            "prognoza_d": [1.0, 2.0],
            config_models.INTRADAY_FORECAST_COL: [1.0, 2.0],
            config_models.BASE_FORECAST_COL: [3.0, 4.0],
            "month_sin": [0.1, 0.2], "month_cos": [0.3, 0.4],
            "doy_sin": [0.1, 0.2], "doy_cos": [0.3, 0.4],
            "interval_sin": [0.1, 0.2], "interval_cos": [0.3, 0.4],
            "hour": [0, 0], "is_holiday": [False, False],
            "bpkd__x": [5.0, 6.0],
        })
        feats = data_processing.feature_columns(df)
        self.assertNotIn("prognoza_d", feats)
        self.assertNotIn(config_models.INTRADAY_FORECAST_COL, feats)
        self.assertIn(config_models.BASE_FORECAST_COL, feats)


class InferenceTests(unittest.TestCase):

    def _synth_pit(self, dates, n_intervals=4):
        rows = []
        for di, d in enumerate(dates):
            times = pd.date_range(f"{d} 00:00", periods=n_intervals, freq="15min", tz=config.TZ)
            for i in range(n_intervals):
                target = 100.0 + 5 * di + i
                rows.append({
                    "date_cet": d, "interval_index": i + 1, "hour": int(times[i].hour),
                    "datetime_timezone": times[i], "day_type": "workday", "is_holiday": False,
                    config_models.TARGET_COL: target, config_models.BASE_FORECAST_COL: target - 7.0,
                    "bpkd__x": target * 0.5,
                    "month_sin": 0.1 * i, "month_cos": 0.2 * di,
                    "doy_sin": 0.05 * di, "doy_cos": 0.03 * i,
                    "interval_sin": 0.1 * i, "interval_cos": 0.2 * i,
                })
        return pd.DataFrame(rows)

    def test_train_models_and_forecast_day(self):
        from utils import inference

        dates = list(pd.bdate_range("2026-03-02", periods=8).strftime("%Y-%m-%d"))
        pit = self._synth_pit(dates)
        target = dates[-1]
        pit.loc[pit["date_cet"] == target, config_models.TARGET_COL] = np.nan  # unsettled forecast day

        models = inference.train_models(
            pit, per_day_type={"workday": {"n_history": 5, "model_params": None}}
        )
        self.assertIn("workday", models)
        self.assertTrue(len(models["workday"].feature_names_in_))  # remembered its columns

        fc = inference.forecast_day(pit, target, models)
        self.assertEqual(len(fc), 4)
        for col in ["y_pred_d1", "day_type", "decision_ts", "model_version"]:
            self.assertIn(col, fc.columns)
        self.assertEqual(fc["day_type"].iloc[0], "workday")


if __name__ == "__main__":
    unittest.main()
