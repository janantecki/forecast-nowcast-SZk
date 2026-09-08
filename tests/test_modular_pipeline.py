
import os
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import config  # noqa: E402
import config_models  # noqa: E402
import ml_config  # noqa: E402
import main  # noqa: E402
from utils import (  # noqa: E402
    analysis,
    backtesting,
    data_processing,
    features,
    nowcast,
    production,
)
from config_models import BacktestConfiguration, DatesConfiguration  # noqa: E402


PIT_CACHE = PROJECT_DIR / "data_cache" / "pit_features_2025-08-07_2026-08-07_20.parquet"
FOLDS_CACHE = PROJECT_DIR / "data_cache" / "fold_records_honest_12mo.parquet"
COMPARE_CACHE = PROJECT_DIR / "data_cache" / "compare_df_honest_12mo.parquet"


class ModularPipelineTests(unittest.TestCase):
    def test_configuration_validation(self):
        with self.assertRaises(ValueError):
            DatesConfiguration(start="2026-01-02", end="2026-01-01")
        with self.assertRaises(ValueError):
            DatesConfiguration(
                start="2026-01-01",
                end="2026-01-02",
                cutoff_hour=24,
            )
        with self.assertRaises(ValueError):
            BacktestConfiguration(n_history_options=(0,))

    def test_public_interface_is_reachable_from_its_module(self):
        expected_locations = {
            main: ["backtest", "train", "predict", "nowcast_backtest", "publish"],
            features: ["build_pit_table_cached", "build_nowcast_inputs", "assemble_nowcast_table"],
            analysis: ["run_analysis", "run_nowcast_backtest", "nowcast_backtest_report"],
            production: ["build_publish_frame", "nowcast_for_date", "resolve_target_date"],
            data_processing: ["feature_columns", "_to_tz_aware"],
            backtesting: [
                "walk_forward_backtest",
                "run_full_backtest",
                "compare_to_baseline",
                "build_honest_fold_records",
            ],
            nowcast: [
                "build_nowcast_table",
                "walk_forward_nowcast_backtest",
                "nowcast_metrics_by_lead",
            ],
            config: ["mongo_update_config", "create_mongo_read_configs"],
            config_models: ["TARGET_COL", "BPKD_FEATURE_COLS", "BPKD_RENAME"],
            ml_config: ["WORKDAY_REGULARIZED_PARAMS", "NOWCAST_FEATURES_RIDGE", "PER_DAY_TYPE"],
        }
        for module, names in expected_locations.items():
            self.assertTrue(
                set(names) <= set(dir(module)),
                f"{module.__name__} is missing {set(names) - set(dir(module))}",
            )

    @unittest.skipUnless(PIT_CACHE.exists(), "representative PIT cache is absent")
    def test_cached_feature_contract_and_no_intraday_leakage(self):
        pit_table = pd.read_parquet(PIT_CACHE)
        self.assertEqual(pit_table.shape, (35136, 49))
        self.assertFalse(
            pit_table.duplicated(["date_cet", "interval_index"]).any()
        )

        features = data_processing.feature_columns("full", pit_table)
        self.assertEqual(len(features), 36)
        forbidden = {
            config_models.TARGET_COL,
            config_models.INTRADAY_FORECAST_COL,
            *config_models.SK_PRICE_COLS_INTRADAY,
        }
        self.assertTrue(forbidden.isdisjoint(features))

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
        self.assertTrue(
            data_processing.audit_cutoff_compliance(
                df_source,
                cutoff_map,
                group_keys=["source"],
                time_col="published_at",
            ).empty
        )

    def test_absolute_hour_distinguishes_autumn_dst_repetition(self):
        repeated_hour = pd.Series(
            [
                "2026-10-25T02:00:00+02:00",
                "2026-10-25T02:00:00+01:00",
            ]
        )
        absolute_hours = data_processing._abs_hour(repeated_hour)
        self.assertEqual(absolute_hours.nunique(), 2)
        self.assertEqual(absolute_hours.dt.hour.tolist(), [2, 2])

    @unittest.skipUnless(
        os.environ.get("RUN_INTEGRATION_TESTS") == "1"
        and FOLDS_CACHE.exists()
        and COMPARE_CACHE.exists(),
        "set RUN_INTEGRATION_TESTS=1 to verify cached metrics",
    )
    def test_cached_metrics_match_golden_results(self):
        warnings.filterwarnings("ignore")
        folds = pd.read_parquet(FOLDS_CACHE)
        expected = pd.read_parquet(COMPARE_CACHE)
        actual = backtesting.compare_to_baseline(folds)
        keys = ["day_type", "n_history", "feature_set"]
        actual = actual.sort_values(keys).reset_index(drop=True)
        expected = expected.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected)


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
            rows, prog, pd.Timestamp("2026-03-11 20:00", tz=self.TZ), historical=True,
        )
        self.assertEqual(y.tolist(), [100.0])
        self.assertEqual(y.index.tolist(), [1000])  # alignment preserved

    def test_2_young_observation_uses_published_prognoza(self):
        rows = self._rows([("2026-03-10", 1, 0, 0, 110.0)])  # today's (final) value
        prog = self._prog([("2026-03-10", 1, 95.0)])
        # decision 2 days later -> age < 4 -> proxy (prognoza published long before)
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-12 20:00", tz=self.TZ), historical=True,
        )
        self.assertEqual(y.tolist(), [95.0])

    def test_3_live_mode_uses_current_target(self):
        rows = self._rows([("2026-03-10", 1, 0, 0, -92.098)])
        prog = self._prog([("2026-03-10", 1, -87.0)])
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-10 12:00", tz=self.TZ), historical=False,
        )
        self.assertEqual(y.tolist(), [-92.098])

    def test_4_live_mode_zero_target_is_used_not_missing(self):
        rows = self._rows([("2026-03-10", 1, 0, 0, 0.0)])
        prog = self._prog([("2026-03-10", 1, -87.0)])
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-10 12:00", tz=self.TZ), historical=False,
        )
        self.assertEqual(y.tolist(), [0.0])  # 0 is data, not missing

    def test_5_missing_target_falls_back_to_published_prognoza(self):
        rows = self._rows([("2026-03-01", 1, 0, 0, np.nan)])
        prog = self._prog([("2026-03-01", 1, 88.0)])
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-11 20:00", tz=self.TZ), historical=True,
        )
        self.assertEqual(y.tolist(), [88.0])

    def test_6_unpublished_prognoza_on_young_date_is_nan(self):
        # young date (age<4) so TARGET not allowed; prognoza exists in table but its
        # interval had NOT been published by the historical decision_ts -> NaN.
        rows = self._rows([("2026-03-12", 90, 22, 15, 110.0)])
        prog = self._prog([("2026-03-12", 90, 95.0)])
        # interval end 22:30 + 30min = 23:00; decision at 22:45 same day -> not yet published
        y = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-12 22:45", tz=self.TZ), historical=True,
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
            rows, prog, pd.Timestamp("2026-03-09 20:00", tz=self.TZ), historical=True,
        )
        self.assertEqual(y.loc[1000], 90.0)      # early -> published proxy
        self.assertTrue(pd.isna(y.loc[1001]))    # late -> unavailable

    def test_representative_contiguous_workdays(self):
        # Correction #3: X-1..X-3 (age 1-3) use published prognoza, X-5..X-7 use TARGET,
        # with source-count diagnostics; one late X-1 interval unavailable at 20:00 cutoff.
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
        y, src = data_processing.build_training_target_asof(
            rows, prog, pd.Timestamp("2026-03-09 20:00", tz=self.TZ), historical=True,
            return_source=True,
        )
        by_date = {(rows.loc[i, "date_cet"], rows.loc[i, "interval_index"]): (y.loc[i], src.loc[i])
                   for i in rows.index}
        # young early intervals -> proxy (prognoza)
        self.assertEqual(by_date[("2026-03-09", 10)], (50.0 + 1, "proxy"))
        self.assertEqual(by_date[("2026-03-08", 10)], (50.0 + 2, "proxy"))
        # old intervals -> final (TARGET)
        self.assertEqual(by_date[("2026-03-05", 10)], (100.0 + 5, "final"))
        self.assertEqual(by_date[("2026-03-03", 10)], (100.0 + 7, "final"))
        # late young interval unpublished at 20:00 -> dropped
        self.assertTrue(pd.isna(by_date[("2026-03-09", 90)][0]))
        self.assertEqual(by_date[("2026-03-09", 90)][1], "none")
        self.assertEqual(int((src == "proxy").sum()), 3)
        self.assertEqual(int((src == "final").sum()), 3)
        self.assertEqual(int((src == "none").sum()), 1)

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

    def test_8_and_11_backtest_asof_yields_final_ytrue_and_no_nan_y(self):
        dates = [f"2026-03-{day:02d}" for day in range(2, 14)]  # contiguous daily
        pit, prog = self._synth_pit(dates)
        diagnostics = []
        folds = backtesting.walk_forward_backtest(
            pit, "workday", 5, "full",
            as_of_date="2027-01-01", min_age_days=4,
            prognoza_d_table=prog, asof_labels=True, diagnostics_sink=diagnostics,
        )
        self.assertFalse(folds.empty)
        # test 8: y_true is the final TARGET_COL for each evaluated (date, interval)
        target_lookup = pit.set_index(["date_cet", "interval_index"])[self.TARGET]
        for _, r in folds.iterrows():
            self.assertEqual(
                r["y_true"], target_lookup.loc[(r["date_cet"], r["interval_index"])]
            )
        # test 11: no fit received NaN y (guarded by assert inside walk_forward; it ran)
        # contiguous window -> recent predecessors relabelled via prognoza proxy
        self.assertTrue(any(d["n_train_proxy"] > 0 for d in diagnostics))
        self.assertTrue(all(d["n_train_final"] > 0 for d in diagnostics))

    def test_10_all_old_training_preserves_predictions(self):
        dates = [f"2026-03-{day:02d}" for day in range(2, 31, 7)]  # spaced 7 days
        pit, prog = self._synth_pit(dates)
        common = dict(as_of_date="2027-01-01", min_age_days=4, prognoza_d_table=prog)
        folds_plain = backtesting.walk_forward_backtest(
            pit, "workday", 2, "full", asof_labels=False, **common
        )
        folds_asof = backtesting.walk_forward_backtest(
            pit, "workday", 2, "full", asof_labels=True, **common
        )
        merged = folds_plain.merge(
            folds_asof, on=["date_cet", "interval_index"], suffixes=("_plain", "_asof")
        )
        self.assertFalse(merged.empty)
        np.testing.assert_allclose(
            merged["y_pred_plain"].to_numpy(), merged["y_pred_asof"].to_numpy(), rtol=1e-9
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
        feats = data_processing.feature_columns("full", df)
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

    def test_train_forecast_and_append_only_store(self):
        from utils import inference

        dates = list(pd.bdate_range("2026-03-02", periods=8).strftime("%Y-%m-%d"))
        pit = self._synth_pit(dates)
        target = dates[-1]
        pit.loc[pit["date_cet"] == target, config_models.TARGET_COL] = np.nan  # unsettled forecast day

        models = inference.train_models(
            pit, per_day_type={"workday": {"n_history": 5, "model_params": None}}
        )
        self.assertIn("workday", models)
        self.assertTrue(models["workday"].feature_names_)  # remembered its columns

        fc = inference.forecast_day(pit, target, models)
        self.assertEqual(len(fc), 4)
        for col in ["y_pred_d1", "day_type", "decision_ts", "model_version"]:
            self.assertIn(col, fc.columns)
        self.assertEqual(fc["day_type"].iloc[0], "workday")

        import tempfile
        store = os.path.join(tempfile.mkdtemp(), "forecasts.parquet")
        self.assertEqual(inference.append_forecasts(fc, store), 4)      # first write
        self.assertEqual(inference.append_forecasts(fc, store), 0)      # idempotent (immutable)
        fc2 = fc.copy()
        fc2["decision_ts"] = fc2["decision_ts"] + pd.Timedelta(hours=1)  # later decision -> new rows
        self.assertEqual(inference.append_forecasts(fc2, store), 4)
        self.assertEqual(len(pd.read_parquet(store)), 8)


if __name__ == "__main__":
    unittest.main()
