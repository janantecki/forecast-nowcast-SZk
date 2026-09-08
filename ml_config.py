from config_models import (
    BASE_FORECAST_COL,
    BPKD_RENAME,
    DAY_TYPES,
    PK5_RENAME,
    REDOZE_COLS,
    BacktestConfiguration,
)

MODEL_VERSION = "d1_absolute_v1"

MODELS_DIR = "models"
METRICS_FILENAME = "last_metrics.json"

N_HISTORY_OPTIONS = [15, 30]

DEFAULT_N_HISTORY = {"saturday": 15, "sunday": 15}

CLIMATOLOGY_N = 30

WORKDAY_REGULARIZED_PARAMS = {
    "max_leaf_nodes": 8,
    "min_samples_leaf": 50,
    "learning_rate": 0.05,
    "max_iter": 200,
    "l2_regularization": 1.0,
    "early_stopping": False,
}

# validated D-1 setup per day type, shared by production inference and honest backtest folds
PER_DAY_TYPE = {
    "workday": {"n_history": 90, "model_params": WORKDAY_REGULARIZED_PARAMS},
    "saturday": {"n_history": DEFAULT_N_HISTORY["saturday"], "model_params": None},
    "sunday": {"n_history": DEFAULT_N_HISTORY["sunday"], "model_params": None},
}

CALENDAR_FEATURE_COLS = [
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "interval_sin",
    "interval_cos",
    "interval_index",
    "hour",
    "is_holiday",
]

NOWCAST_TRAIN_N_HISTORY = {"workday": 30, "saturday": 15, "sunday": 15}

# how many recently published intervals feed the "error so far today" features
NOWCAST_SOFAR_K = 8

NOWCAST_LEAD_BUCKETS = (30, 60, 180, 360, 1440)

NOWCAST_RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)

# intraday change of a source against its D-1 cutoff snapshot (built in nowcast.build_nowcast_table)
BPKD_DELTA_FEATURES = [f"bpkd_delta_{c.removeprefix('bpkd_')}" for c in BPKD_RENAME.values()]
PK5_DELTA_FEATURES = [f"pk5_delta_{c.removeprefix('pk5_')}" for c in PK5_RENAME.values()]

IDA_FEATURES = ["ida2_price", "ida3_price", "ida3_minus_ida2"]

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

NOWCAST_FEATURES_MIN = [
    "lead_min", "n_published", "gap_own_mean", "gap_own_last",
    "interval_sin", "interval_cos", "hour",
]

NOWCAST_FEATURES_DELTAS = (
    NOWCAST_FEATURES_MIN + BPKD_DELTA_FEATURES + PK5_DELTA_FEATURES + IDA_FEATURES
)

# production ols_ridge: deviations only, where 0 means "no information"
NOWCAST_FEATURES_RIDGE = (
    ["gap_own_mean", "gap_own_last"]
    + BPKD_DELTA_FEATURES + PK5_DELTA_FEATURES + REDOZE_COLS
    + ["ida2_minus_rdn"]
)

DEFAULT_BACKTEST_CONFIGURATION = BacktestConfiguration(
    feature_set_name="full",
    day_types=tuple(DAY_TYPES),
    n_history_options=tuple(N_HISTORY_OPTIONS),
)
