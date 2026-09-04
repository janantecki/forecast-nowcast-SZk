from config import DAY_TYPES, BacktestConfiguration


N_HISTORY_OPTIONS = [15, 30]

PUBLISH_D1_N_HISTORY_VARIANTS = [15, 30, 60, 90]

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

DEFAULT_BACKTEST_CONFIGURATION = BacktestConfiguration(
    feature_set_name="full",
    day_types=tuple(DAY_TYPES),
    n_history_options=tuple(N_HISTORY_OPTIONS),
)