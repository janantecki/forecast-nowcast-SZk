def make_model(**params):
    """D-1 estimator: HistGradientBoostingRegressor (regresja stanu zakontraktowania).
    ``random_state=0`` zawsze; reszta hiperparametrow przez ``params`` (np.
    ``ml_config.WORKDAY_REGULARIZED_PARAMS``)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(random_state=0, **params)


def make_nowcast_model():
    """Maly, mocno zregularyzowany HGBR dla wariantow nowcastu `hgbr_min`/`hgbr_deltas`
    (residuum korekty przy 15-30 efektywnych dniach treningu -- patrz `nowcast.py`)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        max_leaf_nodes=7, max_iter=60, learning_rate=0.06,
        min_samples_leaf=300, l2_regularization=1.0, random_state=0,
    )


class D1Model:
    """Trwaly artefakt modelu D-1 (fit/predict/save/load) -- fundament sciezki
    inference (train/predict), rownolegly do `BinaryLogisticModel` z XO. Owija estymator z
    `make_model`; predykcja jest ABSOLUTNA (formulacja "absolute", dzisiejszy zwyciezca), wiec
    bez rekonstrukcji residualnej. Do backtestu walk-forward uzywa sie `make_model` bezposrednio;
    ta klasa jest dla POJEDYNCZEGO, zapisywalnego modelu produkcyjnego."""

    def __init__(self, **params):
        self.model = make_model(**params)
        self.feature_names_: list[str] | None = None

    def fit(self, X, y):
        self.model.fit(X, y)
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        return self

    def predict(self, X):
        return self.model.predict(X)

    def save(self, path):
        import joblib

        joblib.dump({"model": self.model, "feature_names": self.feature_names_}, path)

    @classmethod
    def load(cls, path):
        import joblib

        payload = joblib.load(path)
        instance = cls()
        instance.model = payload["model"]
        instance.feature_names_ = payload.get("feature_names")
        return instance