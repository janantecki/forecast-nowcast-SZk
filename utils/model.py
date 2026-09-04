def make_model(**params):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(random_state=0, **params)


def make_nowcast_model():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        max_leaf_nodes=7, max_iter=60, learning_rate=0.06,
        min_samples_leaf=300, l2_regularization=1.0, random_state=0,
    )


class D1Model:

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