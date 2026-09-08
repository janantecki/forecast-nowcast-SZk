def make_model(**params):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(random_state=0, **params)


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
