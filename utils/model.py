import os

from ml_config import MODELS_DIR


def model_path(day_type_name: str) -> str:
    """Path of the saved D-1 model of a given day type.

    :return: models/last_model_<day_type>.pkl
    """
    return os.path.join(MODELS_DIR, f"last_model_{day_type_name}.pkl")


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