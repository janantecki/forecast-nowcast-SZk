from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor


def make_model(**params) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(random_state=0, **params)
