from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor


def make_model(**params) -> HistGradientBoostingRegressor:
    """D-1 regressor with a fixed seed.

    :param params: HistGradientBoostingRegressor keyword arguments
    :return: unfitted model
    """
    return HistGradientBoostingRegressor(random_state=0, **params)
