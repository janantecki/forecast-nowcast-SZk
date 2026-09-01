import pandas as pd

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal


DayType = Literal["workday", "saturday", "sunday"]


class SKColumns(StrEnum):
    target = "stan_zakontraktowania_KSE[MWh]"
    base_forecast_d1 = "prognozowany_stan_zakontraktowania_KSE_wyznaczony_w_dobie_d-1[MWh]"
    intraday_forecast_d = "prognozowany_stan_zakontraktowania_KSE_wyznaczony_w_dobie_d[MWh]"


class SKPriceColumns(StrEnum):
    niezbilansowana = "cena_energii_niezbilansowana[PLN/MWh]"
    krancowa_bo = "cena_krancowej_oferty_na_energie_bilansujaca_w_planie_BPKD_BO[PLN/MWh]"
    aktywowana_poza_rr = "cena_energii_bilansujacej_aktywowanej_poza_platforma_RR[PLN/MWh]"
    srednia_wazona = "srednia_wazona_cena_energii_bilansujacej[PLN/MWh]"


@dataclass(frozen=True)
class DatesConfiguration:
    start: str
    end: str
    cutoff_hour: int = 20
    force_refresh: bool = False

    def __post_init__(self) -> None:
        try:
            start = pd.Timestamp(self.start)
            end = pd.Timestamp(self.end)
        except (TypeError, ValueError) as exc:
            raise ValueError("start and end must be valid dates") from exc

        if start > end:
            raise ValueError("start must not be later than end")
        if not 0 <= self.cutoff_hour <= 23:
            raise ValueError("cutoff_hour must be between 0 and 23")


@dataclass(frozen=True)
class BacktestConfiguration:
    feature_set_name: str = "full"
    day_types: tuple[DayType, ...] = ("workday", "saturday", "sunday")
    n_history_options: tuple[int, ...] = (15, 30)

    def __post_init__(self) -> None:
        allowed_day_types = {"workday", "saturday", "sunday"}

        if not self.feature_set_name:
            raise ValueError("feature_set_name cannot be empty")
        if not self.day_types or not set(self.day_types) <= allowed_day_types:
            raise ValueError(f"day_types must be a non-empty subset of {allowed_day_types}")
        if not self.n_history_options or any(n <= 0 for n in self.n_history_options):
            raise ValueError("n_history_options must contain positive integers")