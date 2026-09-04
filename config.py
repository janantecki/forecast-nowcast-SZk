import os
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import pandas as pd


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


TZ = "Europe/Warsaw"
CACHE_DIR = os.path.join(os.path.dirname(__file__), "data_cache")

TARGET_COL = SKColumns.target.value
BASE_FORECAST_COL = SKColumns.base_forecast_d1.value
INTRADAY_FORECAST_COL = SKColumns.intraday_forecast_d.value

SK_FINAL_SETTLEMENT_DAYS = 4

PROGNOZA_D_PUB_LAG_MIN = 30

SK_PRICE_COLS_ACTUAL = [c.value for c in SKPriceColumns]

SK_PRICE_COLS_INTRADAY = ["prognozowana_" + c for c in SK_PRICE_COLS_ACTUAL]
SK_PRICE_COLS_FORECAST = SK_PRICE_COLS_INTRADAY  # alias zgodnosciowy
SK_FORECAST_COLS = [BASE_FORECAST_COL]

BPKD_FEATURE_COLS = [
    "zapotrzebowanie_na_moc_KSE[MW]",
    "rezerwa_mocy_ponad_zapotrzebowanie[MW]",
    "rezerwa_mocy_ponizej_zapotrzebowania[MW]",
    "sumaryczna_generacja_zrodel_fotowoltaicznych[MW]",
    "sumaryczna_generacja_zrodel_wiatrowych[MW]",
]
PKD_FEATURE_COLS = list(BPKD_FEATURE_COLS)
PK5_FEATURE_COLS = [
    "prognozowane_zapotrzebowanie_sieci[MW]",
    "wymagana_rezerwa_mocy_OSP[MW]",
    "nadwyzka_mocy_dostepna_dla_OSP[MW]",
    "moc_dyspozycyjna_JW_i_magazynow_energii_swiadczacych_uslugi_bilansujace_w_ramach_RB[MW]",
    "moc_dyspozycyjna_JW_i_magazynow_energii_swiadczacych_uslugi_bilansujace_w_ramach_RB_dostepna_dla_OSP[MW]",
    "planowane_saldo_wymiany_miedzysystemowej[MW]",
    "obowiazki_mocowe_wszystkich_jednostek_rynku_mocy[MW]",
    "prognozowana_sumaryczna_generacja_zrodel_wiatrowych[MW]",
    "prognozowana_sumaryczna_generacja_zrodel_fotowoltaicznych[MW]",
]

CMB_PRICE_COLS = [
    "fcr_d[PLN/MWh]",
    "fcr_g[PLN/MWh]",
    "mfrrd_d[PLN/MWh]",
    "afrr_g[PLN/MWh]",
]

RDN_PRICE_COLS = [
    "dayahead_price[EUR/MWh]",
    "cena_fixingu[PLN/MWh]",
    "wolumen_fixingu[MWh]",
]

DAY_TYPES = ["workday", "saturday", "sunday"]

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

SOURCE_PREFIXES = {
    "bpkd": "bpkd__",
    "pkd": "pkd__",
    "pk5": "pk5__",
    "cmb": "cmb__",
    "rdn": "rdn__",
}