from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, get_args

import pandas as pd

DayType = Literal["workday", "saturday", "sunday"]
DAY_TYPES: tuple[DayType, ...] = get_args(DayType)

SK_FINAL_SETTLEMENT_DAYS = 4     # real value of SZk is final only ~4 days after delivery
PROGNOZA_D_PUB_LAG_MIN = 30      # prognoza_d is published ~15-30 min after the interval ends


class SKColumns(StrEnum):
    target = "stan_zakontraktowania_KSE[MWh]"
    base_forecast_d1 = "prognozowany_stan_zakontraktowania_KSE_wyznaczony_w_dobie_d-1[MWh]"
    intraday_forecast_d = "prognozowany_stan_zakontraktowania_KSE_wyznaczony_w_dobie_d[MWh]"


class SKPriceColumns(StrEnum):
    niezbilansowana = "cena_energii_niezbilansowana[PLN/MWh]"
    krancowa_bo = "cena_krancowej_oferty_na_energie_bilansujaca_w_planie_BPKD_BO[PLN/MWh]"
    aktywowana_poza_rr = "cena_energii_bilansujacej_aktywowanej_poza_platforma_RR[PLN/MWh]"
    srednia_wazona = "srednia_wazona_cena_energii_bilansujacej[PLN/MWh]"


TARGET_COL = SKColumns.target.value
BASE_FORECAST_COL = SKColumns.base_forecast_d1.value
INTRADAY_FORECAST_COL = SKColumns.intraday_forecast_d.value

SK_FORECAST_COLS = [BASE_FORECAST_COL]
SK_PRICE_COLS_ACTUAL = [c.value for c in SKPriceColumns]
# settled prices have a "prognozowana_" twin published during the delivery day
SK_PRICE_COLS_INTRADAY = ["prognozowana_" + c for c in SK_PRICE_COLS_ACTUAL]

BPKD_RENAME = {
    "zapotrzebowanie_na_moc_KSE[MW]": "bpkd_zapotrzebowanie",
    "rezerwa_mocy_ponad_zapotrzebowanie[MW]": "bpkd_rezerwa_ponad",
    "rezerwa_mocy_ponizej_zapotrzebowania[MW]": "bpkd_rezerwa_ponizej",
    "sumaryczna_generacja_zrodel_fotowoltaicznych[MW]": "bpkd_pv",
    "sumaryczna_generacja_zrodel_wiatrowych[MW]": "bpkd_wiatr",
}

PK5_RENAME = {
    "prognozowane_zapotrzebowanie_sieci[MW]": "pk5_zapotrzebowanie",
    "wymagana_rezerwa_mocy_OSP[MW]": "pk5_rezerwa_wymagana",
    "nadwyzka_mocy_dostepna_dla_OSP[MW]": "pk5_nadwyzka",
    "moc_dyspozycyjna_JW_i_magazynow_energii_swiadczacych_uslugi_bilansujace_w_ramach_RB[MW]": "pk5_moc_dyspozycyjna",
    "moc_dyspozycyjna_JW_i_magazynow_energii_swiadczacych_uslugi_bilansujace_w_ramach_RB_dostepna_dla_OSP[MW]": "pk5_moc_dyspozycyjna_dla_osp",
    "planowane_saldo_wymiany_miedzysystemowej[MW]": "pk5_saldo_wymiany",
    "obowiazki_mocowe_wszystkich_jednostek_rynku_mocy[MW]": "pk5_obowiazki_mocowe",
    "prognozowana_sumaryczna_generacja_zrodel_wiatrowych[MW]": "pk5_wiatr",
    "prognozowana_sumaryczna_generacja_zrodel_fotowoltaicznych[MW]": "pk5_pv",
}

REDOZE_RENAME = {
    "fw_zarzadzanie_ograniczeniami_systemowymi[MW]": "redoze_fw_sys",
    "pv_zarzadzanie_ograniczeniami_systemowymi[MW]": "redoze_pv_sys",
    "fw_bilansowanie_KSE[MW]": "redoze_fw_bal",
    "pv_bilansowanie_KSE[MW]": "redoze_pv_bal",
}

BPKD_FEATURE_COLS = list(BPKD_RENAME)
PKD_FEATURE_COLS = list(BPKD_RENAME)  # PKD publishes the same columns as BPKD
PK5_FEATURE_COLS = list(PK5_RENAME)
REDOZE_COLS = list(REDOZE_RENAME.values())

CMB_PRICE_COLS = [
    "fcr_d[PLN/MWh]",
    "fcr_g[PLN/MWh]",
    "mfrrd_d[PLN/MWh]",
    "afrr_g[PLN/MWh]",
]

ENTSOE_PRICE_COLS = ["dayahead_price[EUR/MWh]"]
FIX1_PRICE_COLS = ["cena_fixingu[PLN/MWh]", "wolumen_fixingu[MWh]"]

# prefixes added to source columns when they are merged into the feature table
SOURCE_PREFIXES = {
    "bpkd": "bpkd__",
    "pkd": "pkd__",
    "pk5": "pk5__",
    "cmb": "cmb__",
    "rdn": "rdn__",
}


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
    day_types: tuple[DayType, ...] = DAY_TYPES
    n_history_options: tuple[int, ...] = (15, 30)

    def __post_init__(self) -> None:
        if not self.feature_set_name:
            raise ValueError("feature_set_name cannot be empty")
        if not self.day_types or not set(self.day_types) <= set(DAY_TYPES):
            raise ValueError(f"day_types must be a non-empty subset of {DAY_TYPES}")
        if not self.n_history_options or any(n <= 0 for n in self.n_history_options):
            raise ValueError("n_history_options must contain positive integers")


@dataclass(frozen=True, eq=False)
class NowcastInputs:
    """Intraday sources feeding the nowcast correction, fetched once per run."""

    prognoza_d: pd.DataFrame
    bpkd_asof: pd.DataFrame
    pk5_asof: pd.DataFrame
    ida_table: pd.DataFrame
    redoze_table: pd.DataFrame
