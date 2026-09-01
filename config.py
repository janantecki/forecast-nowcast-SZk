import os

from config_models import SKColumns, SKPriceColumns


TZ = "Europe/Warsaw"
CACHE_DIR = os.path.join(os.path.dirname(__file__), "data_cache")

# Kluczowe kolumny SK -- jedno-zrodlowa definicja w config_models.SKColumns; tu jako zwykle
# stringi (`.value`), zeby runtime/parquet byl bez zmian.
TARGET_COL = SKColumns.target.value
BASE_FORECAST_COL = SKColumns.base_forecast_d1.value
INTRADAY_FORECAST_COL = SKColumns.intraday_forecast_d.value

SK_FINAL_SETTLEMENT_DAYS = 4

PROGNOZA_D_PUB_LAG_MIN = 30

SK_PRICE_COLS_ACTUAL = [c.value for c in SKPriceColumns]

# Te kolumny wypelniaja sie dopiero w dobie dostawy. Nie wolno wlaczac ich do
# modelu D-1; ich obecność w feature_columns() bylaby leakage.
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