import os
from PyXoog.mongo_db import (
    create_read_config_file,
    create_read_config_json,
    create_update_config_file_experimental,
)

# To avoid deprecation warnings in PyXoog 3.3.1
os.environ.pop("IP_LOCAL", None)
os.environ.pop("IP_PRODUCTION", None)

TZ = "Europe/Warsaw"
CACHE_DIR = os.path.join(os.path.dirname(__file__), "data_cache")

# per-day parquet stores in CACHE_DIR; a run downloads and rebuilds only the days that are
# missing or younger than STORE_REFRESH_DAYS (SK settles ~4 days after delivery), the rest is final
STORE_REFRESH_DAYS = 7
PIT_STORE_FILENAME = "pit_features.parquet"
BPKD_ASOF_STORE_FILENAME = "bpkd_asof.parquet"
PK5_ASOF_STORE_FILENAME = "pk5_asof.parquet"
PROGNOZA_D_STORE_FILENAME = "prognoza_d.parquet"
IDA_STORE_FILENAME = "ida.parquet"
REDOZE_STORE_FILENAME = "redoze.parquet"
D1_FOLDS_CACHE_FILENAME = "d1_folds_variants.parquet"

PUBLISH_D1_N_HISTORY_VARIANTS = [15, 30, 60, 90]

D1_VALUE_COLUMN_PREFIX = "forecast_d1_"
NOWCAST_VALUE_COLUMN_PREFIX = "nowcast_"

D1_VALUE_COLUMNS = [
    f"{D1_VALUE_COLUMN_PREFIX}{n}" for n in PUBLISH_D1_N_HISTORY_VARIANTS
]
NOWCAST_VALUE_COLUMNS = [
    f"{NOWCAST_VALUE_COLUMN_PREFIX}{n}" for n in PUBLISH_D1_N_HISTORY_VARIANTS
]

mongo_update_config = create_update_config_file_experimental(
    database_name="xoog_operator",
    file_name="PL_StanZakontraktowania_forecast.parquet.gzip",
    metadata={
        "GitLab_project_name": "XO-FORECAST-NOWCAST-SZk",
        "GitLab_project_ID": 324,
    },
    tabular_data=True,
    columns_to_document=[
        "date_cet",
        "interval_index",
        "interval_type",
        "year",
        "month",
        "hour",
        "datetime_timezone",
        "day_type",
        *D1_VALUE_COLUMNS,
        *NOWCAST_VALUE_COLUMNS,
        "lead_min",
        "exec_datetime_cet",
        "ID",
    ],
    file_grouper=["year", "month"],
    id_column="ID",
    delete_after_x_days=0,
)

def create_mongo_read_configs(start: str, end: str) -> dict:
    mongo_read_config_sk = create_read_config_json(
        start=start,
        end=end,
        database_name="pse",
        collection_name="PL_StanZakontraktowania_scraper",
        objects=["sk"],
    )

    mongo_read_config_bpkd = create_read_config_file(
        start=start,
        end=end,
        database_name="pse",
        file_name="PL_bpkd_scraper_15min.parquet.gzip",
    )

    mongo_read_config_pkd = create_read_config_json(
        start=start,
        end=end,
        database_name="pse",
        collection_name="PL_pkd_scraper",
        objects=["pkd"],
    )

    mongo_read_config_pk5 = create_read_config_file(
        start=start,
        end=end,
        database_name="pse",
        file_name="PL_pk5_scraper.parquet.gzip",
    )

    mongo_read_config_cmb = create_read_config_json(
        start=start,
        end=end,
        database_name="pse",
        collection_name="PL_CenyMocyBilansujacych_scraper",
        objects=["cmbp-tp"],
    )

    mongo_read_config_entsoe = create_read_config_file(
        start=start,
        end=end,
        database_name="entsoe",
        file_name="EU_DayAheadPrices_scraper.parquet.gzip",
    )

    mongo_read_config_fix1 = create_read_config_json(
        start=start,
        end=end,
        database_name="bank_ochrony_srodowiska",
        collection_name="PL_Fix1PriceVolume_scraper",
        objects=["fix1"],
    )

    mongo_read_config_ida = create_read_config_json(
        start=start,
        end=end,
        database_name="nordpool",
        collection_name="EU_IntradayAuctionsPrices_scraper",
        objects=["IDA1", "IDA2", "IDA3"],
    )

    mongo_read_config_redoze = create_read_config_json(
        start=start,
        end=end,
        database_name="pse",
        collection_name="PL_NierynkoweRedysponowanieOZE_scraper",
        objects=["redoze"],
    )

    return {
        "sk": mongo_read_config_sk,
        "bpkd": mongo_read_config_bpkd,
        "pkd": mongo_read_config_pkd,
        "pk5": mongo_read_config_pk5,
        "cmb": mongo_read_config_cmb,
        "entsoe": mongo_read_config_entsoe,
        "fix1": mongo_read_config_fix1,
        "ida": mongo_read_config_ida,
        "redoze": mongo_read_config_redoze,
    }