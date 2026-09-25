import os

from PyXoog import create_api_xoog_config
from PyXoog.mongo_db import create_read_config_json, create_update_config_file_experimental
from PyXoog.mongo_db.mongo_config import MongoReadJsonConfig
from PyXoog.utils.power_bi import PowerBIConfig

# To avoid deprecation warnings in PyXoog 3.3.1 or higher
os.environ.pop("IP_LOCAL", None)
os.environ.pop("IP_PRODUCTION", None)


TZ = "Europe/Warsaw"
CACHE_DIR = os.path.join(os.path.dirname(__file__), "data_cache")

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

D1_VALUE_COLUMNS = [f"{D1_VALUE_COLUMN_PREFIX}{n}" for n in PUBLISH_D1_N_HISTORY_VARIANTS]
NOWCAST_VALUE_COLUMNS = [f"{NOWCAST_VALUE_COLUMN_PREFIX}{n}" for n in PUBLISH_D1_N_HISTORY_VARIANTS]

    # GridFS sources need a fresh read config per calendar month (PyXoog loads a whole monthly
    # parquet file into memory), so only their (database, file) name is a constant here;
    # utils.download_data builds the per-month config from it.

BPKD_FILE = ("pse", "PL_bpkd_scraper_15min.parquet.gzip")
PK5_FILE = ("pse", "PL_pk5_scraper.parquet.gzip")
ENTSOE_FILE = ("entsoe", "EU_DayAheadPrices_scraper.parquet.gzip")


def create_mongo_read_configs(start: str, end: str) -> dict[str, MongoReadJsonConfig]:
    
    mongo_read_config_sk = create_read_config_json(
        start=start, end=end,
        database_name="pse", collection_name="PL_StanZakontraktowania_scraper", objects=["sk"],
    )
    mongo_read_config_pkd = create_read_config_json(
        start=start, end=end, database_name="pse", collection_name="PL_pkd_scraper", objects=["pkd"],
    )
    mongo_read_config_cmb = create_read_config_json(
        start=start, end=end,
        database_name="pse", collection_name="PL_CenyMocyBilansujacych_scraper", objects=["cmbp-tp"],
    )
    mongo_read_config_fix1 = create_read_config_json(
        start=start, end=end,
        database_name="bank_ochrony_srodowiska", collection_name="PL_Fix1PriceVolume_scraper",
        objects=["fix1"],
    )
    mongo_read_config_ida = create_read_config_json(
        start=start, end=end,
        database_name="nordpool", collection_name="EU_IntradayAuctionsPrices_scraper", objects=["IDA2"],
    )
    mongo_read_config_redoze = create_read_config_json(
        start=start, end=end,
        database_name="pse", collection_name="PL_NierynkoweRedysponowanieOZE_scraper", objects=["redoze"],
    )
    return {
        "sk": mongo_read_config_sk,
        "pkd": mongo_read_config_pkd,
        "cmb": mongo_read_config_cmb,
        "fix1": mongo_read_config_fix1,
        "ida": mongo_read_config_ida,
        "redoze": mongo_read_config_redoze,
    }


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


# API XOOG
api_xoog_config = create_api_xoog_config()
branch = api_xoog_config.select_branch()

# Power BI
# dataflow refresh takes 3-4 min, poll up to 6 min
PBI_REFRESH_ATTEMPTS = 12
PBI_REFRESH_INTERVAL_S = 30
PBI_REFRESH_TIMEOUT_S = 360

if branch == "main":
    # XO prod
    pbi_config_dataflow = PowerBIConfig(
        groupId="b614cd3f-5d58-4319-a5e0-146275687888",
        dataflowId="bfd0ca71-461e-4b4c-871a-489b1991f6c2",
    )
else:
    # XO dev
    pbi_config_dataflow = PowerBIConfig(
        groupId="a4df5494-417a-4957-a510-d1ebcb5642c8",
        dataflowId="60238f2d-3ed5-460f-8c29-eb96cee17151",
    )
