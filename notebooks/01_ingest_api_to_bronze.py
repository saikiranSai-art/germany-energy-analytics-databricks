# Databricks notebook source
# MAGIC %md
# MAGIC # 01 – Ingestion: Energy-Charts API ➜ Volume ➜ Bronze Delta table
# MAGIC
# MAGIC **Project:** Germany's Energy Transition: Electricity Mix & Power Prices (MADSC102 Final Exam)
# MAGIC **Author:** Sai Kiran Gaddam
# MAGIC **Data source:** [Energy-Charts API](https://api.energy-charts.info) by **Fraunhofer ISE** (licence CC BY 4.0; prices from Bundesnetzagentur | SMARD.de)
# MAGIC
# MAGIC **Two endpoints are used**
# MAGIC | Endpoint | What it gives | Resolution |
# MAGIC |---|---|---|
# MAGIC | `/v2/public_power?country=de` | Electricity generation in Germany by source (solar, wind, lignite, gas …), load, renewable share | every **15 minutes** |
# MAGIC | `/v2/price?bzn=DE-LU` | Day-ahead wholesale electricity price, Germany–Luxembourg (EUR/MWh) | hourly (15 min since Oct 2025) |
# MAGIC
# MAGIC **What this notebook does**
# MAGIC 1. Calls the API (with rate-limit handling) and saves every raw JSON response as a file in a Unity Catalog **Volume** (landing zone).
# MAGIC 2. Reads those JSON files with **Spark** (`spark.read.json`) and flattens the nested structure with `explode`.
# MAGIC 3. Appends the result to the **Bronze** Delta table (about 1.5 million rows on the first load).
# MAGIC
# MAGIC **Incremental logic:** the first run loads everything since 1 Jan 2025 (one request per year per endpoint).
# MAGIC Later runs (the daily Job) only load the last 3 days.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 – Settings

# COMMAND ----------

import os, json, time
import datetime as dt
import requests
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, ArrayType, MapType

CATALOG = "workspace"          # default catalog in Databricks Free Edition
SCHEMA = "energy_project"      # our schema (database)
VOLUME = "raw_files"           # Volume = governed folder for raw files

COUNTRY = "de"                 # Germany
BIDDING_ZONE = "DE-LU"         # German-Luxembourg electricity price zone
FIRST_YEAR = 2025              # history starts 1 Jan 2025
API_BASE = "https://api.energy-charts.info/v2"
SECONDS_BETWEEN_CALLS = 35     # the API allows about 2 requests per minute

BRONZE_TABLE = f"{CATALOG}.{SCHEMA}.bronze_energy_raw"
DIM_SERIES_TABLE = f"{CATALOG}.{SCHEMA}.dim_energy_series"
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
LANDING_DIR = f"{VOLUME_PATH}/landing"     # raw API responses are saved here
BACKUP_DIR = f"{VOLUME_PATH}/backup"       # Plan B: manually downloaded JSON files go here

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 – Create the schema, the Volume and its folders (only does something on the first run)

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
dbutils.fs.mkdirs(LANDING_DIR)
dbutils.fs.mkdirs(BACKUP_DIR)
print("Ready:", f"{CATALOG}.{SCHEMA}", "|", VOLUME_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 – Full load or incremental load?
# MAGIC * **Full load** (Bronze table does not exist yet): one request per calendar year since 2025.
# MAGIC * **Incremental load**: from (latest date in Bronze − 3 days) until today. The overlap is removed later in Silver.

# COMMAND ----------

today = dt.date.today()

if spark.catalog.tableExists(BRONZE_TABLE):
    last_day = (spark.table(BRONZE_TABLE)
                .agg(F.max(F.substring("timestamp_str", 1, 10)).alias("d"))
                .collect()[0]["d"])
    start = dt.date.fromisoformat(last_day) - dt.timedelta(days=3)
    windows = [(start, today)]
    load_type = "incremental"
else:
    windows = [(dt.date(y, 1, 1), min(dt.date(y, 12, 31), today)) for y in range(FIRST_YEAR, today.year + 1)]
    load_type = "full"

print("Load type:", load_type)
for s, e in windows:
    print("  window:", s, "→", e)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 – Call the API and save each raw response to the Volume
# MAGIC * `call_api` retries when the server answers **HTTP 429 (too many requests)**, waiting as long as the
# MAGIC   `Retry-After` header says.
# MAGIC * Each response is written unchanged as a `.json` file into `landing/`, so it can always be re-processed (data lineage).
# MAGIC * **Plan B:** Databricks Free Edition allows internet access only to some websites. If the API is blocked,
# MAGIC   the notebook uses the JSON files you downloaded in your browser and uploaded to `backup/` (see the guide).
# MAGIC
# MAGIC ⏱️ A full load waits 35 seconds between calls, so it takes about 2–3 minutes.

# COMMAND ----------

def call_api(endpoint, params, max_attempts=5):
    """GET one endpoint and return the parsed JSON. Retries on HTTP 429."""
    for attempt in range(1, max_attempts + 1):
        resp = requests.get(f"{API_BASE}/{endpoint}", params=params, timeout=180)
        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 60))
            print(f"    429 Too Many Requests – waiting {wait}s (attempt {attempt})")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("API kept answering 429 Too Many Requests")

REQUESTS = [("public_power", {"country": COUNTRY}),
            ("price", {"bzn": BIDDING_ZONE})]

run_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
files_to_load, source = [], "energy_charts_api"

try:
    for endpoint, base_params in REQUESTS:
        for s, e in windows:
            params = dict(base_params, start=s.isoformat(), end=e.isoformat())
            print(f"Calling /{endpoint} {params}")
            payload = call_api(endpoint, params)
            path = f"{LANDING_DIR}/{endpoint}_{s}_{e}_{run_ts}.json"
            with open(path, "w") as f:
                json.dump(payload, f)
            files_to_load.append(path)
            print(f"    saved {len(payload.get('data', []))} time steps ➜ {path}")
            time.sleep(SECONDS_BETWEEN_CALLS)
except Exception as err:
    print("\n⚠️ API not reachable:", err)
    print("Switching to Plan B – reading JSON files from", BACKUP_DIR)
    files_to_load = [f"{BACKUP_DIR}/{f}" for f in sorted(os.listdir(BACKUP_DIR)) if f.endswith(".json")]
    source = "volume_backup_file"
    if not files_to_load:
        raise Exception("No backup files found. Follow 'Plan B' in the guide, upload the JSON files, then run again.")

print("\nFiles to load:", len(files_to_load), "| source:", source)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 – Read the JSON files with Spark and flatten them
# MAGIC Each file looks like this (shortened):
# MAGIC ```
# MAGIC {"unit": "MW", "resolution": "PT15M",
# MAGIC  "series": [{"id": "solar", "name": "Solar"}, {"id": "wind_onshore", "name": "Wind onshore"}, ...],
# MAGIC  "data":   [{"timestamp": "2025-06-01T00:00:00+02:00", "values": {"solar": 0.0, "wind_onshore": 7665.4, ...}}, ...]}
# MAGIC ```
# MAGIC We give Spark this structure (a **schema**), then use `explode` twice:
# MAGIC `data` ➜ one row per time step, then `values` ➜ one row per energy source.
# MAGIC `_metadata.file_path` tells us which file each row came from, so we can tell power and price files apart.

# COMMAND ----------

json_schema = StructType([
    StructField("country", StringType()),
    StructField("bidding_zone", StringType()),
    StructField("timezone", StringType()),
    StructField("resolution", StringType()),
    StructField("unit", StringType()),
    StructField("series", ArrayType(StructType([
        StructField("id", StringType()), StructField("name", StringType()), StructField("unit", StringType())]))),
    StructField("data", ArrayType(StructType([
        StructField("timestamp", StringType()),
        StructField("values", MapType(StringType(), DoubleType()))]))),
    StructField("license", StringType()),
])

raw = (spark.read.schema(json_schema).option("multiLine", True).json(files_to_load)
       .withColumn("file_path", F.col("_metadata.file_path"))
       .withColumn("dataset", F.when(F.lower("file_path").contains("price"), "price").otherwise("public_power")))

bronze_df = (
    raw.select("dataset", "country", "bidding_zone", "resolution", "unit", "file_path",
               F.explode("data").alias("d"))                                        # one row per time step
       .select("dataset", "country", "bidding_zone", "resolution", "unit", "file_path",
               F.col("d.timestamp").alias("timestamp_str"),
               F.explode("d.values").alias("series_id", "value"))                    # one row per source
       .withColumn("source", F.lit(source))
       .withColumn("load_type", F.lit(load_type))
       .withColumn("ingested_at", F.current_timestamp())
)

display(bronze_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 – Append to the Bronze Delta table
# MAGIC Bronze keeps the data **as received** (timestamp still a string, nulls not removed). Cleaning happens in Silver.

# COMMAND ----------

bronze_df.write.format("delta").mode("append").saveAsTable(BRONZE_TABLE)
display(spark.table(BRONZE_TABLE).groupBy("dataset", "load_type").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7 – Dimension table `dim_energy_series` (one row per energy source / metric)
# MAGIC We add our own **category** so we can group sources later:
# MAGIC renewable · fossil · other generation · flow/storage (not counted as generation) · metric (load, shares, price).

# COMMAND ----------

RENEWABLE = ["solar", "wind_onshore", "wind_offshore", "biomass", "hydro_run_of_river",
             "hydro_water_reservoir", "geothermal"]
FOSSIL = ["fossil_brown_coal_lignite", "fossil_hard_coal", "fossil_gas", "fossil_oil", "fossil_coal_derived_gas"]
OTHER_GEN = ["waste", "others", "hydro_pumped_storage"]
FLOW = ["hydro_pumped_storage_consumption", "cross_border_electricity_trading"]

dim_df = (
    raw.select("dataset", "unit", F.explode("series").alias("s"))
       .select("dataset",
               F.col("s.id").alias("series_id"),
               F.col("s.name").alias("series_name"),
               F.coalesce(F.col("s.unit"), F.col("unit")).alias("unit"))
       .dropDuplicates(["series_id"])
       .withColumn("category",
                   F.when(F.col("series_id").isin(RENEWABLE), "renewable")
                    .when(F.col("series_id").isin(FOSSIL), "fossil")
                    .when(F.col("series_id").isin(OTHER_GEN), "other_generation")
                    .when(F.col("series_id").isin(FLOW), "flow_storage")
                    .otherwise("metric"))
       .withColumn("is_generation", F.col("category").isin("renewable", "fossil", "other_generation"))
)

dim_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(DIM_SERIES_TABLE)
display(spark.table(DIM_SERIES_TABLE).orderBy("category", "series_id"))

# COMMAND ----------

# MAGIC %md
# MAGIC ✅ **Done.** Next: run `02_clean_silver_gold`.
