# Databricks notebook source
# MAGIC %md
# MAGIC # 02 – Cleaning & Preparation: Bronze ➜ Silver ➜ Gold (PySpark)
# MAGIC
# MAGIC | Layer | Table | Grain | Content |
# MAGIC |---|---|---|---|
# MAGIC | Silver | `silver_power_15min` | 15 min × source | Clean generation/load values, real timestamps, energy in MWh, category |
# MAGIC | Silver | `silver_price_hourly` | 1 hour | Day-ahead price (15-min prices since Oct 2025 averaged to hourly) |
# MAGIC | Gold | `gold_energy_hourly` | 1 hour | Renewable/fossil/solar/wind energy, load, renewable share, price |
# MAGIC | Gold | `gold_energy_daily` | 1 day | Daily GWh, renewable share, avg/min/max price, negative-price hours |
# MAGIC | Gold | `gold_daily_generation_by_source` | 1 day × source | Energy per source and its share of the day |

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

spark.conf.set("spark.sql.session.timeZone", "Europe/Berlin")   # show timestamps in German local time

CATALOG = "workspace"
SCHEMA = "energy_project"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"

BRONZE = T("bronze_energy_raw")
DIM = T("dim_energy_series")
SILVER_POWER = T("silver_power_15min")
SILVER_PRICE = T("silver_price_hourly")
GOLD_HOURLY = T("gold_energy_hourly")
GOLD_DAILY = T("gold_energy_daily")
GOLD_BY_SOURCE = T("gold_daily_generation_by_source")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 – Data quality check on Bronze (BEFORE cleaning)

# COMMAND ----------

bronze = spark.table(BRONZE)
bronze.printSchema()

key = ["dataset", "timestamp_str", "series_id"]
rows_before = bronze.count()
duplicates = rows_before - bronze.select(key).distinct().count()
null_values = bronze.filter(F.col("value").isNull()).count()
bad_timestamps = bronze.filter(F.try_to_timestamp(F.col("timestamp_str")).isNull()).count()

print(f"Rows in Bronze:                 {rows_before:,}")
print(f"Duplicate (time, source) rows:  {duplicates:,}   ← from overlapping incremental loads")
print(f"Null values:                    {null_values:,}   ← e.g. sources not reported at that time")
print(f"Unparseable timestamps:         {bad_timestamps:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 – Common cleaning for both datasets
# MAGIC 1. **Remove duplicates** – keep the most recently ingested row per (dataset, timestamp, source) using `row_number()`.
# MAGIC 2. **Remove nulls** – rows without a value carry no information.
# MAGIC 3. **Fix data types** – timestamp string ➜ real `TIMESTAMP`; German local date, hour and minute are taken from the string.
# MAGIC 4. **Interval length** – `PT15M` ➜ 0.25 h, `PT1H` ➜ 1 h (needed to turn power in MW into energy in MWh).
# MAGIC 5. **Calendar columns** – year, month, weekday, weekend flag, season.
# MAGIC
# MAGIC Note: negative values are **valid** here (pumped-storage consumption, electricity exports, negative prices), so they are kept.

# COMMAND ----------

latest_first = Window.partitionBy(*key).orderBy(F.col("ingested_at").desc())

clean = (
    bronze
    .withColumn("rn", F.row_number().over(latest_first)).filter("rn = 1").drop("rn")      # 1
    .filter(F.col("value").isNotNull())                                                      # 2
    .withColumn("ts", F.try_to_timestamp(F.col("timestamp_str")))                                       # 3
    .filter(F.col("ts").isNotNull())
    .withColumn("local_date", F.to_date(F.substring("timestamp_str", 1, 10)))
    .withColumn("local_hour", F.substring("timestamp_str", 12, 2).cast("int"))
    .withColumn("local_minute", F.substring("timestamp_str", 15, 2).cast("int"))
    .withColumn("interval_hours", F.when(F.col("resolution") == "PT15M", 0.25)               # 4
                                   .when(F.col("resolution") == "PT1H", 1.0)
                                   .otherwise(0.25))
    .withColumn("year", F.year("local_date"))                                                # 5
    .withColumn("month", F.month("local_date"))
    .withColumn("year_month", F.date_format("local_date", "yyyy-MM"))
    .withColumn("day_of_week", F.date_format("local_date", "E"))
    .withColumn("is_weekend", F.dayofweek("local_date").isin(1, 7))
    .withColumn("season", F.when(F.col("month").isin(12, 1, 2), "Winter")
                           .when(F.col("month").isin(3, 4, 5), "Spring")
                           .when(F.col("month").isin(6, 7, 8), "Summer").otherwise("Autumn"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 – Silver table 1: `silver_power_15min`
# MAGIC Join with the dimension table to get the source name and category.
# MAGIC Energy (MWh) = average power (MW) × interval length (h), only for real generation sources and load.

# COMMAND ----------

dim = spark.table(DIM).select("series_id", "series_name", "category", "is_generation")

silver_power = (
    clean.filter(F.col("dataset") == "public_power")
    .join(dim, "series_id", "left")
    .withColumn("energy_mwh", F.when(F.col("is_generation") | F.col("series_id").isin("load", "residual_load"),
                                     F.round(F.col("value") * F.col("interval_hours"), 3)))
    .select("ts", "timestamp_str", "local_date", "local_hour", "local_minute", "year", "month", "year_month",
            "day_of_week", "is_weekend", "season", "series_id", "series_name", "category", "is_generation",
            F.round("value", 3).alias("value"), "energy_mwh", "interval_hours", "source", "ingested_at")
)

silver_power.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(SILVER_POWER)
print(f"{SILVER_POWER}: {spark.table(SILVER_POWER).count():,} rows")
display(spark.table(SILVER_POWER).orderBy(F.desc("ts")).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 – Silver table 2: `silver_price_hourly`
# MAGIC Since **1 October 2025** the European day-ahead market trades in **15-minute** products instead of hourly ones.
# MAGIC To get one consistent time series, we average all prices inside each local hour.

# COMMAND ----------

silver_price = (
    clean.filter(F.col("dataset") == "price")
    .groupBy("local_date", "local_hour", "year", "month", "year_month", "day_of_week", "is_weekend", "season")
    .agg(F.round(F.avg("value"), 2).alias("price_eur_mwh"),
         F.min("ts").alias("hour_start_ts"),
         F.count("*").alias("price_intervals_in_hour"))
    .withColumn("is_negative_price", F.col("price_eur_mwh") < 0)
)

silver_price.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(SILVER_PRICE)
print(f"{SILVER_PRICE}: {spark.table(SILVER_PRICE).count():,} rows")
display(spark.table(SILVER_PRICE).orderBy(F.desc("hour_start_ts")).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 – Gold table 1: `gold_energy_hourly` (conditional aggregation + join)
# MAGIC One row per hour with the energy mix and the price side by side. This is the main table for analysis and ML.

# COMMAND ----------

p = spark.table(SILVER_POWER)
mwh = lambda cond: F.round(F.sum(F.when(cond, F.col("energy_mwh")).otherwise(0.0)), 2)

power_hourly = (
    p.groupBy("local_date", "local_hour", "year", "month", "year_month", "day_of_week", "is_weekend", "season")
     .agg(mwh(F.col("category") == "renewable").alias("renewable_mwh"),
          mwh(F.col("category") == "fossil").alias("fossil_mwh"),
          mwh(F.col("category") == "other_generation").alias("other_mwh"),
          mwh(F.col("series_id") == "solar").alias("solar_mwh"),
          mwh(F.col("series_id").isin("wind_onshore", "wind_offshore")).alias("wind_mwh"),
          mwh(F.col("series_id") == "fossil_brown_coal_lignite").alias("lignite_mwh"),
          mwh(F.col("series_id") == "fossil_gas").alias("gas_mwh"),
          mwh(F.col("series_id") == "load").alias("load_mwh"),
          mwh(F.col("series_id") == "residual_load").alias("residual_load_mwh"))
     .withColumn("total_generation_mwh", F.round(F.col("renewable_mwh") + F.col("fossil_mwh") + F.col("other_mwh"), 2))
     .withColumn("renewable_share_gen_pct",
                 F.round(F.try_divide("renewable_mwh", "total_generation_mwh") * 100, 2))
     .withColumn("renewable_share_load_pct",
                 F.round(F.try_divide("renewable_mwh", "load_mwh") * 100, 2))
)

price_cols = spark.table(SILVER_PRICE).select("local_date", "local_hour", "hour_start_ts",
                                              "price_eur_mwh", "is_negative_price")
gold_hourly = power_hourly.join(price_cols, ["local_date", "local_hour"], "left")

gold_hourly.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(GOLD_HOURLY)
print(f"{GOLD_HOURLY}: {spark.table(GOLD_HOURLY).count():,} rows")
display(spark.table(GOLD_HOURLY).orderBy(F.desc("local_date"), F.desc("local_hour")).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 – Gold table 2: `gold_energy_daily`

# COMMAND ----------

h = spark.table(GOLD_HOURLY)
gwh = lambda c: F.round(F.sum(c) / 1000, 2)

gold_daily = (
    h.groupBy("local_date", "year", "month", "year_month", "day_of_week", "is_weekend", "season")
     .agg(gwh("renewable_mwh").alias("renewable_gwh"),
          gwh("fossil_mwh").alias("fossil_gwh"),
          gwh("solar_mwh").alias("solar_gwh"),
          gwh("wind_mwh").alias("wind_gwh"),
          gwh("lignite_mwh").alias("lignite_gwh"),
          gwh("gas_mwh").alias("gas_gwh"),
          gwh("total_generation_mwh").alias("total_generation_gwh"),
          gwh("load_mwh").alias("load_gwh"),
          F.round(F.avg("price_eur_mwh"), 2).alias("avg_price_eur_mwh"),
          F.round(F.min("price_eur_mwh"), 2).alias("min_price_eur_mwh"),
          F.round(F.max("price_eur_mwh"), 2).alias("max_price_eur_mwh"),
          F.sum(F.col("is_negative_price").cast("int")).alias("negative_price_hours"))
     .withColumn("renewable_share_gen_pct", F.round(F.try_divide("renewable_gwh", "total_generation_gwh") * 100, 2))
     .withColumn("renewable_share_load_pct", F.round(F.try_divide("renewable_gwh", "load_gwh") * 100, 2))
)

gold_daily.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(GOLD_DAILY)
display(spark.table(GOLD_DAILY).orderBy(F.desc("local_date")).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7 – Gold table 3: `gold_daily_generation_by_source` (for stacked charts & the "source" filter)

# COMMAND ----------

by_source = (
    p.filter("is_generation")
     .groupBy("local_date", "year", "year_month", "season", "series_id", "series_name", "category")
     .agg(F.round(F.sum("energy_mwh") / 1000, 3).alias("energy_gwh"))
)
day_total = Window.partitionBy("local_date")
by_source = by_source.withColumn("share_of_day_pct",
                                 F.round(F.try_divide(F.col("energy_gwh"), F.sum("energy_gwh").over(day_total)) * 100, 2))

by_source.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(GOLD_BY_SOURCE)
display(spark.table(GOLD_BY_SOURCE).orderBy(F.desc("local_date"), F.desc("energy_gwh")).limit(15))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8 – Final check: all tables with row counts

# COMMAND ----------

for t in [BRONZE, DIM, SILVER_POWER, SILVER_PRICE, GOLD_HOURLY, GOLD_DAILY, GOLD_BY_SOURCE]:
    print(f"{t:60s} {spark.table(t).count():>12,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ✅ **Done.** Next: `03_explore_and_analyse` and the SQL queries in `sql/analysis_queries.sql`.
