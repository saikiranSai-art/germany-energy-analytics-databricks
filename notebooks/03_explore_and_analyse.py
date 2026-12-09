# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 – Notebook Analysis: load, explore and find insights (PySpark + Spark SQL)
# MAGIC
# MAGIC **Business questions**
# MAGIC 1. How much of Germany's electricity comes from renewables, and how does that change by month and season?
# MAGIC 2. When does solar dominate, and what happens to the electricity price then (the "duck curve")?
# MAGIC 3. How often are prices **negative**, and why?
# MAGIC 4. How strongly does the renewable share drive the wholesale price (merit-order effect)?
# MAGIC
# MAGIC Tip: on any `display(...)` result, click **+ ➜ Visualization** to turn it into a chart.

# COMMAND ----------

from pyspark.sql import functions as F

spark.conf.set("spark.sql.session.timeZone", "Europe/Berlin")
CATALOG, SCHEMA = "workspace", "energy_project"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load the main tables and look at their structure

# COMMAND ----------

power = spark.table(T("silver_power_15min"))
hourly = spark.table(T("gold_energy_hourly"))
daily = spark.table(T("gold_energy_daily"))

power.printSchema()
print(f"silver_power_15min: {power.count():,} rows | gold_energy_hourly: {hourly.count():,} rows | gold_energy_daily: {daily.count():,} rows")
display(hourly.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Coverage & completeness – how many 15-minute intervals per day?
# MAGIC A normal day has 96 intervals (24 × 4). The days when clocks change are special:
# MAGIC 92 intervals in March (23 h) and 100 in October (25 h). Other gaps would be missing data.

# COMMAND ----------

intervals = (power.filter("series_id = 'load'")
             .groupBy("local_date").agg(F.count("*").alias("intervals")))
display(intervals.groupBy("intervals").agg(F.count("*").alias("number_of_days")).orderBy("intervals"))
display(intervals.filter("intervals NOT IN (92, 96, 100)").orderBy("local_date"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Descriptive statistics of the hourly table

# COMMAND ----------

display(hourly.select("price_eur_mwh", "renewable_share_load_pct", "solar_mwh", "wind_mwh", "load_mwh").summary())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Null check on the Gold hourly table

# COMMAND ----------

display(hourly.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in hourly.columns]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Electricity mix by source – total energy and share since 2025

# COMMAND ----------

mix = (power.filter("is_generation")
       .groupBy("series_name", "category")
       .agg(F.round(F.sum("energy_mwh") / 1e6, 2).alias("energy_twh")))
total = mix.agg(F.sum("energy_twh")).collect()[0][0]
display(mix.withColumn("share_pct", F.round(F.col("energy_twh") / F.lit(total) * 100, 1)).orderBy(F.desc("energy_twh")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Monthly renewable share and average price
# MAGIC 👉 Make a **combo/line chart**: X = `year_month`, Y = `renewable_share_pct` and `avg_price`.

# COMMAND ----------

display(daily.groupBy("year_month")
        .agg(F.round(F.try_divide(F.sum("renewable_gwh"), F.sum("load_gwh")) * 100, 1).alias("renewable_share_pct"),
             F.round(F.avg("avg_price_eur_mwh"), 2).alias("avg_price"),
             F.sum("negative_price_hours").alias("negative_price_hours"))
        .orderBy("year_month"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Daily profile ("duck curve") – average solar, wind and price per hour of the day, by season
# MAGIC 👉 Line chart: X = `local_hour`, Y = `avg_price`, group by `season`.

# COMMAND ----------

display(hourly.groupBy("season", "local_hour")
        .agg(F.round(F.avg("solar_mwh"), 0).alias("avg_solar_mwh"),
             F.round(F.avg("wind_mwh"), 0).alias("avg_wind_mwh"),
             F.round(F.avg("price_eur_mwh"), 2).alias("avg_price"))
        .orderBy("season", "local_hour"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Negative prices – when do they happen?

# COMMAND ----------

neg = hourly.filter("is_negative_price")
print("Hours with negative price:", neg.count())
display(neg.groupBy("is_weekend", "local_hour").count().orderBy(F.desc("count")).limit(10))
display(neg.agg(F.round(F.avg("renewable_share_load_pct"), 1).alias("avg_renewable_share_when_negative"),
                F.round(F.avg("solar_mwh"), 0).alias("avg_solar_mwh_when_negative")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Merit-order effect – correlation between renewable share and price
# MAGIC A negative correlation means: more renewables ➜ lower price.

# COMMAND ----------

pairs = hourly.na.drop(subset=["price_eur_mwh", "renewable_share_load_pct", "residual_load_mwh"])
corr_rows = [(c, round(pairs.stat.corr(c, "price_eur_mwh"), 3))
             for c in ["renewable_share_load_pct", "solar_mwh", "wind_mwh", "residual_load_mwh", "gas_mwh", "load_mwh"]]
display(spark.createDataFrame(corr_rows, ["feature", "correlation_with_price"]).orderBy("correlation_with_price"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Spark SQL inside the notebook – price by renewable-share band

# COMMAND ----------

display(spark.sql(f"""
    SELECT CONCAT(CAST(FLOOR(renewable_share_load_pct / 20) * 20 AS INT), '–',
                  CAST(FLOOR(renewable_share_load_pct / 20) * 20 + 20 AS INT), ' %') AS renewable_share_band,
           COUNT(*)                         AS hours,
           ROUND(AVG(price_eur_mwh), 2)     AS avg_price_eur_mwh
    FROM {T('gold_energy_hourly')}
    WHERE renewable_share_load_pct IS NOT NULL AND price_eur_mwh IS NOT NULL
    GROUP BY FLOOR(renewable_share_load_pct / 20)
    ORDER BY FLOOR(renewable_share_load_pct / 20)
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Key insights (from my data, Jan 2025 – Dec 2026)
# MAGIC * Renewables produced about **60 %** of German electricity; the biggest single source was **wind onshore (24.1 %)**, followed by **solar (18 %)** and **lignite (15.4 %)**.
# MAGIC * The renewable share was highest in **June 2025 (70.2 %)**, which also had the lowest average price (**€64/MWh**), and lowest in **February 2025 (41.4 %)** at **€128.52/MWh**.
# MAGIC * There were **1,035 hours with negative prices**, mostly on **weekends around 13:00**, when renewables covered on average **110 % of demand**.
# MAGIC * Correlation with price: renewable share **−0.69**, residual load **+0.73** (strongest driver), gas **+0.63**.
# MAGIC * Merit-order effect: hours with **< 20 % renewables cost €223/MWh** on average, hours with **80–100 % only €47/MWh**, and above 120 % the price turns **negative**.
# MAGIC * Duck curve: in spring and summer, prices are lowest around **13:00** (about €6–21/MWh) when solar peaks, and highest around **19:00** when solar stops.