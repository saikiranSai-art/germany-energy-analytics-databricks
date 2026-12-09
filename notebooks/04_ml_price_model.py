# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 – BONUS: Machine Learning – predicting the hourly German electricity price (PySpark MLlib)
# MAGIC
# MAGIC **Task:** regression – predict the hourly day-ahead price (EUR/MWh).
# MAGIC
# MAGIC **Method: predict the CHANGE versus yesterday.** The model learns *how much the price changes compared with the same hour yesterday*,
# MAGIC based on how much residual load, wind, solar and the renewable share changed.
# MAGIC Final prediction = yesterday's price + predicted change.
# MAGIC
# MAGIC **Why?** Prices can jump to a new level (in autumn 2026 from ~€100 to €200–350/MWh). A model that learns the *level*
# MAGIC directly has never seen such prices and fails – tree models can never predict above the highest value they were trained on.
# MAGIC The *changes* look similar at any price level, so the model keeps working. Yesterday's price is always known in advance,
# MAGIC so this is fair for a day-ahead forecast. (A first version that predicted the level directly failed with a negative R².)
# MAGIC
# MAGIC **Features:** hour, weekday, month, weekend flag, solar, wind, residual load, renewable share **and their change versus yesterday**.
# MAGIC
# MAGIC **Models:** `LinearRegression` (with regularisation) and `RandomForestRegressor`.
# MAGIC **Baseline:** "same hour yesterday" – a model is only useful if it beats this simple rule.
# MAGIC **Split:** by time – the **last 90 days are the test set** (no future information leaks into training).
# MAGIC
# MAGIC ⚙️ If you get "Spark ML not supported": open the **Environment** panel on the right and choose version **4 or higher**.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

spark.conf.set("spark.sql.session.timeZone", "Europe/Berlin")
CATALOG, SCHEMA = "workspace", "energy_project"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"
PRED_TABLE = T("gold_price_predictions")
TEST_DAYS = 90

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 – Build the modelling table
# MAGIC A self-join adds the values of the **same hour yesterday**; then we compute the changes ("deltas").

# COMMAND ----------

h = spark.table(T("gold_energy_hourly")).filter(F.col("price_eur_mwh").isNotNull())

yesterday = h.select(F.date_add("local_date", 1).alias("local_date"), "local_hour",
                     F.col("price_eur_mwh").alias("price_same_hour_yesterday"),
                     F.col("residual_load_mwh").alias("residual_load_yesterday"),
                     F.col("renewable_share_load_pct").alias("renewable_share_yesterday"),
                     F.col("wind_mwh").alias("wind_yesterday"),
                     F.col("solar_mwh").alias("solar_yesterday"))

data = (h.join(yesterday, ["local_date", "local_hour"], "inner")
         .withColumn("dow_num", F.dayofweek("local_date"))
         .withColumn("weekend_flag", F.col("is_weekend").cast("int"))
         .withColumn("delta_residual_load", F.col("residual_load_mwh") - F.col("residual_load_yesterday"))
         .withColumn("delta_renewable_share", F.col("renewable_share_load_pct") - F.col("renewable_share_yesterday"))
         .withColumn("delta_wind", F.col("wind_mwh") - F.col("wind_yesterday"))
         .withColumn("delta_solar", F.col("solar_mwh") - F.col("solar_yesterday"))
         .withColumn("price_change", F.col("price_eur_mwh") - F.col("price_same_hour_yesterday"))   # the label
         .na.drop(subset=["price_change", "delta_residual_load", "delta_renewable_share",
                          "renewable_share_load_pct", "residual_load_mwh"]))

FEATURES = ["local_hour", "dow_num", "month", "weekend_flag",
            "solar_mwh", "wind_mwh", "residual_load_mwh", "renewable_share_load_pct",
            "delta_residual_load", "delta_renewable_share", "delta_wind", "delta_solar"]
display(data.select("local_date", "local_hour", "price_eur_mwh", "price_same_hour_yesterday", "price_change",
                    "delta_residual_load", "delta_renewable_share").orderBy(F.desc("local_date")).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 – Time-based train / test split
# MAGIC We also compare the average price in both periods: a big difference means the test period is "new territory" for the model.

# COMMAND ----------

max_date = data.agg(F.max("local_date")).collect()[0][0]
cutoff = F.date_sub(F.lit(max_date), TEST_DAYS)
train = data.filter(F.col("local_date") <= cutoff)
test = data.filter(F.col("local_date") > cutoff)
print(f"Latest date: {max_date} | train rows: {train.count():,} | test rows: {test.count():,}")

display(data.withColumn("period", F.when(F.col("local_date") <= cutoff, "train").otherwise("test"))
            .groupBy("period")
            .agg(F.round(F.avg("price_eur_mwh"), 1).alias("avg_price"),
                 F.round(F.max("price_eur_mwh"), 1).alias("max_price"),
                 F.round(F.min("price_eur_mwh"), 1).alias("min_price"))
            .orderBy(F.desc("period")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 – Train two models (Pipeline = VectorAssembler ➜ model)
# MAGIC Both models learn the **price change** (`price_change`).
# MAGIC * **Linear Regression** with a small regularisation (`regParam`) – keeps the coefficients stable when features are related to each other.
# MAGIC * **Random Forest** – 50 decision trees that "vote"; captures non-linear effects such as negative prices.

# COMMAND ----------

assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")

lr_model = Pipeline(stages=[assembler, LinearRegression(featuresCol="features", labelCol="price_change",
                                                         predictionCol="chg_lr", regParam=0.1,
                                                         elasticNetParam=0.0)]).fit(train)
rf_model = Pipeline(stages=[assembler, RandomForestRegressor(featuresCol="features", labelCol="price_change",
                                                             predictionCol="chg_rf", numTrees=50,
                                                             maxDepth=8, seed=42)]).fit(train)
print("Models trained.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 – Evaluate on the last 90 days
# MAGIC Predictions are converted back to prices: **yesterday's price + predicted change**.
# MAGIC * **MAE** – average error in €/MWh (lower = better) · **RMSE** – like MAE but punishes big errors more · **R²** – share of price movement explained (closer to 1 = better)

# COMMAND ----------

pred = (rf_model.transform(lr_model.transform(test).drop("features"))
        .withColumn("pred_lr", F.col("price_same_hour_yesterday") + F.col("chg_lr"))     # yesterday + predicted change
        .withColumn("pred_rf", F.col("price_same_hour_yesterday") + F.col("chg_rf")))

def metrics(col):
    ev = lambda m: RegressionEvaluator(labelCol="price_eur_mwh", predictionCol=col, metricName=m).evaluate(pred)
    return round(ev("rmse"), 2), round(ev("mae"), 2), round(ev("r2"), 3)

results = [("Linear Regression",) + metrics("pred_lr"),
           ("Random Forest",) + metrics("pred_rf"),
           ("Baseline: same hour yesterday",) + metrics("price_same_hour_yesterday")]
display(spark.createDataFrame(results, ["model", "RMSE_eur_mwh", "MAE_eur_mwh", "R2"]).orderBy("MAE_eur_mwh"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 – Which features matter most? (Random Forest feature importance)

# COMMAND ----------

importances = rf_model.stages[-1].featureImportances.toArray()
display(spark.createDataFrame([(f, round(float(i), 4)) for f, i in zip(FEATURES, importances)],
                              ["feature", "importance"]).orderBy(F.desc("importance")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 – Save predictions as a Gold table (for the dashboard)
# MAGIC 👉 Line chart: X = `hour_start_ts`, Y = `actual_price`, `predicted_price_lr` and `predicted_price_rf`.

# COMMAND ----------

(pred.select("local_date", "local_hour", "hour_start_ts",
             F.col("price_eur_mwh").alias("actual_price"),
             F.round("pred_rf", 2).alias("predicted_price_rf"),
             F.round("pred_lr", 2).alias("predicted_price_lr"),
             F.col("price_same_hour_yesterday").alias("baseline_price"),
             F.round(F.col("pred_lr") - F.col("price_eur_mwh"), 2).alias("error_lr"),
             F.round(F.col("pred_rf") - F.col("price_eur_mwh"), 2).alias("error_rf"))
     .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(PRED_TABLE))
display(spark.table(PRED_TABLE).orderBy("hour_start_ts"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conclusion (from my results)
# MAGIC * Test period (last 90 days) average price: **€197.8/MWh**, compared with **€95.2/MWh** in training – prices more than doubled in autumn 2026, reaching up to €937/MWh.
# MAGIC * Best model: **Random Forest** with MAE **€32.82/MWh** (R² 0.672), compared with **€51.74/MWh** (R² 0.366) for the baseline "same hour yesterday" – a **37 % smaller error**. Linear Regression was close behind (MAE €33.85).
# MAGIC * Most important features: **change in residual load (0.39)** and **change in renewable share (0.24)** – the price moves when the need for gas and coal changes (merit-order effect).
# MAGIC * Lesson learned: a first version that predicted the price *level* failed (negative R²) because the test period had prices the model had never seen. Predicting the *change versus yesterday* solved this.
# MAGIC * Limitation: we use actual solar, wind and load (not forecasts), and sudden price spikes remain hard to predict.