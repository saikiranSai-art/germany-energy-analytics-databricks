# Germany's Energy Transition: Electricity Mix & Power Prices on Databricks

**MADSC102 – Unlocking the Power of Big Data | Final Exam (Individual)**
**Student:** Sai Kiran Gaddam (25060844) · EU Business School Munich · Lecturer: Hachem Sfar

This is an end-to-end big data project built on **Databricks**. It ingests German electricity generation data in **15-minute intervals** (solar, wind, lignite, gas, and more) and **day-ahead wholesale prices** from the **Energy-Charts API by Fraunhofer ISE**. The data is cleaned with **PySpark** and stored as **Delta tables** in a medallion architecture, with about 1.5 million raw rows. It is then analysed with **SQL** and notebooks and shown in a **Databricks AI/BI dashboard**. A bonus notebook adds an **MLlib** price model.

![Dashboard](screenshots/25_dashboard_full.png)

---

## 1. Business questions

1. How much of Germany's electricity comes from renewables, and how does this vary by month, season and hour?
2. How often are wholesale electricity prices **negative**, and when?
3. Is there a measurable **merit-order effect**, meaning that more renewables lead to lower prices?
4. *(Bonus)* Which factors explain changes in the hourly price best?

## 2. Choices made

| Requirement | Choice |
|---|---|
| Platform | **Databricks Free Edition**: serverless compute, Unity Catalog, Delta Lake, SQL Editor, AI/BI Dashboards |
| Data source | **Option A, API:** [Energy-Charts API](https://api.energy-charts.info) (Fraunhofer ISE), no API key needed |
| Endpoint 1 | `/v2/public_power?country=de`: net generation by about 20 sources, load and renewable share, 15-min resolution |
| Endpoint 2 | `/v2/price?bzn=DE-LU`: day-ahead price in EUR/MWh, bidding zone Germany–Luxembourg |
| Period | 1 Jan 2025 → 5 Dec 2026 (704 days, about 1.48 million raw rows) |
| Licence | CC BY 4.0. Attribution: **energy-charts.info**; prices: **Bundesnetzagentur \| SMARD.de** |

## 3. Architecture (medallion)

```
Energy-Charts API (Fraunhofer ISE)          rate limit ≈ 2 requests/min → wait + retry on HTTP 429
   /v2/public_power   /v2/price
        │  Python requests (full load: one call per year; incremental: last 3 days)
        ▼
Volume  /Volumes/workspace/energy_project/raw_files/landing/*.json   (raw responses, lineage)
        │  spark.read.json + explode(data) + explode(values)
        ▼
BRONZE  bronze_energy_raw                 1,475,181 rows, append-only, as received
        dim_energy_series                 22 series + category (renewable / fossil / other / flow / metric)
        │  PySpark: de-duplication, null removal, string → TIMESTAMP, MW → MWh, calendar columns
        ▼
SILVER  silver_power_15min                1,418,882 rows
        silver_price_hourly                  16,894 rows (15-min prices since Oct 2025 averaged to hourly)
        │  conditional aggregation, joins, window functions
        ▼
GOLD    gold_energy_hourly                   16,890 rows: mix + load + renewable share + price per hour
        gold_energy_daily                       704 rows: daily GWh, renewable share, price stats
        gold_daily_generation_by_source      10,560 rows: energy and share per source per day
        gold_price_predictions             (bonus) ML predictions vs actual
        │
        ├── SQL Editor: 5 analytical queries
        └── AI/BI Dashboard "Germany Power Monitor": 3 charts + 2 filters
```

## 4. Repository contents

| Folder / file | Purpose |
|---|---|
| `notebooks/01_ingest_api_to_bronze` | API calls with 429 handling, raw JSON to Volume, Spark JSON read and flattening, Bronze table, dimension table, full and incremental load |
| `notebooks/02_clean_silver_gold` | Data quality report, cleaning rules, Silver and Gold tables |
| `notebooks/03_explore_and_analyse` | Load, schema, completeness, statistics, nulls, mix, duck curve, negative prices, correlations, key insights |
| `notebooks/04_ml_price_model` | Bonus: MLlib Linear Regression and Random Forest vs a baseline |
| `sql/analysis_queries.sql` | 5 analytical SQL queries |
| `sql/dashboard_datasets.sql` | SQL datasets behind the dashboard |
| `dashboard/` | Exported dashboard definition |
| `exports/` | Notebooks exported as HTML, with all outputs |
| `screenshots/` | Screenshots of every step and result |

## 5. Data cleaning (Silver)

The quality check before cleaning found **8,364 duplicates** (from the 3-day overlap of incremental loads), **4 null values** and **0 invalid timestamps**.

1. **De-duplication.** `row_number()` over (dataset, timestamp, series) keeps the latest ingestion, so re-runs give the same result.
2. **Nulls removed.**
3. **Types.** ISO-8601 strings with UTC offset become `TIMESTAMP`. Local date and hour are kept, so clock-change days (92 / 100 quarter-hours) stay correct.
4. **Units.** Power in MW × 0.25 h = energy in MWh.
5. **Price harmonisation.** The EU day-ahead market switched from hourly to 15-minute products on 1 Oct 2025. All prices are averaged per hour.
6. **Valid negatives kept.** Pumped-storage consumption, exports and negative prices are real values.
7. **Enrichment.** Category per source, plus year, month, weekday, weekend flag and season.

## 6. SQL analysis (`sql/analysis_queries.sql`)

| Query | Question | Techniques |
|---|---|---|
| Q1 | Renewable vs fossil share per month, and change against the same month last year | CTE, `TRY_DIVIDE`, `LAG` window |
| Q2 | Negative-price hours per month and the renewable share in those hours | `COUNT_IF`, `CASE` |
| Q3 | Duck curve: price and solar by hour and season, cheapest-hour ranking | `GROUP BY`, `RANK` window |
| Q4 | Merit-order effect: price by renewable-share band | `CASE` bands, `PERCENTILE` |
| Q5 | Dunkelflaute vs greenest days | `ROW_NUMBER` ×2, `UNION ALL` |

## 7. Key results

* Renewables produced about **60 %** of German electricity. The largest single source was **wind onshore (24.1 %)**, followed by solar (18 %) and lignite (15.4 %).
* The greenest month was **June 2025** (74.5 % of generation), which also had the lowest average price (€64/MWh).
* There were **1,035 hours with negative prices**, mostly on weekends around 13:00. The record low was **−€499/MWh** (May 2026).
* **Merit-order effect:** hours with < 20 % renewables cost **€223/MWh** on average, hours with 80–100 % cost **€47/MWh**, and hours above 100 % cost about **€0**. Correlation of renewable share with price: **−0.69**. Correlation of residual load with price: **+0.73**.
* **Duck curve:** in spring and summer, prices are lowest around 13:00 (about €0–20/MWh) and highest around 19:00–20:00.
* **Dunkelflaute, 3–5 December 2026:** the renewable share fell to 15–17 % and daily average prices rose to €491–558/MWh.

## 8. Dashboard: "Germany Power Monitor"

* **Chart 1:** electricity generation by source (stacked bar, weekly GWh)
* **Chart 2:** duck curve, average price by hour of day per season (line)
* **Chart 3:** renewable share vs price, one dot per hour (scatter)
* **Filters:** date range and season, connected to the charts

![Dashboard filtered to summer](screenshots/26_dashboard_filtered_summer.png)

## 9. Bonus: machine learning (`notebooks/04_ml_price_model`)

PySpark MLlib **Linear Regression** and **Random Forest** predict the **hourly price change versus the same hour yesterday**, from changes in residual load, wind, solar and renewable share. The split is time-based, with the last 90 days as the test set.

* A first version that predicted the price level directly failed (negative R²). Prices in the test period averaged **€198/MWh**, compared with **€95** in training. Predicting the change instead solved this.
* **Random Forest: MAE €32.82, R² 0.672**, compared with **€51.74, R² 0.366** for the "same hour yesterday" baseline. That is a **37 % smaller error**.
* The most important feature is the **change in residual load**.

## 10. How to run

1. Import the four notebooks into a Databricks workspace.
2. Run `01` ➜ `02` ➜ `03` ➜ `04` on serverless compute (environment version 4 or higher for `04`).
3. Run `sql/analysis_queries.sql` in the SQL Editor.
4. Build the dashboard from `sql/dashboard_datasets.sql`, or import the file in `dashboard/`.

## 11. Limitations

* Energy-Charts values are near-real-time and can be revised slightly. The 3-day overlap in incremental loads picks these revisions up.
* The ML model uses actual generation rather than forecasts, so it explains prices rather than forecasting them.
* The renewable share of load can exceed 100 % in surplus hours, when Germany exports electricity.

*Data: Energy-Charts.info (Fraunhofer ISE), CC BY 4.0. Day-ahead prices: Bundesnetzagentur | SMARD.de, CC BY 4.0.*
