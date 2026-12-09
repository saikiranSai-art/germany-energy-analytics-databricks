-- =====================================================================
-- MADSC102 Final Exam – SQL Analysis (Databricks SQL)
-- Project: Germany's Energy Transition – Electricity Mix & Power Prices
-- Author: Sai Kiran Gaddam
-- Run in: Databricks ➜ SQL Editor (warehouse: Serverless Starter Warehouse)
-- Data: Energy-Charts API (Fraunhofer ISE), CC BY 4.0
-- =====================================================================

USE CATALOG workspace;
USE SCHEMA energy_project;


-- ---------------------------------------------------------------------
-- Q1. Monthly electricity mix: what share of generation came from
--     renewables vs fossil fuels each month, and how did it change
--     compared with the same month last year?
--     Techniques: aggregation, TRY_DIVIDE, window function LAG
-- ---------------------------------------------------------------------
WITH monthly AS (
  SELECT year_month,
         year,
         month,
         ROUND(SUM(renewable_gwh), 0)                                         AS renewable_gwh,
         ROUND(SUM(fossil_gwh), 0)                                            AS fossil_gwh,
         ROUND(TRY_DIVIDE(SUM(renewable_gwh), SUM(total_generation_gwh)) * 100, 1) AS renewable_share_pct,
         ROUND(TRY_DIVIDE(SUM(fossil_gwh), SUM(total_generation_gwh)) * 100, 1)    AS fossil_share_pct
  FROM gold_energy_daily
  GROUP BY year_month, year, month
)
SELECT *,
       ROUND(renewable_share_pct - LAG(renewable_share_pct) OVER (PARTITION BY month ORDER BY year), 1)
         AS change_vs_same_month_last_year_pp
FROM monthly
ORDER BY year_month;


-- ---------------------------------------------------------------------
-- Q2. Negative electricity prices: how many hours per month, how low
--     did the price go, and how green was the grid in those hours?
--     Techniques: conditional aggregation (FILTER / CASE)
-- ---------------------------------------------------------------------
SELECT year_month,
       COUNT(*)                                                       AS hours_in_month,
       COUNT_IF(is_negative_price)                                    AS negative_price_hours,
       ROUND(COUNT_IF(is_negative_price) / COUNT(*) * 100, 1)         AS negative_hours_pct,
       ROUND(MIN(price_eur_mwh), 2)                                   AS lowest_price_eur_mwh,
       ROUND(AVG(CASE WHEN is_negative_price THEN renewable_share_load_pct END), 1)
                                                                      AS avg_renewable_share_in_negative_hours
FROM gold_energy_hourly
WHERE price_eur_mwh IS NOT NULL
GROUP BY year_month
ORDER BY year_month;


-- ---------------------------------------------------------------------
-- Q3. The "duck curve": average price and solar output for every hour
--     of the day, by season
--     Techniques: GROUP BY two dimensions, RANK() to find the cheapest hour
-- ---------------------------------------------------------------------
SELECT season,
       local_hour,
       ROUND(AVG(solar_mwh), 0)        AS avg_solar_mwh,
       ROUND(AVG(wind_mwh), 0)         AS avg_wind_mwh,
       ROUND(AVG(price_eur_mwh), 2)    AS avg_price_eur_mwh,
       RANK() OVER (PARTITION BY season ORDER BY AVG(price_eur_mwh)) AS cheapest_hour_rank
FROM gold_energy_hourly
GROUP BY season, local_hour
ORDER BY season, local_hour;


-- ---------------------------------------------------------------------
-- Q4. Merit-order effect: average price by renewable-share band
--     (the more renewables, the cheaper the electricity?)
--     Techniques: CASE bucketing, percentiles
-- ---------------------------------------------------------------------
SELECT CASE
         WHEN renewable_share_load_pct < 20  THEN '1) < 20 %'
         WHEN renewable_share_load_pct < 40  THEN '2) 20–40 %'
         WHEN renewable_share_load_pct < 60  THEN '3) 40–60 %'
         WHEN renewable_share_load_pct < 80  THEN '4) 60–80 %'
         WHEN renewable_share_load_pct < 100 THEN '5) 80–100 %'
         ELSE                                     '6) ≥ 100 % (surplus)'
       END                                              AS renewable_share_band,
       COUNT(*)                                         AS hours,
       ROUND(AVG(price_eur_mwh), 2)                     AS avg_price_eur_mwh,
       ROUND(PERCENTILE(price_eur_mwh, 0.5), 2)         AS median_price_eur_mwh,
       COUNT_IF(is_negative_price)                      AS negative_price_hours
FROM gold_energy_hourly
WHERE renewable_share_load_pct IS NOT NULL AND price_eur_mwh IS NOT NULL
GROUP BY 1
ORDER BY 1;


-- ---------------------------------------------------------------------
-- Q5. "Dunkelflaute" vs. green days: the 5 days with the LOWEST and the
--     5 days with the HIGHEST renewable share, with price and coal/gas use
--     Techniques: CTE, ROW_NUMBER twice, UNION ALL
-- ---------------------------------------------------------------------
WITH ranked AS (
  SELECT local_date,
         renewable_share_load_pct,
         avg_price_eur_mwh,
         lignite_gwh,
         gas_gwh,
         wind_gwh,
         solar_gwh,
         ROW_NUMBER() OVER (ORDER BY renewable_share_load_pct ASC)  AS rn_low,
         ROW_NUMBER() OVER (ORDER BY renewable_share_load_pct DESC) AS rn_high
  FROM gold_energy_daily
  WHERE renewable_share_load_pct IS NOT NULL
)
SELECT 'Least renewable (Dunkelflaute)' AS day_type, local_date, renewable_share_load_pct,
       avg_price_eur_mwh, lignite_gwh, gas_gwh, wind_gwh, solar_gwh
FROM ranked WHERE rn_low <= 5
UNION ALL
SELECT 'Most renewable' AS day_type, local_date, renewable_share_load_pct,
       avg_price_eur_mwh, lignite_gwh, gas_gwh, wind_gwh, solar_gwh
FROM ranked WHERE rn_high <= 5
ORDER BY day_type, renewable_share_load_pct;
