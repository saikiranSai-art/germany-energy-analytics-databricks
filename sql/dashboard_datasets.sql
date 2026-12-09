-- =====================================================================
-- Datasets for the Databricks AI/BI Dashboard
-- "Germany Power Monitor – Electricity Mix & Prices"
-- Paste each query into Dashboard ➜ Data tab ➜ "Create from SQL" and give it the name shown.
-- =====================================================================

-- Dataset 1 name: daily_kpis   (daily summary; used for exploration)
SELECT local_date, year, year_month, season, day_of_week, is_weekend,
       renewable_gwh, fossil_gwh, solar_gwh, wind_gwh, lignite_gwh, gas_gwh,
       total_generation_gwh, load_gwh,
       renewable_share_gen_pct, renewable_share_load_pct,
       avg_price_eur_mwh, min_price_eur_mwh, max_price_eur_mwh, negative_price_hours
FROM workspace.energy_project.gold_energy_daily;


-- Dataset 2 name: generation_by_source   (Chart 1: stacked bar, date + season filters)
SELECT local_date, year_month, season, series_name AS energy_source, category, energy_gwh, share_of_day_pct
FROM workspace.energy_project.gold_daily_generation_by_source;


-- Dataset 3 name: hourly_profile   (Chart 2: duck curve line, season filter)
SELECT season, is_weekend, local_hour,
       ROUND(AVG(price_eur_mwh), 2) AS avg_price_eur_mwh,
       ROUND(AVG(solar_mwh), 0)     AS avg_solar_mwh,
       ROUND(AVG(wind_mwh), 0)      AS avg_wind_mwh,
       ROUND(AVG(load_mwh), 0)      AS avg_load_mwh
FROM workspace.energy_project.gold_energy_hourly
GROUP BY season, is_weekend, local_hour;


-- Dataset 4 name: hourly_points   (Chart 3: scatter renewable share vs price, date + season filters)
SELECT local_date, local_hour, year_month, season,
       renewable_share_load_pct, price_eur_mwh, is_negative_price
FROM workspace.energy_project.gold_energy_hourly
WHERE price_eur_mwh IS NOT NULL AND renewable_share_load_pct IS NOT NULL;
