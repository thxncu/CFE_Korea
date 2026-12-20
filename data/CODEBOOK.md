# Codebook

Definitions of the files in `inputs/` and of `data/parameters.csv`.

Units: energy MWh, capacity and load MW, prices KRW/kWh (equal to thousand KRW/MWh) unless stated. Times are KST, labelled by the start of the hour.

## inputs/hourly_2023_2025.csv.gz (26,304 rows, one per hour)

| Column | Definition | Unit |
|---|---|---|
| `time_kst` | Start of the hour, 2023-01-01 00:00 to 2025-12-31 23:00 | KST |
| `sol_jeonnam`, `sol_jeonbuk`, `sol_chungnam`, `sol_gyeongbuk`, `sol_gyeongnam`, `sol_gyeonggi`, `sol_gangwon` | Solar output shape. Market solar output in the province is divided by national market solar capacity in the same hour, set to zero in dark hours and scaled so that its 2023-2025 mean is 0.144. It is a shape, not the province's own capacity factor | MWh per MW |
| `wind` | Mainland market wind output divided by national market wind capacity less Jeju wind units still counted in it (423 MW to May 2024, then scaled by Jeju wind output relative to the same quarter of 2023) | MWh per MW |
| `smp` | Mainland system marginal price | KRW/kWh |
| `smp25` | `smp` rescaled so that each year's mean equals the 2025 mean | KRW/kWh |
| `nuclear_mwh` | Market output of nuclear plants | MWh |
| `cfe_mwh` | Market output of nuclear, solar, wind, hydro, small hydro, ocean and dispatchable renewable plants | MWh |
| `total_mwh` | Market output of all plants except pumped storage and non-central storage | MWh |
| `f_nuc`, `f_all` | `nuclear_mwh` / `total_mwh`; `cfe_mwh` / `total_mwh` | fraction |
| `tariff_III`, `tariff_II` | Energy charge of KEPCO Industrial (Eul) high-voltage A, choices III and II, in force in the hour (season and time band, with uniform increases of 16 May 2023, 9 November 2023 and 24 October 2024), plus the climate and environment charge (9.0) and fuel adjustment (5.0). Demand charges, taxes and levies are not included | KRW/kWh |
| `tariff25_III`, `tariff25_II` | The same at the 2025 level in every hour | KRW/kWh |
| `workday` | 1 on Monday-Friday that are not statutory or substitute holidays | 0/1 |
| `daytype` | 0 working day, 1 Saturday, 2 Sunday or statutory/substitute holiday (temporary holidays are working days, as in the tariff) | code |
| `load_flat` | Constant load | MW (10) |
| `load_kNN` | Load of two-digit industry NN (KSIC, list below): the KEPCO month-by-hour coefficient repeated on every day of the month and scaled so that each year's mean is 10 MW. Weekend and day-to-day variation are not in this column | MW |

Seasons in the tariff: summer June-August, winter November-February, spring-autumn otherwise. Time bands: off-peak 22:00-08:00; peak 11:00-12:00 and 13:00-18:00 (spring, summer, autumn) or 09:00-12:00 and 16:00-19:00 (winter); mid-load otherwise; on Saturdays peak hours are charged as mid-load, and Sundays and holidays are off-peak all day.

KSIC codes (`load_kNN`, `ksic`):
- 10 food products; 11 beverages; 12 tobacco; 13 textiles except apparel; 14 apparel, accessories and fur
- 15 leather, bags and footwear; 16 wood products except furniture; 17 pulp and paper; 18 printing and recorded media
- 19 coke, briquettes and refined petroleum; 20 chemicals except pharmaceuticals; 21 pharmaceuticals; 22 rubber and plastics
- 23 other non-metallic minerals; 24 primary metals; 25 fabricated metal products; 26 electronic components, computers and communication equipment
- 27 medical, precision and optical instruments; 28 electrical equipment; 29 other machinery; 30 motor vehicles and trailers
- 31 other transport equipment; 32 furniture; 33 other manufacturing; 63 information services

## inputs/kosis_industry_coefficients_2023_2025.csv (21,600 rows)

| Column | Definition |
|---|---|
| `year`, `month` | Year and month |
| `hour_ending` | Hour of the day, 1-24; 1 covers 00:00-01:00 |
| `ksic` | Two-digit industry code (KSIC) |
| `industry_ko` | Industry name in Korean, as published |
| `coefficient` | Mean use in the hour relative to the month's mean hour (1000 = mean) |

Source: KEPCO, Analysis of electricity consumption patterns (approved statistic 337002), KOSIS table 310/DT_3664N_75, updated 10 June 2026, read 17 December 2026.

## inputs/solar_daily_2017_2025.csv (3,287 rows)

`t` date; other columns: daily sum of hourly market solar output (MWh) in `chungbuk`, `chungnam`, `gangwon`, `gyeongbuk`, `gyeonggi`, `gyeongnam`, `jeju`, `jeonbuk`, `jeonnam` and `metro` (metropolitan cities and other regions). Missing source hours count as zero.

## inputs/wind_regional_2017_2025.csv (78,888 rows)

First column (no header): start of the hour, 2017-01-01 00:00 to 2025-12-31 23:00. Other columns: hourly market wind output (MWh).
- Provinces and `metro` cover 2017 to November 2023; they are empty afterwards.
- `jeju` covers the whole period.
- `mainland` is the sum of provinces and `metro` to November 2023 and the published mainland total from December 2023.

## inputs/factory_daytype_ratios.csv (480 rows)

| Column | Definition |
|---|---|
| `factory` | Cement_1, Cement_2, Forge_1, Forge_2, Metal_1, Metal_2, Metal_3, Paper, Steel_1, Steel_2 |
| `daytype` | `sat` Saturday; `hol` Sunday or statutory holiday |
| `hour` | Hour of the day, 0-23 (start) |
| `ratio` | Mean load in that hour on that day type divided by the mean load in the same hour on working days |

## inputs/factory_daily_factors.csv (1,404 rows)

`factory`; `date` (working days only); `factor`: daily mean load divided by the mean working day of the same month, minus 1. Labour Day and the two demand-response event days are excluded.

## inputs/factory_summary.csv (10 rows)

| Column | Definition |
|---|---|
| `days_work`, `days_sat`, `days_hol` | Valid days by type |
| `sat_over_work`, `hol_over_work` | Mean daily load on Saturdays and on Sundays/holidays relative to working days |
| `night_share_work` | Share of working-day use between 22:00 and 08:00 |
| `cv_daily_work` | Standard deviation of daily working-day load over its mean |
| `mean_kw_work` | Mean working-day load (kW) |
| `cv_within_month`, `lag1_within_month` | Standard deviation and lag-one autocorrelation of `factor` |
| `sat_month_min`, `sat_month_max`, `hol_month_min`, `hol_month_max` | Range over months of the Saturday and Sunday/holiday ratios |

## inputs/input_report.json

- `jeonnam_missing_hours`: hours missing in the Jeonnam solar source, 2023-2025.
- `dark_share`: share of Jeonnam solar volume removed in dark hours, by year.
- `annual`: by year, nuclear, carbon-free and total market output (TWh), mean solar and wind output per MW, mean SMP, mean `tariff_III` and mean nuclear share.

## data/parameters.csv

One row per value in `code/params.json`, with columns `group`, `item`, `period`, `value`, `unit` and `source`. Source codes (C1, C3, D3, D7, E1-E7) name folders of the authors' source archives; their files are listed with checksums in `data/source_archive_manifest.csv`.
