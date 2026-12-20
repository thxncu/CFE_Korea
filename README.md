# Replication package: hourly clean-electricity matching in South Korea (20 December 2026)

This package reproduces every number, table and figure of the manuscript "Cheap annual claims, costly hours: Procurement rules and the price of hourly clean-electricity matching in South Korea". It holds the code, the processed inputs, all solutions and the tables and figures they produce. The public source files are not redistributed here: steps 2, 4, 5 and 7 run from the files in this package, and steps 0, 1, 3 and 6 need the source files listed under "Source files". Version 6 changes no run: `code/quoted_numbers.py` adds three-year windows for the joint 90% and 98% designs. Version 5 changed no run either: `code/quoted_numbers.py` adds the storage of the joint 80% designs, their scores averaged over three-year windows of 2017–2022, and the saving from the REC credit at each limit on contracted wind. Version 4 evaluated under the hourly settlement rule the annual claims that version 3 had left unevaluated (the SMP-plus-REC case with technology caps and the REC-priced claim without the nuclear credit), so that `code/summarise.py` now stops if any annual claim lacks such an entry in `results/rule0.csv`. It also re-dispatches target designs with direct use fixed by the rule in every hour (`code/revision.py`, tags `r4_main` and `r4_rec`; `tables/rule_redispatch.csv`), combines limits on contracted wind with the main and SMP-plus-REC cases (`r4_wc`), raises the corporate REC price by 20% and 50% (`code/experiments.py`, tag `instr_rp`; `tables/instr_price.csv`), and operates the joint 80% designs in the weather years 2017–2022 (`code/weather_history.py`). Version 3 added targets met with RECs as the only unbundled claim (tags `instr_t` and `instr_nc`), costs without the nuclear credit at 50% and 70%, and an option of `code/model.py` (`capsplit`) that caps solar and wind excess at their own contract prices. The option is used in the SMP-plus-REC case with wind, whose 15 earlier solutions (wind excess capped at the solar price) were removed from `results/results.jsonl`, and tested for the main case (tag `capsplit`). It adds `tables/instr_target.csv` and `tables/capsplit.csv`, the numbers quoted in the revised text and a redrawn Figure 5. Version 2 added the 70% and 80% targets to the runs with a limit on contracted wind and moved the fleet statistics that need the source files into the function `fleet` of `code/quoted_numbers.py`.

Contents

- `code/params.json`: prices, charges and technology parameters, each with its source.
- `code/factory_weeks.py`: hourly ratios of Saturday and Sunday-holiday use to working-day use, and day-to-day factors of working-day use, for ten factories, from the figshare archive (read only).
- `code/build_inputs.py`: builds the hourly panel from the source zip files (read only) and the industry coefficients.
- `code/model.py`: linear programme, optimality checks and the no-foresight dispatch rule.
- `code/experiments.py`: scenario list and parallel runner. It skips scenarios that are already in the results file.
- `code/weather_history.py`: hourly solar and wind shapes 2017-2025, multi-day shortfalls, and the joint designs operated by the no-foresight rule in every year; writes `inputs/wind_regional_2017_2025.csv`.
- `code/revision.py`: annual-claim portfolios under the hourly settlement rule (`results/rule0.csv`) and the robustness runs (`results/revision.jsonl`): credit capped at the value of own use, storage at the generator, 20 bootstrap draws, price and demand variants, provincial wind, no nuclear credit for industry loads.
- `code/summarise.py`: converts the results to CSV tables, replacing annual-claim linear programmes by their rule-based solutions, and ranks multi-day solar shortfalls.
- `code/quoted_numbers.py`: computes every number quoted in the paper and the paper's tables.
- `code/figures.py`: draws Figures 1-6.
- `inputs/`: hourly panel 2023-2025 with one load column per industry (`load_k24` is KSIC 24), daily provincial solar output 2017-2025, hourly regional wind output 2017-2025, a short input report, and the industry coefficients.
- `inputs/kosis_industry_coefficients_2023_2025.csv`: KEPCO hourly electricity-use coefficients for 24 manufacturing industries and information services (KOSIS table 310/DT_3664N_75, updated 2026-06-10, read on 2026-12-17). `hour_ending` 1 covers 00:00-01:00; 1000 is the mean hour of the month.
- `inputs/factory_daytype_ratios.csv`, `inputs/factory_daily_factors.csv`, `inputs/factory_summary.csv`: weekly patterns and day-to-day variation of ten factories, March-September 2019, computed from Lee, Baek and Kim (2022), figshare 10.6084/m9.figshare.14822256 (CC BY 4.0).
- `results/`: all solutions (`results.jsonl`, `revision.jsonl`, `rule0.csv`), the settlement comparison (`equalised.csv`) and the weather-history files (`history_*.csv`).
- `tables/`: CSV tables and the quoted numbers.
- `figures/`: Figures 1-6 as produced by step 7.
- `data/CODEBOOK.md`: definition and unit of every variable in `inputs/`.
- `data/parameters.csv`: the values of `code/params.json` as a table, with sources.
- `data/sources.csv`: publisher, download page, file date, size, SHA-256 and terms of use of each source file.
- `data/source_archive_manifest.csv`: names, sizes and SHA-256 of all files in the authors' two source archives; the 13 files marked `yes` are the ones the code reads.
- `requirements.txt`: package versions used.
- `SHA256SUMS.txt`: checksums of every file in this package (`sha256sum -c SHA256SUMS.txt`); `SOURCE_SHA256SUMS.txt`: checksums of the authors' copies of the two source zip files. The figshare archive, downloaded unchanged, matches its line; a zip of the 13 files that you assemble yourself will not, so check those files against `data/sources.csv` instead.

Source files

Steps 0, 1, 3 and 6 read two zip files from a folder `raw/` inside this package:

- `raw/figshare/14822256.zip`: the archive of Lee, Baek and Kim (2022), downloaded unchanged from figshare (10.6084/m9.figshare.14822256, CC BY 4.0).
- `raw/kpx_epsis_raw_2017_2025.zip`: a zip holding the 13 Korea Power Exchange and EPSIS files marked `yes` in `data/source_archive_manifest.csv`, each under the path given there (for example `A1_SMP/A1_육지SMP_시간별_2023_EPSIS.csv`). `data/sources.csv` gives the download page, size and SHA-256 of each file.

The code reads every zip file in `raw/` (not its subfolders) and finds the 13 files by their paths, so the zip may hold other files too.

Steps (run from this folder)

0. `python code/factory_weeks.py raw/figshare/14822256.zip inputs`
1. `python code/build_inputs.py raw inputs/kosis_industry_coefficients_2023_2025.csv inputs/hourly_2023_2025.csv.gz`
2. `python code/experiments.py inputs/hourly_2023_2025.csv.gz results 4`
3. `python code/weather_history.py raw inputs/hourly_2023_2025.csv.gz results`
4. `python code/revision.py inputs/hourly_2023_2025.csv.gz results 4`, then `python code/revision.py inputs/hourly_2023_2025.csv.gz results augment`
5. `python code/summarise.py results inputs tables`
6. `python code/quoted_numbers.py results inputs raw tables`
7. `python code/figures.py tables results inputs figures`

Steps 0 and 1 rebuild the files already in `inputs/`; the rebuilt `hourly_2023_2025.csv.gz` differs from the shipped one only in its gzip header (time stamp), and its unzipped contents are identical. Steps 2 and 4 skip scenarios already in `results/`; to rerun the optimisation from scratch, move the files in `results/` elsewhere first. Step 2 takes about three and a half hours on four cores and step 4 about forty minutes. Day-to-day variation is drawn with fixed seeds, so every run gives the same results. Steps 5 and 7 need no source files; step 6 reads four fleet statistics (solar capacity growth and the 2025 wind fleet, in the function `fleet` of `code/quoted_numbers.py`) from them.

Requirements: Python 3.10 or later and the versions in `requirements.txt` (numpy, pandas, scipy, highspy, matplotlib, openpyxl).

Units: energy in MWh, capacity in MW, prices in KRW/kWh (equal to thousand KRW/MWh). Times are Korean standard time, labelled by the start of the hour.
