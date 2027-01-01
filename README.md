# Data center waste heat for district heating

Model behind the MSc thesis *Techno-Economic Assessment of Data Center Waste Heat
Recovery for District Heating: The Role of Cooling Technologies* (Adam Piotr
Zielinski, Technical University of Denmark, January 2027).

When does it pay a district heating operator to take the waste heat of a 1-10 MW
data center? Part 1 ranks four cooling technologies with a multi-criteria analysis
(`excel/Ch4_MCDA.xlsx`). Part 2 simulates 8 760 hours of heat pump, network and
optional storage in Python and prices them from the operator's side, once in Python
and once as formulas in `excel/Part2_Economics.xlsx`.

![Break-even map](figures/threshold_map.png)

Main result: recovery pays where the network's avoided cost of heat exceeds
16.2 + 0.159 x the electricity price (EUR/MWh) on a fourth-generation network and
16.8 + 0.244 x that price on a third-generation one. Storage filled by the data
center alone does not pay in any of the 24 cells of the scenario matrix.

## Quick start

1. Python 3.10 or newer (the thesis runs used 3.10).
2. In a terminal in this folder:

       python -m venv .venv
       .venv\Scripts\activate          (Windows; macOS/Linux: source .venv/bin/activate)
       pip install -r requirements.txt

   In VS Code, select this `.venv` as the interpreter (Ctrl+Shift+P, "Python: Select Interpreter").
3. Run `check_model.py`: it should end with `44 tests, 0 failed`.
4. Run `p2_matrix.py`: the base cell should read `NPV -2.314 MEUR, LCOH 41.7 EUR/MWh`.

All results in the thesis are already in `results/` and `figures/`; nothing has to be rerun to read them.

## Reading the code

Start from one number and follow it. `whatif.py` prints the base cell
(NPV -2.314 MEUR, LCOH 41.7 EUR/MWh); its path through the model is:

    whatif.py  show("base")
      -> core/sweep.py   best_in_case()   the base cell: Scenario A, 4GDH, kappa 0.25, flat
           -> core/model.py  simulate()   one year, hour by hour: energy in MWh
           -> core/econ.py   evaluate()   capital, cash flows, NPV, LCOH

`core/inputs.py` holds every number these use. Every other result is the same
path run for other parameters: `sweep.py` loops over the 24 cells, the storage
designs and the one-at-a-time ranges, and the `p2_*.py` scripts call it and write
CSVs. The names used inside `simulate()` and `evaluate()` are listed at the top
of `core/model.py` and `core/econ.py`.

## Abbreviations

| in the code | meaning |
|---|---|
| A, B | Scenario A (single-phase immersion), Scenario B (cold plate) |
| 3G, 4G | third and fourth generation district heating network |
| TTES, PTES | tank and pit thermal energy storage; `none` = no storage |
| kappa | size ratio: annual waste heat / annual network demand |
| T_b | boundary temperature, water handed over by the data center |
| f_liq | share of the IT heat captured in the liquid loop |
| phi, P_IT | IT load factor, rated IT load (MW) |
| c_av | avoided cost of the network's other heat, EUR/MWh |
| p_el, p_DC | electricity price; price paid to the data center for its heat |
| dT_app, dT_ch | approach of the interface exchanger; temperature lost through the store |
| m | heat pump oversize relative to the no-storage rating |
| flat, seasonal | avoided-cost structure: constant, or following the monthly load |
| OAT | one-at-a-time sensitivity analysis |
| LP | linear programme with perfect foresight (upper bound, `core/bounds.py`) |
| economic, must-run | dispatch rule: run only where it pays (Eq. 3.19), or whenever there is demand |
| `m_`, `a_`, `h` | monthly, annual and hourly values in the dict `simulate()` returns |

## Folders

| folder / file | content |
|---|---|
| `core/` | the model itself; scripts import from here, nothing is run from here |
| `core/inputs.py` | every input with its base year, flag (S from a source / C constructed) and one-at-a-time range, in the order of Table 3.4, which gives the sources; deflators; Scenarios A and B and the air reference handed over from Part 1 (Table 4.4) |
| `core/model.py` | hourly year: Odense TMY, supply temperatures, demand, COP, economic dispatch, storage (Sections 3.2, 3.4) |
| `core/econ.py` | capital, O&M, avoided cost, NPV, LCOH, payback, p_DC^max, emissions (Section 3.5); the Python copy of the workbook |
| `core/sweep.py` | matrix cells, storage grid, argmax NPV, one-at-a-time, separation, value of storage, air reference (Sections 3.5-3.6) |
| `core/bounds.py` | perfect-foresight LP bound and hourly DK1 prices (Section 3.6) |
| `core/output.py` | paths, CSV format, run log |
| `p2_*.py`, `check_model.py`, `figures.py` | the scripts, one per group of results (below) |
| `whatif.py` | what-if runs on the base cell; nothing in the thesis comes from it |
| `data/` | Odense typical meteorological year (PVGIS, 2005-2023) and DK1 day-ahead prices 2024 (Energi Data Service) |
| `data/source/` | the DK1 price file as downloaded from Energi Data Service (dataset Elspotprices, 11.11.2026; `;` and decimal comma, Danish local year): the model's `dk1_spot_2024_utc.csv` is the same series in EUR/MWh on the UTC year 2024, identical to within 3e-5 EUR/MWh on all 8 783 common hours |
| `results/` | every CSV the scripts write, plus `_log.csv` |
| `figures/` | Chapter 5 figures (PDF for LaTeX, PNG preview, pgfplots `.tex` for the threshold map) |
| `excel/` | `Ch4_MCDA.xlsx` (Part 1) and `Part2_Economics.xlsx` (Part 2 economics) |

## Running

To read the results nothing has to be run. To reproduce them, open this
folder in VS Code, open a script and press Run, or call it from a terminal in any folder.

Order: `check_model.py` first (the model works), then 1-3 and 6; 4 and 9 take
long and can be left out; 7, 8 and 10 are independent tests of single
assumptions. `figures.py` needs the CSVs of 1 and 2, `p2_text_numbers.py` that
of 2; nothing else depends on another script. Each script prints its control numbers at the end.

| order | script | time | writes | thesis |
|---|---|---|---|---|
| 1 | `p2_matrix.py` | 20 s | `p2_points`, `p2_cells`, `p2_points_py`, `p2_inputs_check` (for the workbook), `p2_kpi`, `p2_npv_capacity`, `p2_air_reference`, `p2_emissions` | Tables 5.1-5.2, Sections 5.1-5.2 and 5.8 |
| 2 | `p2_sensitivity.py` | 10 s | `p2_oat`, `p2_cop_clip15`, `p2_separation`, `p2_threshold_*` | Table 5.3, Sections 5.3-5.4, 5.7 and 5.9 |
| 3 | `p2_storage.py` | 1 min | `p2_storage_value*`, `p2_storage_fixed*` | Tables 5.5-5.6, Section 5.5, Table B.2 |
| 4 | `p2_storage_bounds.py` | 50 min | `p2_lp_*`, `p2_hourly_*` | Table 5.6, Sections 3.6 and 5.5 |
| 5 | `check_model.py` | 20 s | `check_model.csv`, `p2_romanov.csv` | Sections 3.8 and 5.9, Tables B.1 and B.3 |
| 6 | `figures.py` | 5 s | `figures/*`, `fig_annual_profile.csv` | Figures 5.1-5.5 |
| 7 | `p2_cop_scale.py` | 1 s | `p2_cop_scale` | Table 6.1 (COP without the 0.85 field factor of Ruhnau et al.) |
| 8 | `p2_storage_hotside.py` | 1 s | `p2_storage_hotside`, `_check`, `_fixed` | Table 5.7, Sections 3.6, 5.6 and 6.3, Table 6.1 (storage on the network side of the heat pump) |
| 9 | `p2_storage_heatvalue.py` | 30 min | `p2_storage_heatvalue`, `_points` | Table 5.8, Sections 3.6, 5.6 and 6.3, Table 6.1 (avoided cost following the hourly spot price) |
| 10 | `p2_storage_kappa.py` | 10 s | `p2_storage_kappa` | Sections 3.6, 5.6, 6.3 and 7.1 (storage at kappa 0.75 and 1.0, both sides of the heat pump) |
| 11 | `p2_text_numbers.py` | 1 s | `p2_text_numbers` | Tables 5.4 and 5.5, single numbers in Chapters 5 and 6 and Table 6.1; checks each against its printed value |
| - | `p2_cop_cycle.py` | 5 s | `p2_cop_cycle` | Section 3.4.3 (COP correlation against a vapour-compression cycle); needs CoolProp, and `check_model.py` reads the CSV, so it only has to be rerun if the cycle assumptions change |

Table, figure and section numbers refer to the thesis as handed in (January 2027).

Scripts 2-6 do not depend on each other's output except `figures.py`, which reads
the CSVs of 1 and 2. `p2_storage_bounds.py` and `p2_storage_heatvalue.py` use
several processes: run them from a terminal (`python p2_storage_bounds.py`), not
from an interactive console.
Each script has a `RUN = dict(...)` switch at the top to skip parts.

Every run appends a line to `results/_log.csv` (created on the first run): script, time, duration, a hash of
`core/inputs.py` (so a CSV can be traced to the inputs that made it) and a
control value. After any change, the base cell must read: Scenario A, 4GDH,
kappa 0.25, flat avoided cost, no storage: **NPV -2.314 MEUR, LCOH 41.7 EUR/MWh**.

## CSV format

`;` between columns, `,` as decimal mark, UTF-8 with BOM: Excel with Polish or
Danish regional settings opens the files directly. Numbers carry full precision.
Undefined values (no heat delivered, no electricity used) are `#N/A`, never 0.

## Part2_Economics.xlsx

Energy comes from Python; every money value is a formula in the workbook. Four
blue blocks take model output, one CSV each, always pasted whole at cell **A3**
(the CSV header lands on the sheet's header row):

| CSV (results/) | sheet | cell |
|---|---|---|
| `p2_points.csv` | Points | A3 (columns A:AR) |
| `p2_cells.csv` | Cells | A3 (columns A:P) |
| `p2_points_py.csv` | Python points | A3 |
| `p2_inputs_check.csv` | Python inputs | A3 |

To paste: open the CSV in Excel, Ctrl+A, Ctrl+C, go to the sheet, click A3,
Ctrl+V. Points has formulas for 1,260 rows; if a run gives more points, copy the
last formula row down, if fewer, delete the extra rows (sheet Check compares the
counts).

Colours in the sheets: blue on light blue is pasted model output, blue on yellow
an input typed there, green a link, black a formula. Money is in EUR2025. The
workbook needs Excel 2019 / Microsoft 365 or LibreOffice 5.2 (MAXIFS).

Sheet **Check** then compares the workbook with its Python copy on every point
(NPV, LCOH, p_DC^max and payback, both avoided-cost structures) and every input
and must read **OK**. A difference means an input typed in the workbook or a
formula no longer matches `core/inputs.py` or `core/econ.py`. Inputs are typed
in sheet Inputs (yellow cells); a change there must also be made in
`core/inputs.py`.

## Part 1 hand-over

The values of Scenarios A and B in `core/inputs.py` (`SCEN`, `AIR_REF`) are read
from the MCDA matrix. `check_model.py` (test_mcda_handover) compares them with
sheet Inputs of `excel/Ch4_MCDA.xlsx`; if the MCDA changes, update `inputs.py`
and rerun everything.

## Requirements

Python 3.10+, `pip install -r requirements.txt` (numpy, scipy, matplotlib,
openpyxl).
CoolProp only to regenerate `results/p2_cop_cycle.csv` with `p2_cop_cycle.py`;
`check_model.py` reads that CSV and does not import CoolProp.

## Data and licence

The code is under the MIT licence (`LICENSE`). The data files keep their own terms:

- `data/tmy_55.305_10.345_2005_2023.csv`: PVGIS typical meteorological year,
  (c) European Union, 2001-2026.
- `data/dk1_spot_2024_utc.csv` and `data/source/`: day-ahead prices for DK1, dataset
  Elspotprices, Energi Data Service (Energinet).
- Cost and performance inputs in `core/inputs.py` come from published sources, chiefly
  the technology catalogues of the Danish Energy Agency. Table 3.4 of the thesis gives
  the source of every value.
