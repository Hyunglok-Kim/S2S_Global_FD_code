# S2S_Global_FD_code

Code for **"Subseasonal Forecasts Extend Early Warning of Global Flash Droughts Beyond Persistence"** (submitted to *Earth's Future*).

The code builds a flash-drought intensity index (FDII) from ECMWF subseasonal-to-seasonal (S2S) forecasts and ERA5-Land, verifies the forecasts for 2018–2025 against persistence and statistical benchmarks, runs the component-removal and groundwater experiments, and makes every figure of the paper and its Supporting Information.

## Repository layout

```
S2S_Global_FD_code/
├── run_all.sh          one command for the full reproduction
├── pipeline/           processing and verification, steps 00-12 (run in this order)
├── figures/            Fig00 (derived fields), Fig01-Fig08, FigS1-FigS9
├── data/README.md      expected input data
├── environment.yml     conda environment (requirements.txt for pip)
└── LICENSE             MIT
```

## Quick start

```bash
conda env create -f environment.yml && conda activate s2s-fd
export S2S_FD_DATA=/path/to/data          # inputs in $S2S_FD_DATA/raw, see data/README.md
./run_all.sh                              # pipeline, sensitivity runs and all figures
```

`./run_all.sh pipeline`, `./run_all.sh sensitivity` and `./run_all.sh figures` run one part. Each script also runs on its own (`cd pipeline && python 04_Standardize.py`); its settings are in the CONFIG block at the top.

| Variable | Default | Purpose |
|---|---|---|
| `S2S_FD_DATA` | `<repo>/data` | Input (`raw/`) and output (`processed/`) root |
| `S2S_FD_FIG_OUT` | `<repo>/figures_out` | Figure output folder |
| `FD_REGION` | global | `lat_min,lat_max,lon_min,lon_max` for a quick regional test |
| `FD_OUT_ROOT` | `$S2S_FD_DATA/processed` | Alternative output folder |

The global run is memory-intensive. Parallel workers are capped at the number of CPU cores; reduce `N_WORKERS` / `N_LEAD_WORKERS` in a script's CONFIG block if memory is limited, or start with `FD_REGION`.

## Pipeline

| Step | Script | Content | Output (`processed/`) |
|---|---|---|---|
| 00 | `00_Cropland_Mask.py` | MIRCA2000 cropland and growing-season mask on the 0.25° grid | `0_Inputs` |
| 01 | `01_ERA5L_Daily.py` | ERA5-Land daily SM (0–100 cm), TP, T2m, Td, LHF on land cells | `1_ERA5L_Daily` |
| 02 | `02_S2S_Pentads.py` | S2S control forecasts as pentads P1–P9; daily VPD (FAO-56); resolution-change splice; initial SM and LHF | `2_S2S_Pentads` |
| 03 | `03_GW_Pentads.py` | GLDAS and Aurora groundwater as pentads | `3_GW_Pentads` |
| 04 | `04_Standardize.py` | Standardization against 1986–2015 (leave-one-year-out); lead-dependent drift correction; initial-state correction | `4_Standardized` |
| 05 | `05_Thresholds.py` | Percentile thresholds, onset gates, dry-season precipitation mask | `5_Thresholds` |
| 06 | `06_FDII.py` | Component FDII (SM, TP, LHF, VPD) and combined FDII_C for ERA5-Land and S2S | `6_FDII_Cache` |
| 07 | `07_SA_GW.py` | Groundwater-modifier calibration (α, w) for the GW experiments, 2016–Nov 2017 | `7_SA_GW` |
| 08 | `08_Weights.py` | Component redundancy (Fig. S2) and weight diagnostics; the paper uses equal weights | `8_Weights` |
| 09 | `09_Verification.py` | Verification 2018–2025: r, ETS, SEDI, POD/FAR, BSS, block bootstrap, BH-FDR, component removal, GW experiments | `9_Verification` |
| 10 | `10_Export_NetCDF.py` | FDII as NetCDF per initialization (data product) | `6_FDII_NetCDF` |
| 11 | `11_Damped_Persistence.py` | Damped, anomaly and damped-anomaly persistence benchmarks; verification against all benchmarks | `11_Damped_Persistence` |
| 12 | `12_Logistic_Benchmark.py` | Logistic-regression benchmark (L2, leave-one-year-out) | `11_Damped_Persistence` |

`run_all.sh` runs 00–10, then `figures/Fig00_Prepare_Data.py` and `figures/FigS8_Component_Memory.py` (step 11 uses the component autocorrelation cached by FigS8), then 11, 12 and 11 again to add the logistic regression. The `sensitivity` part repeats steps 06, 08 and 09 with the onset gate at the 80th and 95th percentiles (`processed_on80`, `processed_on95`) for Fig. S4.

## Figures

| Script | Figure |
|---|---|
| `Fig01_Framework.py` | Fig. 1 Framework |
| `Fig02_FD_Climatology.py` | Fig. 2 Flash-drought climatology |
| `Fig03_Skill_vs_Persistence.py` | Fig. 3 Skill versus persistence |
| `Fig04_Skill_Maps.py` | Fig. 4 Skill maps |
| `Fig05_Event_Verification.py` | Fig. 5 Event verification |
| `Fig06_Case_Studies.py` | Fig. 6 Case studies |
| `Fig07_Drivers.py` | Fig. 7 Drivers of skill |
| `Fig08_Cropland_Early_Warning.py` | Fig. 8 Cropland early warning |
| `FigS1_Precip_Skewness.py` | Fig. S1 Skewness of pentad anomalies |
| `FigS2_Component_Redundancy.py` | Fig. S2 Component redundancy |
| `FigS3_S2S_vs_Benchmarks.py` | Fig. S3 S2S versus benchmarks (also two benchmark diagnostics, FigD2–D3) |
| `FigS4_Onset_Sensitivity.py` | Fig. S4 Onset-gate sensitivity |
| `FigS5_Seasonal_Zonal_Skill.py` | Fig. S5 Seasonal and zonal skill |
| `FigS6_Operational_Skill_Maps.py` | Fig. S6 Skill maps over all leads |
| `FigS7_Onset_Sequence.py` | Fig. S7 Component sequence around onset |
| `FigS8_Component_Memory.py` | Fig. S8 Component memory |
| `FigS9_GW_Experiments.py` | Fig. S9 Groundwater experiments |

Each script writes `<script name>.png` (600 dpi, at most 190 mm wide) to `S2S_FD_FIG_OUT`; Fig01 also writes a PDF.

## Citation

Please cite the paper and the archived code release (Zenodo DOI to be added).

## License

MIT License (see `LICENSE`).
