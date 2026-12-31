# Input data

Set `S2S_FD_DATA` to a folder with the layout below (default: this `data/` folder). All datasets are public; see the Open Research section of the paper for access and citations.

```
$S2S_FD_DATA/
├── raw/
│   ├── ERA5L_daily_0p25/     ERA5-Land daily, 0.25°, 1986-01-01 to 2025-12-31
│   ├── ERA5L_0p1/            ERA5-Land daily, native 0.1° (land mask only)
│   ├── ECMWF_S2S/            ECMWF S2S control forecasts (GRIB), 2016-2025
│   ├── GLDAS_CLSM_DA/        GLDAS-2.2 CLSM GRACE-DA daily groundwater storage
│   ├── Aurora_GW_forecast/   Aurora-conditioned groundwater forecasts
│   └── MIRCA2000/            MIRCA2000 v1.1 (original folder structure)
└── processed/                written by the pipeline
```

| Folder | Files | Content |
|---|---|---|
| `ERA5L_daily_0p25/` | `<v>_era5_025_1986_2025.nc`, v = `sm`, `tp`, `t2m`, `d2m`, `lhf` | One record per calendar day from 1986-01-01; lat 90 to −90, lon −180 to 180 (0.25°). Units: sm m³ m⁻³ (0–100 cm), tp mm day⁻¹, t2m and d2m K (daily mean), lhf W m⁻² (ECMWF sign, evaporation < 0). Daily values from ERA5-Land hourly data, regridded from 0.1° with NaN-aware bilinear interpolation. |
| `ERA5L_0p1/` | `ERA5_Land_2018_daily.nc` | An ERA5-Land file on the native 0.1° grid with 2-D `lat` and `lon` coordinates; only the grid is read, to define the land cells. |
| `ECMWF_S2S/` | `<folder>/ECMWF_<folder>_<YYYYMM>.grib`; folders `tp_6haccum`, `lhf_dailyaccum`, `t2m_dailymean`, `td2m_dailymean`, `sm100_dailymean` | ECMWF control forecast (`dataType = cf`), 1.5°, all Monday and Thursday initializations of each month, at least 45 forecast days. tp: 6-hourly accumulations; slhf: daily accumulations; t2m, d2m, sm100: daily means. |
| `GLDAS_CLSM_DA/` | `<YYYY>/<YYYY.MM.DD>/GWS_<YYYYMMDD>_00_resampled.nc` | GLDAS-2.2 CLSM GRACE-DA groundwater storage `GWS_tavg` (mm), 00 UTC, resampled to 0.25° (lat 90 to −90, lon −180 to 179.75), 2003-02 to 2025-11. |
| `Aurora_GW_forecast/` | `<YYYY>_groundwater_prediction.nc` | `gws(I, lead, lat, lon)`: groundwater forecasts for the S2S initializations, lead 0–45 days (lead 0 = state at initialization), 0.25°. Used only for the groundwater experiments. |
| `MIRCA2000/` | `cell_area_grid/`, `monthly_growing_area_grids/` | MIRCA2000 v1.1 as distributed; `pipeline/00_Cropland_Mask.py` builds the 0.25° cropland and growing-season mask from it. |

The exact reader settings are in the CONFIG block of `pipeline/00_Cropland_Mask.py` and `pipeline/01`–`03`.
