# Atmospheric Aerosol Dynamics in the Amazon Basin, South Atlantic, and Pantanal (MERRA-2, 1995–2025)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![xarray](https://img.shields.io/badge/Data-xarray%20%7C%20NetCDF4-0077B5)
![GeoPandas](https://img.shields.io/badge/GIS-GeoPandas%20%7C%20rioxarray-green)
![Stats](https://img.shields.io/badge/Stats-Mann--Kendall%20%7C%20Theil--Sen%20%7C%20EOF%20%7C%20STL-orange)

Computational pipeline developed at the **Laboratory for Environmental Satellite Applications (LASA/UFRJ)** to evaluate seasonal, interannual, and structural regime shifts of atmospheric aerosols over South America and the adjacent South Atlantic Ocean using 31 years (1995–2025) of **NASA MERRA-2** reanalysis (`0.5° × 0.625°`).

## Analytical Architecture

1. **Multi-Domain Climatology & Non-Parametric Trend Detection (`src/01_regional_aerosol_climatology.py`)**
   - Vector masking (ocean/land and biome polygons in `EPSG:4326`) with checkpoint persistence.
   - Monthly/annual climatologies, boxplots, OLS linear trends, standardized anomalies, and 2D year-month heatmaps.
   - Spatial mapping (full period, 5-year intervals, and DJF/MAM/JJA/SON seasons) with cubic + nearest-neighbor grid interpolation.
   - Pixel-wise **Theil-Sen (Sen's Slope)** estimator, **Mann-Kendall** monotonic trend tests, **Pettitt** structural change-point detection, and **Empirical Orthogonal Functions (EOF via SVD)**.

2. **Optical & Chemical Diagnostic Ratios (`src/02_amazon_interpretative_ratios.py`)**
   - Fine-mode mineral dust fraction (`DUEXTT25 / DUEXTTAU`) and fine sea-salt fraction (`SSEXTT25 / SSEXTTAU`).
   - Combustion signature ratio (`BCEXTTAU / OCEXTTAU`) and **Seasonal Enrichment Factors (Dry/Wet)** across multi-year (2000–2025) and extreme drought windows (2024).

3. **Multi-Regional STL Decomposition (`src/03_stl_deseasonalization.py`)**
   - Robust **Seasonal-Trend decomposition using LOESS (STL)** across all 18 MERRA-2 variables for `1995–2025` and `2000–2025`.

## Monitored MERRA-2 Variables (18 Descriptors)

| Category | Variables |
| :--- | :--- |
| **Column Optical Properties (550 nm)** | `TOTEXTTAU`, `TOTSCATAU`, `TOTANGSTR`, `BCEXTTAU`, `OCEXTTAU`, `DUEXTTAU`, `DUEXTT25`, `SSEXTTAU`, `SSEXTT25`, `SUEXTTAU` |
| **Surface Mass Concentrations** | `BCSMASS`, `OCSMASS`, `DUSMASS25`, `DMSSMASS`, `SO2SMASS`, `SO4SMASS`, `SSSMASS`, `SSSMASS25` |

## Setup & Execution

```bash
git clone [https://github.com/vitorsilvacouto/amazon-atlantic-aerosols-merra2.git](https://github.com/vitorsilvacouto/amazon-atlantic-aerosols-merra2.git)
cd amazon-atlantic-aerosols-merra2
pip install -r requirements.txt
```

Place NetCDF files (`Amazonia_1995_2025.nc`, `Oceano_1995_2025.nc`, `Pantanal_1995_2025.nc`) and boundary shapefiles inside `data/input/`, then run:

```bash
python src/01_regional_aerosol_climatology.py
python src/02_amazon_interpretative_ratios.py
python src/03_stl_deseasonalization.py
```