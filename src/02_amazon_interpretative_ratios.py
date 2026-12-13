import os
import gc
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import rioxarray  # noqa: F401
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from matplotlib_scalebar.scalebar import ScaleBar
from scipy.ndimage import gaussian_filter

warnings.filterwarnings("ignore")
plt.ioff()

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
INPUT_NC = "data/input/Amazonia_1995_2025.nc"
COUNTRIES_SHP = "data/input/ne_110m_admin_0_countries.shp"
AMAZONIA_SHP = "data/input/limite_amazonia_nv.shp"
OUTPUT_BASE = "data/output/amazon_interpretative_ratios"

LON_MIN, LON_MAX = -80.0, -40.0
LAT_MIN, LAT_MAX = -23.0, 12.0

PERIODOS = [
    {"nome": "01_Period_2000_2025", "start": "2000-01-01", "end": "2025-12-31", "label": "Full Period (2000-2025)"},
    {"nome": "02_Period_2024_Full", "start": "2024-01-01", "end": "2024-12-31", "label": "2024 (Jan-Dec)"},
    {"nome": "03_Period_2024_Jun_Dec", "start": "2024-06-01", "end": "2024-12-31", "label": "2024 (Jun-Dec)"},
    {"nome": "04_Period_2024_Jul_Dec", "start": "2024-07-01", "end": "2024-12-31", "label": "2024 (Jul-Dec)"},
]

for per in PERIODOS:
    os.makedirs(os.path.join(OUTPUT_BASE, per["nome"]), exist_ok=True)


# =============================================================================
# 2. SPATIAL PLOTTING & DIAGNOSTIC RATIOS
# =============================================================================
def sci_notation(x, pos=None):
    if x == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(x))))
    coef = x / (10 ** exp)
    return f"{coef:.1e}" if abs(exp) >= 3 else f"{x:.4f}"


def plot_mapa_turbo(da_plot, titulo_mapa, out_path, vmin, vmax, gdf_countries, gdf_amazonia):
    if da_plot is None or np.isnan(da_plot.values).all():
        return

    data_raw = np.nan_to_num(da_plot.values, nan=np.nanmin(da_plot.values))
    data_smooth = gaussian_filter(data_raw, sigma=1.2)
    data_smooth[np.isnan(da_plot.values)] = np.nan
    data = np.ma.masked_invalid(data_smooth)

    Lon, Lat = np.meshgrid(da_plot.lon.values, da_plot.lat.values)
    fig, ax = plt.subplots(figsize=(11, 8), dpi=300)
    ax.set_facecolor("#A9CCE3")

    if gdf_countries is not None:
        gdf_countries.plot(ax=ax, color="#D3D3D3", edgecolor="black", linewidth=0.5, zorder=1)

    levels = np.linspace(vmin, vmax, 50)
    im = ax.contourf(Lon, Lat, data, levels=levels, cmap="turbo", vmin=vmin, vmax=vmax, extend="both", zorder=2)

    if gdf_amazonia is not None:
        gdf_amazonia.boundary.plot(ax=ax, color="black", linewidth=2.0, zorder=3)

    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_xlabel("Longitude", fontsize=12)
    ax.set_ylabel("Latitude", fontsize=12)
    ax.set_title(titulo_mapa, fontsize=14, fontweight="bold", pad=15)
    ax.add_artist(ScaleBar(111000, units="m", location="lower left", color="black"))

    cbar = plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.10, fraction=0.04, aspect=40)
    cbar.formatter = FuncFormatter(sci_notation)
    cbar.ax.tick_params(labelsize=10)
    cbar.outline.set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    gc.collect()


def analise_interpretativa(ds_period, out_dir, periodo_label, gdf_countries, gdf_amazonia):
    df_sazonal = pd.DataFrame()

    ratios = [
        ("DUEXTT25", "DUEXTTAU", "Fine_Dust_Fraction", "Fine Dust Fraction (DUEXTT25/DUEXTTAU)", True),
        ("SSEXTT25", "SSEXTTAU", "Fine_Salt_Fraction", "Fine Sea Salt Fraction (SSEXTT25/SSEXTTAU)", True),
        ("BCEXTTAU", "OCEXTTAU", "BC_OC_Ratio", "BC / OC Ratio (BCEXTTAU/OCEXTTAU)", False),
    ]

    for num, den, col_name, title, clamp_zero_one in ratios:
        if num in ds_period and den in ds_period:
            ratio_da = ds_period[num] / ds_period[den].where(ds_period[den] > 0)
            mean_da = ratio_da.mean(dim="time", skipna=True).compute()
            vmin, vmax = np.nanpercentile(mean_da.values, [2, 98])
            if not np.isnan(vmin):
                lo, hi = (0, max(vmax, 1)) if clamp_zero_one else (vmin, vmax)
                plot_mapa_turbo(
                    mean_da,
                    f"{title}\n{periodo_label}",
                    os.path.join(out_dir, f"Map_{col_name}_Turbo.png"),
                    lo,
                    hi,
                    gdf_countries,
                    gdf_amazonia,
                )
            df_sazonal[col_name] = ratio_da.mean(dim=["lat", "lon"], skipna=True).to_pandas()

    if not df_sazonal.empty:
        df_sazonal["Month"] = df_sazonal.index.month
        medias_mensais = df_sazonal.groupby("Month").mean()
        mes_seca = medias_mensais.mean(axis=1).idxmax()
        mes_chuva = medias_mensais.mean(axis=1).idxmin()

        res_ef = []
        for var in ["TOTEXTTAU", "BCEXTTAU", "OCEXTTAU", "DUEXTTAU", "SSEXTTAU"]:
            if var in ds_period:
                ts_var = ds_period[var].mean(dim=["lat", "lon"], skipna=True).to_pandas()
                val_seca = ts_var[ts_var.index.month == mes_seca].mean()
                val_chuva = ts_var[ts_var.index.month == mes_chuva].mean()
                ef = val_seca / val_chuva if val_chuva > 0 else np.nan
                anomalia_pct = ((val_seca - val_chuva) / val_chuva) * 100 if val_chuva > 0 else np.nan
                res_ef.append({"Variable": var, "Enrichment_Factor": ef, "Anomaly(%)": anomalia_pct})

        df_ef = pd.DataFrame(res_ef)
        df_ef.to_csv(os.path.join(out_dir, "Seasonal_Enrichment_Factor.csv"), index=False)

        if not df_ef.empty:
            fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
            sns.barplot(data=df_ef, x="Variable", y="Enrichment_Factor", palette="viridis", ax=ax)
            ax.axhline(1.0, color="red", linestyle="--", label="Neutral (EF = 1)")
            ax.set_title(f"Seasonal Enrichment Factor (Dry/Wet)\n{periodo_label}", fontsize=14, fontweight="bold")
            ax.set_ylabel("EF (Dry / Wet)", fontsize=12)
            plt.xticks(rotation=45)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "Chart_Enrichment_Factor.png"), dpi=300)
            plt.close(fig)


def main():
    gdf_countries = gpd.read_file(COUNTRIES_SHP).to_crs("EPSG:4326")
    gdf_amazonia = gpd.read_file(AMAZONIA_SHP).to_crs("EPSG:4326")

    ds_full = xr.open_dataset(INPUT_NC, engine="h5netcdf")
    ds_full = ds_full.sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))
    ds_full.rio.write_crs("epsg:4326", inplace=True)
    ds_full.rio.set_spatial_dims(x_dim="lon", y_dim="lat", inplace=True)
    ds_masked = ds_full.rio.clip(gdf_amazonia.geometry, ds_full.rio.crs, drop=False)

    for per in PERIODOS:
        out_dir = os.path.join(OUTPUT_BASE, per["nome"])
        ds_period = ds_masked.sel(time=slice(per["start"], per["end"]))
        if ds_period.time.size > 0:
            analise_interpretativa(ds_period, out_dir, per["label"], gdf_countries, gdf_amazonia)
        del ds_period
        gc.collect()


if __name__ == "__main__":
    main()