import os
import calendar
import warnings
import time
import gc
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.interpolate import griddata
from shapely.geometry import Point
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib_scalebar.scalebar import ScaleBar
import pymannkendall as mk

warnings.filterwarnings("ignore")
plt.ioff()

# =============================================================================
# 1. CONFIGURATION (Select REGION = "ocean" or "pantanal")
# =============================================================================
REGION = "ocean"  # Options: "ocean", "pantanal"

CONFIGS = {
    "ocean": {
        "input_nc": "data/input/Oceano_1995_2025.nc",
        "output_base": "data/output/ocean_climatology",
        "lon_bounds": (-60.0, 20.0),
        "lat_bounds": (-45.0, 5.0),
        "mask_shp": "data/input/ne_50m_land.shp",
        "countries_shp": "data/input/ne_50m_admin_0_countries.shp",
        "mask_mode": "exclude_land",
        "interp_factor": 3,
    },
    "pantanal": {
        "input_nc": "data/input/Pantanal_1995_2025.nc",
        "output_base": "data/output/pantanal_climatology",
        "lon_bounds": (-70.0, -44.0),
        "lat_bounds": (-33.0, -5.0),
        "mask_shp": "data/input/lm_bioma_250_pantanal.shp",
        "countries_shp": "data/input/ne_110m_admin_0_countries.shp",
        "mask_mode": "include_polygon",
        "interp_factor": 4,
    },
}

CFG = CONFIGS[REGION]
INPUT_NC = CFG["input_nc"]
OUTPUT_BASE = CFG["output_base"]
LON_MIN, LON_MAX = CFG["lon_bounds"]
LAT_MIN, LAT_MAX = CFG["lat_bounds"]

VARIAVEIS = {
    "BCEXTTAU": "Black Carbon Extinction AOT 550 nm",
    "BCSMASS": "Black Carbon Surface Mass Concentration",
    "DMSSMASS": "DMS Surface Mass Concentration",
    "DUEXTT25": "Dust Extinction AOT 550 nm PM2.5",
    "DUEXTTAU": "Dust Extinction AOT 550 nm",
    "DUSMASS25": "Dust Surface Mass Concentration PM2.5",
    "OCEXTTAU": "Organic Carbon Extinction AOT 550 nm",
    "OCSMASS": "Organic Carbon Surface Mass Concentration",
    "SO2SMASS": "SO2 Surface Mass Concentration",
    "SO4SMASS": "SO4 Surface Mass Concentration",
    "SSEXTT25": "Sea Salt Extinction AOT 550 nm PM2.5",
    "SSEXTTAU": "Sea Salt Extinction AOT 550 nm",
    "SSSMASS25": "Sea Salt Surface Mass Concentration PM2.5",
    "SSSMASS": "Sea Salt Surface Mass Concentration",
    "SUEXTTAU": "SO4 Extinction AOT 550 nm",
    "TOTANGSTR": "Total Aerosol Angstrom Exponent (470-870 nm)",
    "TOTEXTTAU": "Total Aerosol Extinction AOT 550 nm",
    "TOTSCATAU": "Total Aerosol Scattering AOT 550 nm",
}

INTERVALS = [(2000, 2005), (2005, 2010), (2010, 2015), (2015, 2020), (2020, 2025)]
SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}
PASTAS = [
    "01_Media_Mensal", "02_Media_Anual", "03_Boxplot_Mensal", "04_Boxplot_Anual",
    "05_Tendencia_Mensal", "06_Tendencia_Anual", "07_Anomalia_Mensal",
    "08_Anomalia_Anual", "09_Mapa_de_Calor", "10_Espacializacao", "11_SenSlope",
    "12_Dessazonalizacao", "13_Mann_Kendall", "14_Teste_de_Pettitt",
    "15_EOF", "16_Estatistica",
]

for p in PASTAS:
    os.makedirs(os.path.join(OUTPUT_BASE, p), exist_ok=True)


# =============================================================================
# 2. SPATIAL MASKING & HELPER FUNCTIONS
# =============================================================================
def sci_notation(x, pos=None):
    if x == 0 or np.isnan(x):
        return "0"
    exp = int(np.floor(np.log10(abs(x))))
    coef = x / (10 ** exp)
    return f"{coef:.1e}" if abs(exp) >= 3 else f"{x:.4f}"


def theil_sen_trend(y):
    x = np.arange(len(y))
    mask = ~np.isnan(y)
    if mask.sum() < 2:
        return np.nan
    return stats.theilslopes(y[mask], x[mask])[0]


def aplica_theil_sen(da, dim):
    return xr.apply_ufunc(
        theil_sen_trend,
        da,
        input_core_dims=[[dim]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )


def cria_paleta_espacial():
    cores = [
        "#092197", "#0164e3", "#01d1fe", "#33e1a9", "#88e132",
        "#eaf414", "#fcd00a", "#fd8b06", "#fd5705", "#ef0f01", "#a40500",
    ]
    return LinearSegmentedColormap.from_list("espacial_11cores", cores, N=256)


def cria_paleta_sen():
    cores = ["#2c7bb6", "#abd9e9", "#ffffff", "#fdae61", "#d7191c"]
    return LinearSegmentedColormap.from_list("sen_slope", cores, N=256)


def cria_paleta_anomalia():
    cores = [
        "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7",
        "#fddbc7", "#f4a582", "#d6604d", "#b2182b",
    ]
    return LinearSegmentedColormap.from_list("anomalia", cores, N=256)


def build_valid_mask(lon_vals, lat_vals, polygon, mode):
    if polygon is None:
        return np.ones((len(lat_vals), len(lon_vals)), dtype=bool)
    lons2d, lats2d = np.meshgrid(lon_vals, lat_vals)
    pontos = np.column_stack([lons2d.ravel(), lats2d.ravel()])
    inside = np.array([polygon.contains(Point(x, y)) for x, y in pontos]).reshape(lons2d.shape)
    return ~inside if mode == "exclude_land" else inside


def interpolar_e_mascarar(da, polygon, mode, fator_interp=3):
    lon_orig = da.lon.values
    lat_orig = da.lat.values
    data_orig = da.values

    lon_fine = np.linspace(lon_orig.min(), lon_orig.max(), len(lon_orig) * fator_interp)
    lat_fine = np.linspace(lat_orig.min(), lat_orig.max(), len(lat_orig) * fator_interp)
    Lon_fine, Lat_fine = np.meshgrid(lon_fine, lat_fine)

    Lon_orig, Lat_orig = np.meshgrid(lon_orig, lat_orig)
    pontos = np.column_stack([Lon_orig.ravel(), Lat_orig.ravel()])
    valores = data_orig.ravel()
    valid = ~np.isnan(valores)
    if valid.sum() < 4:
        return None, None, None

    data_interp = griddata(pontos[valid], valores[valid], (Lon_fine, Lat_fine), method="cubic")
    if np.any(np.isnan(data_interp)):
        data_nearest = griddata(pontos[valid], valores[valid], (Lon_fine, Lat_fine), method="nearest")
        data_interp[np.isnan(data_interp)] = data_nearest[np.isnan(data_interp)]

    valid_fine = build_valid_mask(lon_fine, lat_fine, polygon, mode)
    data_interp[~valid_fine] = np.nan
    return lon_fine, lat_fine, data_interp


def plot_mapa_base(da_plot, titulo_mapa, out_path, cmap, vmin, vmax, gdf_countries, gdf_mask, polygon):
    if da_plot is None or np.isnan(da_plot.values).all():
        return
    lon_fine, lat_fine, data_fine = interpolar_e_mascarar(
        da_plot, polygon, CFG["mask_mode"], CFG["interp_factor"]
    )
    if data_fine is None:
        return

    Lon_fine, Lat_fine = np.meshgrid(lon_fine, lat_fine)
    data_masked = np.ma.masked_invalid(data_fine)

    fig, ax = plt.subplots(figsize=(11, 8), dpi=300)
    ax.set_facecolor("#D3D3D3" if CFG["mask_mode"] == "exclude_land" else "white")
    im = ax.pcolormesh(Lon_fine, Lat_fine, data_masked, cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud")

    if gdf_countries is not None:
        gdf_countries.boundary.plot(ax=ax, color="black", linewidth=0.6, zorder=2)
    if gdf_mask is not None:
        edge_col = "gray" if CFG["mask_mode"] == "exclude_land" else "red"
        gdf_mask.boundary.plot(ax=ax, color=edge_col, linewidth=1.5, zorder=3)

    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(titulo_mapa, fontsize=12, fontweight="bold")
    ax.add_artist(ScaleBar(111000, units="m", location="lower left"))

    cbar = plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.12, fraction=0.05)
    cbar.formatter = FuncFormatter(sci_notation)
    cbar.ax.tick_params(labelsize=8)
    cbar.update_ticks()

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 3. STATISTICAL & SPATIAL ANALYSES (16 STEPS)
# =============================================================================
def analise_series_temporais(da, var_nc):
    ts_global = da.mean(dim=["lat", "lon"], skipna=True).compute()
    df_ts = ts_global.to_dataframe(name="value").reset_index()
    df_ts["year"] = df_ts["time"].dt.year
    df_ts["month"] = df_ts["time"].dt.month

    monthly_groups = df_ts.groupby("month")["value"].apply(list).to_dict()
    monthly_means = np.array([np.nanmean(monthly_groups.get(m, [np.nan])) for m in range(1, 13)])
    monthly_stds = np.array([np.nanstd(monthly_groups.get(m, [np.nan])) for m in range(1, 13)])

    available_years = sorted(df_ts["year"].unique())
    annual_groups = df_ts.groupby("year")["value"].apply(list).to_dict()
    annual_means = np.array([np.nanmean(annual_groups.get(y, [np.nan])) for y in available_years])
    annual_stds = np.array([np.nanstd(annual_groups.get(y, [np.nan])) for y in available_years])
    months_abbr = list(calendar.month_abbr[1:])

    # 1. Monthly Mean & 5. Monthly Trend
    x_m = np.arange(12)
    mask_m = ~np.isnan(monthly_means)
    coef_m = np.polyfit(x_m[mask_m], monthly_means[mask_m], 1) if mask_m.sum() >= 2 else [0, 0]

    for folder, suffix, add_trend in [
        ("01_Media_Mensal", "Medias_Mensais", False),
        ("05_Tendencia_Mensal", "Tendencia_Mensal", True),
    ]:
        plt.figure(figsize=(10, 5))
        plt.errorbar(months_abbr, monthly_means, yerr=monthly_stds, fmt="o-", color="blue", capsize=3)
        if add_trend:
            plt.plot(months_abbr, coef_m[0] * x_m + coef_m[1], "--", color="orange", linewidth=2)
        plt.gca().yaxis.set_major_formatter(FuncFormatter(sci_notation))
        plt.grid(True)
        plt.title(f"{var_nc} - {suffix.replace('_', ' ')}")
        plt.savefig(os.path.join(OUTPUT_BASE, folder, f"{var_nc}_{suffix}.png"), dpi=300)
        plt.close()

    # 2. Annual Mean & 6. Annual Trend
    x_a = np.arange(len(available_years))
    mask_a = ~np.isnan(annual_means)
    coef_a = np.polyfit(x_a[mask_a], annual_means[mask_a], 1) if mask_a.sum() >= 2 else [0, 0]

    for folder, suffix, add_trend in [
        ("02_Media_Anual", "Medias_Anuais", False),
        ("06_Tendencia_Anual", "Tendencia_Anual", True),
    ]:
        plt.figure(figsize=(14, 5))
        plt.errorbar(available_years, annual_means, yerr=annual_stds, fmt="o-", color="blue", capsize=3)
        if add_trend:
            plt.plot(available_years, coef_a[0] * x_a + coef_a[1], "--", color="orange", linewidth=2)
        plt.xticks(available_years, rotation=90)
        plt.gca().yaxis.set_major_formatter(FuncFormatter(sci_notation))
        plt.grid(True)
        plt.title(f"{var_nc} - {suffix.replace('_', ' ')}")
        plt.savefig(os.path.join(OUTPUT_BASE, folder, f"{var_nc}_{suffix}.png"), dpi=300)
        plt.close()

    # 3 & 4. Monthly and Annual Boxplots
    plt.figure(figsize=(12, 6))
    plt.boxplot([monthly_groups.get(m, [np.nan]) for m in range(1, 13)], labels=months_abbr, showfliers=True)
    plt.gca().yaxis.set_major_formatter(FuncFormatter(sci_notation))
    plt.grid(True)
    plt.title(f"{var_nc} - Boxplot Mensal")
    plt.savefig(os.path.join(OUTPUT_BASE, "03_Boxplot_Mensal", f"{var_nc}_Boxplot_Mensal.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(14, 6))
    plt.boxplot([annual_groups.get(y, [np.nan]) for y in available_years], labels=[str(y) for y in available_years])
    plt.xticks(rotation=90)
    plt.gca().yaxis.set_major_formatter(FuncFormatter(sci_notation))
    plt.grid(True)
    plt.title(f"{var_nc} - Boxplot Anual")
    plt.savefig(os.path.join(OUTPUT_BASE, "04_Boxplot_Anual", f"{var_nc}_Boxplot_Anual.png"), dpi=300)
    plt.close()

    # 7 & 8. Monthly and Annual Anomalies
    for folder, suffix, labels, anom, rot in [
        ("07_Anomalia_Mensal", "Anomalia_Mensal", months_abbr, monthly_means - np.nanmean(monthly_means), 0),
        ("08_Anomalia_Anual", "Anomalia_Anual", available_years, annual_means - np.nanmean(annual_means), 90),
    ]:
        plt.figure(figsize=(12, 5))
        plt.bar(labels, anom, color=["blue" if v >= 0 else "red" for v in anom])
        plt.axhline(0, color="black")
        if rot:
            plt.xticks(labels, rotation=rot)
        plt.gca().yaxis.set_major_formatter(FuncFormatter(sci_notation))
        plt.grid(True, axis="y")
        plt.title(f"{var_nc} - {suffix.replace('_', ' ')}")
        plt.savefig(os.path.join(OUTPUT_BASE, folder, f"{var_nc}_{suffix}.png"), dpi=300)
        plt.close()

    # 9. Heatmaps (Mean & Anomaly)
    df_pivot = df_ts.pivot_table(index="year", columns="month", values="value", aggfunc="mean")
    df_pivot = df_pivot.reindex(index=list(range(2000, 2026)), columns=list(range(1, 13)))
    plt.figure(figsize=(12, 8))
    sns.heatmap(df_pivot, cmap="RdYlGn_r", linewidths=0.4, linecolor="gray", xticklabels=months_abbr)
    plt.title(f"{var_nc} - Mapa de Calor (Médias)")
    plt.savefig(os.path.join(OUTPUT_BASE, "09_Mapa_de_Calor", f"{var_nc}_MapaCalor_Medias.png"), dpi=300)
    plt.close()

    df_anom = df_pivot.subtract(df_pivot.mean(axis=0), axis=1)
    vmax_anom = np.nanmax(np.abs(df_anom.values))
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        df_anom,
        cmap=cria_paleta_anomalia(),
        center=0,
        vmin=-vmax_anom,
        vmax=vmax_anom,
        linewidths=0.4,
        linecolor="gray",
        xticklabels=months_abbr,
    )
    plt.title(f"{var_nc} - Mapa de Calor (Anomalias)")
    plt.savefig(os.path.join(OUTPUT_BASE, "09_Mapa_de_Calor", f"{var_nc}_MapaCalor_Anomalias.png"), dpi=300)
    plt.close()

    return ts_global, monthly_groups, annual_groups, available_years, annual_means


def pettitt_test(data):
    n = len(data)
    if n < 4:
        return np.nan, np.nan, np.nan
    U = np.array([sum(np.sign(data[t] - data[i]) for i in range(n)) for t in range(n)])
    K = np.cumsum(U)
    Kmax = np.max(np.abs(K))
    t_change = np.argmax(np.abs(K))
    p_val = min(2.0 * np.exp(-6.0 * Kmax ** 2 / (n ** 3 + n ** 2)), 1.0)
    return t_change, Kmax, p_val


def analise_eof(da, var_nc, gdf_countries, gdf_mask, polygon):
    da_anom = da.groupby("time.month") - da.groupby("time.month").mean("time")
    da_annual = da_anom.resample(time="YS").mean(dim="time", skipna=True)
    nt = da_annual.time.size
    nlat, nlon = da_annual.lat.size, da_annual.lon.size
    if nt < 3:
        return

    data = da_annual.values.reshape(nt, nlat * nlon)
    valid_cols = ~np.all(np.isnan(data), axis=0)
    if valid_cols.sum() < 2:
        return

    data = data[:, valid_cols]
    data = np.nan_to_num(data - np.nanmean(data, axis=0), nan=0.0)
    U, S, Vt = np.linalg.svd(data, full_matrices=False)
    var_exp = (S ** 2) / np.sum(S ** 2) * 100
    n_modes = min(3, len(S))

    plt.figure(figsize=(10, 5))
    plt.bar(range(1, min(11, len(var_exp) + 1)), var_exp[:10], color="steelblue")
    plt.title(f"{var_nc} - Variância Explicada por EOF (%)")
    plt.savefig(os.path.join(OUTPUT_BASE, "15_EOF", f"{var_nc}_EOF_Variancia.png"), dpi=300)
    plt.close()

    cmap_eof = cria_paleta_sen()
    for mode in range(n_modes):
        pattern = np.full(nlat * nlon, np.nan)
        pattern[valid_cols] = Vt[mode, :]
        da_eof = xr.DataArray(
            pattern.reshape(nlat, nlon),
            dims=["lat", "lon"],
            coords={"lat": da_annual.lat.values, "lon": da_annual.lon.values},
        )
        vmax = np.nanmax(np.abs(pattern))
        plot_mapa_base(
            da_eof,
            f"{var_nc} - EOF {mode + 1} ({var_exp[mode]:.1f}%)",
            os.path.join(OUTPUT_BASE, "15_EOF", f"{var_nc}_EOF_{mode + 1}_Espacial.png"),
            cmap_eof,
            -vmax,
            vmax,
            gdf_countries,
            gdf_mask,
            polygon,
        )


def main():
    ds = xr.open_dataset(INPUT_NC, engine="h5netcdf")
    ds = ds.sel(time=slice("2000-01-01", "2025-12-31"))

    gdf_countries = gpd.read_file(CFG["countries_shp"]).to_crs("EPSG:4326") if os.path.exists(CFG["countries_shp"]) else None
    gdf_mask = gpd.read_file(CFG["mask_shp"]).to_crs("EPSG:4326") if os.path.exists(CFG["mask_shp"]) else None
    polygon = gdf_mask.geometry.unary_union if gdf_mask is not None else None

    valid_mask = build_valid_mask(ds.lon.values, ds.lat.values, polygon, CFG["mask_mode"])
    mask_da = xr.DataArray(valid_mask, dims=("lat", "lon"), coords={"lat": ds.lat.values, "lon": ds.lon.values})

    checkpoint_file = os.path.join(OUTPUT_BASE, "checkpoint.txt")
    processed = set(open(checkpoint_file).read().splitlines()) if os.path.exists(checkpoint_file) else set()

    for var_nc, titulo in VARIAVEIS.items():
        if var_nc not in ds.data_vars or var_nc in processed:
            continue

        print(f"Processing {var_nc}...")
        da_var = ds[var_nc].where(mask_da)
        vmin_esp = float(np.nanpercentile(da_var.values, 2))
        vmax_esp = float(np.nanpercentile(da_var.values, 98))

        ts_g, ms_g, yr_g, anos, med_anual = analise_series_temporais(da_var, var_nc)

        # 10. Spatialization (Total, Quinquennial, Seasonal)
        cmap_esp = cria_paleta_espacial()
        plot_mapa_base(
            da_var.mean(dim="time", skipna=True).compute(),
            f"{var_nc} - Média Total (2000-2025)",
            os.path.join(OUTPUT_BASE, "10_Espacializacao", f"{var_nc}_Total.png"),
            cmap_esp, vmin_esp, vmax_esp, gdf_countries, gdf_mask, polygon,
        )
        for season, months in SEASONS.items():
            da_s = da_var.sel(time=da_var.time.dt.month.isin(months)).mean(dim="time", skipna=True).compute()
            plot_mapa_base(
                da_s,
                f"{var_nc} - Sazonal {season}",
                os.path.join(OUTPUT_BASE, "10_Espacializacao", f"{var_nc}_{season}.png"),
                cmap_esp, vmin_esp, vmax_esp, gdf_countries, gdf_mask, polygon,
            )

        # 11. Pixel-wise Theil-Sen Slope
        da_annual = da_var.resample(time="YS").mean(dim="time", skipna=True)
        trend_tot = aplica_theil_sen(da_annual, dim="time").compute()
        vmax_sen = max(float(np.nanpercentile(np.abs(trend_tot.values), 98)), 1e-6)
        plot_mapa_base(
            trend_tot,
            f"{var_nc} - Sen's Slope (2000-2025)",
            os.path.join(OUTPUT_BASE, "11_SenSlope", f"{var_nc}_SenSlope_Total.png"),
            cria_paleta_sen(), -vmax_sen, vmax_sen, gdf_countries, gdf_mask, polygon,
        )

        # 13. Mann-Kendall & 14. Pettitt
        mask_v = ~np.isnan(med_anual)
        mk_res = mk.original_test(med_anual[mask_v]) if mask_v.sum() >= 4 else None
        t_chg, kmax, p_pett = pettitt_test(med_anual[mask_v])
        yr_chg = np.array(anos)[mask_v][int(t_chg)] if not np.isnan(t_chg) else np.nan

        # 15. EOF
        analise_eof(da_var, var_nc, gdf_countries, gdf_mask, polygon)

        # 16. Summary CSV
        summary = pd.DataFrame([{
            "variavel": var_nc,
            "media_global": float(np.nanmean(ts_g.values)),
            "desvio_global": float(np.nanstd(ts_g.values)),
            "mk_trend": mk_res.trend if mk_res else None,
            "mk_p_value": mk_res.p if mk_res else np.nan,
            "mk_tau": mk_res.Tau if mk_res else np.nan,
            "pettitt_year": yr_chg,
            "pettitt_p_value": p_pett,
        }])
        summary.to_csv(os.path.join(OUTPUT_BASE, "16_Estatistica", f"{var_nc}_Resumo.csv"), index=False)

        with open(checkpoint_file, "a") as f:
            f.write(var_nc + "\n")
        del da_var
        gc.collect()


if __name__ == "__main__":
    main()