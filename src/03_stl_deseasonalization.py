import os
import warnings
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL

warnings.filterwarnings("ignore")
plt.ioff()

INPUT_BASE = "data/input"
OUTPUT_BASE = "data/output/stl_deseasonalization"

ARQUIVOS_NC = {
    "Pantanal": os.path.join(INPUT_BASE, "Pantanal_1995_2025.nc"),
    "Amazonia": os.path.join(INPUT_BASE, "Amazonia_1995_2025.nc"),
    "Oceano_Atlantico": os.path.join(INPUT_BASE, "Oceano_1995_2025.nc"),
}

PERIODOS = {
    "1995_2025": (1995, 2025),
    "2000_2025": (2000, 2025),
}

TITULOS = {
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


def dessazonalizar_stl(serie, periodo_sazonal=12):
    serie = serie.interpolate(method="linear").dropna()
    if len(serie) < 2 * periodo_sazonal:
        return None, None, None, None
    res = STL(serie, period=periodo_sazonal, robust=True).fit()
    return res.trend, res.seasonal, res.resid, serie - res.seasonal


def processar_area_periodo(area, ds, periodo_nome, ano_ini, ano_fim):
    pasta_saida = os.path.join(OUTPUT_BASE, area, periodo_nome)
    os.makedirs(pasta_saida, exist_ok=True)
    ds_per = ds.sel(time=(ds.time.dt.year >= ano_ini) & (ds.time.dt.year <= ano_fim))

    for var, titulo in TITULOS.items():
        if var not in ds_per.data_vars:
            continue

        ts = ds_per[var].mean(dim=["lat", "lon"], skipna=True).compute()
        df = ts.to_dataframe(name="original").reset_index().set_index("time")
        trend, seasonal, resid, dessaz = dessazonalizar_stl(df["original"])
        if trend is None:
            continue

        df_out = pd.DataFrame({
            "original": df["original"],
            "trend": trend,
            "seasonal": seasonal,
            "residual": resid,
            "deseasonalized": dessaz,
        }).dropna()

        fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
        for ax, col, label, color in zip(
            axes,
            ["original", "trend", "seasonal", "residual"],
            [f"{var} - {titulo}\nSérie Original", "Tendência", "Sazonalidade", "Resíduo"],
            ["black", "red", "green", "gray"],
        ):
            ax.plot(df_out.index, df_out[col], color=color, linewidth=0.9)
            ax.set_title(label, fontsize=11)
            ax.grid(True, alpha=0.3)
        axes[-1].set_xlabel("Data")
        plt.tight_layout()
        plt.savefig(os.path.join(pasta_saida, f"{var}_decomposicao.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(df_out.index, df_out["original"], color="black", linewidth=0.8, label="Original")
        ax.plot(df_out.index, df_out["deseasonalized"], color="steelblue", linewidth=0.8, label="Dessazonalizada")
        ax.set_title(f"{var} - {titulo}\nOriginal vs Dessazonalizada", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(pasta_saida, f"{var}_comparacao.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

        df_out.to_csv(os.path.join(pasta_saida, f"{var}_componentes.csv"), float_format="%.8f")


def main():
    for area, nc_path in ARQUIVOS_NC.items():
        if not os.path.exists(nc_path):
            continue
        with xr.open_dataset(nc_path, engine="h5netcdf") as ds:
            for periodo_nome, (ini, fim) in PERIODOS.items():
                processar_area_periodo(area, ds, periodo_nome, ini, fim)


if __name__ == "__main__":
    main()