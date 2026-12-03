import numpy as np
import pandas as pd


def cop_thermopompe(T_ext, T_in, eta, cop_max, T_coupure, cop_resistif=1.0):
    T_ext_C = np.asarray(T_ext, dtype=float)
    T_in_K = T_in + 273.15
    ecart = np.maximum(T_in_K - (T_ext_C + 273.15), 1e-6)
    cop = np.minimum(eta * T_in_K / ecart, cop_max)
    cop = np.where(T_ext_C < T_coupure, cop_resistif, cop)
    return np.where(np.isnan(T_ext_C), np.nan, cop)

def lire_meteo(fichier):
    df = pd.read_excel(fichier)
    for col in ["Month", "Temp (°C)"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def cop_moyen_mensuel(df, **kwargs):
    cop = cop_thermopompe(df["Temp (°C)"].to_numpy(), **kwargs)
    inv = pd.DataFrame({"Month": df["Month"].to_numpy(), "inv": 1.0 / cop}).dropna()
    return 1.0 / inv.groupby("Month")["inv"].mean()

def lire_pvwatts(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()
    header_row = next(i for i, line in enumerate(lines) if "Month" in line or "Hour" in line)
    return pd.read_csv(filepath, skiprows=header_row)
