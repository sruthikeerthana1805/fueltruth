"""Shared helpers: paths, data loading and feature engineering for FuelTruth."""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
MODEL_DIR = os.path.join(BASE, "models")
OUT_DIR = os.path.join(BASE, "outputs")
FILLS_CSV = os.path.join(DATA_DIR, "fill_logs.csv")
BUNKS_CSV = os.path.join(DATA_DIR, "bunks.csv")
for d in (MODEL_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

# Features used to predict the EXPECTED mileage of a vehicle (what it *should* give)
EXP_NUM = ["engine_cc", "vehicle_age"]
EXP_CAT = ["vehicle_type", "model", "fuel_type", "e20_ready", "fuel_ready", "riding_style", "load"]

# Features used to diagnose a single fill (why mileage dropped)
DIAG_FEATURES = ["drop_pct", "bunk_avg_drop", "months_since_service",
                 "tyre_low", "loaded", "city_riding", "e20_ready_num"]

CAUSES = ["Normal", "Vehicle Service", "Bad Fuel"]


def load_fills():
    df = pd.read_csv(FILLS_CSV, parse_dates=["date"])
    return prepare(df)


def load_bunks():
    return pd.read_csv(BUNKS_CSV)


def prepare(df):
    """Add derived columns every module needs."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["vehicle_age"] = (df["date"].dt.year - df["vehicle_year"]).clip(lower=0)
    df["e20_ready"] = np.where(df["vehicle_year"] >= 2023, "Yes", "No")
    # interaction: E20 hurts older (non E20-ready) engines more
    df["fuel_ready"] = df["fuel_type"] + "_" + df["e20_ready"]
    df["mileage"] = df["km_driven"] / df["litres"]
    df["cost_per_km"] = df["price_per_litre"] / df["mileage"]
    df["tyre_low"] = (df["tyre_ok"] == "No").astype(int)
    df["loaded"] = (df["load"] == "Loaded").astype(int)
    df["city_riding"] = (df["riding_style"] == "City").astype(int)
    df["e20_ready_num"] = (df["e20_ready"] == "Yes").astype(int)
    if "cause" in df:
        df["abnormal"] = df["cause"].isin(["Bad Fuel", "Vehicle Service"]).astype(int)
    return df


def get_expected_model():
    """Load the multiple-linear-regression expected-mileage model (train if missing)."""
    import joblib
    path = os.path.join(MODEL_DIR, "expected_mlr.joblib")
    if not os.path.exists(path):
        from lab import exp05_regression
        exp05_regression.run(show=False)
    return joblib.load(path)


def add_diagnostics(df, model=None):
    """expected mileage, % drop and the bunk's average drop (leave-one-out)."""
    df = df.copy()
    model = model or get_expected_model()
    df["expected_mileage"] = model.predict(df[EXP_NUM + EXP_CAT])
    df["drop_pct"] = (1 - df["mileage"] / df["expected_mileage"]) * 100
    g = df.groupby("bunk_id")["drop_pct"]
    s, n = g.transform("sum"), g.transform("count")
    # average drop of OTHER fills at the same bunk (so a fill doesn't judge itself)
    df["bunk_avg_drop"] = np.where(n > 1, (s - df["drop_pct"]) / (n - 1).clip(lower=1), 0.0)
    return df


def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, name), dpi=110, bbox_inches="tight")
