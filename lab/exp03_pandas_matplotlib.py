"""
Experiment 3 - (a) Pandas for data analysis & manipulation
               (b) Matplotlib for visualisation
FuelTruth use: explore the fill-log dataset.
"""
try:
    from . import _path  # noqa: F401
except ImportError:
    import _path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_fills, save_fig


def run(user_id="U001", show=True):
    df = load_fills()

    # ---------- (a) Pandas ----------
    lines = ["Shape: " + str(df.shape),
             "\nFirst rows:\n" + df[["date", "model", "bunk_id", "fuel_type", "litres", "km_driven", "mileage"]].head().round({"mileage": 2}).to_string(),
             "\nMissing values per column: " + str(int(df.isna().sum().sum())),
             "\nAverage mileage by vehicle type & fuel (pivot table):\n" +
             df.pivot_table(values="mileage", index="vehicle_type", columns="fuel_type", aggfunc="mean").round(1).to_string(),
             "\nOlder (pre-2023) vs E20-ready vehicles on E20:\n" +
             df[df.fuel_type == "E20"].groupby("e20_ready")["mileage"].agg(["count", "mean"]).round(1).to_string(),
             "\nTop 5 bunks by number of fills:\n" + df.bunk_id.value_counts().head().to_string()]
    text = "\n".join(lines)

    # ---------- (b) Matplotlib ----------
    figs = []
    mine = df[df.user_id == user_id].sort_values("date")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(mine.date, mine.mileage, marker="o")
    ax.set_title(f"Mileage over time - {mine.model.iloc[0]} ({user_id})")
    ax.set_ylabel("km/l"); ax.grid(alpha=.3)
    figs.append(fig); save_fig(fig, "exp03_mileage_trend.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    two = df[df.vehicle_type != "Car"]
    two.groupby("fuel_type")["mileage"].mean().plot.bar(ax=ax, color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_title("Two-wheelers: average mileage by fuel type"); ax.set_ylabel("km/l")
    figs.append(fig); save_fig(fig, "exp03_fuel_type.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(df.cost_per_km, bins=30, color="#8172B3")
    ax.set_title("Distribution of running cost"); ax.set_xlabel("Rs per km")
    figs.append(fig); save_fig(fig, "exp03_cost_hist.png")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    act = df[df.model == "Honda Activa 6G"]
    ax.scatter(act.vehicle_age, act.mileage, alpha=.5)
    ax.set_title("Honda Activa: vehicle age vs mileage"); ax.set_xlabel("age (years)"); ax.set_ylabel("km/l")
    figs.append(fig); save_fig(fig, "exp03_age_scatter.png")

    if show:
        print(text)
        print("\nCharts saved in outputs/")
    return {"text": text, "figs": figs}


if __name__ == "__main__":
    run()
