"""
Experiment 1 - Central Tendency (Mean, Median, Mode) and Dispersion (Variance, Std Dev)
FuelTruth use: summarise a vehicle's mileage and compare petrol bunks.
"""
try:
    from . import _path  # noqa: F401
except ImportError:
    import _path  # noqa: F401
import statistics
import numpy as np
from common import load_fills


def describe(values):
    values = list(values)
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "mode": statistics.mode([round(v) for v in values]),   # mode of rounded km/l
        "variance": statistics.variance(values),
        "std_dev": statistics.stdev(values),
    }


def run(user_id="U001", show=True):
    df = load_fills()
    mine = df[df.user_id == user_id]
    vehicle = f"{mine.model.iloc[0]} ({mine.vehicle_year.iloc[0]})"
    s = describe(mine.mileage)

    lines = [f"Vehicle of {user_id}: {vehicle}, {len(mine)} fills",
             f"  Mean mileage    : {s['mean']:.2f} km/l",
             f"  Median mileage  : {s['median']:.2f} km/l",
             f"  Mode (rounded)  : {s['mode']} km/l",
             f"  Variance        : {s['variance']:.2f}",
             f"  Std deviation   : {s['std_dev']:.2f} km/l",
             f"  NumPy check     : mean={np.mean(mine.mileage):.2f}, std={np.std(mine.mileage, ddof=1):.2f}",
             "",
             "Interpretation: a HIGH std deviation means mileage is jumping around between",
             "fills - a sign that some fills (or some bunks) are not normal.",
             "",
             "Mileage consistency per bunk used by this vehicle:"]
    for bunk, g in mine.groupby("bunk_id"):
        if len(g) >= 2:
            d = describe(g.mileage)
            lines.append(f"  {bunk}: mean {d['mean']:.1f}  median {d['median']:.1f}  std {d['std_dev']:.2f}  ({len(g)} fills)")
    text = "\n".join(lines)
    if show:
        print(text)
    return {"text": text, "figs": [], "stats": s}


if __name__ == "__main__":
    run()
