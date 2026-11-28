"""
Experiment 2 - Arithmetic array operations (+, -, *, /, **, %) using
statistics, math, NumPy and SciPy.
FuelTruth use: turn raw fill entries into mileage, cost and service reminders.
"""
try:
    from . import _path  # noqa: F401
except ImportError:
    import _path  # noqa: F401
import math
import statistics
import numpy as np
from scipy import stats
from common import load_fills

SERVICE_INTERVAL_KM = 3000


def run(user_id="U001", show=True):
    df = load_fills()
    mine = df[df.user_id == user_id].sort_values("date").head(8)
    litres = mine.litres.to_numpy()
    km = mine.km_driven.to_numpy()
    price = mine.price_per_litre.to_numpy()
    odo = mine.odometer.to_numpy()

    total_km = km + 0                     # Addition (cumulative shown below)
    cumulative = np.cumsum(total_km)
    km_between = np.diff(odo)             # Subtraction: odometer differences
    cost = litres * price                 # Multiplication: money spent per fill
    mileage = km / litres                 # Division: km per litre
    age = int(mine.vehicle_age.iloc[0])
    wear = np.power(0.99, np.arange(age + 1))   # Exponentiation: 1% loss per year
    to_service = SERVICE_INTERVAL_KM - (odo % SERVICE_INTERVAL_KM)  # Modulus

    z = stats.zscore(mileage)             # SciPy: how unusual each fill is
    lines = [
        f"Litres         : {np.round(litres, 2)}",
        f"Km driven      : {np.round(km, 1)}",
        f"Addition       : cumulative km = {np.round(cumulative, 1)}",
        f"Subtraction    : km between odometer readings = {km_between}",
        f"Multiplication : cost per fill (Rs) = {np.round(cost, 0)}",
        f"Division       : mileage km/l = {np.round(mileage, 2)}",
        f"Exponentiation : engine efficiency after each year (0.99^n) = {np.round(wear, 3)}",
        f"Modulus        : km left to next {SERVICE_INTERVAL_KM} km service = {to_service}",
        "",
        f"math.fsum total spend      : Rs {math.fsum(cost):,.0f}",
        f"statistics.mean mileage    : {statistics.mean(mileage):.2f} km/l",
        f"SciPy z-scores of mileage  : {np.round(z, 2)}",
        f"Fills with |z| > 1.5 (suspicious): {[int(i) + 1 for i in np.where(np.abs(z) > 1.5)[0]]}",
    ]
    text = "\n".join(lines)
    if show:
        print(text)
    return {"text": text, "figs": []}


if __name__ == "__main__":
    run()
