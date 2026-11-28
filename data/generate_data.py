"""
FuelTruth - sample data generator
---------------------------------
Creates a realistic SIMULATED dataset of fuel-fill logs so the project can be
built and demoed before real users start logging.

Replace / extend data/fill_logs.csv with REAL logs from friends & family
(the app's "Log a Fill" page appends to the same file).

How the simulation works (the "hidden truth" the ML has to discover):
  mileage = base_kmpl(vehicle)
            x age_factor         (older engine -> lower)
            x fuel_factor        (E20 costs ~4% on E20-ready, ~9% on older vehicles)
            x riding_factor      (city traffic lowers mileage)
            x load_factor        (pillion / loaded car)
            x service_factor     (overdue service hurts)
            x tyre_factor        (low tyre pressure hurts)
            x bunk_factor        (a few bunks give bad / short fuel: -15 to -22%)
            x random noise

Run:  python data/generate_data.py
"""
import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
HERE = os.path.dirname(os.path.abspath(__file__))

# (type, model, engine_cc, base_kmpl with pure petrol, ideal conditions)
VEHICLES = [
    ("Bike", "Hero Splendor Plus", 97, 68),
    ("Bike", "Honda Shine 125", 124, 62),
    ("Bike", "TVS Apache RTR 160", 160, 45),
    ("Bike", "Bajaj Pulsar 150", 150, 48),
    ("Bike", "Royal Enfield Classic 350", 349, 35),
    ("Scooter", "Honda Activa 6G", 110, 50),
    ("Scooter", "TVS Jupiter", 110, 48),
    ("Scooter", "Suzuki Access 125", 124, 47),
    ("Car", "Maruti Alto 800", 796, 22),
    ("Car", "Maruti Swift", 1197, 20),
    ("Car", "Hyundai i20", 1197, 18),
    ("Car", "Tata Nexon", 1199, 16),
]

AREAS = {  # Hyderabad areas with approx. coordinates
    "Kukatpally": (17.4948, 78.3996), "Ameerpet": (17.4375, 78.4482),
    "Madhapur": (17.4483, 78.3915), "Secunderabad": (17.4399, 78.4983),
    "LB Nagar": (17.3457, 78.5522), "Dilsukhnagar": (17.3688, 78.5247),
    "Miyapur": (17.4968, 78.3614), "Bachupally": (17.5449, 78.3640),
    "Uppal": (17.4058, 78.5591), "Mehdipatnam": (17.3959, 78.4312),
}

N_BUNKS = 30
BAD_BUNKS = 4          # bunks giving bad/short fuel (hidden truth)
N_USERS = 70
FILLS_PER_USER = (15, 30)
PRICE = 107.5          # Rs / litre (approx.)


def make_bunks():
    rows = []
    areas = list(AREAS)
    bad_ids = set(RNG.choice(N_BUNKS, BAD_BUNKS, replace=False))
    for i in range(N_BUNKS):
        area = areas[i % len(areas)]
        lat, lon = AREAS[area]
        rows.append({
            "bunk_id": f"B{i+1:02d}",
            "bunk_name": f"{area} Fuel Station {i // len(areas) + 1}",
            "area": area,
            "lat": round(lat + RNG.normal(0, 0.008), 5),
            "lon": round(lon + RNG.normal(0, 0.008), 5),
            # hidden truth - ONLY used to check if K-Means found the right bunks
            "true_quality": "Bad" if i in bad_ids else "Good",
        })
    return pd.DataFrame(rows)


def make_fills(bunks):
    rows, fill_id = [], 1
    bad = dict(zip(bunks.bunk_id, bunks.true_quality == "Bad"))
    for u in range(1, N_USERS + 1):
        vtype, model, cc, base = VEHICLES[RNG.integers(len(VEHICLES))]
        year = int(RNG.integers(2014, 2026))
        home = RNG.choice(list(AREAS))
        # each user mostly uses 2-3 bunks near home, sometimes others
        near = bunks[bunks.area == home].bunk_id.tolist()
        favourites = near + list(RNG.choice(bunks.bunk_id, 2, replace=False))
        style_pref = RNG.choice(["City", "Mixed", "Highway"], p=[0.55, 0.3, 0.15])
        careful = RNG.random() < 0.6          # services vehicle on time?
        tank = 45 if vtype == "Car" else (5.5 if vtype == "Scooter" else 11)
        date = pd.Timestamp("2025-09-01") + pd.Timedelta(days=int(RNG.integers(0, 30)))
        odo = int(RNG.integers(3000, 60000))
        months_service = int(RNG.integers(0, 6))

        for _ in range(int(RNG.integers(*FILLS_PER_USER))):
            gap = int(RNG.integers(4, 15)) if vtype != "Car" else int(RNG.integers(7, 25))
            date += pd.Timedelta(days=gap)
            months_service += gap / 30
            if months_service > (6 if careful else 12) and RNG.random() < 0.5:
                months_service = 0           # got serviced
            bunk = RNG.choice(favourites) if RNG.random() < 0.8 else RNG.choice(bunks.bunk_id)
            fuel = "E20" if date >= pd.Timestamp("2026-04-01") else RNG.choice(["E10", "E20"], p=[0.4, 0.6])
            if RNG.random() < 0.08:
                fuel = "Premium"
            style = style_pref if RNG.random() < 0.7 else RNG.choice(["City", "Mixed", "Highway"])
            load = RNG.choice(["Solo", "Loaded"], p=[0.7, 0.3])
            tyre_ok = "Yes" if RNG.random() < (0.85 if careful else 0.6) else "No"
            age = max(date.year - year, 0)
            e20_ready = year >= 2023

            # ---- hidden physics ----
            age_f = 0.99 ** age
            fuel_f = {"E10": 0.985, "Premium": 1.0,
                      "E20": 0.96 if e20_ready else 0.91}[fuel]
            style_f = {"City": 0.90, "Mixed": 0.97, "Highway": 1.05}[style]
            load_f = 0.93 if load == "Loaded" else 1.0
            serv_f = 1 - 0.012 * max(0, months_service - 6)
            tyre_f = 1.0 if tyre_ok == "Yes" else 0.95
            bunk_f = RNG.uniform(0.78, 0.85) if bad[bunk] else 1.0
            noise = RNG.normal(1, 0.035)
            kmpl = base * age_f * fuel_f * style_f * load_f * serv_f * tyre_f * bunk_f * noise

            litres = round(float(np.clip(RNG.normal(0.75, 0.15), 0.3, 1.0) * tank), 2)
            km = round(litres * kmpl, 1)
            odo += int(km)

            # ground-truth cause (in real use this comes from user feedback,
            # e.g. "mileage came back after servicing" -> Vehicle Service)
            # (E20, traffic and load are NOT causes - they are already part of
            #  the expected mileage, so they never count as a problem)
            if bad[bunk] and fuel != "Premium":
                cause = "Bad Fuel"
            elif months_service > 9 or tyre_ok == "No":
                cause = "Vehicle Service"
            else:
                cause = "Normal"

            rows.append({
                "fill_id": fill_id, "user_id": f"U{u:03d}", "vehicle_type": vtype,
                "model": model, "engine_cc": cc, "vehicle_year": year,
                "date": date.date().isoformat(), "bunk_id": bunk, "fuel_type": fuel,
                "litres": litres, "km_driven": km, "price_per_litre": PRICE,
                "odometer": odo, "riding_style": style, "load": load,
                "months_since_service": round(months_service, 1), "tyre_ok": tyre_ok,
                "cause": cause,
            })
            fill_id += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    bunks = make_bunks()
    fills = make_fills(bunks)
    bunks.to_csv(os.path.join(HERE, "bunks.csv"), index=False)
    fills.to_csv(os.path.join(HERE, "fill_logs.csv"), index=False)
    print(f"Saved {len(bunks)} bunks and {len(fills)} fill logs from {fills.user_id.nunique()} users.")
    print(fills.cause.value_counts())
