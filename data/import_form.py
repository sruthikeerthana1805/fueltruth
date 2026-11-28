"""
Import Google Form responses into FuelTruth
-------------------------------------------
1. Google Form -> Responses tab -> green Sheets icon -> File -> Download -> CSV
2. Save it as  data/form_responses.csv
3. Run:        python data/import_form.py
               python data/import_form.py --real-only   (drop the sample data, keep only real)
4. Retrain:    python train_all.py

Safe to run again after more responses come in: rows already imported are skipped.
"""
import argparse
import hashlib
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import BUNKS_CSV, FILLS_CSV  # noqa: E402

FORM_CSV = os.path.join(HERE, "form_responses.csv")
PRICE = 107.5

AREAS = {
    "Kukatpally": (17.4948, 78.3996), "Ameerpet": (17.4375, 78.4482),
    "Madhapur": (17.4483, 78.3915), "Secunderabad": (17.4399, 78.4983),
    "LB Nagar": (17.3457, 78.5522), "Dilsukhnagar": (17.3688, 78.5247),
    "Miyapur": (17.4968, 78.3614), "Bachupally": (17.5449, 78.3640),
    "Uppal": (17.4058, 78.5591), "Mehdipatnam": (17.3959, 78.4312),
}
HYD_CENTRE = (17.3850, 78.4867)

KNOWN_VEHICLES = {  # model: (type, engine cc)
    "Hero Splendor Plus": ("Bike", 97), "Honda Shine 125": ("Bike", 124),
    "TVS Apache RTR 160": ("Bike", 160), "Bajaj Pulsar 150": ("Bike", 150),
    "Royal Enfield Classic 350": ("Bike", 349), "Honda Activa 6G": ("Scooter", 110),
    "TVS Jupiter": ("Scooter", 110), "Suzuki Access 125": ("Scooter", 124),
    "Maruti Alto 800": ("Car", 796), "Maruti Swift": ("Car", 1197),
    "Hyundai i20": ("Car", 1197), "Tata Nexon": ("Car", 1199),
}
SERVICE = {"less than 3": 1.5, "3 to 6": 4.5, "6 to 12": 9.0, "more than a year": 14.0}
RIDING = {"mix": "Mixed", "highway": "Highway", "city": "City"}   # "mix" first: "Mix of city..."

# keyword that must appear in the form question title -> our field name
QUESTIONS = {
    "timestamp": "timestamp", "your name": "name", "vehicle model": "model",
    "other vehicle": "other_vehicle", "vehicle type": "vehicle_type", "year": "year",
    "date of": "date", "bunk name": "bunk", "area": "area", "petrol type": "fuel",
    "km on": "km", "litres": "litres", "where did you": "riding", "pillion": "pillion",
    "last service": "service", "tyre": "tyre", "full tank": "full_tank",
}


def map_columns(df):
    cols = {}
    for c in df.columns:
        low = c.lower()
        for key, field in QUESTIONS.items():
            if key in low and field not in cols.values():
                cols[c] = field
                break
    missing = {"model", "year", "km", "litres", "bunk", "area"} - set(cols.values())
    if missing:
        sys.exit(f"Could not find these questions in the CSV: {missing}\n"
                 f"Columns found: {list(df.columns)}")
    return df.rename(columns=cols)


def rider_id(name):
    """Anonymous but stable id: the same name always gives the same R-code."""
    name = str(name).strip().lower() or "anonymous"
    return "R" + hashlib.md5(name.encode()).hexdigest()[:5].upper()


def norm(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def vehicle_info(row):
    model = str(row.get("model", "")).strip()
    if model in KNOWN_VEHICLES:
        return model, *KNOWN_VEHICLES[model]
    other = str(row.get("other_vehicle", "") or model).strip()
    cc = re.search(r"(\d{2,4})\s*cc", other.lower()) or re.search(r"(\d{2,4})", other)
    cc = int(cc.group(1)) if cc else None
    vtype = str(row.get("vehicle_type", "")).strip().title() or None
    if vtype not in ("Bike", "Scooter", "Car"):
        vtype = "Car" if cc and cc > 600 else "Bike"
    if cc is None:
        cc = {"Bike": 125, "Scooter": 110, "Car": 1200}[vtype]
    name = re.sub(r"\s*\d{2,4}\s*cc", "", other, flags=re.I).strip() or f"Other {vtype}"
    return name, vtype, cc


def pick(text, table, default):
    t = str(text).lower()
    for key, val in table.items():
        if key in t:
            return val
    return default


def main(real_only=False):
    if not os.path.exists(FORM_CSV):
        sys.exit(f"Put the downloaded form CSV at {FORM_CSV}")
    form = map_columns(pd.read_csv(FORM_CSV))
    fills = pd.read_csv(FILLS_CSV)
    bunks = pd.read_csv(BUNKS_CSV)
    if real_only:
        fills = fills[~fills.user_id.str.startswith("U")]
        bunks = bunks[bunks.bunk_id.isin(fills.bunk_id)]

    bunk_key = {(norm(n), a): b for n, a, b in zip(bunks.bunk_name, bunks.area, bunks.bunk_id)}
    next_bunk = 1 + max([int(b[1:]) for b in bunks.bunk_id] or [0])
    next_fill = 1 + int(fills.fill_id.max() if len(fills) else 0)
    seen = set(zip(fills.user_id, fills.date.astype(str), fills.km_driven.round(1), fills.litres.round(2)))
    rng = np.random.default_rng(0)

    new_rows, new_bunks, skipped = [], [], {"not full tank": 0, "missing numbers": 0,
                                            "impossible mileage": 0, "already imported": 0}
    for _, f in form.iterrows():
        if "full_tank" in f and str(f["full_tank"]).strip().lower().startswith("no"):
            skipped["not full tank"] += 1; continue
        try:
            km, litres = float(f["km"]), float(f["litres"])
            year = int(float(f["year"]))
            if np.isnan(km) or np.isnan(litres):
                raise ValueError
        except (ValueError, TypeError):
            skipped["missing numbers"] += 1; continue
        if litres <= 0 or not 3 <= km / litres <= 120:
            skipped["impossible mileage"] += 1; continue

        uid = rider_id(f.get("name", ""))
        date = pd.to_datetime(f.get("date", f.get("timestamp")), dayfirst=True, errors="coerce")
        date = (date if pd.notna(date) else pd.Timestamp.today()).date().isoformat()
        if (uid, date, round(km, 1), round(litres, 2)) in seen:
            skipped["already imported"] += 1; continue

        area = str(f["area"]).strip()
        area = area if area in AREAS else "Other"
        bname = " ".join(str(f["bunk"]).split())       # keep rider's spelling, tidy spaces
        key = (norm(bname), area)
        if key not in bunk_key:
            lat, lon = AREAS.get(area, HYD_CENTRE)
            bid = f"B{next_bunk:02d}"; next_bunk += 1
            bunk_key[key] = bid
            new_bunks.append({"bunk_id": bid, "bunk_name": bname, "area": area,
                              "lat": round(lat + rng.normal(0, 0.006), 5),
                              "lon": round(lon + rng.normal(0, 0.006), 5), "true_quality": "Unknown"})

        model, vtype, cc = vehicle_info(f)
        new_rows.append({
            "fill_id": next_fill, "user_id": uid, "vehicle_type": vtype, "model": model,
            "engine_cc": cc, "vehicle_year": year, "date": date, "bunk_id": bunk_key[key],
            "fuel_type": "Premium" if "premium" in str(f.get("fuel", "")).lower() else "E20",
            "litres": round(litres, 2), "km_driven": round(km, 1), "price_per_litre": PRICE,
            "odometer": 0, "riding_style": pick(f.get("riding", ""), RIDING, "Mixed"),
            "load": "Loaded" if str(f.get("pillion", "")).lower().startswith("y") else "Solo",
            "months_since_service": pick(f.get("service", ""), SERVICE, 4.5),
            "tyre_ok": "No" if str(f.get("tyre", "")).lower().startswith("n") else "Yes",
            "cause": "Unknown",   # real fills have no confirmed cause yet
        })
        next_fill += 1

    fills = pd.concat([fills, pd.DataFrame(new_rows)], ignore_index=True)
    bunks = pd.concat([bunks, pd.DataFrame(new_bunks)], ignore_index=True)
    fills.to_csv(FILLS_CSV, index=False)
    bunks.to_csv(BUNKS_CSV, index=False)

    print(f"Imported {len(new_rows)} fills from {len({r['user_id'] for r in new_rows})} riders, "
          f"{len(new_bunks)} new bunks.")
    for reason, n in skipped.items():
        if n:
            print(f"  skipped {n}: {reason}")
    print(f"Dataset now: {len(fills)} fills ({(~fills.user_id.str.startswith('U')).sum()} real).")
    print("Next: python train_all.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-only", action="store_true", help="remove the simulated sample data")
    main(ap.parse_args().real_only)
