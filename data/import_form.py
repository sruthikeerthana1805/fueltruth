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
from places import clean_city, geocode, nice_name  # noqa: E402

FORM_CSV = os.path.join(HERE, "form_responses.csv")
PRICE = 107.5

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
    "date of": "date", "bunk name": "bunk", "city": "city", "area": "area", "petrol type": "fuel",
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
    missing = {"model", "year", "km", "litres", "bunk", "area", "city"} - set(cols.values())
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

    bunk_key = {(norm(n), norm(a), c): b for n, a, c, b in zip(bunks.bunk_name, bunks.area, bunks.city, bunks.bunk_id)}
    next_bunk = 1 + max([int(b[1:]) for b in bunks.bunk_id] or [0])
    next_fill = 1 + int(fills.fill_id.max() if len(fills) else 0)
    seen = set(zip(fills.user_id, fills.date.astype(str), fills.km_driven.round(1), fills.litres.round(2)))

    new_rows, new_bunks, skipped = [], [], {"not full tank": 0, "missing numbers": 0,
                                            "already imported": 0}
    details = []   # (who, when, what's wrong) for every skipped response
    unusual = []   # imported, but far outside normal mileage
    for _, f in form.iterrows():
        if "full_tank" in f and str(f["full_tank"]).strip().lower().startswith("no"):
            skipped["not full tank"] += 1
            details.append((f.get("name", "?"), f.get("timestamp", "?"), "not a full-tank-to-full-tank reading")); continue
        try:
            km, litres = float(f["km"]), float(f["litres"])
            year = int(float(f["year"]))
            if np.isnan(km) or np.isnan(litres):
                raise ValueError
        except (ValueError, TypeError):
            skipped["missing numbers"] += 1
            details.append((f.get("name", "?"), f.get("timestamp", "?"), "km, litres or year missing")); continue
        if litres <= 0 or km <= 0:
            skipped["missing numbers"] += 1
            details.append((f.get("name", "?"), f.get("timestamp", "?"), "km or litres is 0")); continue
        if not 5 <= km / litres <= 120:
            # still imported - FuelTruth answers for every input - but worth a quick check with the rider
            unusual.append((f.get("name", "?"), f.get("timestamp", "?"),
                            f"{km:g} km on {litres:g} L = {km / litres:.1f} km per litre"))

        uid = rider_id(f.get("name", ""))
        raw_date = f.get("date", f.get("timestamp"))
        date = pd.to_datetime(raw_date, format="%Y-%m-%d", errors="coerce")   # Google Forms date question
        if pd.isna(date):
            date = pd.to_datetime(str(raw_date).split(" GMT")[0], dayfirst=True, errors="coerce")
        date = (date if pd.notna(date) else pd.Timestamp.today()).date().isoformat()
        if (uid, date, round(km, 1), round(litres, 2)) in seen:
            skipped["already imported"] += 1; continue

        city = clean_city(f["city"])
        area = nice_name(f["area"])
        bname = " ".join(str(f["bunk"]).split())       # keep rider's spelling, tidy spaces
        key = (norm(bname), norm(area), city)
        if key not in bunk_key:
            loc = geocode(bname, area, city)            # OpenStreetMap lookup (needs internet)
            bid = f"B{next_bunk:02d}"; next_bunk += 1
            bunk_key[key] = bid
            new_bunks.append({"bunk_id": bid, "bunk_name": bname, "area": area, "city": city,
                              "lat": round(loc[0], 5) if loc else None,
                              "lon": round(loc[1], 5) if loc else None, "true_quality": "Unknown"})
            print(f"  new bunk: {bname}, {area}, {city}" + ("" if loc else "  (location not found - no map pin)"))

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
    if unusual:
        print("\nImported, but very unusual mileage (maybe ask the rider if the numbers are right):")
        for who, when, what in unusual:
            print(f"  - {who} ({when}): {what}")
    if details:
        print("\nResponses NOT imported (mileage can't be worked out from them):")
        for who, when, why in details:
            print(f"  - {who} ({when}): {why}")
    print(f"Dataset now: {len(fills)} fills ({(~fills.user_id.str.startswith('U')).sum()} real).")
    print("Next: python train_all.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-only", action="store_true", help="remove the simulated sample data")
    main(ap.parse_args().real_only)