"""
FuelTruth - website for everyday riders (any city in India)
Run:  streamlit run app.py

(The 10 lab programs are NOT part of the website. Run them from the terminal:
   python train_all.py            or e.g.   python lab/exp06_decision_tree.py )
"""
import importlib
import os

import joblib
import pandas as pd
import streamlit as st
try:                                   # browser location ("Use my location" button)
    from streamlit_js_eval import get_geolocation
except ImportError:
    get_geolocation = None
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from common import (BUNKS_CSV, DIAG_FEATURES, EXP_CAT, EXP_NUM, FILLS_CSV, MODEL_DIR,
                    add_diagnostics, load_bunks, load_fills, prepare)
from lab.exp07_knn import vehicle_table
from lab.exp09_kmeans import MIN_FILLS, bunk_table, cluster_bunks
from places import CITIES, distance_km, geocode, nice_name

st.set_page_config(page_title="FuelTruth", page_icon="⛽", layout="centered",
                   initial_sidebar_state="collapsed")

SERVICE = {"Less than 3 months ago": 1.5, "3 to 6 months ago": 4.5,
           "6 to 12 months ago": 9.0, "More than a year ago": 14.0}
RIDING = {"Mostly city traffic": "City", "Mix of city and open roads": "Mixed", "Mostly highway": "Highway"}
RIDING_TEXT = {v: k.lower() for k, v in RIDING.items()}
FUEL = {"Normal petrol (E20)": "E20", "Premium / power petrol": "Premium"}
RATING_TEXT = {"Good": "🟢 Good", "Average": "🟢 Good", "Suspicious": "🔴 Many low-mileage reports"}
NEW_BUNK = "➕ My petrol bunk isn't in the list"
OTHER_CITY = "Other city / town"


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Getting things ready (first run only)...")
def get_models():
    needed = {"expected_mlr.joblib": "exp05_regression", "cause_tree.joblib": "exp06_decision_tree",
              "abnormal_logreg.joblib": "exp08_logistic"}
    for f, mod in needed.items():
        if not os.path.exists(os.path.join(MODEL_DIR, f)):
            importlib.import_module(f"lab.{mod}").run(show=False)
    return {k.split(".")[0]: joblib.load(os.path.join(MODEL_DIR, k)) for k in needed}


@st.cache_data
def get_data():
    raw = load_fills()
    fills = add_diagnostics(raw, get_models()["expected_mlr"])
    bunks = load_bunks()
    rated, _ = cluster_bunks(bunk_table(raw))
    return fills, bunks, rated, vehicle_table(raw)


models = get_models()
fills, all_bunks, rated, vehicles = get_data()
catalog = (fills.groupby("model").agg(vehicle_type=("vehicle_type", "first"), engine_cc=("engine_cc", "first"))
           .reset_index().sort_values(["vehicle_type", "model"]))


def similar_riders_mileage(vtype, cc, age, k=5):
    """KNN: average mileage of the k riders whose vehicles are most like yours."""
    same = vehicles[vehicles.vehicle_type == vtype]
    scaler = StandardScaler().fit(same[["engine_cc", "vehicle_age"]])
    nn = NearestNeighbors(n_neighbors=min(k, len(same))).fit(scaler.transform(same[["engine_cc", "vehicle_age"]]))
    idx = nn.kneighbors(scaler.transform(pd.DataFrame([[cc, age]], columns=["engine_cc", "vehicle_age"])),
                        return_distance=False)[0]
    return same.iloc[idx].avg_mileage.mean()


def e20_effect(row):
    """How much E20 alone lowers mileage for this vehicle vs premium petrol (from the model)."""
    m, X = models["expected_mlr"], row[EXP_NUM + EXP_CAT]
    e20 = m.predict(X.assign(fuel_type="E20", fuel_ready="E20_" + X.e20_ready))[0]
    prem = m.predict(X.assign(fuel_type="Premium", fuel_ready="Premium_" + X.e20_ready))[0]
    return (1 - e20 / prem) * 100


def location_button(key):
    """'Use my location' button. Stores (lat, lon) in session_state['user_loc']."""
    if get_geolocation is None:
        return
    if st.button("📍 Use my current location", key=f"locbtn_{key}"):
        st.session_state["want_loc"] = key
    if st.session_state.get("want_loc") == key:
        loc = get_geolocation(component_key=f"geo_{key}")
        if loc and "coords" in loc:
            st.session_state["user_loc"] = (loc["coords"]["latitude"], loc["coords"]["longitude"])
            st.session_state.pop("want_loc", None)
            st.rerun()
        elif loc and "error" in loc:
            st.session_state.pop("want_loc", None)
            st.info("Location was blocked, so we'll use the area you picked instead.")
        else:
            st.caption("Waiting for your browser - click **Allow** if it asks to use your location.")


def show_recommendations(origin, origin_label, exclude=None, litres=None, mine=None, expected=None):
    """Best-rated bunks near `origin` (lat, lon), plus red bunks nearby to avoid."""
    pins = rated.dropna(subset=["lat", "lon"]).copy()
    if exclude is not None:
        pins = pins[pins.bunk_id != exclude]
    pins["km_away"] = [distance_km(origin[0], origin[1], la, lo) for la, lo in zip(pins.lat, pins.lon)]
    for radius in (5, 10, 25):                       # widen the search until something is found
        near = pins[pins.km_away <= radius]
        good = near[near.rating != "Suspicious"]
        if len(good):
            break
    st.markdown(f"#### ⛽ Best petrol bunks near {origin_label}")
    if not len(good):
        st.info("No rated bunks near you yet. Share your results - once a bunk has "
                f"{MIN_FILLS} reports it gets a rating here.")
        return
    good = good.assign(normal=good.avg_drop <= 3)
    best = good.sort_values(["normal", "km_away"], ascending=[False, True]).head(3)  # normal bunks first, closest first
    for b in best.itertuples():
        how = ("riders get **normal mileage** here" if b.avg_drop <= 3
               else f"riders get about {b.avg_drop:.0f}% less than normal")
        link = f"https://www.google.com/maps/dir/?api=1&destination={b.lat},{b.lon}"
        st.markdown(f"🟢 **{b.bunk_name}**, {b.area} · {b.km_away:.1f} km away · {how} "
                    f"({b.fills} reports) · [Directions]({link})")
    if litres and mine and expected and mine < expected:
        extra_km = (expected - mine) * litres
        st.caption(f"With the same {litres:g} litres you could expect about {extra_km:.0f} km more "
                   "if the petrol and your vehicle are both fine.")
    avoid = near[near.rating == "Suspicious"].sort_values("km_away").head(3)
    if len(avoid):
        st.markdown("🔴 **Maybe avoid:** " + "; ".join(
            f"{b.bunk_name} ({b.km_away:.1f} km, riders got ~{b.avg_drop:.0f}% less)" for b in avoid.itertuples()))


def origin_for(bunk_id, city, new_bunk=None):
    """Where to search from: the rider's location, else the bunk they used, else their city."""
    if st.session_state.get("user_loc"):
        return st.session_state["user_loc"], "your location"
    if bunk_id in set(all_bunks.bunk_id):
        b = all_bunks.set_index("bunk_id").loc[bunk_id]
        if pd.notna(b.lat):
            return (b.lat, b.lon), f"{b.area}"
    if new_bunk:
        loc = geocode(new_bunk[0], new_bunk[1], city)
        if loc:
            return loc, new_bunk[1]
    if city in CITIES:
        return CITIES[city], city
    return None, None


# ---------------------------------------------------------------- header
st.title("⛽ FuelTruth")
st.markdown("##### Getting less mileage since E20 petrol? Find out if it's **normal**, your **vehicle**, or the **petrol bunk**.")
tab_check, tab_bunks, tab_how = st.tabs(["Check my mileage", "Petrol bunks", "How it works"])

# ================================================================ CHECK
with tab_check:
    with st.expander("📏 How do I measure my mileage? (2 minutes)"):
        st.markdown("1. Fill the tank **full**. Note the **odometer** reading (or set the trip meter to 0).\n"
                    "2. Ride normally for a few days.\n"
                    "3. Fill the tank **full** again. Km driven = new odometer − old odometer. "
                    "Litres = what the bunk just filled.\n"
                    "4. Enter those numbers below.")

    st.markdown("**Your vehicle**")
    a, b = st.columns([2, 1])
    label = {r.model: f"{r.model}  ({r.vehicle_type.lower()})" for r in catalog.itertuples()}
    model_name = a.selectbox("Vehicle", catalog.model, format_func=lambda m: label[m])
    year = b.number_input("Year bought", 2005, 2026, 2020)

    st.markdown("**Where did you fill?**")
    a, b = st.columns(2)
    known_cities = sorted(set(all_bunks.city) | set(CITIES))
    city = a.selectbox("City", known_cities + [OTHER_CITY],
                       index=known_cities.index("Hyderabad") if "Hyderabad" in known_cities else 0)
    if city == OTHER_CITY:
        city = nice_name(b.text_input("City / town name", placeholder="e.g. Nellore"))
    city_bunks = all_bunks[all_bunks.city == city].sort_values(["area", "bunk_name"])
    options = list(city_bunks.bunk_id) + [NEW_BUNK]
    names = dict(zip(city_bunks.bunk_id, city_bunks.bunk_name + " · " + city_bunks.area))
    bunk_choice = st.selectbox("Petrol bunk", options, format_func=lambda x: names.get(x, x),
                               index=0 if len(city_bunks) else len(options) - 1)
    new_name = new_area = ""
    if bunk_choice == NEW_BUNK:
        a, b = st.columns(2)
        new_name = a.text_input("Bunk name", placeholder="e.g. HP near KPHB metro").strip()
        new_area = nice_name(b.text_input("Area", placeholder="e.g. Kukatpally"))

    st.markdown("**This fill**")
    a, b, c = st.columns(3)
    km = a.number_input("Km driven", min_value=1.0, max_value=2000.0, value=None, placeholder="e.g. 180")
    litres = b.number_input("Litres filled", min_value=0.2, max_value=70.0, value=None,
                            placeholder="e.g. 4.5", step=0.1)
    price = c.number_input("Price per litre (₹)", min_value=50.0, max_value=200.0, value=None,
                           placeholder="from your bill", help="Shown on the bunk's meter or bill")
    fuel = st.radio("Petrol type", list(FUEL), horizontal=True)

    st.markdown("**A few quick questions**")
    a, b = st.columns(2)
    riding = a.selectbox("Where do you ride?", list(RIDING))
    service = b.selectbox("Last service", list(SERVICE))
    pillion = a.radio("Usually with a pillion / full car?", ["No", "Yes"], horizontal=True)
    tyre = b.radio("Tyre air checked in the last 2 weeks?", ["Yes", "No"], horizontal=True)

    if st.button("Check my mileage", type="primary", width="stretch"):
        problems = []
        if not km or not litres:
            problems.append("the km and the litres")
        if not city:
            problems.append("your city")
        if bunk_choice == NEW_BUNK and not (new_name and new_area):
            problems.append("the bunk name and area")
        if problems:
            st.session_state.pop("result", None)
            st.warning("Please enter " + " and ".join(problems) + ".")
        else:
            info = catalog[catalog.model == model_name].iloc[0]
            row = prepare(pd.DataFrame([{
                "fill_id": int(fills.fill_id.max()) + 1, "user_id": "WEB", "vehicle_type": info.vehicle_type,
                "model": model_name, "engine_cc": int(info.engine_cc), "vehicle_year": int(year),
                "date": pd.Timestamp.today().normalize(),
                "bunk_id": bunk_choice if bunk_choice != NEW_BUNK else "NEW",
                "fuel_type": FUEL[fuel], "litres": float(litres), "km_driven": float(km),
                "price_per_litre": float(price or 105.0), "odometer": 0,
                "riding_style": RIDING[riding], "load": "Loaded" if pillion == "Yes" else "Solo",
                "months_since_service": SERVICE[service], "tyre_ok": tyre}]))
            row["expected_mileage"] = models["expected_mlr"].predict(row[EXP_NUM + EXP_CAT])
            row["drop_pct"] = (1 - row.mileage / row.expected_mileage) * 100
            here = fills[fills.bunk_id == row.bunk_id.iloc[0]]
            row["bunk_avg_drop"] = here.drop_pct.mean() if len(here) else 0.0
            st.session_state["result"] = row
            st.session_state["result_meta"] = {"reports": len(here), "city": city, "price_given": bool(price),
                                               "bunk_name": names.get(bunk_choice, new_name),
                                               "new_bunk": (new_name, new_area) if bunk_choice == NEW_BUNK else None}

    if "result" in st.session_state:
        row, meta = st.session_state["result"], st.session_state["result_meta"]
        r = row.iloc[0]
        mine, expected, drop = r.mileage, r.expected_mileage, r.drop_pct
        bunk_name = meta["bunk_name"]

        # ---- 1. is it abnormally low? (logistic regression + clear threshold)
        p_low = models["abnormal_logreg"].predict_proba(row[DIAG_FEATURES])[0, 1]
        is_low = drop >= 10 or (drop >= 5 and p_low >= 0.5)   # 10% = ~3x normal fill-to-fill variation
        # ---- 2. if low: bunk or vehicle? (decision tree) - only if the bunk has enough reports
        enough = meta["reports"] >= MIN_FILLS
        vehicle_reasons = []
        if r.months_since_service > 6:
            vehicle_reasons.append("your last service was a while ago")
        if r.tyre_ok == "No":
            vehicle_reasons.append("tyre air hasn't been checked recently (low air = lower mileage)")
        if not is_low:
            cause = "Normal"
        elif enough:
            cause = models["cause_tree"].predict(row[DIAG_FEATURES])[0]
        else:
            cause = "Vehicle Service" if vehicle_reasons else "Unclear"

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric(f"You ran on {r.litres:g} litres", f"{r.km_driven:,.0f} km")
        c2.metric(f"A healthy {r.model} runs on {r.litres:g} litres", f"about {expected * r.litres:,.0f} km")
        st.caption(f"That's {mine:.1f} km per litre for you vs {expected:.1f} km per litre for a healthy vehicle. "
                   f"'Healthy' already includes E20 petrol, your riding ({RIDING_TEXT[r.riding_style]}), "
                   f"a {int(r.vehicle_age)}-year-old vehicle and the load you carry.")

        if cause == "Normal":
            if drop < -40:
                better = (f"You ran **{-drop:.0f}% more** than a typical healthy {r.model} on the same petrol - "
                          "excellent! (If the tank wasn't filled full both times, mileage can look higher than it "
                          "really is - full-to-full readings give the most accurate result.)")
            elif drop < 0:
                better = "It's even a little better than expected."
            else:
                better = f"It's only {drop:.0f}% below the ideal - that's normal day-to-day variation."
            st.success("### ✅ Your mileage is normal\n" + better)
            if rated.set_index("bunk_id").rating.get(r.bunk_id) == "Suspicious":
                st.info("Note: other riders often get low mileage at this bunk, but your fill looks fine this time.")
        elif cause == "Bad Fuel":
            st.error(f"### ⚠️ {drop:.0f}% lower than it should be\n"
                     "**Most likely reason: the petrol from this bunk.**\n\n"
                     f"Other riders who filled at **{bunk_name}** also got about **{r.bunk_avg_drop:.0f}% less** "
                     "mileage than normal, while nothing points to a problem with your vehicle.")
            st.markdown("**What you can do**\n"
                        "- Fill at a different bunk next time and compare.\n"
                        "- You can ask any petrol bunk to show the **5-litre measure check** and the "
                        "**filter paper test** - they are required to do this on request.\n"
                        "- If you're sure something is wrong, complain to the oil company's helpline.")
        elif cause == "Vehicle Service":
            why = (" - " + " and ".join(vehicle_reasons)) if vehicle_reasons else ""
            others = (f"Other riders get normal mileage at {bunk_name}, so the petrol is probably fine."
                      if enough else "")
            st.warning(f"### 🔧 {drop:.0f}% lower than it should be\n"
                       f"**Most likely reason: your vehicle{why}.**\n\n{others}")
            st.markdown("**What you can do**\n"
                        "- Check tyre air (free at most bunks).\n"
                        "- Get the vehicle serviced - air filter, spark plug and chain/engine oil all affect mileage.\n"
                        "- Check again after the next full tank.")
        else:  # Unclear: low mileage, new bunk, vehicle looks fine
            st.warning(f"### 🤔 {drop:.0f}% lower than it should be\n"
                       f"**Not enough riders have reported {bunk_name} yet**, so we can't tell yet whether it's "
                       "the petrol. Your vehicle answers don't point to a problem.")
            st.markdown("**What you can do**\n"
                        "- Fill your next tank at a 🟢 bunk (see the *Petrol bunks* tab) and check again.\n"
                        "- If the next tank is normal, this bunk was probably the cause.\n"
                        "- Share this result below - it helps rate this bunk for everyone.")
        if cause != "Normal":
            extra = r.km_driven / mine - r.km_driven / expected
            approx = "" if meta["price_given"] else " (at about ₹105/litre)"
            st.markdown(f"💸 This tank cost you about **₹{extra * r.price_per_litre:.0f} more** than it should have{approx}.")

        if drop >= 50:
            st.error(f"🚨 **This is a very big drop - {drop:.0f}% below normal.** If the km and litres are right, "
                     "don't ignore it: it can mean a fuel leak, the bunk filling much less than it billed, or a "
                     "serious engine problem. Get the vehicle checked soon, and fill at a different bunk next time.")

        if r.fuel_type == "E20":
            st.info(f"ℹ️ E20 petrol by itself lowers mileage by about **{e20_effect(row):.0f}%** on a vehicle like yours. "
                    "That part is expected and is already included above.")
        sim = similar_riders_mileage(r.vehicle_type, r.engine_cc, r.vehicle_age)
        st.markdown(f"👥 Riders with vehicles similar to yours average about **{sim:.0f} km/l** "
                    "(all kinds of riding mixed together).")

        st.divider()
        location_button("result")
        origin, label = origin_for(r.bunk_id, meta["city"], meta["new_bunk"])
        if origin:
            show_recommendations(origin, label, exclude=r.bunk_id if cause == "Bad Fuel" else None,
                                 litres=r.litres, mine=mine, expected=expected)
        st.divider()

        if st.button("👍 Share this result to help other riders (anonymous)"):
            bunk_id = r.bunk_id
            if meta["new_bunk"]:
                name, area = meta["new_bunk"]
                loc = geocode(name, area, meta["city"])
                bunk_id = f"B{1 + max(int(b[1:]) for b in all_bunks.bunk_id):02d}"
                pd.DataFrame([{"bunk_id": bunk_id, "bunk_name": name, "area": area, "city": meta["city"],
                               "lat": loc[0] if loc else None, "lon": loc[1] if loc else None,
                               "true_quality": "Unknown"}]).to_csv(BUNKS_CSV, mode="a", header=False, index=False)
            cols = pd.read_csv(FILLS_CSV, nrows=0).columns
            (row.assign(bunk_id=bunk_id, cause="Unknown", date=row.date.dt.date)[cols]
             .to_csv(FILLS_CSV, mode="a", header=False, index=False))
            get_data.clear()
            st.session_state.pop("result", None)
            st.success("Thanks! Your result now counts towards this bunk's rating.")

# ================================================================ BUNKS
with tab_bunks:
    st.subheader("Petrol bunks near you")
    st.write(f"Each bunk is rated from the mileage that riders got after filling there "
             f"(a bunk needs at least {MIN_FILLS} reports to get a rating).")
    a, b = st.columns(2)
    cities = sorted(rated.city.dropna().unique())
    default_city = "Hyderabad"
    pts = rated.dropna(subset=["lat", "lon"])
    if st.session_state.get("user_loc") and len(pts):    # open the map on the rider's own city
        la, lo = st.session_state["user_loc"]
        dist = [distance_km(la, lo, x, y) for x, y in zip(pts.lat, pts.lon)]
        default_city = pts.city.iloc[dist.index(min(dist))]
    pick_city = a.selectbox("City", cities, index=cities.index(default_city) if default_city in cities else 0)
    in_city = rated[rated.city == pick_city]
    area = b.selectbox("Area", ["All areas"] + sorted(in_city.area.unique()))
    show = in_city if area == "All areas" else in_city[in_city.area == area]

    location_button("bunks")
    if st.session_state.get("user_loc"):
        show_recommendations(st.session_state["user_loc"], "your location")
    elif area != "All areas":
        pts = show.dropna(subset=["lat", "lon"])
        if len(pts):
            show_recommendations((pts.lat.mean(), pts.lon.mean()), area)
    st.divider()

    colors = {"Good": "#2ca02c", "Average": "#2ca02c", "Suspicious": "#d62728"}
    pins = show.dropna(subset=["lat", "lon"])
    st.map(pins.assign(color=pins.rating.map(colors), size=250),
           latitude="lat", longitude="lon", color="color", size="size", zoom=11 if area == "All areas" else 13)
    st.markdown("🟢 Riders get normal mileage &nbsp;&nbsp; 🔴 Many riders got much lower mileage here")

    table = show.sort_values("avg_drop", ascending=False).assign(
        Rating=lambda d: d.rating.map(RATING_TEXT),
        **{"Riders' mileage here": lambda d: d.avg_drop.map(
            lambda x: f"{x:.0f}% lower than normal" if x > 3 else "Normal")},
        Reports=lambda d: d.fills)
    st.dataframe(table[["bunk_name", "area", "Rating", "Riders' mileage here", "Reports"]]
                 .rename(columns={"bunk_name": "Petrol bunk", "area": "Area"}), hide_index=True, width="stretch")
    st.caption("Ratings come from riders' mileage, not a laboratory test of the fuel. A red bunk is "
               "'worth checking', not proof of anything. Sample data: bunk names are made up for this demo.")

# ================================================================ HOW IT WORKS
with tab_how:
    st.subheader("How FuelTruth works")
    st.markdown("""
**1. You give two numbers** - km driven and litres filled.
We divide them to get your mileage (km per litre).

**2. We work out what your vehicle *should* give.**
FuelTruth has learned from thousands of fills of different vehicles how much mileage changes with
the vehicle model, its age, E20 petrol, city traffic and carrying a pillion. So it knows, for example,
that a 6-year-old Activa in city traffic on E20 should give about 36-40 km/l.

**3. If yours is clearly lower, we find out why.** It's like asking two questions:
- *Did other riders also get low mileage at the same bunk?* → probably **the petrol**.
- *Is it only you, everywhere?* → probably **your vehicle** (service, tyre air).

**4. Every shared result makes the bunk ratings better** for everyone - in any city.
""")
    st.markdown("**How much does E20 itself reduce mileage?** (learned from the data)")
    X = fills[EXP_NUM + EXP_CAT]
    m = models["expected_mlr"]
    e20 = m.predict(X.assign(fuel_type="E20", fuel_ready="E20_" + X.e20_ready))
    prem = m.predict(X.assign(fuel_type="Premium", fuel_ready="Premium_" + X.e20_ready))
    eff = (pd.Series((1 - e20 / prem) * 100).groupby(fills["e20_ready"].values).mean()
           .rename({"Yes": "Vehicles bought 2023 or later", "No": "Older vehicles (before 2023)"}))
    st.bar_chart(eff, y_label="% less mileage on E20", x_label="", horizontal=True)
    st.caption("Newer vehicles are built for E20, so they lose less. This app shows sample data until real riders join.")