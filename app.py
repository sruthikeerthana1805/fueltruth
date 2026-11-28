"""
FuelTruth - website for everyday riders
Run:  streamlit run app.py

(The 10 lab programs are NOT part of the website. Run them from the terminal:
   python train_all.py            or e.g.   python lab/exp06_decision_tree.py )
"""
import importlib
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from common import (DIAG_FEATURES, EXP_CAT, EXP_NUM, FILLS_CSV, MODEL_DIR,
                    add_diagnostics, load_bunks, load_fills, prepare)
from lab.exp07_knn import vehicle_table
from lab.exp09_kmeans import bunk_table, cluster_bunks

st.set_page_config(page_title="FuelTruth", page_icon="⛽", layout="centered",
                   initial_sidebar_state="collapsed")

PRICE = 107.5
SERVICE = {"Less than 3 months ago": 1.5, "3 to 6 months ago": 4.5,
           "6 to 12 months ago": 9.0, "More than a year ago": 14.0}
RIDING = {"Mostly city traffic": "City", "Mix of city and open roads": "Mixed", "Mostly highway": "Highway"}
FUEL = {"Normal petrol (E20)": "E20", "Premium / power petrol": "Premium"}
RATING_TEXT = {"Good": "🟢 Good", "Average": "🟢 Good", "Suspicious": "🔴 Many low-mileage reports"}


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
    bunks, _ = cluster_bunks(bunk_table(raw))
    vehicles = vehicle_table(raw)
    return fills, bunks, vehicles


models = get_models()
fills, rated, vehicles = get_data()
all_bunks = load_bunks()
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
    m = models["expected_mlr"]
    X = row[EXP_NUM + EXP_CAT]
    e20 = m.predict(X.assign(fuel_type="E20", fuel_ready="E20_" + X.e20_ready))[0]
    prem = m.predict(X.assign(fuel_type="Premium", fuel_ready="Premium_" + X.e20_ready))[0]
    return (1 - e20 / prem) * 100


# ---------------------------------------------------------------- header
st.title("⛽ FuelTruth")
st.markdown("##### Getting less mileage since E20 petrol? Find out if it's **normal**, your **vehicle**, or the **petrol bunk**.")

tab_check, tab_bunks, tab_how = st.tabs(["Check my mileage", "Petrol bunks", "How it works"])

# ================================================================ CHECK
with tab_check:
    with st.expander("📏 How do I measure my mileage? (2 minutes)"):
        st.markdown("1. Fill the tank **full** and set your **trip meter to 0**.\n"
                    "2. Ride normally for a few days.\n"
                    "3. Fill the tank **full** again. Note the **trip meter km** and the **litres** you just filled.\n"
                    "4. Enter those two numbers below.")

    with st.form("check"):
        st.markdown("**Your vehicle**")
        a, b = st.columns([2, 1])
        label = {r.model: f"{r.model}  ({r.vehicle_type.lower()})" for r in catalog.itertuples()}
        model_name = a.selectbox("Vehicle", catalog.model, format_func=lambda m: label[m])
        year = b.number_input("Year bought", 2005, 2026, 2020)

        st.markdown("**This fill**")
        a, b = st.columns(2)
        km = a.number_input("Km on trip meter", min_value=1.0, max_value=2000.0, value=None,
                            placeholder="e.g. 180")
        litres = b.number_input("Litres filled", min_value=0.2, max_value=70.0, value=None,
                                placeholder="e.g. 4.5", step=0.1)
        bunk_label = dict(zip(all_bunks.bunk_id, all_bunks.bunk_name))
        bunk_id = a.selectbox("Petrol bunk", all_bunks.bunk_id, format_func=lambda x: bunk_label[x])
        fuel = b.selectbox("Petrol type", list(FUEL))

        st.markdown("**A few quick questions**")
        a, b = st.columns(2)
        riding = a.selectbox("Where do you ride?", list(RIDING))
        service = b.selectbox("Last service", list(SERVICE))
        pillion = a.radio("Usually with a pillion / full car?", ["No", "Yes"], horizontal=True)
        tyre = b.radio("Tyre air checked in the last 2 weeks?", ["Yes", "No"], horizontal=True)
        submitted = st.form_submit_button("Check my mileage", type="primary", width="stretch")

    if submitted:
        if not km or not litres:
            st.warning("Please enter both the km and the litres.")
            st.stop()
        info = catalog[catalog.model == model_name].iloc[0]
        row = prepare(pd.DataFrame([{
            "fill_id": int(fills.fill_id.max()) + 1, "user_id": "WEB", "vehicle_type": info.vehicle_type,
            "model": model_name, "engine_cc": int(info.engine_cc), "vehicle_year": int(year),
            "date": pd.Timestamp.today().normalize(), "bunk_id": bunk_id, "fuel_type": FUEL[fuel],
            "litres": float(litres), "km_driven": float(km), "price_per_litre": PRICE, "odometer": 0,
            "riding_style": RIDING[riding], "load": "Loaded" if pillion == "Yes" else "Solo",
            "months_since_service": SERVICE[service], "tyre_ok": tyre}]))
        row["expected_mileage"] = models["expected_mlr"].predict(row[EXP_NUM + EXP_CAT])
        row["drop_pct"] = (1 - row.mileage / row.expected_mileage) * 100
        here = fills[fills.bunk_id == bunk_id]
        row["bunk_avg_drop"] = here.drop_pct.mean() if len(here) else 0.0
        st.session_state["result"] = row

    if "result" in st.session_state:
        row = st.session_state["result"]
        r = row.iloc[0]
        mine, expected, drop = r.mileage, r.expected_mileage, r.drop_pct
        vname = r.model

        # ---- 1. are the numbers believable?
        if mine > expected * 1.6 or mine < expected * 0.3:
            st.error(f"**These numbers don't look right.** {r.km_driven:.0f} km on {r.litres:g} litres = "
                     f"**{mine:.1f} km per litre**, but a {vname} normally gives around **{expected:.0f} km/l**.\n\n"
                     "Please check the trip meter km and the litres (they should be from one full tank to the next).")
            st.stop()

        # ---- 2. is it abnormally low? (logistic regression + clear threshold)
        p_low = models["abnormal_logreg"].predict_proba(row[DIAG_FEATURES])[0, 1]
        is_low = (drop >= 5 and p_low >= 0.5) or drop >= 20
        # ---- 3. if low: bunk or vehicle? (decision tree)
        cause = models["cause_tree"].predict(row[DIAG_FEATURES])[0] if is_low else "Normal"

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Your mileage", f"{mine:.1f} km/l")
        c2.metric(f"A healthy {vname} should give", f"{expected:.1f} km/l")
        st.caption(f"'Should give' already includes E20 petrol, your riding ({ {v: k for k, v in RIDING.items()}[r.riding_style].lower()}), "
                   f"a {int(r.vehicle_age)}-year-old vehicle and the load you carry.")

        if cause == "Normal":
            st.success("### ✅ Your mileage is normal\n"
                       + ("It's even a little better than expected. " if drop < 0 else
                          f"It's only {drop:.0f}% below the ideal - that's normal day-to-day variation. "))
            if rated.set_index("bunk_id").rating.get(r.bunk_id) == "Suspicious":
                st.info("Note: other riders often get low mileage at this bunk, but your fill looks fine this time.")
        else:
            others = r.bunk_avg_drop
            if cause == "Bad Fuel":
                st.error(f"### ⚠️ {drop:.0f}% lower than it should be\n"
                         "**Most likely reason: the petrol from this bunk.**\n\n"
                         f"Other riders who filled at **{bunk_label[r.bunk_id]}** also got about "
                         f"**{others:.0f}% less** mileage than normal, while nothing points to a problem with your vehicle.")
                st.markdown("**What you can do**\n"
                            "- Fill at a different bunk next time and compare.\n"
                            "- You can ask any petrol bunk to show the **5-litre measure check** and the "
                            "**filter paper test** - they are required to do this on request.\n"
                            "- If you're sure something is wrong, complain to the oil company's helpline.")
            else:
                reasons = []
                if r.months_since_service > 6:
                    reasons.append("your last service was a while ago")
                if r.tyre_ok == "No":
                    reasons.append("tyre air hasn't been checked recently (low air = lower mileage)")
                why = (" - " + " and ".join(reasons)) if reasons else ""
                st.warning(f"### 🔧 {drop:.0f}% lower than it should be\n"
                           f"**Most likely reason: your vehicle{why}.**\n\n"
                           f"Other riders get normal mileage at {bunk_label[r.bunk_id]}, so the petrol is probably fine.")
                st.markdown("**What you can do**\n"
                            "- Check tyre air (free at most bunks).\n"
                            "- Get the vehicle serviced - air filter, spark plug and chain/engine oil all affect mileage.\n"
                            "- Check again after the next full tank.")
            extra = r.km_driven / mine - r.km_driven / expected
            st.markdown(f"💸 This tank cost you about **₹{extra * PRICE:.0f} more** than it should have.")

        if r.fuel_type == "E20":
            st.info(f"ℹ️ E20 petrol by itself lowers mileage by about **{e20_effect(row):.0f}%** on a vehicle like yours. "
                    "That part is expected and is already included above.")
        sim = similar_riders_mileage(r.vehicle_type, r.engine_cc, r.vehicle_age)
        st.markdown(f"👥 Riders with vehicles similar to yours average about **{sim:.0f} km/l** "
                    "(all kinds of riding mixed together).")

        if st.button("👍 Share this result to help other riders (anonymous)"):
            cols = pd.read_csv(FILLS_CSV, nrows=0).columns
            row.assign(cause="Unknown", date=row.date.dt.date)[cols].to_csv(FILLS_CSV, mode="a", header=False, index=False)
            get_data.clear()
            st.success("Thanks! Your result now counts towards this bunk's rating.")

# ================================================================ BUNKS
with tab_bunks:
    st.subheader("Petrol bunks near you")
    st.write("Each bunk is rated from the mileage that riders got after filling there.")
    areas = ["All areas"] + sorted(rated.area.unique())
    area = st.selectbox("Area", areas)
    show = rated if area == "All areas" else rated[rated.area == area]
    colors = {"Good": "#2ca02c", "Average": "#2ca02c", "Suspicious": "#d62728"}
    st.map(show.assign(color=show.rating.map(colors), size=300),
           latitude="lat", longitude="lon", color="color", size="size", zoom=10)
    st.markdown("🟢 Riders get normal mileage &nbsp;&nbsp; 🔴 Many riders got much lower mileage here")

    table = show.sort_values("avg_drop", ascending=False).assign(
        Rating=lambda d: d.rating.map(RATING_TEXT),
        **{"Riders' mileage here": lambda d: d.avg_drop.map(
            lambda x: f"{x:.0f}% lower than normal" if x > 3 else "Normal")},
        Reports=lambda d: d.fills)
    st.dataframe(table[["bunk_name", "Rating", "Riders' mileage here", "Reports"]]
                 .rename(columns={"bunk_name": "Petrol bunk"}), hide_index=True, width="stretch")
    st.caption("Ratings come from riders' mileage, not a laboratory test of the fuel. A red bunk is "
               "'worth checking', not proof of anything. Sample data: bunk names are made up for this demo.")

# ================================================================ HOW IT WORKS
with tab_how:
    st.subheader("How FuelTruth works")
    st.markdown("""
**1. You give two numbers** - km on the trip meter and litres filled.
We divide them to get your mileage (km per litre).

**2. We work out what your vehicle *should* give.**
FuelTruth has learned from hundreds of fills of different vehicles how much mileage changes with
the vehicle model, its age, E20 petrol, city traffic and carrying a pillion. So it knows, for example,
that a 6-year-old Activa in city traffic on E20 should give about 38-40 km/l.

**3. If yours is clearly lower, we find out why.** It's like asking two questions:
- *Did other riders also get low mileage at the same bunk?* → probably **the petrol**.
- *Is it only you, everywhere?* → probably **your vehicle** (service, tyre air).

**4. Every shared result makes the bunk ratings better** for everyone.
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
