"""
Experiment 7 - k-Nearest Neighbour classification
FuelTruth use:
  * classify each VEHICLE's mileage health: Good / Average / Poor
  * "Vehicles like yours" - the k most similar vehicles and their mileage
"""
try:
    from . import _path  # noqa: F401
except ImportError:
    import _path  # noqa: F401
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import MODEL_DIR, add_diagnostics, load_fills

VEH_FEATURES = ["engine_cc", "vehicle_age", "avg_drop", "drop_std", "avg_service_months", "tyre_low_rate"]


def vehicle_table(df=None):
    df = add_diagnostics(df if df is not None else load_fills())
    v = df.groupby("user_id").agg(
        model=("model", "first"), vehicle_type=("vehicle_type", "first"),
        engine_cc=("engine_cc", "first"), vehicle_age=("vehicle_age", "max"),
        avg_mileage=("mileage", "mean"), avg_drop=("drop_pct", "mean"),
        drop_std=("drop_pct", "std"), avg_service_months=("months_since_service", "mean"),
        tyre_low_rate=("tyre_low", "mean"), fills=("fill_id", "count")).reset_index()
    v["drop_std"] = v["drop_std"].fillna(0)
    v["health"] = pd.cut(v.avg_drop, [-np.inf, 2, 6, np.inf], labels=["Good", "Average", "Poor"]).astype(str)
    return v


def similar_vehicles(v, user_id, k=5):
    me = v[v.user_id == user_id].iloc[0]
    same = v[(v.vehicle_type == me.vehicle_type)].reset_index(drop=True)
    feats = same[["engine_cc", "vehicle_age"]].to_numpy(float)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(same))).fit(StandardScaler().fit_transform(feats))
    scaled = StandardScaler().fit(feats).transform([[me.engine_cc, me.vehicle_age]])
    idx = nn.kneighbors(scaled, return_distance=False)[0]
    out = same.iloc[idx]
    return out[out.user_id != user_id].head(k)


def run(user_id="U001", k=5, show=True):
    v = vehicle_table()
    X, y = v[VEH_FEATURES], v["health"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=3)
    lines = ["Choosing k (accuracy on test vehicles):"]
    best = (0, 1)
    for kk in [1, 3, 5, 7, 9]:
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=kk)).fit(Xtr, ytr)
        acc = accuracy_score(yte, m.predict(Xte))
        lines.append(f"  k={kk}: {acc:.2%}")
        if acc > best[0]:
            best = (acc, kk)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best[1])).fit(X, y)
    joblib.dump(knn, os.path.join(MODEL_DIR, "health_knn.joblib"))

    me = v[v.user_id == user_id].iloc[0]
    pred = knn.predict(v[v.user_id == user_id][VEH_FEATURES])[0]
    sim = similar_vehicles(v, user_id, k)
    lines += ["", f"Best k = {best[1]}",
              f"\n{user_id}: {me.model}, {me.vehicle_age} yrs, avg {me.avg_mileage:.1f} km/l, "
              f"avg drop vs expected {me.avg_drop:.1f}%  ->  predicted health: {pred}",
              "\nVehicles like yours (nearest neighbours by engine size & age):",
              sim[["user_id", "model", "vehicle_age", "avg_mileage", "health"]].round(1).to_string(index=False)]
    text = "\n".join(lines)
    if show:
        print(text)
    return {"text": text, "figs": [], "similar": sim, "health": pred}


if __name__ == "__main__":
    run()
