"""
Experiment 9 - K-Means clustering
FuelTruth use: group petrol bunks into Good / Average / Suspicious using the
mileage results of everyone who filled there (crowdsourced).
"""
try:
    from . import _path  # noqa: F401
except ImportError:
    import _path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from common import add_diagnostics, load_bunks, load_fills, save_fig

FEATURES = ["avg_drop", "drop_std", "abnormal_rate"]
MIN_FILLS = 5


def bunk_table(df=None):
    df = add_diagnostics(df if df is not None else load_fills())
    df["big_drop"] = (df.drop_pct > 10).astype(int)
    # drop_capped: one extreme report can't make a bunk look bad on its own
    b = df.groupby("bunk_id").agg(fills=("fill_id", "count"), avg_drop=("drop_capped", "mean"),
                                  drop_std=("drop_capped", "std"), abnormal_rate=("big_drop", "mean")).reset_index()
    b = b.merge(load_bunks(), on="bunk_id", how="left")
    return b[b.fills >= MIN_FILLS].reset_index(drop=True)


def cluster_bunks(b, k=3):
    X = StandardScaler().fit_transform(b[FEATURES].fillna(0))
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    b = b.copy()
    b["cluster"] = km.labels_
    order = b.groupby("cluster").avg_drop.mean().sort_values().index   # lowest drop = best
    names = dict(zip(order, ["Good", "Average", "Suspicious"]))
    b["rating"] = b.cluster.map(names)
    return b, X


def run(show=True):
    b = bunk_table()
    X = StandardScaler().fit_transform(b[FEATURES].fillna(0))
    inertias = [KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).inertia_ for k in range(1, 8)]
    b, _ = cluster_bunks(b)

    fig1, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(range(1, 8), inertias, marker="o"); ax.set_xlabel("k"); ax.set_ylabel("inertia (WCSS)")
    ax.set_title("Elbow method"); save_fig(fig1, "exp09_elbow.png")

    fig2, ax = plt.subplots(figsize=(6, 4))
    colors = {"Good": "#2ca02c", "Average": "#ff7f0e", "Suspicious": "#d62728"}
    for r, g in b.groupby("rating"):
        ax.scatter(g.avg_drop, g.abnormal_rate * 100, s=g.fills * 3, c=colors[r], label=r, alpha=.7)
    ax.set_xlabel("average mileage drop vs expected (%)"); ax.set_ylabel("% fills with >10% drop")
    ax.set_title("Petrol bunk clusters"); ax.legend(); save_fig(fig2, "exp09_clusters.png")

    sus = b[b.rating == "Suspicious"]
    hit = (sus.true_quality == "Bad").sum()
    total_bad = (b.true_quality == "Bad").sum()
    text = (f"Bunks with at least {MIN_FILLS} fills: {len(b)}\n"
            f"Elbow inertia for k=1..7: {np.round(inertias, 1)}\n\n"
            + b.groupby("rating")[["avg_drop", "abnormal_rate", "fills"]].mean().round(2).to_string() +
            "\n\nSuspicious bunks:\n" +
            sus[["bunk_id", "bunk_name", "fills", "avg_drop", "abnormal_rate"]].round(2).to_string(index=False) +
            f"\n\nCheck against the simulator's hidden truth: found {hit} of {total_bad} truly bad bunks"
            + " (only possible with sample data).")
    if show:
        print(text)
    return {"text": text, "figs": [fig1, fig2], "bunks": b}


if __name__ == "__main__":
    run()