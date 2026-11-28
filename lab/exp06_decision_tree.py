"""
Experiment 6 - Decision Tree
FuelTruth use: when a fill's mileage IS too low (decided by Exp 8), find WHY:
    Bad Fuel (the petrol bunk)  vs  Vehicle Service (the vehicle itself)

Step 1 (Exp 8, logistic regression): is this fill abnormally low?   yes / no
Step 2 (this tree)                 : if yes -> bunk or vehicle?
"""
try:
    from . import _path  # noqa: F401
except ImportError:
    import _path  # noqa: F401
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from common import DIAG_FEATURES, MODEL_DIR, add_diagnostics, load_fills, save_fig


def run(show=True):
    df = add_diagnostics(load_fills())
    df = df[df.cause != "Unknown"]          # learn only from fills with a confirmed cause
    low = df[df.cause.isin(["Bad Fuel", "Vehicle Service"])]   # only confirmed low fills                  # only fills that really were low
    X, y = low[DIAG_FEATURES], low["cause"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=8, random_state=0)
    tree.fit(Xtr, ytr)
    pred = tree.predict(Xte)
    acc = accuracy_score(yte, pred)
    joblib.dump(tree, os.path.join(MODEL_DIR, "cause_tree.joblib"))

    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(tree, feature_names=DIAG_FEATURES, class_names=tree.classes_, filled=True,
              fontsize=9, ax=ax, impurity=False, proportion=True)
    ax.set_title("Decision tree: low mileage - is it the bunk or the vehicle?")
    save_fig(fig, "exp06_tree.png")

    text = (f"Trained on {len(low)} low-mileage fills (Bad Fuel vs Vehicle Service)\n"
            f"Accuracy on test set: {acc:.2%}\n\n"
            + classification_report(yte, pred) +
            "\nThe tree as rules:\n" + export_text(tree, feature_names=DIAG_FEATURES) +
            "\nModel saved to models/cause_tree.joblib")
    if show:
        print(text)
    return {"text": text, "figs": [fig], "accuracy": acc}


if __name__ == "__main__":
    run()
