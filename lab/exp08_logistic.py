"""
Experiment 8 - Logistic Regression
FuelTruth use: probability that a fill is ABNORMAL (bad fuel or vehicle problem),
not just the normal E20 / traffic effect.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import DIAG_FEATURES, MODEL_DIR, add_diagnostics, load_fills, save_fig


def run(show=True):
    df = add_diagnostics(load_fills())
    X, y = df[DIAG_FEATURES], df["abnormal"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=5, stratify=y)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    joblib.dump(model, os.path.join(MODEL_DIR, "abnormal_logreg.joblib"))

    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=["Normal", "Abnormal"], ax=ax, colorbar=False)
    ax.set_title("Logistic regression: abnormal fill?")
    save_fig(fig, "exp08_confusion.png")

    coefs = model[-1].coef_[0]
    text = (f"Accuracy: {accuracy_score(yte, pred):.2%}    ROC-AUC: {roc_auc_score(yte, proba):.3f}\n\n"
            + classification_report(yte, pred, target_names=["Normal", "Abnormal"]) +
            "\nCoefficients (positive = raises the chance of an abnormal fill):\n" +
            "\n".join(f"  {f:22s} {c:+.2f}" for f, c in sorted(zip(DIAG_FEATURES, coefs), key=lambda t: -abs(t[1]))) +
            "\n\nModel saved to models/abnormal_logreg.joblib")
    if show:
        print(text)
    return {"text": text, "figs": [fig]}


if __name__ == "__main__":
    run()
