"""
Experiment 5 - (a) Simple Linear Regression + correlation
               (b) Multiple Linear Regression with scikit-learn
FuelTruth use:
  (a) how strongly does vehicle AGE affect mileage?  (like Salary vs Experience)
  (b) the core model: EXPECTED mileage of a vehicle under given conditions.
      Actual mileage far below expected => something is wrong.
"""
try:
    from . import _path  # noqa: F401
except ImportError:
    import _path  # noqa: F401
import os
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from common import EXP_CAT, EXP_NUM, MODEL_DIR, load_fills, save_fig, trainable


def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), EXP_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), EXP_CAT),
    ])


def simple_lr(df, model_name="Honda Activa 6G"):
    d = df[(df.model == model_name) & (df.fuel_type == "E20")]
    x, y = d.vehicle_age.to_numpy(float), d.mileage.to_numpy(float)
    # least squares by formula (same as the lab program)
    b1 = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    b0 = y.mean() - b1 * x.mean()
    r = np.corrcoef(x, y)[0, 1]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.scatter(x, y, alpha=.5, label="fills")
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, b0 + b1 * xs, color="red", label=f"y = {b0:.1f} + {b1:.2f}x")
    ax.set_xlabel("vehicle age (years)"); ax.set_ylabel("mileage (km/l)")
    ax.set_title(f"Simple LR: age vs mileage - {model_name} on E20"); ax.legend()
    save_fig(fig, "exp05a_simple_lr.png")
    text = (f"(a) Simple Linear Regression ({model_name}, E20 fills: {len(d)})\n"
            f"    Correlation r = {r:.3f}  ({'negative' if r < 0 else 'positive'} relationship)\n"
            f"    mileage = {b0:.2f} + ({b1:.3f}) x age\n"
            f"    => every extra year costs about {abs(b1):.2f} km/l")
    return text, fig


def make_mlr():
    # log-target: fuel/age effects are percentages, so they become additive in log space
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", make_preprocessor()), ("lr", LinearRegression())]),
        func=np.log, inverse_func=np.exp)


def train_mlr(df):
    df = trainable(df)
    X, y = df[EXP_NUM + EXP_CAT], df["mileage"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=1)
    model = make_mlr()
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {"r2": r2_score(yte, pred), "mae": mean_absolute_error(yte, pred)}
    model.fit(X, y)  # final model on all data
    joblib.dump(model, os.path.join(MODEL_DIR, "expected_mlr.joblib"))
    return model, metrics, (yte, pred)


def run(show=True):
    df = load_fills()
    t1, fig1 = simple_lr(df)
    model, m, (yte, pred) = train_mlr(df)

    fig2, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(yte, pred, alpha=.4)
    lim = [yte.min(), yte.max()]
    ax.plot(lim, lim, "r--"); ax.set_xlabel("actual km/l"); ax.set_ylabel("predicted km/l")
    ax.set_title("Multiple LR: expected vs actual"); save_fig(fig2, "exp05b_mlr.png")

    sample = df.iloc[[0]][EXP_NUM + EXP_CAT]
    exp = model.predict(sample)[0]
    t2 = (f"\n(b) Multiple Linear Regression - expected mileage model\n"
          f"    Features: {', '.join(sample.columns)}\n"
          f"    Test R^2 = {m['r2']:.3f}   MAE = {m['mae']:.2f} km/l\n"
          f"    Example: {sample.model.iloc[0]}, {sample.vehicle_age.iloc[0]} yrs old, "
          f"{sample.fuel_type.iloc[0]}, {sample.riding_style.iloc[0]} -> expected {exp:.1f} km/l\n"
          f"    Model saved to models/expected_mlr.joblib")
    text = t1 + "\n" + t2
    if show:
        print(text)
    return {"text": text, "figs": [fig1, fig2], "metrics": m}


if __name__ == "__main__":
    run()