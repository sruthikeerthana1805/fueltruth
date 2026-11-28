"""
Experiment 10 - Multi-Layer Perceptron (MLP) for Regression using Keras
FuelTruth use: a neural-network version of the expected-mileage model,
compared with the Multiple Linear Regression from Experiment 5.
"""
try:
    from . import _path  # noqa: F401
except ImportError:
    import _path  # noqa: F401
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from common import EXP_CAT, EXP_NUM, MODEL_DIR, load_fills, save_fig, trainable
from lab.exp05_regression import make_mlr, make_preprocessor


def build_model(n_inputs):
    from tensorflow import keras
    model = keras.Sequential([
        keras.layers.Input(shape=(n_inputs,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1),                      # regression output: log(km/l)
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.003), loss="mse", metrics=["mae"])
    return model


def run(show=True, epochs=150):
    from tensorflow import keras
    keras.utils.set_random_seed(0)
    df = trainable(load_fills())
    X, y = df[EXP_NUM + EXP_CAT], df["mileage"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=1)
    prep = make_preprocessor().fit(Xtr)
    Xtr_p, Xte_p = prep.transform(Xtr).toarray(), prep.transform(Xte).toarray()

    model = build_model(Xtr_p.shape[1])
    # train on log(km/l) so the network learns % effects, like Exp 5 does
    hist = model.fit(Xtr_p, np.log(ytr), validation_split=0.15, epochs=epochs, batch_size=32, verbose=0,
                     callbacks=[keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)])
    pred = np.exp(model.predict(Xte_p, verbose=0).ravel())
    mlr_pred = make_mlr().fit(Xtr, ytr).predict(Xte)   # same split -> fair comparison

    model.save(os.path.join(MODEL_DIR, "expected_mlp.keras"))
    joblib.dump(prep, os.path.join(MODEL_DIR, "mlp_preprocessor.joblib"))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(hist.history["loss"], label="train loss"); ax.plot(hist.history["val_loss"], label="val loss")
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE"); ax.legend()
    ax.set_title("MLP training curve"); save_fig(fig, "exp10_loss.png")

    summary = []
    model.summary(print_fn=lambda s: summary.append(s))
    text = ("\n".join(summary) +
            f"\n\nTrained for {len(hist.history['loss'])} epochs\n"
            f"MLP (Keras)          : R^2 = {r2_score(yte, pred):.3f}   MAE = {mean_absolute_error(yte, pred):.2f} km/l\n"
            f"Multiple LR (Exp 5)  : R^2 = {r2_score(yte, mlr_pred):.3f}   MAE = {mean_absolute_error(yte, mlr_pred):.2f} km/l\n"
            "\nSample predictions (actual -> MLP):\n" +
            "\n".join(f"  {a:6.1f} -> {p:6.1f}" for a, p in zip(yte[:6], pred[:6])) +
            "\n\nModel saved to models/expected_mlp.keras")
    if show:
        print(text)
    return {"text": text, "figs": [fig]}


if __name__ == "__main__":
    run()