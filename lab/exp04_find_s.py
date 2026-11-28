"""
Experiment 4 - FIND-S algorithm (most specific hypothesis)
FuelTruth use: learn the pattern of a "bad mileage fill" from labelled examples.

Attributes: VehicleAge, Fuel, BunkHistory, Riding, Service, Tyres  -> BadFill?
data/finds_training.csv holds small labelled examples (like the lab's EnjoySport
table). From real data the app builds the same table from the user's own fills.
"""
try:
    from . import _path  # noqa: F401
except ImportError:
    import _path  # noqa: F401
import os
import pandas as pd
from common import DATA_DIR

ATTRS = ["VehicleAge", "Fuel", "BunkHistory", "Riding", "Service", "Tyres"]


def find_s(rows, target):
    """rows: list of attribute lists, target: list of 'Yes'/'No'."""
    hypothesis = None
    steps = []
    for x, y in zip(rows, target):
        if y != "Yes":                 # FIND-S ignores negative examples
            steps.append((x, y, "ignored (negative)", list(hypothesis) if hypothesis else None))
            continue
        if hypothesis is None:         # first positive example
            hypothesis = list(x)
        else:                          # generalise where it disagrees
            hypothesis = [h if h == v else "?" for h, v in zip(hypothesis, x)]
        steps.append((x, y, "generalised", list(hypothesis)))
    return hypothesis, steps


def run(show=True):
    df = pd.read_csv(os.path.join(DATA_DIR, "finds_training.csv"))
    rows = df[ATTRS].values.tolist()
    h, steps = find_s(rows, df["BadFill"].tolist())
    lines = ["Training examples:", df.to_string(index=False), "", "Steps:"]
    for i, (x, y, act, hyp) in enumerate(steps, 1):
        lines.append(f"  {i}. {x} -> {y:3s} : {act:20s} h = {hyp}")
    lines += ["", f"Most specific hypothesis: {h}", "",
              "Meaning: a fill is BAD when " +
              " AND ".join(f"{a} = {v}" for a, v in zip(ATTRS, h) if v != "?") +
              "  (other attributes don't matter)"]
    text = "\n".join(lines)
    if show:
        print(text)
    return {"text": text, "figs": [], "hypothesis": h}


if __name__ == "__main__":
    run()
