"""Run all 10 lab experiments in order and train every model the app needs.
Usage:  python train_all.py
"""
import importlib
import time

EXPERIMENTS = [
    "exp01_stats", "exp02_arrays", "exp03_pandas_matplotlib", "exp04_find_s",
    "exp05_regression", "exp06_decision_tree", "exp07_knn", "exp08_logistic",
    "exp09_kmeans", "exp10_mlp_keras",
]

if __name__ == "__main__":
    for name in EXPERIMENTS:
        print("\n" + "=" * 70 + f"\n{name}\n" + "=" * 70)
        t = time.time()
        importlib.import_module(f"lab.{name}").run()
        print(f"[done in {time.time() - t:.1f}s]")
    print("\nAll experiments finished. Models in models/, charts in outputs/.")
