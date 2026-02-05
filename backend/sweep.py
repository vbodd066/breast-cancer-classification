# sweep.py
# Run hyperparameter + seed sweeps and save results

import random
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from data import load_data, split_and_scale
from model import build_model, train_model

# Load and prepare data
X, y = load_data()
X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

# Save scaler for later inference
joblib.dump(scaler, "tmp/scaler.pkl")

# Hyperparameter grids
architectures = [
    (20, 20),
    (20, 25),
    (20, 15),
    (25, 30),
    (25, 25),
    (40, 40),
    (15, 15),
]
activations = ["relu"]
seeds = [0, 1, 2, 3, 4]

results = []
best_acc = 0.0
best_model = None

for n1, n2 in architectures:
    for act in activations:
        for seed in seeds:
            # Set all relevant seeds
            tf.random.set_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

            model = build_model(n1, n2, act)
            model = train_model(model, X_train, y_train)

            loss, acc = model.evaluate(X_test, y_test, verbose=0)

            results.append({
                "layer1": n1,
                "layer2": n2,
                "activation": act,
                "seed": seed,
                "accuracy": acc
            })

            if acc > best_acc:
                best_acc = acc
                best_model = model

# Save sweep results
pd.DataFrame(results).to_csv("tmp/results.tsv", sep="\t", index=False)

# Save best model
best_model.save("tmp/best_model.keras")

print("Sweep complete.")
print(f"Best test accuracy observed: {best_acc:.4f}")
